//! The cases of a pair placed under a document whose pair bindings ask a
//! fact of the request. The call makes the request, and the binding the
//! request takes decides the pair's first decision and names its kept
//! record. A decode decided again on the placement finds the binding of
//! the request it is handed, and reads that binding's sessions rule and
//! its routing key. Where that call reads another key than the first call
//! read, the request's count follows the key.

use smg_worker::identity::basic::WorkerLoadGuard;

use super::*;
use crate::{
    document::spec::Bounds,
    engine::{framework::Engine, view::fingerprint},
    tracking::{Placed, PlacedPair, Stated},
};

/// A prompt the document's first binding takes, and one it leaves to the
/// second.
const LONG: &[u32] = &[7; 8];
const SHORT: &[u32] = &[7; 7];

/// The stock pair document, round robin for its prefills and the fewest
/// requests for its decodes, stated by two bindings. A prompt of eight
/// token ids or more pairs under the prefill profile `long`, a copy of the
/// preset's, and every other request under `prefill`. Both bindings name
/// the one decode profile. A pair's decode is picked after its prefill,
/// and every decision is kept as a sample.
fn sized_pairs() -> PolicySpec {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    document.explain.sample = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let long = document.profiles["prefill"].clone();
    document.profiles.insert("long".to_owned(), long);
    let mut first = document.bindings[0].clone();
    first.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    first
        .profiles
        .insert("prefill".to_owned(), "long".to_owned());
    document.bindings.insert(0, first);
    document
}

/// [`sized_pairs`] in a host's engine.
fn pairs_by_size() -> &'static InProcess {
    hosted(engine_of(&sized_pairs()))
}

/// A pair is placed by the binding its prompt's size names among its
/// model's pair bindings. The placement names that binding's prefill
/// profile by its label, beside the one decode profile the model's pair
/// bindings name, and the record kept of the decision names the binding.
/// A request that states no prompt has the size zero.
#[test]
fn a_pair_is_placed_by_the_binding_its_prompt_size_names() {
    let engine = pairs_by_size();
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let placed_by = |tokens: Option<&'static [u32]>, id: &'static str| {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = tokens;
        request.request_id = Some(id);
        let placement = engine.place(&request).expect("a placement");
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        let names = record.names(engine.standing_spec().engine());
        assert_eq!(names.expect("its names").plan, "pd-pair", "{id}");
        (placement.profile, placement.decode_profile, record.binding)
    };
    let decode = Some("decode");
    assert_eq!(placed_by(Some(LONG), "eight"), ("long", decode, Some(0)));
    assert_eq!(
        placed_by(Some(SHORT), "seven"),
        ("prefill", decode, Some(1))
    );
    assert_eq!(placed_by(None, "none"), ("prefill", decode, Some(1)));
}

/// The stock pair document stated by three bindings, in the engine of a
/// host that states a request's tenant and its priority band. The first
/// takes the pairs of the tenant `acme` under the prefill profile `tenants`,
/// the second the pairs of band 100 and above under `banded`, and the third
/// every other pair under `prefill`. The three name the one decode profile,
/// and every decision is kept as a sample.
fn pairs_by_caller() -> &'static InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    document.explain.sample = 1;
    let prefill = document.profiles["prefill"].clone();
    let mut by_tenant = document.bindings[0].clone();
    by_tenant.matcher.tenant = Some("acme".to_owned());
    let mut by_band = document.bindings[0].clone();
    by_band.matcher.priority = Some(Bounds {
        min: Some(100),
        max: None,
    });
    for (binding, name) in [(&mut by_tenant, "tenants"), (&mut by_band, "banded")] {
        document.profiles.insert(name.to_owned(), prefill.clone());
        binding
            .profiles
            .insert("prefill".to_owned(), name.to_owned());
    }
    document.bindings.insert(0, by_band);
    document.bindings.insert(0, by_tenant);
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

/// A pair is placed by the binding its caller names among its model's pair
/// bindings, under a host that states the caller. A tenant is matched by
/// its text and by its fingerprint alike, and a band by its number. The
/// first binding that takes the request decides it, so the tenant's pair in
/// a high band stays the tenant's. A pair that states no caller is of no
/// tenant and in band zero, and the last binding takes it.
#[test]
fn a_pair_is_placed_by_the_binding_its_caller_names() {
    let engine = pairs_by_caller();
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let acme = fingerprint(b"acme");
    let placed_by = |tenant: Option<&'static str>, hash: u64, band: i32, id: &'static str| {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        (request.tenant, request.tenant_hash, request.priority) = (tenant, hash, band);
        request.request_id = Some(id);
        let placement = engine.place(&request).expect("a placement");
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        (placement.profile, record.binding)
    };
    assert_eq!(placed_by(Some("acme"), 0, 0, "text"), ("tenants", Some(0)));
    assert_eq!(placed_by(None, acme, 0, "print"), ("tenants", Some(0)));
    assert_eq!(placed_by(None, acme, 200, "both"), ("tenants", Some(0)));
    assert_eq!(
        placed_by(Some("other"), 0, 100, "band"),
        ("banded", Some(1))
    );
    assert_eq!(
        placed_by(Some("other"), 0, 99, "under"),
        ("prefill", Some(2))
    );
    assert_eq!(placed_by(None, 0, 0, "none"), ("prefill", Some(2)));
}

/// A pair's request that names a profile is placed as one that names none,
/// under a document whose pair bindings ask a fact of the request. No
/// pair's binding says `override: allowed` here, so the binding that takes
/// the request ignores the name, whatever another binding says. Here a
/// binding of one profile, of another model, says the word. The call finds
/// the pair's binding by the request, and the pair is placed by the binding
/// its prompt's size names.
#[test]
fn a_pairs_name_is_ignored_beside_a_match_on_the_request() {
    let mut document = sized_pairs();
    let allowed = r#"{"match":{"model":"other-*"},"profile":"decode","override":"allowed"}"#;
    let allowed = serde_json::from_str(allowed).expect("a binding");
    document.bindings.insert(0, allowed);
    let catalog = StageRegistry::builtin().naming_profiles();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    for (tokens, id, prefill, binding) in
        [(LONG, "eight", "long", 1), (SHORT, "seven", "prefill", 2)]
    {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        request.request_id = Some(id);
        let placement = engine.place_overriding(&request, b"decode");
        let placement = placement.expect("a placement");
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, (prefill, Some("decode")), "{id}");
        let record = engine.explained(id.as_bytes());
        let record = record.expect("the decision is kept");
        assert_eq!(record.binding, Some(binding), "{id}");
    }
}

/// A pair's decode decided again on its placement runs under the binding
/// the request its call is handed takes. The model's pair bindings name one
/// decode profile, so a call that states a size of the other binding runs
/// it: the decode that holds the fewest requests at the call is taken,
/// whatever the first decision named, and the placement names its two
/// profiles as it did.
#[test]
fn a_decode_decided_again_runs_the_one_decode_profile_whatever_size_its_call_states() {
    let engine = pairs_by_size();
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let sized = |tokens: &'static [u32]| {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        request.decode_again = true;
        request
    };
    let (named, other) = (&lists.decodes[0], &lists.decodes[1]);
    for (first, again, prefill) in [(LONG, SHORT, "long"), (SHORT, LONG, "prefill")] {
        let (asked, called) = (sized(first), sized(again));
        // At the first call the second decode holds a request. Behind the
        // prefill's send the two change places.
        other.increment_load();
        let mut placement = engine.place(&asked).expect("a placement");
        assert_eq!(lists.places(&placement), (0, 0), "{prefill}");
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, (prefill, Some("decode")));
        placement.sent(Side::Prefill);
        other.decrement_load();
        named.increment_load();
        assert_eq!(placement.decode_again(&called), Ok(()), "{prefill}");
        assert_eq!(lists.places(&placement), (0, 1), "{prefill}");
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, (prefill, Some("decode")));
        named.decrement_load();
    }
}

/// A pair's decode decided again on its placement runs under the sessions
/// rule of the binding its request takes. Here the short prompts' binding
/// states a rule, and the long prompts' binding states none. A session's
/// first short request is sent on both sides, and pins its key there. Its
/// second one asks its decode again behind the prefill's send, when the
/// other decode holds the fewest requests: the key's pin answers the call,
/// and the decode stays. A long request of the same header runs under no
/// rule at both calls, and its decode call takes the decode that holds the
/// fewest requests.
#[test]
fn a_decode_decided_again_runs_under_the_sessions_rule_of_its_requests_binding() {
    let mut document = sized_pairs();
    document.view.headers = vec!["x-talk".to_owned()];
    // The rule states no cap: the session's first request is not ended.
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","inflight_cap":65535}"#);
    document.bindings[1].sessions = Some(rule.expect("a sessions rule"));
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let session = [("x-talk", "s-1")];
    let sized = |tokens: &'static [u32], again: bool| {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        request.headers = &session;
        request.decode_again = again;
        request
    };
    let (named, other) = (&lists.decodes[0], &lists.decodes[1]);
    // The session's first request: the second decode holds a request, so
    // the first is picked, and each side's send pins the key.
    other.increment_load();
    let mut first = engine.place(&sized(SHORT, false)).expect("a placement");
    assert_eq!(lists.places(&first), (0, 0));
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    other.decrement_load();
    for (tokens, later) in [(SHORT, (0, 0)), (LONG, (0, 1))] {
        let request = sized(tokens, true);
        let size = tokens.len();
        // At the first call the second decode holds a request. Behind the
        // prefill's send the two change places.
        other.increment_load();
        let mut placement = engine.place(&request).expect("a placement");
        assert_eq!(lists.places(&placement), (0, 0), "{size} token ids");
        placement.sent(Side::Prefill);
        other.decrement_load();
        named.increment_load();
        assert_eq!(placement.decode_again(&request), Ok(()), "{size} token ids");
        assert_eq!(lists.places(&placement), later, "{size} token ids");
        named.decrement_load();
    }
}

/// A pair's decode decided again whose request none of its model's pair
/// bindings takes runs under the first of them: the pair's prefill has run.
/// Here the document's one pair binding takes the long prompts alone, and a
/// short request is shed at its first call. A long request's pair is
/// placed, and its decode call states a short prompt: the call takes the
/// decode that holds the fewest requests, by the one decode profile.
#[test]
fn a_decode_decided_again_no_binding_takes_runs_under_the_models_first_pair_binding() {
    let mut document = sized_pairs();
    document.bindings.truncate(1);
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let sized = |tokens: &'static [u32]| {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        request.decode_again = true;
        request
    };
    let shed = engine.place(&sized(SHORT)).err();
    assert!(matches!(shed, Some(Unplaced::Shed { .. })), "{shed:?}");
    let (named, other) = (&lists.decodes[0], &lists.decodes[1]);
    // At the first call the second decode holds a request. Behind the
    // prefill's send the two change places.
    other.increment_load();
    let mut placement = engine.place(&sized(LONG)).expect("a placement");
    assert_eq!(lists.places(&placement), (0, 0));
    placement.sent(Side::Prefill);
    other.decrement_load();
    named.increment_load();
    assert_eq!(placement.decode_again(&sized(SHORT)), Ok(()));
    assert_eq!(lists.places(&placement), (0, 1));
    named.decrement_load();
}

/// [`sized_pairs`] with a decode profile of its own on the long prompts'
/// binding: `turned`, a copy of the prefill's round robin. Every other
/// request picks its decode by `decode`, the fewest requests.
fn sized_decodes() -> PolicySpec {
    let mut document = sized_pairs();
    let turned = document.profiles["prefill"].clone();
    document.profiles.insert("turned".to_owned(), turned);
    document.bindings[0]
        .profiles
        .insert("decode".to_owned(), "turned".to_owned());
    document
}

/// A fact of the request chooses a pair's decode profile. The placement
/// names the decode profile of the binding its request takes, by its
/// label: no one binding answers for the model, so the call finds the
/// label by the request. A decode decided again runs the decode profile of
/// the binding its call's request takes. Here two long prompts' pairs are
/// asked again with a short prompt while the first decode holds a request:
/// each call takes the other decode, by the fewest requests, where a
/// rotation would take each decode once. The placement keeps the label of
/// its first decision.
#[test]
fn a_fact_of_the_request_chooses_a_pairs_decode_profile() {
    let engine = hosted(engine_of(&sized_decodes()));
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let sized = |tokens: &'static [u32]| {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        request.decode_again = true;
        request
    };
    for (tokens, prefill, decode) in [(LONG, "long", "turned"), (SHORT, "prefill", "decode")] {
        let placement = engine.place(&sized(tokens)).expect("a placement");
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, (prefill, Some(decode)));
    }
    let loaded = &lists.decodes[0];
    for turn in 0..2 {
        let mut placement = engine.place(&sized(LONG)).expect("a placement");
        placement.sent(Side::Prefill);
        loaded.increment_load();
        assert_eq!(placement.decode_again(&sized(SHORT)), Ok(()), "{turn}");
        assert_eq!(lists.places(&placement), (0, 1), "{turn}");
        assert_eq!(placement.decode_profile, Some("turned"), "{turn}");
        loaded.decrement_load();
    }
}

/// A prompt no binding of [`gold_for_long_prompts`] takes.
const BRIEF: &[u32] = &[7; 3];

/// The stock pair, a rotation for its prefills and the fewest requests for
/// its decodes, stated by two bindings. A prompt of eight token ids or
/// more pairs under the first, which holds its workers to those that carry
/// `tier=gold`. One of four to seven pairs under the second, which lists
/// no label, and no binding takes a shorter one. A pair's decode is picked
/// after its prefill. The host's catalog says that it holds a binding's
/// labels.
fn gold_for_long_prompts() -> &'static InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.view.labels = vec!["tier=gold".to_owned()];
    let from = |min| {
        Some(Bounds {
            min: Some(min),
            max: None,
        })
    };
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = from(8);
    long.matcher.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].matcher.prompt_tokens = from(4);
    document.bindings.insert(0, long);
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

/// A fact of the request chooses the labels a pair is held to: those of
/// the binding its request takes, a side at a time. Here the second
/// prefill carries the label, and the first decode, which holds a request:
/// the fewest requests name the second decode. Every long prompt's pair is
/// the two that carry the label all the same. The short prompts' binding
/// lists no label: their pairs take each prefill in its turn, and the
/// second decode.
#[test]
fn a_fact_of_the_request_chooses_the_labels_a_pair_is_held_to() {
    let engine = gold_for_long_prompts();
    // Prefill 1 carries the label, and decode 0.
    let lists = named::carrying([&[false, true], &[true, false]]);
    let classes = lists.every();
    let loaded = &lists.decodes[0];
    loaded.increment_load();
    let placed = |tokens: &'static [u32]| -> BTreeSet<(usize, usize)> {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        let mut taken = BTreeSet::new();
        for _ in 0..4 {
            let placement = engine.place(&request).expect("a placement");
            taken.insert(lists.places(&placement));
        }
        taken
    };
    assert_eq!(placed(LONG), BTreeSet::from([(1, 0)]));
    assert_eq!(placed(SHORT), BTreeSet::from([(0, 1), (1, 1)]));
    loaded.decrement_load();
}

/// A decode decided after its prefill is held to the labels of the binding
/// its own request takes, whatever the pair's first decision was held to.
/// Here the prefill carries the label, and the first decode, which holds a
/// request at each decode call: the fewest requests name the second. A
/// long prompt's pair asked again with a short prompt takes the second
/// decode: the short prompts' binding lists no label. A short prompt's
/// pair asked again with a long prompt takes the first: the long prompts'
/// binding holds its decodes to the label. A call whose prompt no binding
/// takes is held to the labels of the model's first pair binding, the long
/// prompts': it takes the first decode too.
#[test]
fn a_decode_decided_again_is_held_to_the_labels_of_its_requests_binding() {
    let engine = gold_for_long_prompts();
    let lists = named::carrying([&[true], &[true, false]]);
    let classes = lists.every();
    let sized = |tokens: &'static [u32]| {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        request.decode_again = true;
        request
    };
    let loaded = &lists.decodes[0];
    for (first, again, decode) in [(LONG, SHORT, 1), (SHORT, LONG, 0), (SHORT, BRIEF, 0)] {
        let sizes = (first.len(), again.len());
        let mut placement = engine.place(&sized(first)).expect("a placement");
        placement.sent(Side::Prefill);
        loaded.increment_load();
        assert_eq!(placement.decode_again(&sized(again)), Ok(()), "{sizes:?}");
        assert_eq!(lists.places(&placement), (0, decode), "{sizes:?}");
        loaded.decrement_load();
    }
}

/// A pair under a document one of whose pair bindings lists a label finds
/// its binding ahead of the labels' road, and its decisions look nothing
/// up. The pass looks it up there, for a long prompt's pair, held to the
/// workers that carry the label, and for a short one's, held to none. The
/// pair's decision takes that binding by the word the pass lent, and runs
/// the table's lookup at no decision. So does a decode asked again, by its
/// own call's request. The word spares those lookups and no other. The
/// pass's test of whether its rows rest finds the binding itself where a
/// document's bindings differ in that word, and a pair's side shadows
/// asked of the request find it by the table: this document holds
/// neither, and the count here reads the decisions' lookups alone.
#[test]
fn a_pair_beside_a_labelled_binding_finds_its_binding_once() {
    let engine = gold_for_long_prompts();
    let lists = named::carrying([&[true, true], &[true, true]]);
    let classes = lists.every();
    for tokens in [LONG, SHORT] {
        let size = tokens.len();
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        request.decode_again = true;
        Engine::resolved_how();
        for _ in 0..4 {
            let mut placement = engine.place(&request).expect("a placement");
            placement.sent(Side::Prefill);
            assert_eq!(placement.decode_again(&request), Ok(()), "{size}");
        }
        let (lent, found) = Engine::resolved_how();
        assert!(
            lent >= 8 && found == 0,
            "{size} token ids: {lent} by the word, {found} by the table"
        );
    }
}

/// A pair's binding beside a match on the request lets a request name its
/// profile. Here the long prompts' binding says `override: allowed` and
/// the other is locked. A long prompt that names `decode` is decided by
/// that profile on both sides, under its own binding. A short prompt's
/// name is ignored, and a long prompt that names none is decided by its
/// binding's own profiles.
#[test]
fn a_pairs_binding_beside_a_match_takes_a_name() {
    let mut document = sized_pairs();
    document.bindings[0].profile_override = serde_json::from_str(r#""allowed""#).expect("the word");
    let catalog = StageRegistry::builtin().naming_profiles();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    for (tokens, id, name, labels, binding) in [
        (LONG, "named", Some(&b"decode"[..]), ("decode", "decode"), 0),
        (LONG, "plain", None, ("long", "decode"), 0),
        (
            SHORT,
            "locked",
            Some(&b"decode"[..]),
            ("prefill", "decode"),
            1,
        ),
    ] {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        request.request_id = Some(id);
        let placement = match name {
            Some(name) => engine.place_overriding(&request, name),
            None => engine.place(&request),
        };
        let placement = placement.expect("a placement");
        let named = (placement.profile, placement.decode_profile);
        assert_eq!(named, (labels.0, Some(labels.1)), "{id}");
        let record = engine.explained(id.as_bytes());
        let record = record.expect("the decision is kept");
        assert_eq!(record.binding, Some(binding), "{id}");
    }
}

/// A pair that named its profile beside a match on the request is decided
/// by that profile at its decode decided again too. The call finds its
/// request's binding by the request, as the first call did, and decides
/// under the document held for the name. Here the long prompts' binding
/// says `override: allowed` and picks its own decodes in turns
/// ([`sized_decodes`]). Two long pairs name `decode`, the fewest requests,
/// and each is asked again while the first decode holds a request: each
/// call takes the other decode, where the binding's own rotation would
/// take each decode once.
#[test]
fn a_named_pairs_decode_decided_again_beside_a_match_goes_by_its_name() {
    let mut document = sized_decodes();
    document.bindings[0].profile_override = serde_json::from_str(r#""allowed""#).expect("the word");
    let catalog = StageRegistry::builtin().naming_profiles();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let loaded = &lists.decodes[0];
    for turn in 0..2 {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(LONG);
        request.decode_again = true;
        let placement = engine.place_overriding(&request, b"decode");
        let mut placement = placement.expect("a placement");
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, ("decode", Some("decode")), "{turn}");
        placement.sent(Side::Prefill);
        loaded.increment_load();
        assert_eq!(placement.decode_again(&request), Ok(()), "{turn}");
        assert_eq!(lists.places(&placement), (0, 1), "{turn}");
        loaded.decrement_load();
    }
}

/// The header that holds a session's key, with the one session of the cases
/// below, and that key.
const TALK: [(&str, &str); 1] = [("x-talk", "s-1")];
const KEY: &str = "s-1";

/// [`sized_pairs`] under `generation`, read by the header `x-talk`, in a
/// host that keys a request by its own binding. With a `cap`, the short
/// prompts' binding states a sessions rule by that header, which lets a
/// worker hold `cap` requests of a key. The long prompts' binding states no
/// rule under either.
fn talks(cap: Option<u16>, generation: u64) -> AppliedSpec {
    let mut document = sized_pairs();
    document.generation = generation;
    document.view.headers = vec!["x-talk".to_owned()];
    if let Some(cap) = cap {
        let rule = format!(r#"{{"sticky_header":"x-talk","inflight_cap":{cap}}}"#);
        let rule = serde_json::from_str(&rule).expect("a sessions rule");
        document.bindings[1].sessions = Some(rule);
    }
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates")
}

/// A request of the session of `tokens` over `lists`. `again` says that its
/// decode is asked again behind its prefill.
fn talk<'a>(
    lists: &'a Lists,
    classes: &'a PartnerClasses,
    tokens: &'static [u32],
    again: bool,
) -> PlaceRequest<'a> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(classes, &Open)));
    request.prompt.tokens = Some(tokens);
    request.headers = &TALK;
    request.decode_again = again;
    request
}

/// A pair of the session placed under `engine` while the second decode
/// holds two requests, so that a decision by the fewest requests names the
/// first: the two answers its host keeps ([`PlacedPair`]) and the two load
/// guards its host makes, each under the key the engine names. The
/// prefill's guard says its send. The decode's is made ahead of its send
/// where the decode is asked `again`, and says the send where it is not.
fn placed(
    engine: &'static InProcess,
    lists: &Lists,
    classes: &PartnerClasses,
    tokens: &'static [u32],
    again: bool,
) -> (PlacedPair, [WorkerLoadGuard; 2]) {
    let other = &lists.decodes[1];
    (0..2).for_each(|_| other.increment_load());
    let request = talk(lists, classes, tokens, again);
    let placement = engine.place(&request).expect("a placement");
    (0..2).for_each(|_| other.decrement_load());
    assert_eq!(lists.places(&placement), (0, 0));
    let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");
    let prefill = answers.prefill.guard(None);
    let decode = if again {
        answers.decode.ahead(None)
    } else {
        answers.decode.guard(None)
    };
    (answers, [prefill, decode])
}

/// The decode call of the pair of `answers`, stated as a request of the
/// session of `tokens` whose host counts it on its first decode, under
/// `ahead`: the answer the request moved to, where it moved, and the guard
/// its host keeps.
fn called(
    answers: &PlacedPair,
    ahead: WorkerLoadGuard,
    lists: &Lists,
    classes: &PartnerClasses,
    tokens: &'static [u32],
) -> (Option<Placed>, WorkerLoadGuard) {
    answers.decode.decode_again(ahead, |side, _, _| {
        let mut request = talk(lists, classes, tokens, true);
        request.counted_on_decode = true;
        side.decode_again(&request).ok()
    })
}

/// What a decode's object counts: its requests in flight, and the
/// session's among them.
fn counts(decode: &Arc<dyn Worker>) -> (usize, usize) {
    (decode.load(), decode.routing_key_inflight(KEY))
}

/// A decode call that reads another key than its pair's first decision read
/// takes the request off no count of that key, and its host's guard counts
/// the request under that key from the call on. Here the session's first
/// request runs on the first decode, counted under the key, and a long
/// request of the same header is counted there under no key: the long
/// prompts' binding states no rule. Its decode call states a short prompt,
/// so the short prompts' rule answers under the header's key.
///
/// Under a cap of one the key's pin stands at its cap, by the session's
/// first request alone: the decode moves to the other decode, and the guard
/// counts the request there under the key. The answer the request moved to
/// names that key. Read with one of the key's requests less, the pin would
/// hold the decode over its cap. Under a cap of two the pin holds, and the
/// guard that stands counts the request under the key.
///
/// A short request is one binding's at both calls, under one key: its
/// count is taken off its first decode once, so the pin holds under a cap
/// of two, and its guard's key stands.
#[test]
fn an_answers_guard_counts_under_the_key_its_decode_call_read() {
    // The cap, the size the first call states, whether the decode moves,
    // and each decode's counts behind the call.
    let cases = [
        (1, LONG, true, [(1, 1), (1, 1)]),
        (2, LONG, false, [(2, 2), (0, 0)]),
        (2, SHORT, false, [(2, 2), (0, 0)]),
    ];
    for (cap, first, moves, behind) in cases {
        let engine = hosted(InProcess::new(talks(Some(cap), 1)));
        let lists = Lists::of(1, 2);
        let classes = lists.every();
        let size = first.len();
        let _session = placed(engine, &lists, &classes, SHORT, false);
        assert_eq!(counts(&lists.decodes[0]), (1, 1), "the session's first");
        let (answers, [_prefill, ahead]) = placed(engine, &lists, &classes, first, true);
        let (moved, guard) = called(&answers, ahead, &lists, &classes, SHORT);
        assert_eq!(moved.is_some(), moves, "a cap of {cap}, {size} token ids");
        let taken = &lists.decodes[usize::from(moves)];
        assert!(guard.counts(taken), "a cap of {cap}, {size} token ids");
        let counted = [&lists.decodes[0], &lists.decodes[1]].map(counts);
        assert_eq!(counted, behind, "a cap of {cap}, {size} token ids");
        // The answer the request moved to names the key its guard counts
        // under: a second guard made of it counts the request there too.
        if let Some(moved) = &moved {
            let _twin = moved.ahead(None);
            assert_eq!(counts(taken), (2, 2), "a second guard of the answer");
        }
    }
}

/// A host's guard counts a request under its route's own key where the
/// engine names none ([`Placed::ahead`]). A decode call that reads that
/// very key finds the request in the key's count on its first decode, and
/// reads the pin without it. Here a long request's first call reads no key,
/// and its guard counts it under the route's key, the session's. Its decode
/// call states a short prompt under a cap of two, while the session's first
/// request runs on the same decode. The pin holds one other request, so the
/// decode stands and the guard keeps its key. Read with the request itself,
/// the pin would stand at its cap and the decode would move.
///
/// A guard under another key of the route stands in no count the call
/// reads. Under a cap of one the pin stands at its cap by the session's
/// first request: the decode moves, and the guard counts the request under
/// the call's key on the decode it moved to.
#[test]
fn a_decode_call_reads_its_first_decode_without_the_request_under_its_guards_key() {
    // The route's own key, the cap, whether the decode moves, and each
    // decode's counts behind the call.
    let cases = [
        (KEY, 2, false, [(2, 2), (0, 0)]),
        ("another", 1, true, [(1, 1), (1, 1)]),
    ];
    for (own, cap, moves, behind) in cases {
        let engine = hosted(InProcess::new(talks(Some(cap), 1)));
        let lists = Lists::of(1, 2);
        let classes = lists.every();
        let _session = placed(engine, &lists, &classes, SHORT, false);
        // The long request, placed as [`placed`] places one, with its
        // decode's guard made ahead under the route's own key.
        let other = &lists.decodes[1];
        (0..2).for_each(|_| other.increment_load());
        let request = talk(&lists, &classes, LONG, true);
        let placement = engine.place(&request).expect("a placement");
        (0..2).for_each(|_| other.decrement_load());
        assert_eq!(lists.places(&placement), (0, 0), "the route's {own}");
        let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");
        let _prefill = answers.prefill.guard(None);
        let ahead = answers.decode.ahead(Some(own));
        assert_eq!(ahead.routing_key(), Some(own), "the route's {own}");
        let (moved, guard) = called(&answers, ahead, &lists, &classes, SHORT);
        assert_eq!(moved.is_some(), moves, "the route's {own}");
        let taken = &lists.decodes[usize::from(moves)];
        assert!(guard.counts(taken), "the route's {own}");
        assert_eq!(guard.routing_key(), Some(KEY), "the route's {own}");
        let counted = [&lists.decodes[0], &lists.decodes[1]].map(counts);
        assert_eq!(counted, behind, "the route's {own}");
    }
}

/// The placement's own call names the key its decode call read, where the
/// pair's first decision read another or none: what a host that holds its
/// own guard counts the decode under from that call on
/// ([`Placement::decode_again_keyed`]). Here the long request's first call
/// reads no key, and its decode call states a short prompt, so it names the
/// header's key and moves off the pin that stands at its cap. A short
/// request reads one key at both calls, and its decode call names none.
#[test]
fn a_decode_call_names_the_key_it_read_where_the_first_call_read_another() {
    for (first, named, later) in [(LONG, Some(KEY), (0, 1)), (SHORT, None, (0, 0))] {
        // The long request finds the pin at its cap of one, and the short
        // one, counted under the key, finds it under its cap of two.
        let cap = if first == LONG { 1 } else { 2 };
        let engine = hosted(InProcess::new(talks(Some(cap), 1)));
        let lists = Lists::of(1, 2);
        let classes = lists.every();
        let size = first.len();
        let _session = placed(engine, &lists, &classes, SHORT, false);
        let other = &lists.decodes[1];
        (0..2).for_each(|_| other.increment_load());
        let request = talk(&lists, &classes, first, true);
        let mut placement = engine.place(&request).expect("a placement");
        (0..2).for_each(|_| other.decrement_load());
        assert_eq!(lists.places(&placement), (0, 0), "{size} token ids");
        let key = placement.routing_key;
        assert_eq!(key.is_some(), first == SHORT, "{size} token ids");
        let _ahead = WorkerLoadGuard::with_key(Arc::clone(&lists.decodes[0]), key);
        placement.sent(Side::Prefill);
        let mut again = talk(&lists, &classes, SHORT, true);
        again.counted_on_decode = true;
        let keyed = placement.decode_again_keyed(&again);
        assert_eq!(keyed, Ok(named), "{size} token ids");
        assert_eq!(lists.places(&placement), later, "{size} token ids");
    }
}

/// A spec put in force between a pair's two calls changes the key its
/// decode call reads as another binding does. Here the first spec states
/// no rule and the second states the header's rule under a cap of one. The
/// request's first call reads no key. The session's first request then
/// runs under the second spec on the first decode, where the request is
/// counted under no key. The request's decode call reads the header's key
/// and finds the pin at its cap: the decode moves, and the guard counts
/// the request under the key on the decode it moved to.
///
/// The reverse reads no key at the decode call: the spec in force states
/// no rule. Nothing is taken off a key's count, the decode is picked by
/// the fewest requests, and the guard keeps the key it holds.
#[test]
fn a_spec_put_in_force_between_a_pairs_two_calls_moves_the_count_with_the_key() {
    let engine = hosted(InProcess::new(talks(None, 1)));
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let (answers, [_prefill, ahead]) = placed(engine, &lists, &classes, SHORT, true);
    assert_eq!(counts(&lists.decodes[0]), (1, 0), "counted under no key");
    let applied = engine.apply(talks(Some(1), 2));
    applied.expect("a number above the standing one");
    let _session = placed(engine, &lists, &classes, SHORT, false);
    assert_eq!(counts(&lists.decodes[0]), (2, 1), "the session's first");
    let (moved, guard) = called(&answers, ahead, &lists, &classes, SHORT);
    assert!(moved.is_some() && guard.counts(&lists.decodes[1]));
    let counted = [&lists.decodes[0], &lists.decodes[1]].map(counts);
    assert_eq!(counted, [(1, 1), (1, 1)]);

    let engine = hosted(InProcess::new(talks(Some(1), 1)));
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let (answers, [_prefill, ahead]) = placed(engine, &lists, &classes, SHORT, true);
    assert_eq!(counts(&lists.decodes[0]), (1, 1), "counted under the key");
    let applied = engine.apply(talks(None, 2));
    applied.expect("a number above the standing one");
    // Another request holds the first decode: the fewest requests name the
    // second.
    lists.decodes[0].increment_load();
    let (moved, guard) = called(&answers, ahead, &lists, &classes, SHORT);
    assert!(moved.is_some() && guard.counts(&lists.decodes[1]));
    let counted = [&lists.decodes[0], &lists.decodes[1]].map(counts);
    assert_eq!(counted, [(1, 0), (1, 1)]);
}

/// [`sized_pairs`] with a routing key on each binding, read by the headers
/// `x-talk` and `x-chat`, in a host that keys a request by its own
/// binding. A long prompt's key is the value of `x-talk`. Every other
/// request's is the value of `x-chat`, else the request's own id. With a
/// `rule`, the short prompts' binding states it beside its key: a sessions
/// rule that names no header pins the binding's key.
fn keyed_pairs(rule: Option<&str>) -> &'static InProcess {
    let mut document = sized_pairs();
    document.view.headers = vec!["x-talk".to_owned(), "x-chat".to_owned()];
    let blocks = [
        r#"{"sources":[{"header":"x-talk"}]}"#,
        r#"{"sources":[{"header":"x-chat"},{"rid":true}]}"#,
    ];
    for (binding, block) in document.bindings.iter_mut().zip(blocks) {
        let block = serde_json::from_str(block).expect("a routing key");
        binding.routing_key = Some(block);
    }
    if let Some(rule) = rule {
        let rule = serde_json::from_str(rule).expect("a sessions rule");
        document.bindings[1].sessions = Some(rule);
    }
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

/// A value under each binding's header, and one under each header alone.
const BOTH: [(&str, &str); 2] = [("x-talk", "t-1"), ("x-chat", "c-1")];
const TALK_ALONE: [(&str, &str); 1] = [("x-talk", "t-1")];
const CHAT_ALONE: [(&str, &str); 1] = [("x-chat", "c-1")];

/// A pair's routing key is read off the sources of the binding that takes
/// its request, at each of its two calls. The first decision names the key
/// its own binding's sources read, in their order. The other binding's
/// header is no key of the request, and a short prompt with no `x-chat` is
/// keyed by its own id. A decode decided again reads by the binding its
/// own call's request takes. A call that states the request as the first
/// call did reads the same key, and names none. A call that states a
/// prompt of the other binding names that binding's key, where the first
/// call read another or none.
#[test]
fn a_pairs_two_calls_read_the_routing_key_of_the_binding_each_request_takes() {
    // The request's id and its headers, the prompt each call states, the
    // key and the binding of the first call, and the key the decode call
    // names.
    type Case = (
        &'static str,
        &'static dyn HeaderRead,
        [&'static [u32]; 2],
        Option<&'static str>,
        u32,
        Option<&'static str>,
    );
    let engine = keyed_pairs(None);
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let stated = |tokens: &'static [u32], headers: &'static dyn HeaderRead, id: &'static str| {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        request.headers = headers;
        request.request_id = Some(id);
        request.decode_again = true;
        request
    };
    let cases: [Case; 7] = [
        ("long", &BOTH, [LONG, LONG], Some("t-1"), 0, None),
        ("short", &BOTH, [SHORT, SHORT], Some("c-1"), 1, None),
        ("plain", &CHAT_ALONE, [LONG, LONG], None, 0, None),
        (
            "own-id",
            &TALK_ALONE,
            [SHORT, SHORT],
            Some("own-id"),
            1,
            None,
        ),
        ("cut", &BOTH, [LONG, SHORT], Some("t-1"), 0, Some("c-1")),
        ("grown", &BOTH, [SHORT, LONG], Some("c-1"), 1, Some("t-1")),
        (
            "keyed-late",
            &CHAT_ALONE,
            [LONG, SHORT],
            None,
            0,
            Some("c-1"),
        ),
    ];
    for (id, headers, [first, again], key, binding, later) in cases {
        let asked = stated(first, headers, id);
        let mut placement = engine.place(&asked).expect("a placement");
        assert_eq!(placement.routing_key, key, "{id}");
        let record = engine.explained(id.as_bytes());
        let record = record.expect("the decision is kept");
        assert_eq!(record.binding, Some(binding), "{id}");
        placement.sent(Side::Prefill);
        let keyed = placement.decode_again_keyed(&stated(again, headers, id));
        assert_eq!(keyed, Ok(later), "{id}");
    }
}

/// A sessions rule pins the key a pair's binding reads by its routing key,
/// at each of the pair's two calls. Here the short prompts' binding states
/// a rule that names no header beside its key, and the long prompts'
/// binding states none. A session's first short request is sent on both
/// sides, and pins its key there. Its second one asks its decode again
/// behind the prefill's send, when the other decode holds the fewest
/// requests: the key's pin answers the call, and the decode stays. A short
/// request that carries the session's value under the long prompts' header
/// alone is no request of the session, and neither is a long request of
/// the session's headers. The decode call of each takes the decode that
/// holds the fewest requests.
#[test]
fn a_rule_pins_a_pairs_routing_key_at_both_of_its_calls() {
    const MISNAMED: [(&str, &str); 1] = [("x-talk", "c-1")];
    // What the request is, its prompt and its headers, and the pair it
    // stands on behind its decode call.
    type Case = (
        &'static str,
        &'static [u32],
        &'static dyn HeaderRead,
        (usize, usize),
    );
    // The rule states no cap: the session's first request is not ended.
    let engine = keyed_pairs(Some(r#"{"inflight_cap":65535}"#));
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let sized = |tokens: &'static [u32], headers: &'static dyn HeaderRead, again: bool| {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        request.headers = headers;
        request.decode_again = again;
        request
    };
    let (named, other) = (&lists.decodes[0], &lists.decodes[1]);
    // The session's first request: the second decode holds a request, so
    // the first is picked, and each side's send pins the key.
    other.increment_load();
    let first = engine.place(&sized(SHORT, &BOTH, false));
    let mut first = first.expect("a placement");
    assert_eq!(lists.places(&first), (0, 0));
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    other.decrement_load();
    let cases: [Case; 3] = [
        ("the session's", SHORT, &BOTH, (0, 0)),
        ("under the other header", SHORT, &MISNAMED, (0, 1)),
        ("a long prompt's", LONG, &BOTH, (0, 1)),
    ];
    for (what, tokens, headers, later) in cases {
        let request = sized(tokens, headers, true);
        // At the first call the second decode holds a request. Behind the
        // prefill's send the two change places.
        other.increment_load();
        let mut placement = engine.place(&request).expect("a placement");
        assert_eq!(lists.places(&placement), (0, 0), "{what}");
        placement.sent(Side::Prefill);
        other.decrement_load();
        named.increment_load();
        assert_eq!(placement.decode_again(&request), Ok(()), "{what}");
        assert_eq!(lists.places(&placement), later, "{what}");
        named.decrement_load();
    }
}
