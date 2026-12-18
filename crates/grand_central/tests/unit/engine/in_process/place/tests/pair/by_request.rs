//! Placement labels keep the first decision's profiles. Its sample names the binding.
//! `decode_again` matches its own request for worker labels, decode profile and session rule.
//! A saved name can override the profile if the matched binding accepts that name.
//! Since prefill has run, an unmatched decode uses the model's first pair binding, if any.
//! The session rule or view supplies the key. `inflight_cap: 65535` disables the cap so the
//! first request can stay in flight without blocking the pin.

use smg_worker::identity::basic::WorkerLoadGuard;

use super::*;
use crate::{
    document::spec::{Bounds, ProfileNames, TenantSpec},
    engine::view::fingerprint,
    tracking::{Placed, PlacedPair, Stated},
};

const LONG: &[u32] = &[7; 8];
const SHORT: &[u32] = &[7; 7];

/// Both sizes share the least-load decode profile. `long` differs from `prefill` only in name.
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
    let Some(ProfileNames::Sides(sides)) = &mut first.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("prefill".to_owned(), "long".to_owned());
    document.bindings.insert(0, first);
    document
}

fn pairs_by_size() -> &'static InProcess {
    hosted(engine_of(&sized_pairs()))
}

/// A missing prompt counts as zero tokens.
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

/// The wildcard priority cap lets the test reach the band boundary without clamping.
fn pairs_by_caller() -> &'static InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    document.explain.sample = 1;
    document.tenants.insert(
        "*".to_owned(),
        TenantSpec {
            max_priority: Some(200),
            ..TenantSpec::default()
        },
    );
    let prefill = document.profiles["prefill"].clone();
    let mut by_tenant = document.bindings[0].clone();
    document
        .tenants
        .insert("acme".to_owned(), TenantSpec::default());
    by_tenant.matcher.tenant = Some("acme".to_owned());
    let mut by_band = document.bindings[0].clone();
    by_band.matcher.priority = Some(Bounds {
        min: Some(100),
        max: None,
    });
    for (binding, name) in [(&mut by_tenant, "tenants"), (&mut by_band, "banded")] {
        document.profiles.insert(name.to_owned(), prefill.clone());
        let Some(ProfileNames::Sides(sides)) = &mut binding.profile else {
            panic!("expected profiles by side");
        };
        sides.insert("prefill".to_owned(), name.to_owned());
    }
    document.bindings.insert(0, by_band);
    document.bindings.insert(0, by_tenant);
    let catalog = StageRegistry::builtin().stating_tenants();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

/// Tenant matches precede priority here. Without a caller the pair has no tenant and priority zero.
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

/// Override permission on another model's binding cannot unlock this pair's binding.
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
        // Swapping loads after the send distinguishes a fresh pick from the first decision.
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

/// The same header pins the decode only under the short prompt's session rule.
#[test]
fn a_decode_decided_again_runs_under_the_sessions_rule_of_its_requests_binding() {
    let mut document = sized_pairs();
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","inflight_cap":65535}"#);
    document.set_rule(1, Some(rule.expect("a sessions rule")));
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
    // Sending both sides establishes the session pins.
    other.increment_load();
    let mut first = engine.place(&sized(SHORT, false)).expect("a placement");
    assert_eq!(lists.places(&first), (0, 0));
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    other.decrement_load();
    for (tokens, later) in [(SHORT, (0, 0)), (LONG, (0, 1))] {
        let request = sized(tokens, true);
        let size = tokens.len();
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

/// Long prompts rotate decodes. Short prompts keep the least-load picker from `sized_pairs`.
fn sized_decodes() -> PolicySpec {
    let mut document = sized_pairs();
    let turned = document.profiles["prefill"].clone();
    document.profiles.insert("turned".to_owned(), turned);
    let Some(ProfileNames::Sides(sides)) = &mut document.bindings[0].profile else {
        panic!("expected profiles by side");
    };
    sides.insert("decode".to_owned(), "turned".to_owned());
    document
}

/// Two picks of the idle decode distinguish least load from rotation.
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

const BRIEF: &[u32] = &[7; 3];

/// The first match wins, so the gold requirement takes precedence where the ranges overlap.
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
    long.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].matcher.prompt_tokens = from(4);
    document.bindings.insert(0, long);
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

/// The gold restriction applies independently to both sides, even when the gold decode is busier.
#[test]
fn a_fact_of_the_request_chooses_the_labels_a_pair_is_held_to() {
    let engine = gold_for_long_prompts();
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

/// `BRIEF` exercises the fallback to the first binding's gold requirement.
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

/// An allowed override applies one profile to both sides without changing the matched binding.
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

/// The saved override must still beat the long binding's rotation after the prefill send.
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

const TALK: [(&str, &str); 1] = [("x-talk", "s-1")];
const KEY: &str = "s-1";

/// `Some(cap)` enables `x-talk` sessions for short prompts only. The cap counts in-flight
/// requests per worker and key. `None` leaves both bindings without a session rule.
fn talks(cap: Option<u16>, generation: u64) -> AppliedSpec {
    let mut document = sized_pairs();
    document.generation = generation;
    document.view.headers = vec!["x-talk".to_owned()];
    if let Some(cap) = cap {
        let rule = format!(r#"{{"sticky_header":"x-talk","inflight_cap":{cap}}}"#);
        let rule = serde_json::from_str(&rule).expect("a sessions rule");
        document.set_rule(1, Some(rule));
    }
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates")
}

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

/// The prefill guard records its send. With `again`, the decode guard counts the request
/// before dispatch. Otherwise it records the send too.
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

/// Exclude this request once from the first decode's session count only if `ahead` counts it
/// under the key this call reads. Only a move returns a new answer. The guard adopts a returned
/// cleartext key even on the same worker and keeps its key if none is returned.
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

fn counts(decode: &Arc<dyn Worker>) -> (usize, usize) {
    (decode.load(), decode.routing_key_inflight(KEY))
}

/// Subtracting an unkeyed request from the session count would let the pin exceed a cap of one.
#[test]
fn an_answers_guard_counts_under_the_key_its_decode_call_read() {
    // Each decode's counts are (all requests in flight, requests in flight under `KEY`).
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
        // A new guard must recover the same key from the moved answer.
        if let Some(moved) = &moved {
            let _twin = moved.ahead(None);
            assert_eq!(counts(taken), (2, 2), "a second guard of the answer");
        }
    }
}

/// If the engine supplies no key, `Placed::ahead` can count under the route's key instead.
#[test]
fn a_decode_call_reads_its_first_decode_without_the_request_under_its_guards_key() {
    let cases = [
        (KEY, 2, false, [(2, 2), (0, 0)]),
        ("another", 1, true, [(1, 1), (1, 1)]),
    ];
    for (own, cap, moves, behind) in cases {
        let engine = hosted(InProcess::new(talks(Some(cap), 1)));
        let lists = Lists::of(1, 2);
        let classes = lists.every();
        let _session = placed(engine, &lists, &classes, SHORT, false);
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

/// Hosts managing their own guards must use the returned key even if the worker stays.
#[test]
fn a_decode_call_names_the_key_it_read_where_the_first_call_read_another() {
    for (first, named, later) in [(LONG, Some(KEY), (0, 1)), (SHORT, None, (0, 0))] {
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

/// Here removing the rule leaves no key to check. Load decides and the guard keeps its key.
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
    lists.decodes[0].increment_load();
    let (moved, guard) = called(&answers, ahead, &lists, &classes, SHORT);
    assert!(moved.is_some() && guard.counts(&lists.decodes[1]));
    let counted = [&lists.decodes[0], &lists.decodes[1]].map(counts);
    assert_eq!(counted, [(1, 0), (1, 1)]);
}

/// `Some` sets a rule for short prompts only. The view then tries `x-chat` before request ID.
/// `None` gives each binding its own header rule.
fn keyed_pairs(rule: Option<&str>) -> &'static InProcess {
    let mut document = sized_pairs();
    document.view.headers = vec!["x-talk".to_owned(), "x-chat".to_owned()];
    if let Some(rule) = rule {
        let key = r#"{"sources":[{"header":"x-chat"},{"rid":true}]}"#;
        document.view.routing_key = Some(serde_json::from_str(key).expect("a routing key"));
        let rule = serde_json::from_str(rule).expect("a sessions rule");
        document.set_rule(1, Some(rule));
    } else {
        for (at, header) in ["x-talk", "x-chat"].into_iter().enumerate() {
            let rule = format!(r#"{{"sticky_header":"{header}"}}"#);
            let rule = serde_json::from_str(&rule).expect("a sessions rule");
            document.set_rule(at, Some(rule));
        }
    }
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

const BOTH: [(&str, &str); 2] = [("x-talk", "t-1"), ("x-chat", "c-1")];
const TALK_ALONE: [(&str, &str); 1] = [("x-talk", "t-1")];
const CHAT_ALONE: [(&str, &str); 1] = [("x-chat", "c-1")];

/// With separate rules, only the matched header counts. An unchanged key yields `None`.
#[test]
fn a_pairs_two_calls_read_the_routing_key_of_the_binding_each_request_takes() {
    // Request ID, headers, both prompts, initial key and binding, then the returned key.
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
        ("other-header", &TALK_ALONE, [SHORT, SHORT], None, 1, None),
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

/// With no request ID here, `x-talk` alone supplies no key. Long prompts have no session rule.
#[test]
fn a_rule_pins_a_pairs_routing_key_at_both_of_its_calls() {
    const MISNAMED: [(&str, &str); 1] = [("x-talk", "c-1")];
    type Case = (
        &'static str,
        &'static [u32],
        &'static dyn HeaderRead,
        (usize, usize),
    );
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
