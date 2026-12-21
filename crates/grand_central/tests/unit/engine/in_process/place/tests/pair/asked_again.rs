use std::{cell::RefCell, collections::BTreeMap, fmt};

use serde_json::json;

use super::*;
use crate::{
    document::spec::{
        Admission, BindingSpec, Bounds, CanarySpec, Match, PickSpec, PlanName, ProfileNames,
        SessionsSpec, ShadowSpec,
    },
    engine::{
        framework::admission::booked::tests::booked as kept_bookings, in_process::pair::BUFFERS,
    },
};

fn unfiltered(decode: DecodePick) -> &'static InProcess {
    filtered(decode, &[], |_| {})
}

fn filtered(
    decode: DecodePick,
    filters: &[&str],
    edit: impl FnOnce(&mut PolicySpec),
) -> &'static InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = decode;
    for profile in document.profiles.values_mut() {
        let named = filters
            .iter()
            .map(|name| FilterSpec::Name((*name).to_owned()));
        profile.filter = named.collect();
    }
    edit(&mut document);
    hosted(engine_of(&document))
}

fn twelve(engine: &'static InProcess, lists: &Lists, request: &PlaceRequest<'_>) -> Vec<usize> {
    let placed = || engine.place(request).expect("a placement");
    (0..12).map(|_| lists.places(&placed()).1).collect()
}

fn taken_prefills(
    engine: &'static InProcess,
    lists: &Lists,
    request: &PlaceRequest<'_>,
    count: usize,
) -> Vec<usize> {
    let placed = || engine.place(request).expect("a placement");
    (0..count).map(|_| lists.places(&placed()).0).collect()
}

fn shares(taken: &[usize], workers: usize) -> Vec<usize> {
    let mut counts = vec![0; workers];
    for &worker in taken {
        counts[worker] += 1;
    }
    counts
}

pub(in super::super) fn in_turn(taken: &[usize], decodes: usize) -> bool {
    !taken.is_empty()
        && (0..taken.len())
            .map(|turn| (taken[0] + turn) % decodes)
            .eq(taken.iter().copied())
}

pub(in super::super) struct Reads<'a>(pub(in super::super) &'a dyn Fn());

impl HeaderRead for Reads<'_> {
    fn header(&self, _: &str) -> Option<&[u8]> {
        (self.0)();
        None
    }
}

pub(in super::super) struct Gate<'a>(pub(in super::super) &'a dyn Fn());

impl fmt::Debug for Gate<'_> {
    fn fmt(&self, to: &mut fmt::Formatter<'_>) -> fmt::Result {
        to.write_str("Gate")
    }
}

impl PairAdmission for Gate<'_> {
    fn has_capacity(&self, _: usize) -> bool {
        (self.0)();
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

#[test]
fn a_pair_asked_again_behind_a_dead_prefill_takes_one_decode_turn() {
    let every = |_: &dyn Worker| true;
    let cases = [
        (false, DecodePick::WithPrefill),
        (true, DecodePick::WithPrefill),
        (false, DecodePick::AfterPrefill),
    ];
    let mut out_of_turn = Vec::new();
    for (prefills, decodes) in [(2, 2), (3, 3), (2, 4)] {
        for (ruled, pick) in cases {
            let engine = unfiltered(pick);
            let lists = Lists::of(prefills, decodes);
            let classes = lists.every();
            lists.prefills[1].set_status(WorkerStatus::NotReady);
            let request = PlaceRequest {
                admits: ruled.then_some(&every as WorkerRule<'_>),
                decode_again: true,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
            };
            let placed: Vec<(usize, usize)> = (0..12)
                .map(|_| lists.places(&engine.place(&request).expect("a placement")))
                .collect();
            let case = format!("{prefills} prefills, {decodes} decodes, ruled {ruled}, {pick:?}");
            assert!(placed.iter().all(|&(prefill, _)| prefill != 1), "{case}");
            let taken: Vec<usize> = placed.iter().map(|&(_, decode)| decode).collect();
            if !in_turn(&taken, decodes) {
                out_of_turn.push(format!("{case}: decodes {taken:?}"));
            }
        }
    }
    assert!(out_of_turn.is_empty(), "{out_of_turn:#?}");
}

#[test]
fn a_rule_that_places_a_request_leaves_the_kept_decode_to_its_own_call() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let (lists, other) = (Lists::of(2, 3), Lists::of(1, 2));
    let (classes, other_classes) = (lists.every(), other.every());
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    let others = WorkerLists::Pair(other.under(&other_classes, &Open));
    let nested = PlaceRequest::of(MODEL, others);
    let rule = |_: &dyn Worker| engine.place(&nested).is_ok();
    let request = PlaceRequest {
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let taken = twelve(engine, &lists, &request);
    assert!(in_turn(&taken, 3), "{taken:?}");
}

#[test]
fn a_kept_decode_that_does_not_pair_with_the_next_prefill_is_not_kept() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(2, 2);
    let classes = PartnerClasses::number(2, [&[0_u32][..], &[1][..]]);
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    for _ in 0..4 {
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(lists.places(&placement), (0, 0), "a pair of one class");
    }
}

#[test]
fn a_decode_named_among_narrower_partners_is_not_kept_among_wider_ones() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(2, 3);
    let classes = PartnerClasses::number(3, [&[0_u32, 1, 2][..], &[0, 1][..]]);
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let mut taken = [0; 3];
    for decode in twelve(engine, &lists, &request) {
        taken[decode] += 1;
    }
    assert_eq!(taken, [4, 4, 4]);
}

#[test]
fn a_pair_asked_again_keeps_the_first_decode_its_walk_could_send_to() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(2, 4);
    let classes = lists.every();
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    lists.decodes[0].set_status(WorkerStatus::NotReady);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let taken = twelve(engine, &lists, &request);
    let by_turn = [1, 1, 2, 3];
    let from = |first: usize| (0..12).map(move |turn| by_turn[(first + turn) % 4]);
    let ok = (0..4).any(|first| from(first).eq(taken.iter().copied()));
    assert!(ok, "{taken:?}");
}

#[test]
fn a_call_that_places_nobody_keeps_no_decode_for_the_next_request() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(2, 5);
    let classes = lists.every();
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let placed = || engine.place(&request).expect("a placement");
    let decode = || lists.places(&placed()).1;
    let first = decode();
    for prefill in lists.prefills.iter() {
        prefill.set_status(WorkerStatus::NotReady);
    }
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    for prefill in lists.prefills.iter() {
        prefill.set_status(WorkerStatus::Ready);
    }
    assert_eq!([decode(), decode()], [(first + 2) % 5, (first + 3) % 5]);
}

#[test]
fn a_request_placed_within_another_call_keeps_its_own_decode_and_leaves_that_calls() {
    let read_headers = |document: &mut PolicySpec| document.view.headers = vec!["x".to_owned()];
    let engine = filtered(DecodePick::WithPrefill, &[], read_headers);
    let mut out_of_turn = Vec::new();
    for decided in [false, true] {
        let (lists, inner) = (Lists::of(3, 3), Lists::of(2, 2));
        let (classes, inner_classes) = (lists.every(), inner.every());
        lists.prefills[1].set_status(WorkerStatus::NotReady);
        inner.prefills[1].set_status(WorkerStatus::NotReady);
        let inners = WorkerLists::Pair(inner.under(&inner_classes, &Open));
        let nested = PlaceRequest::of(MODEL, inners);
        let within = RefCell::new(Vec::new());
        let place = || {
            let placement = engine.place(&nested).expect("a placement");
            within.borrow_mut().push(inner.places(&placement).1);
        };
        let (reads, gate) = (Reads(&place), Gate(&place));
        let admission: &dyn PairAdmission = if decided { &gate } else { &Open };
        let pair = WorkerLists::Pair(lists.under(&classes, admission));
        let mut request = PlaceRequest::of(MODEL, pair);
        if !decided {
            request.headers = &reads;
        }
        let taken = twelve(engine, &lists, &request);
        let within = within.borrow();
        if !(in_turn(&taken, 3) && within.len() >= 12 && in_turn(&within, 2)) {
            out_of_turn.push(format!("decided {decided}: {taken:?}, within {within:?}"));
        }
    }
    assert!(out_of_turn.is_empty(), "{out_of_turn:#?}");
}

#[test]
fn a_decode_picked_past_the_overload_veto_is_kept() {
    let mut out_of_turn = Vec::new();
    for decodes in [true, false] {
        let engine = filtered(DecodePick::WithPrefill, &["not-overloaded"], |_| {});
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        lists.prefills[1].set_status(WorkerStatus::NotReady);
        let over = if decodes {
            &lists.decodes
        } else {
            &lists.prefills
        };
        for worker in over.iter() {
            worker.set_overloaded(true);
        }
        let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
        let taken = twelve(engine, &lists, &request);
        if !in_turn(&taken, 2) {
            let side = if decodes { "decodes" } else { "prefills" };
            out_of_turn.push(format!("{side} over their thresholds: {taken:?}"));
        }
    }
    assert!(out_of_turn.is_empty(), "{out_of_turn:#?}");
}

#[test]
fn a_decode_named_among_narrower_first_partners_is_not_kept_among_all_partners() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(2, 3);
    let classes = PartnerClasses::number_first(
        3,
        [(&[0, 1, 2][..], &[][..]), (&[0, 1, 2][..], &[0, 1][..])],
    );
    let mut taken = [0; 3];
    for _ in 0..12 {
        let seen = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            if worker.url() != lists.prefills[1].url() {
                return true;
            }
            seen.set(seen.get() + 1);
            seen.get() == 1
        };
        let request = PlaceRequest {
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        taken[lists.places(&placement).1] += 1;
    }
    assert_eq!(taken, [4, 4, 4]);
}

#[test]
fn a_preferred_decode_under_overload_fallback_is_kept() {
    let engine = filtered(DecodePick::WithPrefill, &["not-overloaded"], |_| {});
    let lists = Lists::of(2, 2);
    let classes =
        PartnerClasses::number_first(2, [(&[0, 1][..], &[0][..]), (&[0, 1][..], &[0][..])]);
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    for prefill in lists.prefills.iter() {
        prefill.set_overloaded(true);
    }
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let taken = twelve(engine, &lists, &request);
    assert!(in_turn(&taken, 2), "{taken:?}");
}

#[test]
fn a_decode_named_among_first_partners_when_all_decodes_are_overloaded_is_not_kept_among_all_partners(
) {
    let engine = filtered(DecodePick::WithPrefill, &["not-overloaded"], |_| {});
    let lists = Lists::of(2, 3);
    let classes = PartnerClasses::number_first(
        3,
        [(&[0, 1, 2][..], &[][..]), (&[0, 1, 2][..], &[0, 1][..])],
    );
    for decode in lists.decodes.iter() {
        decode.set_overloaded(true);
    }
    let mut taken = [0; 3];
    for _ in 0..12 {
        let seen = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            if worker.url() != lists.prefills[1].url() {
                return true;
            }
            seen.set(seen.get() + 1);
            seen.get() == 1
        };
        let request = PlaceRequest {
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        taken[lists.places(&placement).1] += 1;
    }
    assert_eq!(taken, [4, 4, 4]);
}

#[test]
fn a_turnless_first_ask_keeps_no_decode_for_a_later_placement() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(2, 3);
    let classes = lists.every();
    let plain = || PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let decode =
        |request: &PlaceRequest<'_>| lists.places(&engine.place(request).expect("a placement")).1;
    let first = decode(&plain());
    let prefills = [lists.prefills[0].url(), lists.prefills[1].url()];
    let checks = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        if !prefills.contains(&worker.url()) {
            return true;
        }
        checks.set(checks.get() + 1);
        checks.get() > 5
    };
    let ruled = PlaceRequest {
        admits: Some(&rule),
        ..plain()
    };
    let taken = [first, decode(&ruled), decode(&plain())];
    assert!(in_turn(&taken, 3), "{taken:?}");
}

#[test]
fn a_mixed_binding_model_under_a_turnless_prefill_still_keeps_its_real_decode_turn() {
    let engine = filtered(DecodePick::WithPrefill, &[], |document| {
        let mut least = document.profiles["decode"].clone();
        least.pick = PickSpec::Name("best".to_owned());
        document.profiles.insert("least_decode".into(), least);
        let rr_binding = BindingSpec {
            matcher: Match {
                model: MODEL.to_owned(),
                prompt_tokens: Some(Bounds {
                    min: Some(10),
                    max: None,
                }),
                ..Match::default()
            },
            ..document.bindings[0].clone()
        };
        let mut least_binding = document.bindings[0].clone();
        least_binding.matcher.model = MODEL.to_owned();
        least_binding.profile = Some(ProfileNames::Sides(BTreeMap::from([
            ("prefill".to_owned(), "prefill".to_owned()),
            ("decode".to_owned(), "least_decode".to_owned()),
        ])));
        document.bindings = vec![rr_binding, least_binding];
    });
    let lists = Lists::of(2, 3);
    let classes = lists.every();
    let long = [1_u32; 16];
    let plain = || PlaceRequest {
        prompt: Prompt {
            tokens: Some(&long),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let decode =
        |request: &PlaceRequest<'_>| lists.places(&engine.place(request).expect("a placement")).1;
    let first = decode(&plain());
    let prefills = [lists.prefills[0].url(), lists.prefills[1].url()];
    let checks = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        if !prefills.contains(&worker.url()) {
            return true;
        }
        checks.set(checks.get() + 1);
        checks.get() > 5
    };
    let ruled = PlaceRequest {
        admits: Some(&rule),
        ..plain()
    };
    let taken = [first, decode(&ruled), decode(&plain())];
    assert!(in_turn(&taken, 3), "{taken:?}");
}

#[test]
fn a_canary_on_one_model_keeps_turns_for_other_models_and_skips_switched_profiles() {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    let mut healthy_prefill = document.profiles["prefill"].clone();
    healthy_prefill.filter = vec![FilterSpec::Name("healthy".to_owned())];
    document
        .profiles
        .insert("healthy_prefill".into(), healthy_prefill);
    let mut passthrough = document.profiles["decode"].clone();
    passthrough.pick = PickSpec::Name("passthrough".to_owned());
    document
        .profiles
        .insert("canary_prefill".into(), passthrough.clone());
    document
        .profiles
        .insert("canary_decode".into(), passthrough);
    let canaried = BindingSpec {
        matcher: Match {
            model: "canaried-model".to_owned(),
            ..Match::default()
        },
        plan: Some(PlanName::PdPair),
        profile: Some(ProfileNames::Sides(BTreeMap::from([
            ("prefill".to_owned(), "healthy_prefill".to_owned()),
            ("decode".to_owned(), "decode".to_owned()),
        ]))),
        canary: Some(CanarySpec {
            profile: ProfileNames::Sides(BTreeMap::from([
                ("prefill".to_owned(), "canary_prefill".to_owned()),
                ("decode".to_owned(), "canary_decode".to_owned()),
            ])),
            percent: Some(50),
            tenants: Vec::new(),
            header: None,
        }),
        ..document.bindings[0].clone()
    };
    document.bindings.insert(0, canaried);
    let catalog = StageRegistry::builtin().following_first_decisions();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document");
    let engine = hosted(InProcess::new(spec));

    let other = Lists::of(2, 2);
    let other_classes = other.every();
    other.prefills[1].set_status(WorkerStatus::NotReady);
    let other_req = PlaceRequest::of(MODEL, WorkerLists::Pair(other.under(&other_classes, &Open)));
    let other_taken = twelve(engine, &other, &other_req);
    assert!(in_turn(&other_taken, 2), "unrelated model: {other_taken:?}");

    let lists = Lists::of(2, 3);
    let classes = lists.every();
    lists.prefills[0].set_status(WorkerStatus::NotReady);
    let req = PlaceRequest::of(
        "canaried-model",
        WorkerLists::Pair(lists.under(&classes, &Open)),
    );
    let mut own = Vec::new();
    for _ in 0..48 {
        if let Ok(placement) = engine.place(&req) {
            if placement.decode_profile == Some("decode") {
                own.push(lists.places(&placement).1);
            }
        }
    }
    assert!(own.len() >= 20 && in_turn(&own, 3), "{own:?}");
}

#[test]
fn a_fresh_decode_pick_on_the_second_attempt_is_kept_by_the_third() {
    let engine = filtered(DecodePick::WithPrefill, &[], |document| {
        let prefill = document.profiles.get_mut("prefill").expect("prefill");
        prefill.pick = PickSpec::Name("passthrough".to_owned());
        prefill.filter = vec![FilterSpec::Name("not-tried".to_owned())];
    });
    let lists = Lists::of(3, 3);
    let classes = PartnerClasses::number(3, [&[0_u32][..], &[1, 2][..], &[1, 2][..]]);
    lists.prefills[0].set_status(WorkerStatus::NotReady);
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let mut taken = [0; 3];
    for decode in twelve(engine, &lists, &request) {
        taken[decode] += 1;
    }
    assert_eq!(taken, [0, 6, 6]);
}

#[test]
fn a_decode_shadow_does_not_overwrite_the_live_decode_turn_under_overload() {
    let engine = filtered(DecodePick::WithPrefill, &["not-overloaded"], |document| {
        let shadow = document.profiles["decode"].clone();
        document.profiles.insert("shadow_decode".into(), shadow);
        document.bindings[0].shadow = Some(ShadowSpec::Sides(BTreeMap::from([(
            "decode".to_owned(),
            "shadow_decode".to_owned(),
        )])));
    });
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    for prefill in lists.prefills.iter() {
        prefill.set_overloaded(true);
    }
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let taken = twelve(engine, &lists, &request);
    assert!(in_turn(&taken, 2), "{taken:?}");
}

#[test]
fn an_unpinned_session_under_delegate_keeps_its_decode_turn_and_a_pinned_session_keeps_its_pin() {
    let engine = filtered(DecodePick::WithPrefill, &[], |document| {
        document.view.headers.push("x-session-id".into());
        document.view.routing_key = Some(
            serde_json::from_str(r#"{"sources":[{"header":"x-session-id"}]}"#)
                .expect("a routing key"),
        );
        let rule: SessionsSpec = serde_json::from_str(
            r#"{"assignment":"delegate","sides":["decode"],"inflight_cap":65535}"#,
        )
        .expect("valid session spec");
        document.sessions.insert("sticky".into(), rule);
        document.bindings[0].sessions = Some("sticky".into());
    });
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    let mut taken = Vec::new();
    for i in 0..12 {
        let key = format!("sess-{i}");
        let headers = [("x-session-id", key.as_str())];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        taken.push(lists.places(&placement).1);
    }
    assert!(in_turn(&taken, 2), "unpinned sessions: {taken:?}");
    let headers = [("x-session-id", "sess-0")];
    let pinned = PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    for _ in 0..4 {
        let placement = engine.place(&pinned).expect("pinned placement");
        assert_eq!(lists.places(&placement).1, taken[0]);
    }
}

#[test]
fn a_turnless_probe_under_delegate_session_takes_no_real_decode_turn() {
    let engine = filtered(DecodePick::WithPrefill, &[], |document| {
        document.view.headers.push("x-session-id".into());
        document.view.routing_key = Some(
            serde_json::from_str(r#"{"sources":[{"header":"x-session-id"}]}"#)
                .expect("a routing key"),
        );
        let rule: SessionsSpec = serde_json::from_str(
            r#"{"assignment":"delegate","sides":["decode"],"inflight_cap":65535}"#,
        )
        .expect("valid session spec");
        document.sessions.insert("sticky".into(), rule);
        document.bindings[0].sessions = Some("sticky".into());
    });
    let lists = Lists::of(2, 3);
    let classes = lists.every();
    let prefills = [lists.prefills[0].url(), lists.prefills[1].url()];
    let rejected_decode = lists.decodes[2].url();
    let unrestricted = |key: &str| {
        let headers = [("x-session-id", key)];
        let req = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        lists.places(&engine.place(&req).expect("unrestricted")).1
    };
    let before = unrestricted("bracket-before");
    let mut taken = [0; 3];
    for i in 0..12 {
        let key = format!("probe-{i}");
        let headers = [("x-session-id", key.as_str())];
        let checks = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            if worker.url() == rejected_decode {
                return false;
            }
            if !prefills.contains(&worker.url()) {
                return true;
            }
            checks.set(checks.get() + 1);
            checks.get() > 5
        };
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        taken[lists.places(&placement).1] += 1;
        if i == 0 {
            let after = unrestricted("bracket-after");
            assert_eq!(after, (before + 1) % 3, "probe advanced A/B/C rotation");
        }
    }
    assert_eq!(taken, [6, 6, 0]);
}

#[test]
fn a_nested_delegated_session_in_header_read_during_a_turnless_probe_keeps_its_scores() {
    let mut scored = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    for profile in scored.profiles.values_mut() {
        profile.filter.clear();
    }
    let least_load_decode = scored.profiles["decode"].clone();
    let engine = filtered(DecodePick::WithPrefill, &[], |document| {
        document.view.headers.push("x".into());
        document.view.headers.push("x-session-id".into());
        document.view.routing_key = Some(
            serde_json::from_str(r#"{"sources":[{"header":"x-session-id"}]}"#)
                .expect("a routing key"),
        );
        document
            .profiles
            .insert("least_load_decode".into(), least_load_decode);
        let rule: SessionsSpec = serde_json::from_str(
            r#"{"assignment":"delegate","sides":["decode"],"inflight_cap":65535}"#,
        )
        .expect("valid session spec");
        document.sessions.insert("sticky".into(), rule);
        let nested_binding = BindingSpec {
            matcher: Match {
                model: "nested-scored".to_owned(),
                ..Match::default()
            },
            plan: Some(PlanName::PdPair),
            profile: Some(ProfileNames::Sides(BTreeMap::from([
                ("prefill".to_owned(), "prefill".to_owned()),
                ("decode".to_owned(), "least_load_decode".to_owned()),
            ]))),
            sessions: Some("sticky".into()),
            ..document.bindings[0].clone()
        };
        document.bindings.insert(0, nested_binding);
    });
    let (outer, inner) = (Lists::of(2, 3), Lists::of(1, 4));
    let (outer_classes, inner_classes) = (outer.every(), inner.every());
    for worker in inner.decodes.iter().take(3) {
        for _ in 0..20 {
            worker.increment_load();
        }
    }
    let prefills = [outer.prefills[0].url(), outer.prefills[1].url()];
    let within = RefCell::new(Vec::new());
    let seq = Cell::new(0_u32);
    for _ in 0..12 {
        let checks = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            if !prefills.contains(&worker.url()) {
                return true;
            }
            checks.set(checks.get() + 1);
            checks.get() > 5
        };
        let fired = Cell::new(false);
        let place_nested = || {
            if fired.replace(true) {
                return;
            }
            let n = seq.get();
            seq.set(n + 1);
            let key = format!("nested-{n}");
            let headers = [("x-session-id", key.as_str())];
            let nested = PlaceRequest {
                headers: &headers,
                ..PlaceRequest::of(
                    "nested-scored",
                    WorkerLists::Pair(inner.under(&inner_classes, &Open)),
                )
            };
            let placed = engine.place(&nested).expect("nested placement");
            within.borrow_mut().push(inner.places(&placed).1);
        };
        let reads = Reads(&place_nested);
        let request = PlaceRequest {
            headers: &reads,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(outer.under(&outer_classes, &Open)))
        };
        let _ = engine.place(&request).expect("outer placement");
    }
    let within = within.into_inner();
    assert_eq!(within, vec![3; 12], "nested scored decodes: {within:?}");
}

#[test]
fn a_nested_scored_pair_in_header_read_during_a_turnless_probe_keeps_its_scores() {
    let mut scored = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    for profile in scored.profiles.values_mut() {
        profile.filter.clear();
    }
    let least_load_decode = scored.profiles["decode"].clone();
    let engine = filtered(DecodePick::WithPrefill, &[], |document| {
        document.view.headers.push("x".into());
        document
            .profiles
            .insert("least_load_decode".into(), least_load_decode);
        let nested_binding = BindingSpec {
            matcher: Match {
                model: "nested-scored".to_owned(),
                ..Match::default()
            },
            plan: Some(PlanName::PdPair),
            profile: Some(ProfileNames::Sides(BTreeMap::from([
                ("prefill".to_owned(), "prefill".to_owned()),
                ("decode".to_owned(), "least_load_decode".to_owned()),
            ]))),
            ..document.bindings[0].clone()
        };
        document.bindings.insert(0, nested_binding);
    });
    let (outer, inner) = (Lists::of(2, 3), Lists::of(1, 4));
    let (outer_classes, inner_classes) = (outer.every(), inner.every());
    for worker in inner.decodes.iter().take(3) {
        for _ in 0..20 {
            worker.increment_load();
        }
    }
    let prefills = [outer.prefills[0].url(), outer.prefills[1].url()];
    let within = RefCell::new(Vec::new());
    for _ in 0..24 {
        let checks = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            if !prefills.contains(&worker.url()) {
                return true;
            }
            checks.set(checks.get() + 1);
            checks.get() > 5
        };
        let fired = Cell::new(false);
        let place_nested = || {
            if fired.replace(true) {
                return;
            }
            let mut pair = inner.under(&inner_classes, &Open);
            pair.decode_places = Some(&[0, 1, 2, 3]);
            let nested = PlaceRequest::of("nested-scored", WorkerLists::Pair(pair));
            let placed = engine.place(&nested).expect("nested placement");
            within.borrow_mut().push(inner.places(&placed).1);
        };
        let reads = Reads(&place_nested);
        let request = PlaceRequest {
            headers: &reads,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(outer.under(&outer_classes, &Open)))
        };
        let _ = engine.place(&request).expect("outer placement");
    }
    let within = within.into_inner();
    assert_eq!(within, vec![3; 24], "nested scored decodes: {within:?}");
}

#[test]
fn a_nested_round_robin_pair_in_header_read_keeps_its_turn_and_outer_turnless_probe() {
    for delegated in [false, true] {
        let engine = filtered(DecodePick::WithPrefill, &[], |document| {
            document.view.headers.push("x".into());
            if delegated {
                document.view.headers.push("x-session-id".into());
                document.view.routing_key = Some(
                    serde_json::from_str(r#"{"sources":[{"header":"x-session-id"}]}"#)
                        .expect("a routing key"),
                );
                let rule: SessionsSpec = serde_json::from_str(
                    r#"{"assignment":"delegate","sides":["decode"],"inflight_cap":65535}"#,
                )
                .expect("valid session spec");
                document.sessions.insert("sticky".into(), rule);
                document.bindings[0].sessions = Some("sticky".into());
            }
        });
        let (outer, inner) = (Lists::of(2, 3), Lists::of(1, 4));
        let (outer_classes, inner_classes) = (outer.every(), inner.every());
        let prefills = [outer.prefills[0].url(), outer.prefills[1].url()];
        let rejected_decode = outer.decodes[2].url();
        let unrestricted = |key: &str| {
            let headers = [("x-session-id", key)];
            let request = PlaceRequest {
                headers: if delegated { &headers } else { &() },
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(outer.under(&outer_classes, &Open)))
            };
            outer
                .places(&engine.place(&request).expect("unrestricted"))
                .1
        };
        let inner_unrestricted = |key: &str| {
            let headers = [("x-session-id", key)];
            let request = PlaceRequest {
                headers: if delegated { &headers } else { &() },
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(inner.under(&inner_classes, &Open)))
            };
            inner
                .places(&engine.place(&request).expect("inner unrestricted"))
                .1
        };
        let before = unrestricted("bracket-before");
        let inner_before = inner_unrestricted("inner-before");
        let mut inner_after = 0;
        let within = RefCell::new(Vec::new());
        let mut outer_taken = [0; 3];
        for i in 0..12 {
            let checks = Cell::new(0_u32);
            let rule = |worker: &dyn Worker| {
                if worker.url() == rejected_decode {
                    return false;
                }
                if !prefills.contains(&worker.url()) {
                    return true;
                }
                checks.set(checks.get() + 1);
                checks.get() > 5
            };
            let fired = Cell::new(false);
            let nested_key = format!("nested-{i}");
            let place_nested = || {
                if fired.replace(true) {
                    return;
                }
                let headers = [("x-session-id", nested_key.as_str())];
                let nested = PlaceRequest {
                    headers: if delegated { &headers } else { &() },
                    ..PlaceRequest::of(MODEL, WorkerLists::Pair(inner.under(&inner_classes, &Open)))
                };
                let placed = engine.place(&nested).expect("nested placement");
                within.borrow_mut().push(inner.places(&placed).1);
            };
            let reads = Reads(&place_nested);
            let request = PlaceRequest {
                headers: &reads,
                admits: Some(&rule),
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(outer.under(&outer_classes, &Open)))
            };
            let placed = engine.place(&request).expect("outer placement");
            outer_taken[outer.places(&placed).1] += 1;
            if i == 0 {
                let after = unrestricted("bracket-after");
                assert_eq!(
                    after,
                    (before + 1) % 3,
                    "delegated={delegated}: outer probe advanced A/B/C rotation"
                );
                let first = within
                    .borrow()
                    .first()
                    .copied()
                    .expect("first nested placement");
                inner_after = inner_unrestricted("inner-after");
                assert_eq!(
                    first,
                    (inner_before + 1) % 4,
                    "delegated={delegated}: nested pick broke inner rotation"
                );
                assert_eq!(
                    inner_after,
                    (inner_before + 2) % 4,
                    "delegated={delegated}: nested pick did not advance inner rotation"
                );
            }
        }
        let within = within.into_inner();
        assert_eq!(
            within.len(),
            12,
            "delegated={delegated}: nested placements {within:?}"
        );
        assert_eq!(
            within[1],
            (inner_after + 1) % 4,
            "delegated={delegated}: nested turns diverged after bracket {within:?}"
        );
        assert!(
            in_turn(&within[1..], 4),
            "delegated={delegated}: nested turns {within:?}"
        );
        assert_eq!(outer_taken, [6, 6, 0], "delegated={delegated}");
    }
}

#[test]
fn a_nested_turnless_probe_on_private_scratch_takes_no_rotation_turn() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let (host, inner) = (Lists::of(1, 1), Lists::of(2, 3));
    let (host_classes, inner_classes) = (host.every(), inner.every());
    let unrestricted = || {
        let request =
            PlaceRequest::of(MODEL, WorkerLists::Pair(inner.under(&inner_classes, &Open)));
        inner
            .places(&engine.place(&request).expect("unrestricted"))
            .1
    };
    let before = unrestricted();
    let prefills = [inner.prefills[0].url(), inner.prefills[1].url()];
    let rejected_decode = inner.decodes[2].url();
    let saw_borrowed = Cell::new(false);
    let fired = Cell::new(false);
    let run_probe = || {
        if fired.replace(true) {
            return;
        }
        saw_borrowed.set(BUFFERS.with(|buffers| buffers.try_borrow_mut().is_err()));
        let checks = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            if worker.url() == rejected_decode {
                return false;
            }
            if !prefills.contains(&worker.url()) {
                return true;
            }
            checks.set(checks.get() + 1);
            checks.get() > 5
        };
        let probe = PlaceRequest {
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(inner.under(&inner_classes, &Open)))
        };
        let placed = engine.place(&probe).expect("nested probe placement");
        assert_ne!(inner.places(&placed).1, 2);
    };
    let gate = Gate(&run_probe);
    let outer = PlaceRequest::of(MODEL, WorkerLists::Pair(host.under(&host_classes, &gate)));
    let _ = engine.place(&outer).expect("outer placement");
    assert!(fired.get(), "nested probe ran");
    assert!(
        saw_borrowed.get(),
        "nested probe ran while BUFFERS borrowed"
    );
    let after = unrestricted();
    assert_eq!(
        after,
        (before + 1) % 3,
        "private-scratch probe advanced A/B/C rotation"
    );
}

#[test]
fn a_booked_turnless_pair_probe_takes_no_rotation_turn() {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::WithPrefill;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("valid admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid document");
    let engine = hosted(InProcess::new(applied));
    let lists = Lists::of(2, 3);
    let classes = lists.every();
    let bookings = || {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted().expect("admission");
        kept_bookings(admitted)
    };
    let unrestricted = || {
        let request = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        lists
            .places(&engine.place(&request).expect("unrestricted"))
            .1
    };
    let before = unrestricted();
    let prefills = [lists.prefills[0].url(), lists.prefills[1].url()];
    let rejected_decode = lists.decodes[2].url();
    let checks = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        if worker.url() == rejected_decode {
            return false;
        }
        if !prefills.contains(&worker.url()) {
            return true;
        }
        checks.set(checks.get() + 1);
        checks.get() > 2
    };
    let probe = PlaceRequest {
        priority: -100,
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let placed = engine.place(&probe).expect("booked pair probe placement");
    assert_eq!(
        bookings(),
        1,
        "probe kept a booking through decided_holding"
    );
    assert_ne!(lists.places(&placed).1, 2);
    drop(placed);
    assert_eq!(bookings(), 0, "dropping placement releases booking");
    let after = unrestricted();
    assert_eq!(
        after,
        (before + 1) % 3,
        "booked pair probe advanced A/B/C rotation"
    );
}

#[test]
fn a_pair_asked_again_behind_dead_decodes_takes_one_prefill_turn() {
    let every = |_: &dyn Worker| true;
    let cases = [
        (false, DecodePick::WithPrefill),
        (true, DecodePick::WithPrefill),
        (false, DecodePick::AfterPrefill),
    ];
    let mut defects = Vec::new();
    for (prefills, decodes) in [(2, 5), (2, 6), (3, 5), (2, 8)] {
        for (ruled, pick) in cases {
            let engine = unfiltered(pick);
            let lists = Lists::of(prefills, decodes);
            let classes = lists.every();
            for decode in lists.decodes.iter().take(4) {
                decode.set_status(WorkerStatus::NotReady);
            }
            let request = PlaceRequest {
                admits: ruled.then_some(&every as WorkerRule<'_>),
                decode_again: true,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
            };
            let total = 12 * decodes;
            let placed: Vec<(usize, usize)> = (0..total)
                .map(|_| lists.places(&engine.place(&request).expect("a placement")))
                .collect();
            let case = format!("{prefills}x{decodes}, ruled {ruled}, {pick:?}");
            assert!(placed.iter().all(|&(_, decode)| decode >= 4), "{case}");
            let taken: Vec<usize> = placed.iter().map(|&(prefill, _)| prefill).collect();
            let got = shares(&taken, prefills);
            let expected = vec![total / prefills; prefills];
            if got != expected || !in_turn(&taken, prefills) {
                defects.push(format!("{case}: shares {got:?}, first {:?}", &taken[..12]));
            }
        }
    }
    let engine = filtered(DecodePick::WithPrefill, &["not-tried"], |_| {});
    let lists = Lists::of(2, 10);
    let classes = lists.every();
    for decode in lists.decodes.iter().take(8) {
        decode.set_status(WorkerStatus::NotReady);
    }
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let taken = taken_prefills(engine, &lists, &request, 120);
    let got = shares(&taken, 2);
    if got != vec![60, 60] || !in_turn(&taken, 2) {
        defects.push(format!(
            "2x10 (8 down): shares {got:?}, first {:?}",
            &taken[..12]
        ));
    }
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn a_call_that_places_nobody_behind_dead_decodes_keeps_no_prefill_for_the_next_request() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(5, 5);
    let classes = lists.every();
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let placed = || engine.place(&request).expect("a placement");
    let prefill = || lists.places(&placed()).0;
    let first = prefill();
    for decode in lists.decodes.iter() {
        decode.set_status(WorkerStatus::NotReady);
    }
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    for decode in lists.decodes.iter() {
        decode.set_status(WorkerStatus::Ready);
    }
    assert_eq!([prefill(), prefill()], [(first + 2) % 5, (first + 3) % 5]);
}

#[test]
fn a_prefill_picked_past_the_overload_veto_is_kept_behind_dead_decodes() {
    let mut defects = Vec::new();
    for decodes in [true, false] {
        let engine = filtered(DecodePick::WithPrefill, &["not-overloaded"], |_| {});
        let lists = Lists::of(2, 6);
        let classes = lists.every();
        for decode in lists.decodes.iter().take(4) {
            decode.set_status(WorkerStatus::NotReady);
        }
        let over = if decodes {
            &lists.decodes
        } else {
            &lists.prefills
        };
        for worker in over.iter() {
            worker.set_overloaded(true);
        }
        let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
        let taken = taken_prefills(engine, &lists, &request, 72);
        let got = shares(&taken, 2);
        if got != vec![36, 36] || !in_turn(&taken, 2) {
            let side = if decodes { "decodes" } else { "prefills" };
            defects.push(format!("{side} over thresholds: shares {got:?}"));
        }
    }
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn a_rule_that_places_a_request_leaves_the_kept_prefill_to_its_own_call() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let (lists, other) = (Lists::of(3, 6), Lists::of(2, 1));
    let (classes, other_classes) = (lists.every(), other.every());
    for decode in lists.decodes.iter().take(4) {
        decode.set_status(WorkerStatus::NotReady);
    }
    let others = WorkerLists::Pair(other.under(&other_classes, &Open));
    let nested = PlaceRequest::of(MODEL, others);
    let rule = |_: &dyn Worker| engine.place(&nested).is_ok();
    let request = PlaceRequest {
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let taken = taken_prefills(engine, &lists, &request, 36);
    assert!(in_turn(&taken, 3), "{taken:?}");
}

#[test]
fn a_request_placed_within_another_call_keeps_its_own_prefill_and_leaves_that_calls() {
    let read_headers = |document: &mut PolicySpec| document.view.headers = vec!["x".to_owned()];
    let engine = filtered(DecodePick::WithPrefill, &[], read_headers);
    let mut defects = Vec::new();
    for decided in [false, true] {
        let (lists, inner) = (Lists::of(3, 6), Lists::of(2, 6));
        let (classes, inner_classes) = (lists.every(), inner.every());
        for decode in lists.decodes.iter().take(4) {
            decode.set_status(WorkerStatus::NotReady);
        }
        for decode in inner.decodes.iter().take(4) {
            decode.set_status(WorkerStatus::NotReady);
        }
        let inners = WorkerLists::Pair(inner.under(&inner_classes, &Open));
        let nested = PlaceRequest::of(MODEL, inners);
        let within = RefCell::new(Vec::new());
        let place = || {
            let placement = engine.place(&nested).expect("a placement");
            within.borrow_mut().push(inner.places(&placement).0);
        };
        let (reads, gate) = (Reads(&place), Gate(&place));
        let admission: &dyn PairAdmission = if decided { &gate } else { &Open };
        let pair = WorkerLists::Pair(lists.under(&classes, admission));
        let mut request = PlaceRequest::of(MODEL, pair);
        if !decided {
            request.headers = &reads;
        }
        let taken = taken_prefills(engine, &lists, &request, 36);
        let within = within.borrow();
        if !(in_turn(&taken, 3) && within.len() >= 36 && in_turn(&within, 2)) {
            defects.push(format!(
                "decided {decided}: outer {:?}, inner {:?}",
                &taken[..12],
                &within[..12.min(within.len())]
            ));
        }
    }
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn a_prefill_named_among_narrower_first_partners_is_not_kept_among_all_partners() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(3, 3);
    let classes = PartnerClasses::number_first(
        3,
        [
            (&[0, 1, 2][..], &[0][..]),
            (&[0, 1, 2][..], &[0][..]),
            (&[0, 1, 2][..], &[][..]),
        ],
    );
    let mut taken = [0; 3];
    for _ in 0..12 {
        let seen = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            if worker.url() != lists.decodes[0].url() {
                return true;
            }
            seen.set(seen.get() + 1);
            seen.get() == 1
        };
        let request = PlaceRequest {
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        taken[lists.places(&placement).0] += 1;
    }
    assert_eq!(taken, [4, 4, 4]);
}

#[test]
fn a_prefill_named_before_decode_overload_lifts_is_not_kept_among_wider_classes() {
    let engine = filtered(DecodePick::WithPrefill, &["not-overloaded"], |_| {});
    let lists = Lists::of(3, 3);
    let classes = PartnerClasses::number(3, [&[0_u32, 1, 2][..], &[0, 1, 2][..], &[1, 2][..]]);
    lists.decodes[1].set_overloaded(true);
    lists.decodes[2].set_overloaded(true);
    let mut taken = [0; 3];
    for _ in 0..12 {
        let seen = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            if worker.url() != lists.decodes[0].url() {
                return true;
            }
            seen.set(seen.get() + 1);
            seen.get() == 1
        };
        let request = PlaceRequest {
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        taken[lists.places(&placement).0] += 1;
    }
    assert_eq!(taken, [4, 4, 4]);
}

#[test]
fn a_turnless_first_ask_keeps_no_prefill_for_a_later_placement() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(3, 6);
    let classes = lists.every();
    let plain = || PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let prefill =
        |request: &PlaceRequest<'_>| lists.places(&engine.place(request).expect("a placement")).0;
    let first = prefill(&plain());
    let decodes: Vec<&str> = lists.decodes.iter().map(|w| w.url()).collect();
    let checks = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        if !decodes.contains(&worker.url()) {
            return true;
        }
        checks.set(checks.get() + 1);
        checks.get() > 10
    };
    let ruled = PlaceRequest {
        admits: Some(&rule),
        ..plain()
    };
    let taken = [first, prefill(&ruled), prefill(&plain())];
    assert!(in_turn(&taken, 3), "{taken:?}");
}

#[test]
fn a_mixed_binding_model_under_a_turnless_decode_still_keeps_its_real_prefill_turn() {
    let engine = filtered(DecodePick::WithPrefill, &[], |document| {
        let mut least = document.profiles["prefill"].clone();
        least.pick = PickSpec::Name("best".to_owned());
        document.profiles.insert("least_prefill".into(), least);
        let rr_binding = BindingSpec {
            matcher: Match {
                model: MODEL.to_owned(),
                prompt_tokens: Some(Bounds {
                    min: Some(10),
                    max: None,
                }),
                ..Match::default()
            },
            ..document.bindings[0].clone()
        };
        let mut least_binding = document.bindings[0].clone();
        least_binding.matcher.model = MODEL.to_owned();
        least_binding.profile = Some(ProfileNames::Sides(BTreeMap::from([
            ("prefill".to_owned(), "least_prefill".to_owned()),
            ("decode".to_owned(), "decode".to_owned()),
        ])));
        document.bindings = vec![rr_binding, least_binding];
    });
    let lists = Lists::of(3, 6);
    let classes = lists.every();
    let long = [1_u32; 16];
    let plain = || PlaceRequest {
        prompt: Prompt {
            tokens: Some(&long),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let prefill =
        |request: &PlaceRequest<'_>| lists.places(&engine.place(request).expect("a placement")).0;
    let first = prefill(&plain());
    let decodes: Vec<&str> = lists.decodes.iter().map(|w| w.url()).collect();
    let checks = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        if !decodes.contains(&worker.url()) {
            return true;
        }
        checks.set(checks.get() + 1);
        checks.get() > 10
    };
    let ruled = PlaceRequest {
        admits: Some(&rule),
        ..plain()
    };
    let taken = [first, prefill(&ruled), prefill(&plain())];
    assert!(in_turn(&taken, 3), "{taken:?}");
}

#[test]
fn a_prefill_shadow_does_not_overwrite_the_live_prefill_turn_under_overload() {
    let engine = filtered(DecodePick::WithPrefill, &["not-overloaded"], |document| {
        let shadow = document.profiles["prefill"].clone();
        document.profiles.insert("shadow_prefill".into(), shadow);
        document.bindings[0].shadow = Some(ShadowSpec::Sides(BTreeMap::from([(
            "prefill".to_owned(),
            "shadow_prefill".to_owned(),
        )])));
    });
    let lists = Lists::of(2, 6);
    let classes = lists.every();
    for decode in lists.decodes.iter().take(4) {
        decode.set_status(WorkerStatus::NotReady);
    }
    for prefill in lists.prefills.iter() {
        prefill.set_overloaded(true);
    }
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let taken = taken_prefills(engine, &lists, &request, 72);
    assert_eq!(shares(&taken, 2), vec![36, 36]);
    assert!(in_turn(&taken, 2), "{:?}", &taken[..12]);
}

#[test]
fn an_unpinned_prefill_session_under_delegate_keeps_its_turn_and_a_pinned_session_keeps_its_pin() {
    let engine = filtered(DecodePick::WithPrefill, &[], |document| {
        document.view.headers.push("x-session-id".into());
        document.view.routing_key = Some(
            serde_json::from_str(r#"{"sources":[{"header":"x-session-id"}]}"#)
                .expect("a routing key"),
        );
        let rule: SessionsSpec = serde_json::from_str(
            r#"{"assignment":"delegate","sides":["prefill"],"inflight_cap":65535}"#,
        )
        .expect("valid session spec");
        document.sessions.insert("sticky".into(), rule);
        document.bindings[0].sessions = Some("sticky".into());
    });
    let lists = Lists::of(2, 6);
    let classes = lists.every();
    for decode in lists.decodes.iter().take(4) {
        decode.set_status(WorkerStatus::NotReady);
    }
    let mut taken = Vec::new();
    for i in 0..72 {
        let key = format!("prefill-sess-{i}");
        let headers = [("x-session-id", key.as_str())];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        taken.push(lists.places(&placement).0);
    }
    assert_eq!(shares(&taken, 2), vec![36, 36]);
    assert!(in_turn(&taken, 2), "unpinned sessions: {:?}", &taken[..12]);
    let headers = [("x-session-id", "prefill-sess-0")];
    let pinned = PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    for _ in 0..4 {
        let placement = engine.place(&pinned).expect("pinned placement");
        assert_eq!(lists.places(&placement).0, taken[0]);
    }
}

#[test]
fn a_canary_on_one_model_keeps_prefill_turns_for_other_models_and_skips_switched_profiles() {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    let mut healthy_decode = document.profiles["decode"].clone();
    healthy_decode.filter = vec![FilterSpec::Name("healthy".to_owned())];
    document
        .profiles
        .insert("healthy_decode".into(), healthy_decode);
    let mut passthrough = document.profiles["prefill"].clone();
    passthrough.pick = PickSpec::Name("passthrough".to_owned());
    document
        .profiles
        .insert("canary_prefill".into(), passthrough.clone());
    document
        .profiles
        .insert("canary_decode".into(), passthrough);
    let canaried = BindingSpec {
        matcher: Match {
            model: "canaried-model".to_owned(),
            ..Match::default()
        },
        plan: Some(PlanName::PdPair),
        profile: Some(ProfileNames::Sides(BTreeMap::from([
            ("prefill".to_owned(), "prefill".to_owned()),
            ("decode".to_owned(), "healthy_decode".to_owned()),
        ]))),
        canary: Some(CanarySpec {
            profile: ProfileNames::Sides(BTreeMap::from([
                ("prefill".to_owned(), "canary_prefill".to_owned()),
                ("decode".to_owned(), "canary_decode".to_owned()),
            ])),
            percent: Some(50),
            tenants: Vec::new(),
            header: None,
        }),
        ..document.bindings[0].clone()
    };
    document.bindings.insert(0, canaried);
    let catalog = StageRegistry::builtin().following_first_decisions();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document");
    let engine = hosted(InProcess::new(spec));

    let other = Lists::of(2, 6);
    let other_classes = other.every();
    for decode in other.decodes.iter().take(4) {
        decode.set_status(WorkerStatus::NotReady);
    }
    let other_req = PlaceRequest::of(MODEL, WorkerLists::Pair(other.under(&other_classes, &Open)));
    let other_taken = taken_prefills(engine, &other, &other_req, 72);
    assert_eq!(shares(&other_taken, 2), vec![36, 36]);
    assert!(
        in_turn(&other_taken, 2),
        "unrelated model: {:?}",
        &other_taken[..12]
    );

    let lists = Lists::of(3, 6);
    let classes = lists.every();
    for decode in lists.decodes.iter().take(4) {
        decode.set_status(WorkerStatus::NotReady);
    }
    let req = PlaceRequest::of(
        "canaried-model",
        WorkerLists::Pair(lists.under(&classes, &Open)),
    );
    let mut own = Vec::new();
    for _ in 0..48 {
        if let Ok(placement) = engine.place(&req) {
            if placement.profile == "prefill" {
                own.push(lists.places(&placement).0);
            }
        }
    }
    assert!(own.len() >= 20 && in_turn(&own, 3), "{own:?}");
}

#[test]
fn a_synchronous_ticket_wake_during_a_pair_decision_keeps_the_prefill_turn() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::{AtomicUsize, Ordering},
        task::{Context, Wake, Waker},
    };

    use crate::engine::framework::admission::booked::tests::released;

    struct ShedOnWake {
        other: &'static InProcess,
        lists: &'static Lists,
        classes: &'static PartnerClasses,
        wakes: AtomicUsize,
    }

    impl Wake for ShedOnWake {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.wakes.fetch_add(1, Ordering::SeqCst);
            let req = PlaceRequest::of(
                MODEL,
                WorkerLists::Pair(self.lists.under(self.classes, &Open)),
            );
            let _ = self.other.place(&req);
        }
    }

    let make_engine = |prefill_limit: u32, decode_limit: u32| {
        let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        document.generation = 1;
        document.plans.pd_pair.decode = DecodePick::WithPrefill;
        for profile in document.profiles.values_mut() {
            profile.filter.clear();
        }
        let admission: Admission = serde_json::from_value(json!({
            "load_limits": {
                "prefill": [{ "limit": prefill_limit, "metrics": [{ "name": "sent.requests" }] }],
                "decode": [{ "limit": decode_limit, "metrics": [{ "name": "sent.requests" }] }],
            },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
        }))
        .expect("valid admission");
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        let catalog = StageRegistry::builtin().holding_requests();
        let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid document");
        hosted(InProcess::new(applied))
    };

    let other_doc = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let other = hosted(engine_of(&other_doc));
    let other_lists: &'static Lists = Box::leak(Box::new(Lists::of(1, 1)));
    other_lists.prefills[0].set_status(WorkerStatus::NotReady);
    let other_classes: &'static PartnerClasses = Box::leak(Box::new(other_lists.every()));
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("runtime");
    let _rt = rt.enter();

    let engine = make_engine(1, 8);
    let lists = Lists::of(3, 5);
    let classes = lists.every();
    let held_req = || PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let mut last = (0, 0);
    for _ in 0..3 {
        let p = engine.place(&held_req()).expect("fill prefill");
        last = lists.places(&p);
        std::mem::forget(p);
    }
    let Err(Unplaced::Held(ticket)) = engine.place(&held_req()) else {
        panic!("fourth held request must wait");
    };
    let on_wake = Arc::new(ShedOnWake {
        other,
        lists: other_lists,
        classes: other_classes,
        wakes: AtomicUsize::new(0),
    });
    let waker = Waker::from(Arc::clone(&on_wake));
    let mut cx = Context::from_waker(&waker);
    let mut wait = pin!(engine.turn(ticket));
    assert!(wait.as_mut().poll(&mut cx).is_pending());
    for (i, decode) in lists.decodes.iter().enumerate() {
        if i != last.1 {
            decode.set_status(WorkerStatus::NotReady);
        }
    }
    {
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admission");
        released(admitted, 0);
    }
    assert_eq!(on_wake.wakes.load(Ordering::SeqCst), 0);
    let unheld = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let second = engine.place(&unheld).expect("unheld pair placement");
    assert_eq!(on_wake.wakes.load(Ordering::SeqCst), 1);
    let third = engine.place(&unheld).expect("third pair placement");
    let taken = [last.0, lists.places(&second).0, lists.places(&third).0];
    assert!(
        in_turn(&taken, 3),
        "wake_owed broke prefill turn: {taken:?}"
    );
    drop((wait, second, third));

    let engine = make_engine(8, 2);
    let lists = Lists::of(3, 5);
    let classes = lists.every();
    let held_req = || PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let mut filled: [Vec<_>; 5] = std::array::from_fn(|_| Vec::new());
    let mut last = (0, 0);
    for _ in 0..10 {
        let p = engine.place(&held_req()).expect("fill decode");
        last = lists.places(&p);
        filled[last.1].push(p);
    }
    let Err(Unplaced::Held(t1)) = engine.place(&held_req()) else {
        panic!("t1 must wait");
    };
    let Err(Unplaced::Held(t2)) = engine.place(&held_req()) else {
        panic!("t2 must wait");
    };
    let on_wake = Arc::new(ShedOnWake {
        other,
        lists: other_lists,
        classes: other_classes,
        wakes: AtomicUsize::new(0),
    });
    let waker = Waker::from(Arc::clone(&on_wake));
    let mut cx = Context::from_waker(&waker);
    let mut wait_t2 = pin!(engine.turn(t2));
    assert!(wait_t2.as_mut().poll(&mut cx).is_pending());
    drop(filled[last.1].pop());
    drop(filled[last.1].pop());
    assert_eq!(on_wake.wakes.load(Ordering::SeqCst), 0);
    for (i, decode) in lists.decodes.iter().enumerate() {
        if i != last.1 {
            decode.set_status(WorkerStatus::NotReady);
        }
    }
    let stamps = Cell::new(0);
    let gate = Gate(&|| stamps.set(stamps.get() + 1));
    let turned = PlaceRequest {
        priority: -100,
        ticket: Some(t1),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &gate)))
    };
    let p3 = engine.place(&turned).expect("t1 placement");
    assert_eq!(on_wake.wakes.load(Ordering::SeqCst), 1);
    assert_eq!(stamps.get(), 6, "first ask and retry ask must both run");
    assert_eq!(
        lists.places(&p3).1,
        last.1,
        "retry must land on ready decode"
    );
    let unheld = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let p4 = engine.place(&unheld).expect("next pair placement");
    let taken = [last.0, lists.places(&p3).0, lists.places(&p4).0];
    assert!(in_turn(&taken, 3), "wake_one broke prefill turn: {taken:?}");
    drop((wait_t2, filled, p3, p4));
}

#[test]
fn dropping_a_booked_placement_during_thread_teardown_wakes_waiters_without_panicking() {
    use std::{
        future::Future,
        panic::{catch_unwind, AssertUnwindSafe},
        pin::pin,
        sync::atomic::{AtomicUsize, Ordering},
        task::{Context, Wake, Waker},
        thread,
    };

    use parking_lot::Mutex;

    struct CountWake(AtomicUsize);

    impl Wake for CountWake {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    type TeardownOutcome = (bool, Result<(), String>);

    struct DropAtEnd {
        placement: Option<Placement<'static>>,
        result: Arc<Mutex<Option<TeardownOutcome>>>,
    }

    impl Drop for DropAtEnd {
        fn drop(&mut self) {
            let buffers_gone = BUFFERS.try_with(|_| ()).is_err();
            let placement = self.placement.take();
            let dropped = catch_unwind(AssertUnwindSafe(|| drop(placement))).map_err(|panic| {
                panic
                    .downcast_ref::<&str>()
                    .map(|msg| (*msg).to_owned())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "panic".to_owned())
            });
            *self.result.lock() = Some((buffers_gone, dropped));
        }
    }

    thread_local! {
        static HELD_AHEAD: RefCell<Option<DropAtEnd>> = const { RefCell::new(None) };
    }

    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::WithPrefill;
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("valid admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid document");
    let engine = hosted(InProcess::new(applied));
    let lists: &'static Lists = Box::leak(Box::new(Lists::of(1, 1)));
    let classes: &'static PartnerClasses = Box::leak(Box::new(lists.every()));

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("runtime");
    let _rt = rt.enter();

    let other_doc = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let other = hosted(engine_of(&other_doc));
    let held_req = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(classes, &Open)))
    };
    let placement = engine.place(&held_req).expect("fill prefill");
    let Err(Unplaced::Held(ticket)) = engine.place(&held_req) else {
        panic!("second request must wait");
    };
    let wakes = Arc::new(CountWake(AtomicUsize::new(0)));
    let waker = Waker::from(Arc::clone(&wakes));
    let mut cx = Context::from_waker(&waker);
    let mut wait = pin!(engine.turn(ticket));
    assert!(wait.as_mut().poll(&mut cx).is_pending());
    assert_eq!(wakes.0.load(Ordering::SeqCst), 0);

    let result = Arc::new(Mutex::new(None));
    let result_slot = Arc::clone(&result);
    let worker = thread::spawn(move || {
        HELD_AHEAD.with_borrow_mut(|slot| {
            *slot = Some(DropAtEnd {
                placement: None,
                result: result_slot,
            });
        });
        let warm = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(classes, &Open)));
        drop(
            other
                .place(&warm)
                .expect("initialize BUFFERS after HELD_AHEAD"),
        );
        HELD_AHEAD.with_borrow_mut(|slot| {
            slot.as_mut().expect("slot").placement = Some(placement);
        });
    });
    worker.join().expect("worker thread exits cleanly");

    let (buffers_gone, dropped) = result.lock().take().expect("teardown ran");
    assert!(buffers_gone, "BUFFERS must be destroyed before HELD_AHEAD");
    assert_eq!(dropped, Ok(()), "teardown drop must not panic");
    assert_eq!(
        wakes.0.load(Ordering::SeqCst),
        1,
        "teardown drop must wake waiter"
    );
}

#[test]
fn a_reentrant_explain_id_header_read_during_sampling_keeps_outer_pair_decode_turn() {
    let mut non_rr = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    for profile in non_rr.profiles.values_mut() {
        profile.filter.clear();
    }
    let non_rr_decode = non_rr.profiles["decode"].clone();
    let engine = filtered(DecodePick::WithPrefill, &[], |document| {
        document.explain.sample = 1;
        document
            .profiles
            .insert("non_rr_decode".into(), non_rr_decode);
        let nested_binding = BindingSpec {
            matcher: Match {
                model: "nested-non-rr".to_owned(),
                ..Match::default()
            },
            plan: Some(PlanName::PdPair),
            profile: Some(ProfileNames::Sides(BTreeMap::from([
                ("prefill".to_owned(), "prefill".to_owned()),
                ("decode".to_owned(), "non_rr_decode".to_owned()),
            ]))),
            ..document.bindings[0].clone()
        };
        document.bindings.insert(0, nested_binding);
    });
    let (lists, inner) = (Lists::of(2, 3), Lists::of(1, 2));
    let (classes, inner_classes) = (lists.every(), inner.every());
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    let fired = Cell::new(0_u32);
    let nested = || {
        let req = PlaceRequest::of(
            "nested-non-rr",
            WorkerLists::Pair(inner.under(&inner_classes, &Open)),
        );
        assert!(engine.place(&req).is_ok());
        fired.set(fired.get() + 1);
    };
    let reads = Reads(&nested);
    let request = PlaceRequest {
        headers: &reads,
        explain_id_header: Some("x-explain-id"),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let taken = twelve(engine, &lists, &request);
    assert!(fired.get() >= 12, "explain-id header callback ran");
    assert_eq!(
        (engine.faults(), engine.unheard()),
        (0, 0),
        "nested placement panicked under sampling"
    );
    assert!(in_turn(&taken, 3), "outer decode turns broken: {taken:?}");
}

#[test]
fn a_reentrant_explain_id_header_read_during_sampling_keeps_outer_pair_prefill_turn() {
    let mut non_rr = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    for profile in non_rr.profiles.values_mut() {
        profile.filter.clear();
    }
    let non_rr_prefill = non_rr.profiles["prefill"].clone();
    let non_rr_decode = non_rr.profiles["decode"].clone();
    let engine = filtered(DecodePick::WithPrefill, &[], |document| {
        document.explain.sample = 1;
        document
            .profiles
            .insert("non_rr_prefill".into(), non_rr_prefill);
        document
            .profiles
            .insert("non_rr_decode".into(), non_rr_decode);
        let nested_binding = BindingSpec {
            matcher: Match {
                model: "nested-non-rr".to_owned(),
                ..Match::default()
            },
            plan: Some(PlanName::PdPair),
            profile: Some(ProfileNames::Sides(BTreeMap::from([
                ("prefill".to_owned(), "non_rr_prefill".to_owned()),
                ("decode".to_owned(), "non_rr_decode".to_owned()),
            ]))),
            ..document.bindings[0].clone()
        };
        document.bindings.insert(0, nested_binding);
    });
    let (lists, inner) = (Lists::of(3, 6), Lists::of(1, 2));
    let classes = PartnerClasses::number(
        6,
        [
            &[0_u32, 1, 2, 3, 4][..],
            &[0, 1, 2, 3, 4, 5][..],
            &[0, 1, 2, 3, 5][..],
        ],
    );
    let inner_classes = inner.every();
    for decode in lists.decodes.iter().take(4) {
        decode.set_status(WorkerStatus::NotReady);
    }
    let fired = Cell::new(0_u32);
    let nested = || {
        let req = PlaceRequest::of(
            "nested-non-rr",
            WorkerLists::Pair(inner.under(&inner_classes, &Open)),
        );
        assert!(engine.place(&req).is_ok());
        fired.set(fired.get() + 1);
    };
    let reads = Reads(&nested);
    let request = PlaceRequest {
        headers: &reads,
        explain_id_header: Some("x-explain-id"),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let taken = taken_prefills(engine, &lists, &request, 12);
    assert!(fired.get() >= 12, "explain-id header callback ran");
    assert_eq!(
        (engine.faults(), engine.unheard()),
        (0, 0),
        "nested placement panicked under sampling"
    );
    assert!(in_turn(&taken, 3), "outer prefill turns broken: {taken:?}");
}
