use std::{
    cell::Cell,
    collections::BTreeSet,
    sync::{atomic::Ordering, Arc},
    thread,
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker},
        builder::BasicWorkerBuilder,
    },
    model_card::ModelCard,
    test_support::no_health_check,
    worker::{WorkerStatus, WorkerType},
};

use super::{admitting, counted, pool, side, stock, Open};
use crate::{
    document::spec::{Admission, AppliedSpec, FilterSpec, PolicySpec},
    engine::{
        decision::LimitAmount,
        framework::{AloneAsks, InTheWay, Place, ADMISSIONS},
        in_process::{
            document::SingleFirst, lists::PublishedList, task::tests::MODEL, InProcess, WorkerLists,
        },
        view::Phase,
        PairAdmission, PairLists, PartnerClasses, PlaceRequest, Prompt, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::lease::Side,
};

mod amount;
mod drawn;
mod enforced;
mod kinds;
mod named;
mod narrowed;
mod refusal_block;
mod tenants;
mod trued;
mod would_refuse;

const PROMPT: [u32; 4] = [7; 4];

/// `batch` has no load limit. Its rate limits default to `count-only`.
fn limiting(mut document: PolicySpec, number: u64, limits: Value) -> PolicySpec {
    let written = json!({ "rate_limits": limits });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = number;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document
}

fn mixed(limits: Value) -> PolicySpec {
    let mut document = limiting(stock("round_robin"), 1, limits);
    let two = json!({ "filter": ["healthy", "not-tried"], "pick": "round-robin" });
    let two = serde_json::from_value(two).expect("a well-formed profile");
    document.profiles.insert("two".to_owned(), two);
    let mut first = document.bindings[0].clone();
    first.matcher.model = "whole".into();
    first.profile = Some("two".into());
    first.admission = None;
    document.bindings.insert(0, first);
    document
}

fn heard(limits: Value) -> PolicySpec {
    let mut document = mixed(limits);
    document.profiles.extend(stock("least_load").profiles);
    document.bindings[0].profile = Some("least_load".into());
    document
}

fn applied(document: &PolicySpec) -> AppliedSpec {
    let catalog = StageRegistry::builtin().stating_tenants();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    applied.expect("the document validates")
}

fn hosted(document: &PolicySpec) -> &'static InProcess {
    hosted_as(applied(document))
}

fn hosted_as(applied: AppliedSpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(applied)))
}

pub(super) fn among_hosts(limits: Value) -> &'static InProcess {
    let document = limiting(stock("round_robin"), 1, limits);
    let mut admissions = document.admissions.values();
    assert!(admissions.all(Admission::share_is_auto), "a share left out");
    let catalog = StageRegistry::builtin().stating_tenants().stating_hosts();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted_as(applied.expect("the document validates"))
}

fn limits_of(engine: &InProcess) -> Vec<([u64; 5], usize)> {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let mut limits = Vec::new();
    admitted
        .expect("an admission is on")
        .limit_counts(|admission, place, counts| {
            assert_eq!((admission, place), ("batch", limits.len()));
            limits.push((counts.results, counts.counters));
        });
    limits
}

fn asked<'a>(tenant: Option<&'a str>, attempt: u8, lists: WorkerLists<'a>) -> PlaceRequest<'a> {
    PlaceRequest {
        tenant,
        attempt,
        body_tokens: 4,
        prompt: Prompt {
            tokens: Some(&PROMPT),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, lists)
    }
}

#[test]
fn a_request_is_charged_at_its_first_decision_in_each_limit_of_its_admission() {
    let limits = json!([
        { "by": "admission", "requests_per_minute": 3 },
        { "by": "tenant", "tokens_per_minute": 10 },
    ]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |tenant: Option<&'static str>, attempt: u8| {
        let request = asked(tenant, attempt, WorkerLists::Single(members.lent()));
        drop(engine.place(&request).expect("a placement"));
    };
    assert_eq!(
        limits_of(engine),
        [([0; 5], 1), ([0; 5], 0)],
        "nothing charged yet"
    );
    place(Some("a"), 0);
    place(Some("a"), 0);
    assert_eq!(
        limits_of(engine),
        [([2, 0, 0, 0, 0], 1), ([2, 0, 0, 0, 0], 1)],
        "each limit charged each request: eight of the tenant's ten tokens"
    );
    place(Some("a"), 0);
    assert_eq!(
        limits_of(engine),
        [([3, 0, 0, 0, 0], 1), ([2, 0, 1, 0, 0], 1)],
        "each limit judges alone"
    );
    place(Some("b"), 0);
    assert_eq!(
        limits_of(engine),
        [([3, 0, 1, 0, 0], 1), ([3, 0, 1, 0, 0], 2)]
    );
    place(None, 0);
    assert_eq!(
        limits_of(engine),
        [([3, 0, 2, 0, 0], 1), ([3, 0, 1, 1, 0], 2)],
        "no tenant stated: the limit by tenant passes it uncounted"
    );
    place(Some("b"), 1);
    assert_eq!(
        limits_of(engine),
        [([3, 0, 2, 0, 0], 1), ([3, 0, 1, 1, 0], 2)],
        "a retry charges nothing"
    );
}

#[test]
fn a_request_that_states_no_size_of_its_body_is_charged_no_token() {
    let limits = json!([
        { "by": "tenant", "requests_per_minute": 100, "tokens_per_minute": 1 },
    ]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |body_tokens: u32| {
        let request = PlaceRequest {
            body_tokens,
            ..asked(Some("a"), 0, WorkerLists::Single(members.lent()))
        };
        drop(engine.place(&request).expect("a placement"));
    };
    place(0);
    place(0);
    assert_eq!(
        limits_of(engine),
        [([2, 0, 0, 0, 0], 1)],
        "a prompt of four ids and no size stated: two requests, no token"
    );
    place(2);
    assert_eq!(
        limits_of(engine),
        [([2, 0, 1, 0, 0], 1)],
        "two stated tokens of the one the tenant has"
    );
}

#[test]
fn two_limits_of_tokens_charge_the_one_size_a_request_states() {
    let limits = json!([
        { "by": "admission", "tokens_per_minute": 12 },
        { "by": "tenant", "tokens_per_minute": 6 },
    ]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |body_tokens: u32| {
        let request = PlaceRequest {
            body_tokens,
            ..asked(Some("a"), 0, WorkerLists::Single(members.lent()))
        };
        drop(engine.place(&request).expect("a placement"));
    };
    place(5);
    assert_eq!(
        limits_of(engine),
        [([1, 0, 0, 0, 0], 1), ([1, 0, 0, 0, 0], 1)],
        "five of the admission's twelve, and five of the tenant's six"
    );
    place(5);
    assert_eq!(
        limits_of(engine),
        [([2, 0, 0, 0, 0], 1), ([1, 0, 1, 0, 0], 1)],
        "ten of twelve, and the tenant's six hold one body"
    );
    place(5);
    assert_eq!(
        limits_of(engine),
        [([2, 0, 1, 0, 0], 1), ([1, 0, 2, 0, 0], 1)],
        "the admission's twelve hold two bodies of five, and no third"
    );
    place(0);
    assert_eq!(
        limits_of(engine),
        [([3, 0, 1, 0, 0], 1), ([2, 0, 2, 0, 0], 1)],
        "no size stated: a request in each limit, and no token of its prompt"
    );
}

#[test]
fn a_validated_document_says_whether_it_limits_tokens() {
    let of_tokens = json!([{ "by": "admission", "tokens_per_minute": 9000 }]);
    let of_requests = json!([{ "by": "admission", "requests_per_minute": 5 }]);
    let limits = |limits: Value| applied(&limiting(stock("round_robin"), 1, limits));
    assert!(limits(of_tokens).limits_tokens());
    assert!(!limits(of_requests).limits_tokens());
}

#[test]
fn a_single_request_is_charged_under_each_stock_profile() {
    for name in ["round_robin", "random", "power_of_two", "least_load"] {
        let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
        let engine = hosted(&limiting(stock(name), 1, limits));
        let list = pool(3);
        let members = PublishedList::new(Arc::clone(&list));
        for _ in 0..5 {
            let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
            drop(engine.place(&request).expect("a placement"));
        }
        assert_eq!(limits_of(engine), [([5, 0, 0, 0, 0], 1)], "{name}");
    }
}

#[test]
fn a_call_that_decides_again_charges_its_request_once() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    let mut document = stock("round_robin");
    let profile = document.profiles.get_mut("round_robin");
    let filters = &mut profile.expect("the preset's profile").filter;
    filters.retain(|filter| *filter != FilterSpec::Name("healthy".to_owned()));
    let engine = hosted(&limiting(document, 1, limits));
    let list = pool(2);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
    assert!(engine.place(&request).is_err(), "no worker can be sent to");
    assert_eq!(
        limits_of(engine),
        [([1, 0, 0, 0, 0], 1)],
        "three decisions, one charge"
    );
}

#[test]
fn a_pair_is_charged_once_ahead_of_its_two_sides() {
    let limits = json!([
        { "by": "admission", "requests_per_minute": 2 },
        { "by": "tenant", "tokens_per_minute": 600 },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&limiting(presets, 1, limits));
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let place = || {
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
        let request = asked(Some("a"), 0, WorkerLists::Pair(lists));
        drop(engine.place(&request).expect("a placement"));
    };
    place();
    place();
    assert_eq!(
        limits_of(engine),
        [([2, 0, 0, 0, 0], 1), ([2, 0, 0, 0, 0], 1)],
        "one charge a pair: one request, and its body's four tokens"
    );
    place();
    assert_eq!(
        limits_of(engine),
        [([2, 0, 1, 0, 0], 1), ([3, 0, 0, 0, 0], 1)],
        "the admission's two are spent, and the pair is placed all the same"
    );
}

#[derive(Debug)]
struct Room(Cell<bool>);

impl PairAdmission for Room {
    fn has_capacity(&self, _: usize) -> bool {
        self.0.get()
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

/// After a prefill wait without a ticket, the host must set [`PlaceRequest::asked_again`] for
/// the same attempt, even if it may wait again. Omitting it starts a new request.
#[test]
fn a_pair_that_waits_for_a_prefills_room_is_charged_once() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&limiting(presets, 1, limits));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..], &[0][..]]);
    let room = Room(Cell::new(false));
    let ask = |again: bool| {
        let lists = PairLists {
            prefill: published[0].lent(),
            decode: published[1].lent(),
            classes: &classes,
            admission: &room,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let request = PlaceRequest {
            asked_again: again,
            ..asked(Some("a"), 0, WorkerLists::Pair(lists))
        };
        engine.place(&request).map(drop)
    };
    let waits = ask(false);
    assert!(
        matches!(waits, Err(Unplaced::PrefillsFull)),
        "the one prefill has no room: {waits:?}"
    );
    assert_eq!(
        limits_of(engine),
        [([1, 0, 0, 0, 0], 1)],
        "charged at its first ask"
    );
    let waits = ask(true);
    assert!(
        matches!(waits, Err(Unplaced::PrefillsFull)),
        "asked again, and no room yet: {waits:?}"
    );
    room.0.set(true);
    ask(true).expect("the prefill has room");
    assert_eq!(
        limits_of(engine),
        [([1, 0, 0, 0, 0], 1)],
        "the same request, asked again at one attempt: one charge"
    );
    ask(false).expect("the prefill has room");
    assert_eq!(
        limits_of(engine),
        [([2, 0, 0, 0, 0], 1)],
        "an ask that does not say so is a new request's"
    );
}

#[test]
fn a_single_request_asked_again_is_neither_charged_nor_judged_again() {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = admitting(stock("round_robin"), 1, load_limits);
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |again: bool| {
        let request = PlaceRequest {
            priority: -100,
            asked_again: again,
            ..asked(Some("a"), 0, WorkerLists::Single(members.lent()))
        };
        drop(engine.place(&request).expect("a placement"));
    };
    place(false);
    place(true);
    assert_eq!(limits_of(engine), [([1, 0, 0, 0, 0], 1)], "one charge");
    assert_eq!(counted(engine, Some(-100)), (1, 0), "and one judgement");
}

#[test]
fn a_rate_limit_counts_a_request_of_every_band_and_the_load_limits_judge_their_own() {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = admitting(stock("round_robin"), 1, load_limits);
    let limits = json!([{ "by": "admission", "requests_per_minute": 2 }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32| {
        let request = PlaceRequest {
            priority,
            ..asked(Some("a"), 0, WorkerLists::Single(members.lent()))
        };
        drop(engine.place(&request).expect("a placement"));
    };
    place(0);
    assert_eq!(limits_of(engine), [([1, 0, 0, 0, 0], 1)]);
    assert_eq!(
        counted(engine, Some(0)),
        (0, 0),
        "no row for a band not held"
    );
    place(-100);
    place(-100);
    assert_eq!(
        limits_of(engine),
        [([2, 0, 1, 0, 0], 1)],
        "the third finds no room in the budget"
    );
    assert_eq!(
        counted(engine, Some(-100)),
        (2, 0),
        "and the load limit judges it as it judges any request of its band"
    );
}

#[test]
fn a_limit_goes_on_under_a_later_document_where_its_place_keeps_its_key() {
    let by_admission = |amount: u32| json!([{ "by": "admission", "requests_per_minute": amount }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, by_admission(3)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
        drop(engine.place(&request).expect("a placement"));
    };
    (0..4).for_each(|_| place());
    assert_eq!(limits_of(engine), [([3, 0, 1, 0, 0], 1)]);

    let wider = applied(&limiting(stock("random"), 2, by_admission(5)));
    engine
        .apply(wider)
        .expect("a number above the standing one");
    assert_eq!(
        limits_of(engine),
        [([3, 0, 1, 0, 0], 1)],
        "the counts go on"
    );
    (0..3).for_each(|_| place());
    assert_eq!(
        limits_of(engine),
        [([5, 0, 2, 0, 0], 1)],
        "three of the five were spent"
    );

    let by_tenant = json!([{ "by": "tenant", "requests_per_minute": 5 }]);
    let keyed = applied(&limiting(stock("round_robin"), 3, by_tenant));
    engine
        .apply(keyed)
        .expect("a number above the standing one");
    assert_eq!(limits_of(engine), [([0; 5], 0)], "another key starts anew");
    place();
    assert_eq!(limits_of(engine), [([1, 0, 0, 0, 0], 1)]);

    let mut none = stock("round_robin");
    none.generation = 4;
    engine
        .apply(applied(&none))
        .expect("a number above the standing one");
    place();
    let document = engine.in_force();
    assert!(document.spec.engine().admitted().is_none());
}

/// Settle idle time at the old rate. Two milliseconds refill all three requests at ten per
/// microsecond, but would leave too little for the next request at one per minute.
#[test]
fn a_pushed_amount_pays_no_time_its_counter_idled_ahead_of_the_push() {
    for by in ["admission", "tenant"] {
        let limits = |amount: u32| json!([{ "by": by, "requests_per_minute": amount }]);
        let engine = hosted(&limiting(stock("round_robin"), 1, limits(600_000_000)));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let place = || {
            let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
            drop(engine.place(&request).expect("a placement"));
        };
        (0..3).for_each(|_| place());
        assert_eq!(limits_of(engine), [([3, 0, 0, 0, 0], 1)], "{by}");
        thread::sleep(Duration::from_millis(2));
        let narrower = applied(&limiting(stock("round_robin"), 2, limits(1)));
        engine
            .apply(narrower)
            .expect("a number above the standing one");
        let held = usize::from(by == "admission");
        assert_eq!(
            limits_of(engine),
            [([3, 0, 0, 0, 0], held)],
            "{by}: the counts go on, and a counter by tenant that filled again is dropped"
        );
        place();
        assert_eq!(
            limits_of(engine),
            [([4, 0, 0, 0, 0], 1)],
            "{by}: the standing amount paid the two milliseconds"
        );
        place();
        assert_eq!(
            limits_of(engine),
            [([4, 0, 1, 0, 0], 1)],
            "{by}: one request a minute behind the push"
        );
    }
}

#[test]
fn a_document_says_whether_an_admission_that_is_on_states_a_limit() {
    let charges = |document: &PolicySpec| hosted(document).in_force().charges;
    let limits = json!([{ "by": "admission", "requests_per_minute": 3 }]);
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let limited = limiting(stock("round_robin"), 1, limits.clone());
    assert!(charges(&limited), "limits alone");
    let load_limited = admitting(stock("round_robin"), 1, load_limits);
    assert!(!charges(&load_limited), "load limits alone");
    let mut both = load_limited.clone();
    for admission in both.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    assert!(charges(&both), "load limits and rate limits");
    let mut off = limited;
    for binding in &mut off.bindings {
        binding.admission = None;
    }
    assert!(!charges(&off), "an admission that no binding names");
    assert!(!hosted(&off).in_force().admits, "nothing is on");
}

#[test]
fn a_place_under_a_limit_alone_is_not_one_pick_and_asks_no_band() {
    let by = |key: &str| json!([{ "by": key, "requests_per_minute": 3 }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, by("admission")));
    let document = engine.in_force();
    let asked = document.spec.engine();
    let Place::NotAlone { in_the_way, .. } = asked.place_for(MODEL, Phase::Single) else {
        panic!("a place that is alone, or none");
    };
    assert_eq!(in_the_way, InTheWay::Admission);
    let word = |model| asked.alone_for(model, Phase::Single).map(|word| word.1);
    assert_eq!(word(MODEL), Some(AloneAsks::Charged), "the list's one word");
    assert!(asked.picks_charged() && asked.singles_alone());
    assert!(document.first_ask.picks_charged);
    assert_eq!(document.single_first, SingleFirst::Place);
    assert_eq!(asked.seat_flags() & ADMISSIONS, 0, "no load limit");
    assert_eq!(asked.asks_of_callers(), (false, false));
    let engine = hosted(&limiting(stock("round_robin"), 1, by("tenant")));
    let document = engine.in_force();
    assert_eq!(document.spec.engine().asks_of_callers(), (true, false));
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let mut both = admitting(stock("round_robin"), 1, load_limits);
    for admission in both.admissions.values_mut() {
        admission.rate_limits =
            serde_json::from_value(by("admission")).expect("well-formed limits");
    }
    let engine = hosted(&both);
    let document = engine.in_force();
    let asked = document.spec.engine();
    assert!(asked.alone_for(MODEL, Phase::Single).is_none());
    assert!(!asked.picks_charged() && !asked.singles_alone());
    assert!(!document.first_ask.picks_charged);
    assert_eq!(document.single_first, SingleFirst::Decision);
    let engine = hosted(&mixed(by("admission")));
    let document = engine.in_force();
    let asked = document.spec.engine();
    let word = |model| asked.alone_for(model, Phase::Single).map(|word| word.1);
    let words = (word(MODEL), word("whole"));
    assert_eq!(words, (Some(AloneAsks::Charged), None));
    assert!(document.first_ask.picks_charged && !asked.singles_alone());
    assert_eq!(document.single_first, SingleFirst::Decision);
    let words = |document: &PolicySpec| {
        let document = hosted(document).in_force();
        (
            document.first_ask.picks_charged,
            document.first_ask.notes_charged,
        )
    };
    assert_eq!(words(&heard(by("admission"))), (false, true));
    let bucket = limiting(stock("bucket"), 1, by("admission"));
    assert_eq!(words(&bucket), (false, true));
    let mut sampled = heard(by("admission"));
    sampled.explain.sample = 1;
    assert_eq!(words(&sampled), (false, false));
}

#[test]
fn a_plain_request_under_a_limit_alone_is_picked_and_charged() {
    let limits = json!([
        { "by": "admission", "requests_per_minute": 600 },
        { "by": "tenant", "requests_per_minute": 600 },
    ]);
    let alone = limiting(stock("round_robin"), 1, limits.clone());
    picked_and_charged(&alone, SingleFirst::Place);
    picked_and_charged(&mixed(limits.clone()), SingleFirst::Decision);
    picked_and_charged(&heard(limits), SingleFirst::Decision);
}

fn picked_and_charged(document: &PolicySpec, first: SingleFirst) {
    let engine = hosted(document);
    assert_eq!(engine.in_force().single_first, first);
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    let turn = |request: &PlaceRequest<'_>| {
        let placed = engine.place(request).expect("a placement");
        let at = list
            .iter()
            .position(|worker| Arc::ptr_eq(worker, &placed.worker));
        at.expect("a worker of the list")
    };
    let took: Vec<_> = (0..6).map(|_| turn(&asked(Some("a"), 0, lists))).collect();
    for turns in took.chunks(3) {
        let turns = BTreeSet::from_iter(turns.iter().copied());
        assert_eq!(turns, BTreeSet::from([0, 1, 2]), "{took:?}");
    }
    let six = [([6, 0, 0, 0, 0], 1), ([6, 0, 0, 0, 0], 1)];
    assert_eq!(limits_of(engine), six, "one charge a pick in each limit");
    let judged = || {
        let own = engine.loaded().members_of(members.lent());
        own.load_limits[0].get().is_some()
    };
    assert!(!judged(), "no whole decision ran over the list");
    let again = PlaceRequest {
        asked_again: true,
        ..asked(Some("a"), 0, lists)
    };
    turn(&again);
    assert_eq!(limits_of(engine), six, "an ask made again charges nothing");
    assert!(!judged(), "and it is picked all the same");
    turn(&asked(Some("a"), 1, lists));
    assert_eq!(limits_of(engine), six, "a retry charges nothing");
    assert!(judged(), "a retry is a request made");
    let hashed = PlaceRequest {
        tenant_hash: 9,
        ..asked(None, 0, lists)
    };
    turn(&hashed);
    let seven = [([7, 0, 0, 0, 0], 1), ([7, 0, 0, 0, 0], 2)];
    assert_eq!(limits_of(engine), seven);
}

#[test]
fn a_request_whose_pick_keeps_nobody_is_charged_once() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    charged_once(&limiting(stock("round_robin"), 1, limits.clone()), None);
    charged_once(&mixed(limits.clone()), Some("whole"));
    charged_once(&heard(limits), Some("whole"));
}

#[test]
fn a_charged_pick_is_noted_where_its_own_stage_takes_a_lease() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    let engine = hosted(&limiting(stock("bucket"), 1, limits));
    assert_eq!(engine.in_force().single_first, SingleFirst::Decision);
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    for _ in 0..3 {
        let placed = engine.place(&asked(Some("a"), 0, lists));
        let placed = placed.expect("a placement");
        assert!(placed.owes_events(), "the pick's lease is the placement's");
    }
    assert_eq!(limits_of(engine), [([3, 0, 0, 0, 0], 1)], "one charge");
    let own = engine.loaded().members_of(members.lent());
    assert!(own.load_limits[0].get().is_none(), "no whole decision ran");
}

#[test]
fn a_charged_pick_beside_a_load_limit_over_sends_holds_no_lease_and_its_send_is_in_the_load_limit()
{
    let engine = hosted(&capped_beside_a_load_limit());
    let in_force = engine.loaded().document;
    assert!(in_force.first_ask.owes_sends_unadmitted && !in_force.owes_sends_alone);
    assert!(
        in_force.first_ask.sends_serve_load_limits,
        "no stage reads the count"
    );
    assert_eq!(
        (
            in_force.first_ask.picks_charged,
            in_force.first_ask.notes_charged
        ),
        (false, true),
        "the count of sends takes a word on a lease"
    );
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = || WorkerLists::Single(members.lent());
    let ids = || engine.leases.0.load(Ordering::Relaxed);
    let before = ids();
    let plain = |owes: bool| {
        let request = PlaceRequest::of("plain", lists());
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(placement.owes_events(), owes, "whether a send is owed");
        placement
    };
    for _ in 0..2 {
        drop(plain(false));
    }
    assert_eq!(ids(), before, "neither takes an id");
    let own = engine.loaded().members_of(members.lent());
    assert!(own.load_limits[0].get().is_none(), "no whole decision ran");
    let twice = [("capped".to_owned(), 0, [2, 0, 0, 0, 0], 1)];
    assert_eq!(capped_of(engine), twice, "one charge a pick");
    let judged = engine.place(&super::request(-100, 0, lists()));
    let mut judged = judged.expect("a placement");
    let leased = ids();
    assert!(leased > before, "the load limit's own binding is leased");
    assert_eq!(super::load_limits_of(engine), [(0.0, 200.0, 2)]);
    let mut later = [plain(true), plain(true)];
    assert_eq!(ids(), leased, "neither takes an id");
    let four = [("capped".to_owned(), 0, [4, 0, 0, 0, 0], 1)];
    assert_eq!(capped_of(engine), four, "one charge a pick");
    let mut sent = 0.0;
    for placement in &mut later {
        placement.sent(Side::Single);
        sent += 1.0;
        let load_limit = [(sent, 200.0, 2)];
        assert_eq!(
            super::load_limits_of(engine),
            load_limit,
            "its worker's load limit"
        );
    }
    judged.sent(Side::Single);
    let three = [(3.0, 200.0, 2)];
    assert_eq!(
        super::load_limits_of(engine),
        three,
        "a dispatch beside them"
    );
}

fn capped_beside_a_load_limit() -> PolicySpec {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let load_limited = admitting(stock("round_robin"), 1, load_limits);
    let mut document = super::beside_a_plain_model(load_limited);
    let capped = json!({
        "rate_limits": [{ "by": "admission", "requests_per_minute": 600 }],
    });
    let capped: Admission = serde_json::from_value(capped).expect("a well-formed admission");
    document.admissions.insert("capped".to_owned(), capped);
    document.bindings[0].admission = Some("capped".to_owned());
    document
}

fn capped_of(engine: &InProcess) -> Vec<(String, usize, [u64; 5], usize)> {
    let standing = engine.in_force();
    let admitted = standing.spec.engine().admitted();
    let mut charged = Vec::new();
    admitted
        .expect("an admission is on")
        .limit_counts(|admission, place, counts| {
            charged.push((admission.to_owned(), place, counts.results, counts.counters));
        });
    charged
}

#[test]
fn a_charged_request_is_made_where_the_call_asks_first_for_a_place_that_owes_its_send() {
    let mut document = capped_beside_a_load_limit();
    let mut free = document.bindings[0].clone();
    free.admission = None;
    "free".clone_into(&mut free.matcher.model);
    document.bindings.insert(0, free);
    let engine = hosted(&document);
    let in_force = engine.loaded().document;
    assert_eq!(in_force.single_first, SingleFirst::Owing);
    let charged = (
        in_force.first_ask.picks_charged,
        in_force.first_ask.notes_charged,
    );
    assert_eq!(charged, (false, true), "as with no third binding");
    let list = pool(2);
    let ids = || engine.leases.0.load(Ordering::Relaxed);
    let before = ids();
    let free = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of("free", WorkerLists::Single(free.lent()));
    let picked = engine.place(&request).expect("a placement");
    assert!(!picked.owes_events(), "no pool names a worker of its list");
    assert_eq!(ids(), before, "the pick takes no id");
    let none = [("capped".to_owned(), 0, [0; 5], 1)];
    assert_eq!(capped_of(engine), none, "no charge");
    let capped = PublishedList::new(Arc::clone(&list));
    for requests in 1..=2 {
        let request = PlaceRequest::of("plain", WorkerLists::Single(capped.lent()));
        let placed = engine.place(&request).expect("a placement");
        assert!(placed.owes_events(), "its lease's words are owed");
        let once = [("capped".to_owned(), 0, [requests, 0, 0, 0, 0], 1)];
        assert_eq!(capped_of(engine), once, "one charge a request");
    }
    assert!(ids() > before, "each decision is leased");
    let own = engine.loaded().members_of(capped.lent());
    assert!(own.load_limits[0].get().is_some(), "a whole decision ran");
}

fn charged_once(document: &PolicySpec, other: Option<&str>) {
    let engine = hosted(document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    if let Some(model) = other {
        let request = PlaceRequest::of(model, WorkerLists::Single(members.lent()));
        drop(engine.place(&request).expect("a placement"));
        assert_eq!(limits_of(engine), [([0; 5], 1)], "no charge");
    }
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
    assert!(engine.place(&request).is_err(), "no worker can be sent to");
    assert_eq!(limits_of(engine), [([1, 0, 0, 0, 0], 1)], "one charge");
}

#[test]
fn a_pick_charges_the_binding_that_names_the_limit_alone() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"turns":{"filter":["healthy","not-overloaded","not-tried"],
          "pick":"round-robin"}},
        "admissions":{"batch":{
          "rate_limits":[{"by":"admission","requests_per_minute":600}]}},
        "bindings":[
          {"match":{"model":"free"},"profile":"turns"},
          {"match":{"model":"*"},"profile":"turns","admission":"batch"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = hosted(&document);
    assert_eq!(engine.in_force().single_first, SingleFirst::Place);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    for model in ["free", MODEL, "free", MODEL, "free"] {
        let request = PlaceRequest::of(model, lists);
        drop(engine.place(&request).expect("a placement"));
    }
    assert_eq!(limits_of(engine), [([2, 0, 0, 0, 0], 1)]);
}

#[test]
fn a_limit_beside_a_matched_place_is_charged_by_its_decision() {
    const LONG: [u32; 8] = [7; 8];
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"turns":{"filter":["healthy","not-overloaded","not-tried"],
          "pick":"round-robin"}},
        "admissions":{"batch":{
          "rate_limits":[{"by":"admission","requests_per_minute":600}]}},
        "bindings":[
          {"match":{"model":"*"},"profile":"turns"},
          {"match":{"model":"*"},"profile":"turns","admission":"batch"}]}"#;
    let mut document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let sized = serde_json::from_str(r#"{"min":8}"#).ok();
    assert!(sized.is_some(), "the size parses");
    document.bindings[0].matcher.prompt_tokens = sized;
    let engine = hosted(&document);
    let in_force = engine.in_force();
    let words = in_force.spec.engine();
    assert!(words.picks_charged(), "the second binding's place");
    assert!(!words.singles_alone() && !words.singles_alone_by_request());
    assert!(
        !in_force.first_ask.picked_by_request,
        "no pick by a request's facts"
    );
    assert_eq!(in_force.single_first, SingleFirst::Decision);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    let short = asked(Some("a"), 0, lists);
    for _ in 0..3 {
        drop(engine.place(&short).expect("a placement"));
    }
    assert_eq!(limits_of(engine), [([3, 0, 0, 0, 0], 1)], "one charge each");
    let long = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&LONG),
            ..Prompt::NONE
        },
        ..asked(Some("a"), 0, lists)
    };
    for _ in 0..2 {
        drop(engine.place(&long).expect("a placement"));
    }
    assert_eq!(limits_of(engine), [([3, 0, 0, 0, 0], 1)], "none more");
}

#[test]
fn the_engines_upkeep_drops_the_counters_that_have_filled_again() {
    let limits = json!([{ "by": "tenant", "requests_per_minute": 60 }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for tenant in ["a", "b", "c"] {
        let request = asked(Some(tenant), 0, WorkerLists::Single(members.lent()));
        drop(engine.place(&request).expect("a placement"));
    }
    assert_eq!(limits_of(engine), [([3, 0, 0, 0, 0], 3)]);
    engine.admitted_swept(Instant::now());
    assert_eq!(
        limits_of(engine),
        [([3, 0, 0, 0, 0], 3)],
        "a request fills again in a second"
    );
    engine.admitted_swept(Instant::now() + Duration::from_secs(61));
    assert_eq!(limits_of(engine), [([3, 0, 0, 0, 0], 0)]);
}

#[test]
fn a_page_shows_what_each_limit_counted() {
    let limits = json!([
        { "by": "admission", "requests_per_minute": 1 },
        { "by": "tenant", "requests_per_minute": 600 },
    ]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for tenant in [Some("a"), Some("b"), None] {
        let request = asked(tenant, 0, WorkerLists::Single(members.lent()));
        drop(engine.place(&request).expect("a placement"));
    }
    let mut page = String::new();
    engine.render_series(&mut page);
    let requests = "smg_policy_admission_rate_limit_requests_total";
    let counters = "smg_policy_admission_rate_limit_counters";
    for row in [
        format!(r#"{requests}{{admission="batch",rate_limit="0",result="passed"}} 1"#),
        format!(
            r#"{requests}{{admission="batch",rate_limit="0",result="refused",amount="requests"}} 0"#
        ),
        format!(
            r#"{requests}{{admission="batch",rate_limit="0",result="would-refuse",amount="requests"}} 2"#
        ),
        format!(r#"{requests}{{admission="batch",rate_limit="1",result="passed"}} 2"#),
        format!(r#"{requests}{{admission="batch",rate_limit="1",result="no-tenant"}} 1"#),
        format!(r#"{requests}{{admission="batch",rate_limit="1",result="past-bound"}} 0"#),
        format!(r#"{counters}{{admission="batch",rate_limit="0"}} 1"#),
        format!(r#"{counters}{{admission="batch",rate_limit="1"}} 2"#),
    ] {
        let times = page.lines().filter(|line| **line == row).count();
        assert_eq!(times, 1, "{row}: {page}");
    }
    assert_eq!(page.matches("# TYPE ").count(), 7, "{page}");
    assert_eq!(
        page.lines().count(),
        2 * 2 + 2 * 5 + 2 + 6 + 3 + 7,
        "{page}"
    );
}

fn carrying(place: usize, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
    let mut made = <BasicWorkerBuilder>::new(format!("http://worker-{place}:8000"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check());
    for &(name, value) in labels {
        made = made.label(name, value);
    }
    let worker = made.build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn labelled_under(limits: &str) -> (&'static InProcess, Arc<[Arc<dyn Worker>]>) {
    labelled_picked(r#""pick":"round-robin""#, limits)
}

fn labelled_picked(pick: &str, limits: &str) -> (&'static InProcess, Arc<[Arc<dyn Worker>]>) {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{"gold":{"filter":["healthy","not-overloaded","not-tried"],
          PICK}},
        "admissions":{"batch":{"rate_limits":[LIMITS]}},
        "bindings":[
          {"match":{"model":"*"},"labels":["tier=gold"],"profile":"gold",
           "admission":"batch"}]}"#;
    let text = text.replace("PICK", pick).replace("LIMITS", limits);
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted_as(applied.expect("the document validates"));
    (
        engine,
        Arc::new([carrying(0, &[]), carrying(1, &[("tier", "gold")])]),
    )
}

#[test]
fn a_binding_that_lists_labels_is_charged_under_an_admission_of_limits_alone() {
    let (engine, list) = labelled_under(r#"{"by":"admission","requests_per_minute":2}"#);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..3 {
        let request = asked(None, 0, WorkerLists::Single(members.lent()));
        let placement = engine.place(&request).expect("a placement");
        let carries = Arc::ptr_eq(&placement.worker, &list[1]);
        assert!(carries, "the worker that carries the label");
    }
    assert_eq!(
        limits_of(engine),
        [([2, 0, 1, 0, 0], 1)],
        "each request is charged once"
    );
    let document = engine.in_force();
    assert!(!document.spec.engine().picks_charged() && !document.first_ask.picks_charged);
    assert!(document.picks_labelled && document.first_ask.charges_labelled);
    let own = engine.loaded().members_of(members.lent());
    assert!(own.load_limits[0].get().is_none(), "no whole decision ran");
    assert!(own.labelled(&document.spec, MODEL).is_none());
    let word = own.labelled_charged(&document.spec, MODEL);
    assert!(word.is_some(), "charged ahead of its pick");
}

#[test]
fn a_labelled_request_is_refused_ahead_of_its_pick_and_charged_once() {
    let limit = r#"{"by":"admission","requests_per_minute":1,"mode":"enforce"}"#;
    let (engine, list) = labelled_under(limit);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    drop(engine.place(&asked(None, 0, lists)).expect("a placement"));
    let refused = engine.place(&asked(None, 0, lists)).err();
    assert!(
        matches!(refused, Some(Unplaced::Shed { .. })),
        "{refused:?}"
    );
    assert_eq!(limits_of(engine), [([1, 1, 0, 0, 0], 1)]);
    let own = engine.loaded().members_of(members.lent());
    assert!(own.load_limits[0].get().is_none(), "no whole decision ran");

    let (engine, list) = labelled_under(r#"{"by":"admission","requests_per_minute":9}"#);
    let members = PublishedList::new(Arc::clone(&list));
    list[1].set_status(WorkerStatus::NotReady);
    let request = asked(None, 0, WorkerLists::Single(members.lent()));
    assert!(engine.place(&request).is_err(), "no worker can be sent to");
    assert_eq!(limits_of(engine), [([1, 0, 0, 0, 0], 1)], "one charge");
}

#[test]
fn a_labelled_place_is_charged_ahead_of_its_pick_under_each_own_picker() {
    for pick in ["round-robin", "random", "passthrough"] {
        let picked = format!(r#""pick":"{pick}""#);
        let limit = r#"{"by":"admission","requests_per_minute":2}"#;
        let (engine, list) = labelled_picked(&picked, limit);
        let members = PublishedList::new(Arc::clone(&list));
        for _ in 0..3 {
            let request = asked(None, 0, WorkerLists::Single(members.lent()));
            let placement = engine.place(&request).expect("a placement");
            let carries = Arc::ptr_eq(&placement.worker, &list[1]);
            assert!(carries, "{pick}: the worker that carries the label");
        }
        assert_eq!(limits_of(engine), [([2, 0, 1, 0, 0], 1)], "{pick}");
        let document = engine.in_force();
        assert!(document.picks_labelled && document.first_ask.charges_labelled);
        let own = engine.loaded().members_of(members.lent());
        let whole = own.load_limits[0].get().is_some();
        assert!(!whole, "{pick}: no whole decision ran");
        assert!(own.labelled(&document.spec, MODEL).is_none(), "{pick}");
        let word = own.labelled_charged(&document.spec, MODEL);
        assert!(word.is_some(), "{pick}: charged ahead of its pick");

        let limit = r#"{"by":"admission","requests_per_minute":9}"#;
        let (engine, list) = labelled_picked(&picked, limit);
        let members = PublishedList::new(Arc::clone(&list));
        list[1].set_status(WorkerStatus::NotReady);
        let request = asked(None, 0, WorkerLists::Single(members.lent()));
        assert!(engine.place(&request).is_err(), "{pick}: nobody to send to");
        assert_eq!(limits_of(engine), [([1, 0, 0, 0, 0], 1)], "{pick}");
    }
}

#[test]
fn a_labelled_place_under_another_picker_is_decided_whole_under_a_limit() {
    let limit = r#"{"by":"admission","requests_per_minute":2}"#;
    let ranked = r#""score":["least-requests"],"pick":"best""#;
    let (engine, list) = labelled_picked(ranked, limit);
    let members = PublishedList::new(Arc::clone(&list));
    let request = asked(None, 0, WorkerLists::Single(members.lent()));
    let placement = engine.place(&request).expect("a placement");
    let carries = Arc::ptr_eq(&placement.worker, &list[1]);
    assert!(carries, "the worker that carries the label");
    assert_eq!(limits_of(engine), [([1, 0, 0, 0, 0], 1)], "one charge");
    let document = engine.in_force();
    assert!(!document.spec.engine().charges_labelled());
    assert!(!document.first_ask.charges_labelled);
    let own = engine.loaded().members_of(members.lent());
    assert!(own.load_limits[0].get().is_some(), "a whole decision ran");
    assert!(own.labelled_charged(&document.spec, MODEL).is_none());
}

#[test]
fn paid_admission_skips_duplicate_charge_only_for_same_admission_across_fast_and_held_paths() {
    use crate::{
        engine::{decision::ShedReason, view::fingerprint},
        tracking::lease::{Outcome, ReleaseReason, TransportClass},
    };

    let engine_of = |spec: &PolicySpec| {
        let catalog = StageRegistry::builtin()
            .stating_tenants()
            .holding_requests();
        let applied = AppliedSpec::validate_in(spec, &catalog, &[]).expect("a valid policy spec");
        hosted_as(applied)
    };
    let list_of = |model: &str, url: &str| {
        let worker: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(no_health_check())
                .models(vec![ModelCard::new(model)])
                .build(),
        );
        PublishedList::new(Arc::new([worker]))
    };

    // Fast `charged_ahead` path: rate-limit-only wildcard admission.
    let fast_spec = limiting(
        stock("round_robin"),
        1,
        json!([{ "by": "tenant", "requests_per_minute": 1, "mode": "enforce" }]),
    );
    let fast = engine_of(&fast_spec);
    let list_a = list_of(MODEL, "http://127.0.0.1:40101");
    let list_b = list_of("other", "http://127.0.0.1:40102");
    let paid = Cell::new(None);
    let mut req_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    req_a.tenant = Some("t-fast");
    req_a.paid_admission = Some(&paid);
    let _p1 = fast.place(&req_a).expect("first ask passes");
    assert_eq!(paid.take().as_deref(), Some("batch"));
    paid.set(Some(Arc::from("batch")));

    let mut req_b = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    req_b.tenant = Some("t-fast");
    req_b.paid_admission = Some(&paid);
    let _p2 = fast
        .place(&req_b)
        .expect("same paid admission skips duplicate RPM");
    assert_eq!(limits_of(fast), [([1, 0, 0, 0, 0], 1)]);

    let fresh = Cell::new(None);
    let mut req_second = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    req_second.tenant = Some("t-fast");
    req_second.paid_admission = Some(&fresh);
    assert!(matches!(
        fast.place(&req_second),
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        })
    ));
    assert!(fresh.into_inner().is_none(), "refusal writes no paid name");

    // Distinct admissions: paying `gate_a` still charges `gate_b`.
    let split_spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate_a": { "rate_limits": [{ "by": "tenant", "requests_per_minute": 1, "mode": "enforce" }] },
            "gate_b": { "rate_limits": [{ "by": "tenant", "requests_per_minute": 1, "mode": "enforce" }] },
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "p", "admission": "gate_a" },
            { "match": { "model": "other" }, "profile": "p", "admission": "gate_b" },
        ],
    }))
    .expect("two-admission spec");
    let split = engine_of(&split_spec);
    let paid_split = Cell::new(None);
    let mut req_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    req_a.tenant = Some("t-split");
    req_a.paid_admission = Some(&paid_split);
    let _pa = split.place(&req_a).expect("gate_a passes");
    assert_eq!(paid_split.take().as_deref(), Some("gate_a"));
    paid_split.set(Some(Arc::from("gate_a")));

    let mut req_b = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    req_b.tenant = Some("t-split");
    req_b.paid_admission = Some(&paid_split);
    let _pb = split.place(&req_b).expect("gate_b charged once");
    assert_eq!(paid_split.into_inner().as_deref(), Some("gate_b"));

    let mut req_b2 = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    req_b2.tenant = Some("t-split");
    assert!(matches!(
        split.place(&req_b2),
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        })
    ));

    // Held load-limit + scheduler path: same paid admission skips RPM while still holding on B.
    let held_spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "batch": {
                "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
                "rate_limits": [{ "by": "tenant", "requests_per_minute": 1, "mode": "enforce" }],
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [{ "priority": 0, "size": 2, "timeout_ms": 60_000 }],
                },
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }],
    }))
    .expect("held spec");
    let held = engine_of(&held_spec);
    let paid_held = Cell::new(None);
    let mut req_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    req_a.tenant = Some("t-held");
    req_a.paid_admission = Some(&paid_held);
    let placed_a = held.place(&req_a).expect("model A placed");
    drop(placed_a);
    assert_eq!(paid_held.take().as_deref(), Some("batch"));
    paid_held.set(Some(Arc::from("batch")));

    let mut ahead_req = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    ahead_req.tenant = Some("t-ahead");
    let ahead_b = held.place(&ahead_req).expect("ahead fills B");

    let mut req_b_held = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    req_b_held.tenant = Some("t-held");
    req_b_held.paid_admission = Some(&paid_held);
    let ticket = match held.place(&req_b_held) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected B to hold on its own load limit, got {other:?}"),
    };
    held.give_up(ticket, ReleaseReason::Abandoned);
    drop(ahead_b);

    let mut req_b_ok = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    req_b_ok.tenant = Some("t-held");
    req_b_ok.paid_admission = Some(&paid_held);
    let _placed_b = held.place(&req_b_ok).expect("B passes once room frees");

    let mut req_b_second = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    req_b_second.tenant = Some("t-held");
    assert!(matches!(
        held.place(&req_b_second),
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        })
    ));

    // Token + request rate-limit (`charge_at`) path: B skips duplicate RPM and settles output.
    let token_spec = limiting(
        stock("round_robin"),
        1,
        json!([{ "by": "tenant", "requests_per_minute": 1, "tokens_per_minute": 1000, "mode": "enforce" }]),
    );
    let token_engine = engine_of(&token_spec);
    let paid_tok = Cell::new(None);
    let mut tok_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    tok_a.tenant = Some("t-tok");
    tok_a.body_tokens = 10;
    tok_a.paid_admission = Some(&paid_tok);
    let ta = token_engine.place(&tok_a).expect("token A passes");
    drop(ta);
    assert_eq!(paid_tok.take().as_deref(), Some("batch"));
    paid_tok.set(Some(Arc::from("batch")));

    let mut tok_b = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    tok_b.tenant = Some("t-tok");
    tok_b.body_tokens = 10;
    tok_b.paid_admission = Some(&paid_tok);
    let mut tb = token_engine
        .place(&tok_b)
        .expect("token B skips duplicate RPM for same admission");
    tb.sent(Side::Single);
    tb.ended(
        Side::Single,
        Outcome {
            tokens_in: 10,
            tokens_out: 90,
            ..Outcome::reported(200, TransportClass::Ok)
        },
    );
    drop(tb);
    let doc = token_engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admission active");
    let spent = admitted.limits_of(0)[0]
        .spent(fingerprint(b"t-tok"))
        .expect("tenant token spend recorded");
    assert!(
        (90.0..=100.0).contains(&spent),
        "token B completion must settle output tokens, got {spent}"
    );
}

#[test]
fn paid_admission_settles_tokens_across_charge_at_charge_looking_and_turned_tickets() {
    use crate::{
        engine::{decision::LimitAmount, view::fingerprint, Refusal},
        tracking::lease::{Outcome, TransportClass},
    };

    let engine_of = |spec: &PolicySpec| {
        let catalog = StageRegistry::builtin()
            .stating_tenants()
            .holding_requests();
        let applied = AppliedSpec::validate_in(spec, &catalog, &[]).expect("a valid policy spec");
        hosted_as(applied)
    };
    let list_of = |model: &str, url: &str| {
        let worker: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(no_health_check())
                .models(vec![ModelCard::new(model)])
                .build(),
        );
        PublishedList::new(Arc::new([worker]))
    };
    let good = |tokens_in: u32, tokens_out: u32| Outcome {
        tokens_in,
        tokens_out,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    let refusal_amount = |engine: &'static InProcess, req: &PlaceRequest<'_>| {
        let kept = Cell::new(None);
        let req = PlaceRequest {
            refusal_amount_kept: Some(&kept),
            made: Default::default(),
            ..*req
        };
        let err = engine.place(&req).map(drop).expect_err("expected refusal");
        assert!(
            matches!(err.refusal(), Some(Refusal::Limit { .. })),
            "{err:?}"
        );
        req.refusal_amount()
    };

    let list_a = list_of(MODEL, "http://127.0.0.1:40201");
    let list_b = list_of("other", "http://127.0.0.1:40202");

    // 1. `charge_at` path: output settlement exhausts tokens_per_minute for a follow-up request.
    let tok_spec = limiting(
        stock("round_robin"),
        1,
        json!([{ "by": "tenant", "requests_per_minute": 10, "tokens_per_minute": 100, "mode": "enforce" }]),
    );
    let tok_engine = engine_of(&tok_spec);
    let paid = Cell::new(None);
    let mut req_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    req_a.tenant = Some("t-at");
    req_a.body_tokens = 10;
    req_a.paid_admission = Some(&paid);
    drop(tok_engine.place(&req_a).expect("A passes"));
    let mut req_b = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    req_b.tenant = Some("t-at");
    req_b.body_tokens = 10;
    req_b.paid_admission = Some(&paid);
    let mut pb = tok_engine
        .place(&req_b)
        .expect("B passes via paid admission");
    pb.sent(Side::Single);
    pb.ended(Side::Single, good(10, 95));
    drop(pb);
    let mut follow = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    follow.tenant = Some("t-at");
    follow.body_tokens = 10;
    assert_eq!(
        refusal_amount(tok_engine, &follow),
        Some(LimitAmount::Tokens)
    );

    // 2. `charge_looking` (estimated prefix-affinity + token-by-kind) path.
    let est_spec = limiting(
        stock("cache_aware"),
        1,
        json!([{
            "by": "admission",
            "requests_per_minute": 10,
            "uncached_tokens_per_minute": 100,
            "cached_tokens_per_minute": 1000,
            "output_tokens_per_minute": 30,
            "mode": "enforce"
        }]),
    );
    let est_engine = engine_of(&est_spec);
    let paid_est = Cell::new(None);
    let mut est_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    est_a.body_tokens = 10;
    est_a.paid_admission = Some(&paid_est);
    drop(est_engine.place(&est_a).expect("estimated A passes"));
    assert_eq!(paid_est.take().as_deref(), Some("batch"));
    paid_est.set(Some(Arc::from("batch")));

    let mut est_b = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    est_b.body_tokens = 10;
    est_b.paid_admission = Some(&paid_est);
    let mut peb = est_engine
        .place(&est_b)
        .expect("estimated B skips duplicate charge");
    assert_eq!(limits_of(est_engine), [([1, 0, 0, 0, 0], 1)]);
    peb.sent(Side::Single);
    peb.ended(Side::Single, good(10, 40));
    drop(peb);
    let mut est_follow = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    est_follow.body_tokens = 1;
    assert_eq!(
        refusal_amount(est_engine, &est_follow),
        Some(LimitAmount::OutputTokens)
    );

    // 3. Turned ticket recovers its own settlement state ahead of `already_paid`.
    let turn_spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "batch": {
                "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
                "rate_limits": [{ "by": "tenant", "tokens_per_minute": 100, "mode": "enforce" }],
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [{ "priority": 0, "size": 2, "timeout_ms": 60_000 }],
                },
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }],
    }))
    .expect("turned ticket spec");
    let turn_engine = engine_of(&turn_spec);
    let mut ahead_req = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    ahead_req.tenant = Some("t-ahead");
    let ahead = turn_engine.place(&ahead_req).expect("ahead holds slot");

    let paid_turn = Cell::new(None);
    let mut held_req = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    held_req.tenant = Some("t-turn");
    held_req.body_tokens = 40;
    held_req.paid_admission = Some(&paid_turn);
    let ticket = match turn_engine.place(&held_req) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected held ticket, got {other:?}"),
    };
    assert_eq!(paid_turn.take().as_deref(), Some("batch"));
    paid_turn.set(Some(Arc::from("batch")));
    drop(ahead);
    assert!(turn_engine.tickets.turned_for(ticket.id, MODEL, 1));

    held_req.ticket = Some(ticket);
    let mut placed_turn = turn_engine.place(&held_req).expect("turned ticket places");
    placed_turn.sent(Side::Single);
    placed_turn.ended(Side::Single, good(10, 5));
    drop(placed_turn);
    let doc = turn_engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admission active");
    let spent = admitted.limits_of(0)[0]
        .spent(fingerprint(b"t-turn"))
        .expect("turned tenant token spend");
    assert!(
        (10.0..=15.0).contains(&spent),
        "turned ticket must recover Again::Sized refund ahead of already_paid, got {spent}"
    );
}

#[test]
fn queued_paid_handback_does_not_refund_unreserved_tokens_after_policy_update() {
    use crate::{
        engine::{decision::LimitAmount, view::fingerprint},
        tracking::lease::{Outcome, TransportClass},
    };

    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .holding_requests();
    let validate = |spec: &PolicySpec| {
        AppliedSpec::validate_in(spec, &catalog, &[]).expect("a valid policy spec")
    };
    let list_of = |model: &str, url: &str| {
        let worker: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(no_health_check())
                .models(vec![ModelCard::new(model)])
                .build(),
        );
        PublishedList::new(Arc::new([worker]))
    };
    let good = |tokens_in: u32, tokens_out: u32| Outcome {
        tokens_in,
        tokens_out,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    let queued_spec = |generation: u64, preset: &str, rate_limits: Value| -> PolicySpec {
        let mut document = stock(preset);
        let admission: Admission = serde_json::from_value(json!({
            "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
            "rate_limits": rate_limits,
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 1 },
                "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }],
            },
        }))
        .expect("queued admission");
        document.generation = generation;
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        document
    };

    let list_a = list_of(MODEL, "http://127.0.0.1:40301");
    let list_b = list_of("other", "http://127.0.0.1:40302");

    // 1. `charge_at` path: A pays RPM-only, reload adds tokens_per_minute, B queues and wakes.
    let rpm_only = queued_spec(
        1,
        "round_robin",
        json!([{ "by": "tenant", "requests_per_minute": 10, "mode": "enforce" }]),
    );
    let engine = hosted_as(validate(&rpm_only));
    let paid = Cell::new(None);
    let mut req_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    req_a.tenant = Some("t-queued");
    req_a.paid_admission = Some(&paid);
    drop(engine.place(&req_a).expect("A pays RPM-only admission"));
    let kept = paid.take();
    assert_eq!(kept.as_deref(), Some("batch"));
    paid.set(kept);

    let with_tokens = queued_spec(
        2,
        "round_robin",
        json!([{
            "by": "tenant",
            "requests_per_minute": 10,
            "tokens_per_minute": 100,
            "mode": "enforce"
        }]),
    );
    engine
        .apply(validate(&with_tokens))
        .expect("reload adds token limit");

    let mut unrelated = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    unrelated.tenant = Some("t-queued");
    unrelated.body_tokens = 50;
    let mut pu = engine.place(&unrelated).expect("unrelated spend places");
    pu.sent(Side::Single);
    pu.ended(Side::Single, good(50, 0));
    drop(pu);

    let spent_of = |engine: &InProcess, tenant: &[u8], amount: LimitAmount| {
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admission active");
        admitted.limits_of(0)[0]
            .spent_of(fingerprint(tenant), amount)
            .expect("tenant spend recorded")
    };
    let spent_before = spent_of(engine, b"t-queued", LimitAmount::Tokens);
    assert!(
        (45.0..=50.5).contains(&spent_before),
        "expected unrelated spend around 50, got {spent_before}"
    );

    let mut ahead_req = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    ahead_req.tenant = Some("t-ahead");
    let ahead = engine.place(&ahead_req).expect("ahead holds slot");

    let mut req_b = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    req_b.tenant = Some("t-queued");
    req_b.body_tokens = 40;
    req_b.paid_admission = Some(&paid);
    let ticket = match engine.place(&req_b) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected queued ticket for B, got {other:?}"),
    };
    drop(ahead);
    assert!(engine.tickets.turned_for(ticket.id, "other", 1));

    req_b.ticket = Some(ticket);
    let mut placed_b = engine.place(&req_b).expect("queued paid handback wakes");
    placed_b.sent(Side::Single);
    placed_b.ended(Side::Single, good(10, 5));
    drop(placed_b);

    let spent_after = spent_of(engine, b"t-queued", LimitAmount::Tokens);
    assert!(
        spent_after >= spent_before - 1.0,
        "queued paid handback must not refund unreserved tokens: before={spent_before}, after={spent_after}"
    );

    // 2. `charge_looking` (estimated prefix-affinity + token-by-kind) path.
    let est_rpm_only = queued_spec(
        1,
        "cache_aware",
        json!([{ "by": "tenant", "requests_per_minute": 10, "mode": "enforce" }]),
    );
    let est_engine = hosted_as(validate(&est_rpm_only));
    let paid_est = Cell::new(None);
    let mut est_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    est_a.tenant = Some("t-est-queued");
    est_a.paid_admission = Some(&paid_est);
    drop(est_engine.place(&est_a).expect("estimated A pays RPM-only"));

    let est_with_tokens = queued_spec(
        2,
        "cache_aware",
        json!([{
            "by": "tenant",
            "requests_per_minute": 10,
            "uncached_tokens_per_minute": 100,
            "cached_tokens_per_minute": 1000,
            "output_tokens_per_minute": 100,
            "mode": "enforce"
        }]),
    );
    est_engine
        .apply(validate(&est_with_tokens))
        .expect("reload adds by-kind token limits");

    let mut est_unrelated = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    est_unrelated.tenant = Some("t-est-queued");
    est_unrelated.body_tokens = 50;
    let mut peu = est_engine
        .place(&est_unrelated)
        .expect("estimated unrelated spend places");
    peu.sent(Side::Single);
    peu.ended(Side::Single, good(50, 0));
    drop(peu);

    let uncached_before = spent_of(est_engine, b"t-est-queued", LimitAmount::UncachedTokens);
    assert!(
        (45.0..=50.5).contains(&uncached_before),
        "expected uncached spend around 50, got {uncached_before}"
    );

    let mut est_ahead_req = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    est_ahead_req.tenant = Some("t-ahead");
    let est_ahead = est_engine.place(&est_ahead_req).expect("ahead holds slot");

    let mut est_b = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    est_b.tenant = Some("t-est-queued");
    est_b.body_tokens = 40;
    est_b.paid_admission = Some(&paid_est);
    let est_ticket = match est_engine.place(&est_b) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected queued ticket for estimated B, got {other:?}"),
    };
    drop(est_ahead);
    assert!(est_engine.tickets.turned_for(est_ticket.id, "other", 1));

    est_b.ticket = Some(est_ticket);
    let mut placed_est_b = est_engine
        .place(&est_b)
        .expect("queued estimated paid handback wakes");
    placed_est_b.sent(Side::Single);
    placed_est_b.ended(Side::Single, good(10, 5));
    drop(placed_est_b);

    let uncached_after = spent_of(est_engine, b"t-est-queued", LimitAmount::UncachedTokens);
    let output_after = spent_of(est_engine, b"t-est-queued", LimitAmount::OutputTokens);
    assert!(
        uncached_after >= uncached_before - 1.0,
        "charge_looking queued paid handback must not refund unreserved tokens: before={uncached_before}, after={uncached_after}"
    );
    assert!(
        output_after >= 4.0,
        "charge_looking queued paid handback must still settle output tokens, got {output_after}"
    );
}

fn assert_swept_turn_replacement_preserves_uncharged(
    preset: &str,
    rate_limits: Value,
    tenant: &'static str,
    checked_amount: LimitAmount,
) {
    use std::sync::atomic::AtomicBool;

    use crate::{
        engine::{
            decision_engine::DecisionEngine, in_process::tickets::tests::at_the_file,
            view::fingerprint,
        },
        tracking::lease::{Outcome, TransportClass, DISPATCH_TTL},
    };

    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .holding_requests();
    let validate = |spec: &PolicySpec| {
        AppliedSpec::validate_in(spec, &catalog, &[]).expect("a valid policy spec")
    };
    let list_of = |model: &str, url: &str| {
        let worker: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(no_health_check())
                .models(vec![ModelCard::new(model)])
                .build(),
        );
        PublishedList::new(Arc::new([worker]))
    };
    let good = |tokens_in: u32, tokens_out: u32| Outcome {
        tokens_in,
        tokens_out,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    let queued_spec = |generation: u64, limits: Value| -> PolicySpec {
        let mut document = stock(preset);
        let admission: Admission = serde_json::from_value(json!({
            "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
            "rate_limits": limits,
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 1 },
                "queues": [{ "priority": 0, "size": 4, "timeout_ms": 60_000 }],
            },
        }))
        .expect("queued admission");
        document.generation = generation;
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        document
    };

    let list_a = list_of(MODEL, "http://127.0.0.1:40311");
    let list_b = list_of("other", "http://127.0.0.1:40312");
    let rpm_only = queued_spec(
        1,
        json!([{ "by": "tenant", "requests_per_minute": 10, "mode": "enforce" }]),
    );
    let engine = hosted_as(validate(&rpm_only));

    let paid = Cell::new(None);
    let mut req_a = PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    req_a.tenant = Some(tenant);
    req_a.paid_admission = Some(&paid);
    drop(engine.place(&req_a).expect("A pays RPM-only admission"));
    assert_eq!(paid.take().as_deref(), Some("batch"));
    paid.set(Some(Arc::from("batch")));

    let with_tokens = queued_spec(2, rate_limits);
    engine
        .apply(validate(&with_tokens))
        .expect("reload adds token limit");

    let mut unrelated = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    unrelated.tenant = Some(tenant);
    unrelated.body_tokens = 50;
    let mut pu = engine.place(&unrelated).expect("unrelated spend places");
    pu.sent(Side::Single);
    pu.ended(Side::Single, good(50, 0));
    drop(pu);

    let spent_of = || {
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admission active");
        admitted.limits_of(0)[0]
            .spent_of(fingerprint(tenant.as_bytes()), checked_amount)
            .expect("tenant spend recorded")
    };
    let spent_before = spent_of();
    assert!(
        (45.0..=50.5).contains(&spent_before),
        "expected unrelated spend around 50, got {spent_before}"
    );

    let mut ahead_req = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    ahead_req.tenant = Some("t-ahead");
    let ahead = engine.place(&ahead_req).expect("ahead holds slot");

    let mut req_b = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    req_b.tenant = Some(tenant);
    req_b.body_tokens = 40;
    req_b.paid_admission = Some(&paid);
    let first_ticket = match engine.place(&req_b) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected queued ticket for B, got {other:?}"),
    };

    let mut req_c = PlaceRequest::of("other", WorkerLists::Single(list_b.lent()));
    req_c.tenant = Some("t-behind");
    let c_ticket = match engine.place(&req_c) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected queued ticket for C, got {other:?}"),
    };

    drop(ahead);
    assert!(engine.tickets.turned_for(first_ticket.id, "other", 1));

    let swept = Arc::new(AtomicBool::new(false));
    let swept_cb = Arc::clone(&swept);
    at_the_file(move || {
        swept_cb.store(true, Ordering::SeqCst);
        engine.sweep(Instant::now() + DISPATCH_TTL + Duration::from_secs(1));
    });
    req_b.ticket = Some(first_ticket);
    let replacement = match engine.place(&req_b) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected replacement ticket after sweep, got {other:?}"),
    };
    assert!(swept.load(Ordering::SeqCst));
    assert_ne!(replacement.id, first_ticket.id);
    assert!(engine.tickets.turned_for(c_ticket.id, "other", 1));

    req_c.ticket = Some(c_ticket);
    let placed_c = engine.place(&req_c).expect("C takes woken turn");
    drop(placed_c);
    assert!(engine.tickets.turned_for(replacement.id, "other", 1));

    req_b.ticket = Some(replacement);
    let mut placed_b = engine.place(&req_b).expect("replacement ticket wakes");
    let spent_before_end = spent_of();
    assert!(
        (35.0..=50.5).contains(&spent_before_end),
        "expected unrefunded spend before B ends, got {spent_before_end}"
    );
    placed_b.sent(Side::Single);
    placed_b.ended(Side::Single, good(10, 5));
    drop(placed_b);

    let spent_after = spent_of();
    assert!(
        spent_after >= spent_before_end - 1.0,
        "{preset}: replacement ticket must preserve uncharged flag: before={spent_before_end}, after={spent_after}"
    );
}

#[test]
fn swept_turn_replacement_ticket_preserves_uncharged_in_charge_at() {
    assert_swept_turn_replacement_preserves_uncharged(
        "round_robin",
        json!([{
            "by": "tenant",
            "requests_per_minute": 10,
            "tokens_per_minute": 100,
            "mode": "enforce"
        }]),
        "t-swept-at",
        LimitAmount::Tokens,
    );
}

#[test]
fn swept_turn_replacement_ticket_preserves_uncharged_in_charge_looking() {
    assert_swept_turn_replacement_preserves_uncharged(
        "cache_aware",
        json!([{
            "by": "tenant",
            "requests_per_minute": 10,
            "uncached_tokens_per_minute": 100,
            "cached_tokens_per_minute": 1000,
            "output_tokens_per_minute": 100,
            "mode": "enforce"
        }]),
        "t-swept-looking",
        LimitAmount::UncachedTokens,
    );
}

#[test]
fn put_out_paid_handback_does_not_refund_unreserved_tokens() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use crate::{
        engine::view::fingerprint,
        tracking::lease::{Outcome, TransportClass},
    };

    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .holding_requests();
    let validate = |spec: &PolicySpec| {
        AppliedSpec::validate_in(spec, &catalog, &[]).expect("a valid policy spec")
    };
    let worker: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("http://127.0.0.1:40321")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .models(vec![ModelCard::new(MODEL)])
            .build(),
    );
    let list = PublishedList::new(Arc::new([worker]));
    let good = |tokens_in: u32, tokens_out: u32| Outcome {
        tokens_in,
        tokens_out,
        ..Outcome::reported(200, TransportClass::Ok)
    };

    let mut document = stock("round_robin");
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
        "rate_limits": [{
            "by": "tenant",
            "requests_per_minute": 10,
            "tokens_per_minute": 100,
            "mode": "enforce"
        }],
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 1 },
            "queues": [
                { "priority": -1, "size": 4, "timeout_ms": 60_000, "can_preempt": true },
                { "priority": -11, "size": 4, "timeout_ms": 60_000, "preemptible": "before_first_byte" }
            ],
        },
    }))
    .expect("preemptible admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let engine = hosted_as(validate(&document));

    let mut unrelated = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    unrelated.tenant = Some("t-put-out");
    unrelated.priority = -5;
    unrelated.body_tokens = 50;
    let mut pu = engine.place(&unrelated).expect("unrelated spend places");
    pu.sent(Side::Single);
    pu.ended(Side::Single, good(50, 0));
    drop(pu);

    let spent_of = || {
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admission active");
        admitted.limits_of(0)[0]
            .spent_of(fingerprint(b"t-put-out"), LimitAmount::Tokens)
            .expect("tenant spend recorded")
    };
    let spent_before = spent_of();
    assert!(
        (45.0..=50.5).contains(&spent_before),
        "expected unrelated spend around 50, got {spent_before}"
    );

    let paid = Cell::new(Some(Arc::from("batch")));
    let mut req_b = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req_b.tenant = Some("t-put-out");
    req_b.priority = -100;
    req_b.body_tokens = 40;
    req_b.paid_admission = Some(&paid);
    let (placed_b, preemptible_b) = engine.preemptible(|| engine.place(&req_b));
    let placed_b = placed_b.expect("paid handback places at once");
    let preemptible_b = preemptible_b.expect("lower-band placement is preemptible");

    let mut req_high = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req_high.tenant = Some("t-high");
    req_high.priority = -5;
    let high_ticket = match engine.place(&req_high) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected higher-band arrival to hold while preempting B, got {other:?}"),
    };

    let put_back = {
        let mut ended = pin!(preemptible_b.preempted());
        let mut cx = Context::from_waker(Waker::noop());
        match ended.as_mut().poll(&mut cx) {
            Poll::Ready(Unplaced::Held(ticket)) => ticket,
            other => panic!("expected put-back ticket for B, got {other:?}"),
        }
    };
    drop(placed_b);
    assert!(engine.tickets.turned_for(high_ticket.id, MODEL, 1));

    req_high.ticket = Some(high_ticket);
    let placed_high = engine.place(&req_high).expect("higher-band turn places");
    drop(placed_high);
    assert!(engine.tickets.turned_for(put_back.id, MODEL, 1));

    req_b.ticket = Some(put_back);
    let mut placed_b2 = engine.place(&req_b).expect("put-back turn places");
    placed_b2.sent(Side::Single);
    placed_b2.ended(Side::Single, good(10, 5));
    drop((placed_b2, preemptible_b));

    let spent_after = spent_of();
    assert!(
        spent_after >= spent_before - 1.0,
        "put-out paid handback must not refund unreserved tokens: before={spent_before}, after={spent_after}"
    );
}
