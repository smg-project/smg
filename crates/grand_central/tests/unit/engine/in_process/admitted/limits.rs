//! The cases of an admission's limits at the engine over worker lists: a
//! request is charged once, at its call's first decision, in each limit
//! of its own binding's admission, ahead of its judge. The cases of a
//! request that an admission holds stand with the hold's
//! (tests/unit/engine/in_process/hold). The counters' own cases stand
//! with them
//! (tests/unit/engine/framework/limits), and those of what the engine
//! keeps of a document's limits with the admission's
//! (tests/unit/engine/framework/admission).

use std::{
    cell::{Cell, RefCell},
    collections::BTreeSet,
    rc::Rc,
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
        decision::Targets,
        framework::{AloneAsks, InTheWay, Picker, Place, TieBand, ADMISSIONS},
        in_process::{
            document::SingleFirst,
            lists::PublishedList,
            membership::tests::{handed, registry},
            task::tests::MODEL,
            InProcess, WorkerLists,
        },
        view::{Candidate, Phase, RequestFacts},
        PairAdmission, PairLists, PartnerClasses, PlaceRequest, Prompt, Unplaced,
    },
    policies::random::Random,
    stages::{registry::StageRegistry, Lifecycle},
    tracking::lease::{Membership, Side},
};

mod amount;
mod drawn;
mod enforced;
mod entries;
mod narrowed;
mod trued;

/// The prompt of each request of these cases: four token ids.
const PROMPT: [u32; 4] = [7; 4];

/// `document` under the generation `number`, whose first binding names
/// the admission `batch`: on, with no load limit, under `limits`.
fn limiting(mut document: PolicySpec, number: u64, limits: Value) -> PolicySpec {
    let written = json!({ "rate_limits": limits });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = number;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document
}

/// The stock rotation's spec under `limits` ([`limiting`]), with a place
/// of another kind ahead of its own: the model `whole` under a rotation
/// that tests two of the three stock filters, which a whole decision
/// decides. Its binding names no admission, and no stage of the spec
/// takes a word on a lease.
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

/// [`mixed`] with the place of the model `whole` under the stock
/// `least_load`: a stage of the spec takes a word on a lease, and the spec
/// keeps no sample.
fn heard(limits: Value) -> PolicySpec {
    let mut document = mixed(limits);
    document.profiles.extend(stock("least_load").profiles);
    document.bindings[0].profile = Some("least_load".into());
    document
}

/// `document` as applied by a host that states each request's tenant and
/// its priority band.
fn applied(document: &PolicySpec) -> AppliedSpec {
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    applied.expect("the document validates")
}

/// The engine of `document`, as its host holds it: for the life of the
/// process.
fn hosted(document: &PolicySpec) -> &'static InProcess {
    hosted_as(applied(document))
}

/// The engine of a document as `applied`, for the life of the process.
fn hosted_as(applied: AppliedSpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(applied)))
}

/// What each limit of the admission `batch` counted under the document
/// `engine` runs, in list order. The counts are passed, refused and
/// past-bound requests, followed by the number of counters.
fn limits_of(engine: &InProcess) -> Vec<([u64; 3], usize)> {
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

/// One request of the tenant `tenant` over `lists`, of [`PROMPT`] and of
/// a body that its host sizes at as many tokens, at the decision `attempt`
/// of its call.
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

/// Each limit charges a request at its first decision. A refusal charges
/// neither limit. Requests without a tenant share their own budget.
#[test]
fn a_request_is_charged_at_its_first_decision_in_each_limit_of_its_admission() {
    let limits = json!([
        { "requests_per_minute": 3 },
        { "tokens_per_minute": 10 },
    ]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let members = PublishedList::new(pool(2));
    let place = |tenant: Option<&'static str>, attempt: u8| {
        let request = asked(tenant, attempt, WorkerLists::Single(members.lent()));
        engine.place(&request).map(drop)
    };
    assert_eq!(limits_of(engine), [([0; 3], 0), ([0; 3], 0)]);
    assert_eq!(place(Some("a"), 0), Ok(()));
    assert_eq!(place(Some("a"), 0), Ok(()));
    assert_eq!(limits_of(engine), [([2, 0, 0], 1), ([2, 0, 0], 1)]);
    // Four tokens do not fit the two left to this tenant.
    assert!(place(Some("a"), 0).is_err());
    assert_eq!(limits_of(engine), [([2, 0, 0], 1), ([2, 1, 0], 1)]);
    assert_eq!(place(Some("b"), 0), Ok(()));
    assert_eq!(limits_of(engine), [([3, 0, 0], 2), ([3, 1, 0], 2)]);
    assert_eq!(place(None, 0), Ok(()));
    let charged = [([4, 0, 0], 2), ([4, 1, 0], 2)];
    assert_eq!(limits_of(engine), charged);
    assert_eq!(place(Some("b"), 1), Ok(()));
    assert_eq!(limits_of(engine), charged, "a retry charges nothing");
}

/// A limit of tokens charges the size that a request's host states of its
/// body, and nothing else: a request that states a prompt and no such
/// size is charged one request and no token.
#[test]
fn a_request_that_states_no_size_of_its_body_is_charged_no_token() {
    // A zero-sized body fits the tenant's one token. A body of two does not.
    let limits = json!([
        { "requests_per_minute": 100, "tokens_per_minute": 1 },
    ]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |body_tokens: u32| {
        let request = PlaceRequest {
            body_tokens,
            ..asked(Some("a"), 0, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).map(drop)
    };
    assert_eq!(place(0), Ok(()));
    assert_eq!(place(0), Ok(()));
    assert_eq!(
        limits_of(engine),
        [([2, 0, 0], 1)],
        "a prompt of four ids and no size stated: two requests, no token"
    );
    assert!(place(2).is_err());
    assert_eq!(
        limits_of(engine),
        [([2, 1, 0], 1)],
        "two stated tokens of the one the tenant has"
    );
}

/// Under two limits of tokens a request's size is one word: the size its
/// host makes of its body once and states with the request
/// ([`PlaceRequest::body_tokens`]). The charge reads that word once and
/// charges it in each limit: no limit asks a size of its own, and none
/// reads the prompt.
///
/// A body of five tokens fits both budgets once. A second body that one
/// limit refuses spends nothing in the other. A body with no stated size
/// takes no tokens in either limit.
#[test]
fn two_limits_of_tokens_charge_the_one_size_a_request_states() {
    let limits = json!([
        { "tokens_per_minute": 12 },
        { "tokens_per_minute": 6 },
    ]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |body_tokens: u32| {
        let request = PlaceRequest {
            body_tokens,
            ..asked(None, 0, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).map(drop)
    };
    assert_eq!(place(5), Ok(()));
    assert_eq!(limits_of(engine), [([1, 0, 0], 0), ([1, 0, 0], 0)]);
    assert!(place(5).is_err());
    assert_eq!(limits_of(engine), [([1, 0, 0], 0), ([1, 1, 0], 0)]);
    assert!(place(8).is_err());
    assert_eq!(limits_of(engine), [([1, 1, 0], 0), ([1, 2, 0], 0)]);
    assert_eq!(place(0), Ok(()));
    assert_eq!(limits_of(engine), [([2, 1, 0], 0), ([2, 2, 0], 0)]);
}

/// A document that validates with a limit of tokens says so
/// ([`AppliedSpec::limits_tokens`]): its host then states the size of
/// each request's body. A limit of requests alone asks no size.
#[test]
fn a_validated_document_says_whether_it_limits_tokens() {
    let of_tokens = json!([{ "tokens_per_minute": 9000 }]);
    let of_requests = json!([{ "requests_per_minute": 5 }]);
    let limits = |limits: Value| applied(&limiting(stock("round_robin"), 1, limits));
    assert!(limits(of_tokens).limits_tokens());
    assert!(!limits(of_requests).limits_tokens());
}

/// Every road a single request takes to its worker charges it once: its
/// pick under the two stock pickers that one pick decides, its draw under
/// the one that draws two rows, and its whole decision under the last,
/// whether the profile counts sends or not.
/// A document of rate limits alone leases no send for a load limit.
#[test]
fn a_single_request_is_charged_under_each_stock_profile() {
    for name in ["round_robin", "random", "power_of_two", "least_load"] {
        let limits = json!([{ "requests_per_minute": 600 }]);
        let engine = hosted(&limiting(stock(name), 1, limits));
        let list = pool(3);
        let members = PublishedList::new(Arc::clone(&list));
        for _ in 0..5 {
            let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
            drop(engine.place(&request).expect("a placement"));
        }
        assert_eq!(limits_of(engine), [([5, 0, 0], 1)], "{name}");
    }
}

/// A call that decides again decides the same request: where none of a
/// decision's targets can be sent to, the call makes three decisions, and
/// its request is charged once.
#[test]
fn a_call_that_decides_again_charges_its_request_once() {
    let limits = json!([{ "requests_per_minute": 600 }]);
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
        [([1, 0, 0], 1)],
        "three decisions, one charge"
    );
}

/// A pair is charged once, at its first decision, ahead of its two sides:
/// its decode charges nothing more.
#[test]
fn a_pair_is_charged_once_ahead_of_its_two_sides() {
    let limits = json!([
        { "requests_per_minute": 3 },
        { "tokens_per_minute": 600 },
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
        [([2, 0, 0], 1), ([2, 0, 0], 1)],
        "one charge a pair: one request, and its body's four tokens"
    );
    place();
    assert_eq!(
        limits_of(engine),
        [([3, 0, 0], 1), ([3, 0, 0], 1)],
        "the third pair takes the last request"
    );
}

/// A pair's host whose prefills have no room, or have it: the word of its
/// own admission of prefills ([`PairAdmission`]).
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

/// A pair that waits for a prefill's room is charged once. Its first ask
/// is charged and answered the prefills' wait: its host keeps the
/// request and asks again at the same attempt, with no ticket, and says
/// so ([`PlaceRequest::asked_again`]). That ask is the same request's,
/// and no limit counts it again, placed or not. An ask that does not say
/// so is a new request's.
#[test]
fn a_pair_that_waits_for_a_prefills_room_is_charged_once() {
    let limits = json!([{ "requests_per_minute": 600 }]);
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
        [([1, 0, 0], 1)],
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
        [([1, 0, 0], 1)],
        "the same request, asked again at one attempt: one charge"
    );
    ask(false).expect("the prefill has room");
    assert_eq!(
        limits_of(engine),
        [([2, 0, 0], 1)],
        "an ask that does not say so is a new request's"
    );
}

/// A single request that its host asks again at one attempt is neither
/// charged nor judged again: under a load limit and a rate limit, a request
/// of a held band reads one charge and one judgement behind its two asks.
#[test]
fn a_single_request_asked_again_is_neither_charged_nor_judged_again() {
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 100 }]);
    let mut document = admitting(stock("round_robin"), 1, load_limits);
    let limits = json!([{ "requests_per_minute": 600 }]);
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
    assert_eq!(limits_of(engine), [([1, 0, 0], 1)], "one charge");
    assert_eq!(counted(engine, Some(-100)), (1, 0), "and one judgement");
}

/// A limit counts a request of every band: the band is the hold's word.
/// Under an admission of a load limit and a rate limit, a request of a band the
/// admission does not hold is charged and not judged against the load limit,
/// and one of a held band is charged first and judged then.
#[test]
fn a_rate_limit_counts_a_request_of_every_band_and_the_load_limits_judge_their_own() {
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 100 }]);
    let mut document = admitting(stock("round_robin"), 1, load_limits);
    let limits = json!([{ "requests_per_minute": 3 }]);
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
    assert_eq!(limits_of(engine), [([1, 0, 0], 1)]);
    assert_eq!(
        counted(engine, Some(0)),
        (0, 0),
        "no row for a band not held"
    );
    place(-100);
    place(-100);
    assert_eq!(
        limits_of(engine),
        [([3, 0, 0], 1)],
        "the rate limit charged all three requests"
    );
    assert_eq!(
        counted(engine, Some(-100)),
        (2, 0),
        "the load limit judged the two requests of its band"
    );
}

/// A limit at the same place keeps its counts and uses the new amount.
/// One that gains an output budget keeps what was spent, and its counts
/// start from zero. A document with no admission charges nothing.
#[test]
fn a_limit_goes_on_under_a_later_document_at_the_same_place() {
    let requests = |amount: u32| json!([{ "requests_per_minute": amount }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, requests(3)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = asked(None, 0, WorkerLists::Single(members.lent()));
        engine.place(&request).map(drop)
    };
    for _ in 0..3 {
        assert_eq!(place(), Ok(()));
    }
    assert!(place().is_err());
    assert_eq!(limits_of(engine), [([3, 1, 0], 0)]);

    let wider = applied(&limiting(stock("random"), 2, requests(5)));
    engine
        .apply(wider)
        .expect("a number above the standing one");
    assert_eq!(limits_of(engine), [([3, 1, 0], 0)], "the counts go on");
    assert_eq!(place(), Ok(()));
    assert_eq!(place(), Ok(()));
    assert!(place().is_err());
    assert_eq!(
        limits_of(engine),
        [([5, 2, 0], 0)],
        "three of the five were spent"
    );

    let output = json!([{ "requests_per_minute": 5, "output_tokens_per_minute": 10 }]);
    let next = applied(&limiting(stock("round_robin"), 3, output));
    engine.apply(next).expect("a number above the standing one");
    assert_eq!(
        limits_of(engine),
        [([0; 3], 0)],
        "the counts start from zero beside the output budget"
    );
    assert!(place().is_err(), "the five stay spent");
    assert_eq!(limits_of(engine), [([0, 1, 0], 0)]);

    let mut none = stock("round_robin");
    none.generation = 4;
    engine
        .apply(applied(&none))
        .expect("a number above the standing one");
    assert_eq!(place(), Ok(()));
    let document = engine.in_force();
    assert!(document.spec.engine().admitted().is_none());
}

/// A pushed document's amounts pay a counter the time behind the push
/// alone: the time it idled ahead of the push is paid by the amounts it
/// was spent under, where the push settles it. Here three requests are
/// spent of an amount that fills ten again in a microsecond, and a
/// document of one request a minute is pushed two milliseconds behind
/// them. Both the shared counter and a named tenant's counter fill
/// before the new amount takes effect. So they do where the pushed
/// document gives the limit a budget of output tokens: the limit copies
/// its counters as the push settled them, and its counts start from zero.
#[test]
fn a_pushed_amount_pays_no_time_its_counter_idled_ahead_of_the_push() {
    let plain = json!({ "requests_per_minute": 1 });
    let with_output = json!({ "requests_per_minute": 1, "output_tokens_per_minute": 10 });
    // The requests that the limit counted ahead of the push go on in its
    // count where its counters stay as they are.
    let cases = [
        (None, &plain, 3),
        (Some("a"), &plain, 3),
        (None, &with_output, 0),
        (Some("a"), &with_output, 0),
    ];
    for (tenant, pushed, counted) in cases {
        let wide = json!([{ "requests_per_minute": 600_000_000 }]);
        let engine = hosted(&limiting(stock("round_robin"), 1, wide));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let place = || {
            let request = asked(tenant, 0, WorkerLists::Single(members.lent()));
            engine.place(&request).map(drop)
        };
        for _ in 0..3 {
            assert_eq!(place(), Ok(()));
        }
        // The shared counter is none of the table's.
        let held = usize::from(tenant.is_some());
        assert_eq!(limits_of(engine), [([3, 0, 0], held)], "{tenant:?}");
        thread::sleep(Duration::from_millis(2));
        let narrower = applied(&limiting(stock("round_robin"), 2, json!([pushed])));
        engine
            .apply(narrower)
            .expect("a number above the standing one");
        assert_eq!(
            limits_of(engine),
            [([counted, 0, 0], 0)],
            "{tenant:?} under {pushed}: the counter is full"
        );
        assert_eq!(place(), Ok(()));
        assert_eq!(
            limits_of(engine),
            [([counted + 1, 0, 0], held)],
            "{tenant:?} under {pushed}: the standing amount paid the two milliseconds"
        );
        assert!(place().is_err());
        assert_eq!(
            limits_of(engine),
            [([counted + 1, 1, 0], held)],
            "{tenant:?} under {pushed}: one request a minute behind the push"
        );
    }
}

/// How long [`SpendsAtTheList`] waits at the word of the workers that
/// stand, behind its step.
const LIST_WORD: Duration = Duration::from_millis(20);

thread_local! {
    /// What [`SpendsAtTheList`] runs at the word of the workers that
    /// stand, ahead of its wait: a case's step, on the thread that applies.
    static AT_THE_LIST: RefCell<Option<Box<dyn Fn()>>> = const { RefCell::new(None) };
}

/// A picker of a host's own build, the stock random pick. At the word of
/// the workers that stand it runs the case's step ([`AT_THE_LIST`]) and
/// then waits [`LIST_WORD`].
#[derive(Debug)]
struct SpendsAtTheList;

impl Lifecycle for SpendsAtTheList {
    fn on_membership(&self, change: &Membership<'_>) {
        if matches!(change, Membership::Snapshot(_)) {
            AT_THE_LIST.with(|step| {
                if let Some(step) = &*step.borrow() {
                    step();
                }
            });
            thread::sleep(LIST_WORD);
        }
    }
}

impl Picker for SpendsAtTheList {
    fn name(&self) -> &'static str {
        "spends-at-the-list"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

/// A push settles its limits behind the last word it tells a stage: the
/// time a stage takes over a word is paid by the standing amounts. Here
/// the pushed document, of one request a minute, builds a picker that
/// spends three requests under the standing document at the word of the
/// workers that stand, and then waits twenty milliseconds. The standing
/// amount fills three again in ten. The first request under the pushed
/// document finds its counter full.
#[test]
fn a_push_settles_its_limits_behind_its_last_word_to_a_stage() {
    for tenant in [None, Some("a")] {
        let standing = json!([{ "requests_per_minute": 18_000 }]);
        let engine = hosted(&limiting(stock("round_robin"), 1, standing));
        engine.set_registry(handed(&registry(2)));
        let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(2))));
        let place = move || {
            let request = asked(tenant, 0, WorkerLists::Single(members.lent()));
            engine.place(&request).map(drop)
        };

        let mut catalog = StageRegistry::builtin()
            .stating_tenants()
            .stating_priorities();
        let make = || -> Box<dyn Picker> { Box::new(SpendsAtTheList) };
        catalog
            .picker("spends-at-the-list", make)
            .expect("a free name");
        let pushed = json!([{ "requests_per_minute": 1 }]);
        let mut narrower = limiting(stock("round_robin"), 2, pushed);
        for profile in narrower.profiles.values_mut() {
            profile.pick = "spends-at-the-list".into();
        }
        let narrower = AppliedSpec::validate_in(&narrower, &catalog, &[]);
        let narrower = narrower.expect("the stages hold the picker");

        // The stage's word holds a panic of its step, so the step counts
        // what it spent and the case reads the count behind the push.
        let spent = Rc::new(Cell::new(0));
        let counted = Rc::clone(&spent);
        let spend = move || {
            for _ in 0..3 {
                counted.set(counted.get() + u32::from(place().is_ok()));
            }
        };
        AT_THE_LIST.with(|step| *step.borrow_mut() = Some(Box::new(spend)));
        engine
            .apply(narrower)
            .expect("a number above the standing one");
        AT_THE_LIST.with(|step| *step.borrow_mut() = None);
        assert_eq!(
            spent.get(),
            3,
            "{tenant:?}: three were spent under the standing document"
        );
        assert_eq!(
            place(),
            Ok(()),
            "{tenant:?}: the standing amount paid the stage's word"
        );
        assert!(
            place().is_err(),
            "{tenant:?}: one request a minute behind the push"
        );
    }
}

/// A document says once, where it is applied, whether an admission of it
/// that is on states a limit: a request is charged under such a document
/// alone. A document whose admissions state none tests that byte on its
/// admission's road, and runs no other instruction of a limit.
#[test]
fn a_document_says_whether_an_admission_that_is_on_states_a_limit() {
    let charges = |document: &PolicySpec| hosted(document).in_force().charges;
    let limits = json!([{ "requests_per_minute": 3 }]);
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 2 }]);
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

/// A place whose binding names an admission of limits alone asks more
/// than one pick of a caller's own, and says so by name: such a pick
/// charges none. The call that places a request charges the request and
/// picks its place where nothing else stands in the way: the engine
/// names the place's profile, and the document asks a request's place
/// first. An admission that states a load limit
/// beside its rate limits judges a request, and no pick decides its place.
/// A document of rate limits alone reads no band, and leases no send for a
/// load limit. It reads each request's tenant for the rate limit.
#[test]
fn a_place_under_a_limit_alone_is_not_one_pick_and_asks_no_band() {
    let limits = json!([{ "requests_per_minute": 3 }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits.clone()));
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
    assert_eq!(asked.asks_of_callers(), (true, false));
    // A load limit beside the rate limit: the admission judges, and no pick
    // decides.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 2 }]);
    let mut both = admitting(stock("round_robin"), 1, load_limits);
    for admission in both.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    let engine = hosted(&both);
    let document = engine.in_force();
    let asked = document.spec.engine();
    assert!(asked.alone_for(MODEL, Phase::Single).is_none());
    assert!(!asked.picks_charged() && !asked.singles_alone());
    assert!(!document.first_ask.picks_charged);
    assert_eq!(document.single_first, SingleFirst::Decision);
    // A place of another kind beside the charged one: the call asks a
    // decision first, and the list's word names the charged place.
    let engine = hosted(&mixed(limits.clone()));
    let document = engine.in_force();
    let asked = document.spec.engine();
    let word = |model| asked.alone_for(model, Phase::Single).map(|word| word.1);
    let words = (word(MODEL), word("whole"));
    assert_eq!(words, (Some(AloneAsks::Charged), None));
    assert!(document.first_ask.picks_charged && !asked.singles_alone());
    assert_eq!(document.single_first, SingleFirst::Decision);
    // Beside a place whose stage takes a word on a lease, no pick is the
    // whole of an answer, by the first word. The second says that the
    // charged place's pick goes on as a pick of no limit does. So it is
    // where the charged place's own stage takes that word. Under a spec
    // that keeps a sample its request is made, as before.
    let words = |document: &PolicySpec| {
        let document = hosted(document).in_force();
        (
            document.first_ask.picks_charged,
            document.first_ask.notes_charged,
        )
    };
    assert_eq!(words(&heard(limits.clone())), (false, true));
    let bucket = limiting(stock("bucket"), 1, limits.clone());
    assert_eq!(words(&bucket), (false, true));
    let mut sampled = heard(limits);
    sampled.explain.sample = 1;
    assert_eq!(words(&sampled), (false, false));
}

/// A plain single request of a place that one pick decides but for a
/// limit is picked and charged, and no request is made. Under a document
/// of limits alone whose every single place is such a place, the placing
/// call asks a request's place first, as under no admission. The pick
/// takes the rotation's turn. The request is charged once ahead of it, in
/// each limit, by the tenant and the size that it states. No request of
/// the list is judged behind the picks: the judge stands at the head of a
/// whole decision under such a document, and it asks the list its word.
///
/// A request that its host says it asks again is picked too, and charged
/// nothing. A retry is a request made, as before: its whole decision
/// charges nothing.
///
/// So it is under a spec that mixes such a place with a place of another
/// kind. Its call asks a decision first, and the charge and the pick
/// stand inside that decision's pass, ahead of the request's making.
///
/// And so it is beside a place whose stage takes a word on a lease: the
/// pick then goes on as a pick of no limit does there, and no request is
/// made for it.
///
/// The limits state requests alone. Under a limit of tokens the place's
/// request takes its whole decision and a lease, whose end trues it up
/// (`limits/trued.rs`).
#[test]
fn a_plain_request_under_a_limit_alone_is_picked_and_charged() {
    let limits = json!([
        { "requests_per_minute": 600 },
        { "requests_per_minute": 600 },
    ]);
    let alone = limiting(stock("round_robin"), 1, limits.clone());
    picked_and_charged(&alone, SingleFirst::Place);
    picked_and_charged(&mixed(limits.clone()), SingleFirst::Decision);
    picked_and_charged(&heard(limits), SingleFirst::Decision);
}

/// The requests of that case under `document`, whose call asks `first`.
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
    let six = [([6, 0, 0], 1), ([6, 0, 0], 1)];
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
    // A tenant stated by its fingerprint, as a gateway states it, is
    // charged in a counter of its own.
    let hashed = PlaceRequest {
        tenant_hash: 9,
        ..asked(None, 0, lists)
    };
    turn(&hashed);
    let seven = [([7, 0, 0], 2), ([7, 0, 0], 2)];
    assert_eq!(limits_of(engine), seven);
}

/// A request whose pick keeps nobody is charged once: ahead of the pick.
/// It is then made, and its whole decision names its shed and charges
/// nothing more. So it is beside a place of another kind, whose own
/// request is charged nothing, and beside one whose stage takes a word on
/// a lease.
#[test]
fn a_request_whose_pick_keeps_nobody_is_charged_once() {
    let limits = json!([{ "requests_per_minute": 600 }]);
    charged_once(&limiting(stock("round_robin"), 1, limits.clone()), None);
    charged_once(&mixed(limits.clone()), Some("whole"));
    charged_once(&heard(limits), Some("whole"));
}

/// A charged place whose own stage takes a word on a lease: under the
/// stock `bucket` beneath a limit, a plain request is charged and picked,
/// and the pick is noted as under no limit. Its placement owes the lease's
/// words, and no whole decision ran over the list.
#[test]
fn a_charged_pick_is_noted_where_its_own_stage_takes_a_lease() {
    let limits = json!([{ "requests_per_minute": 600 }]);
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
    assert_eq!(limits_of(engine), [([3, 0, 0], 1)], "one charge");
    let own = engine.loaded().members_of(members.lent());
    assert!(own.load_limits[0].get().is_none(), "no whole decision ran");
}

/// A charged place where a count of sends is all that takes a word on a
/// lease: another binding's admission states a load limit over sends, and the
/// model `plain` is bound under an admission of rate limits alone. A plain
/// request of that place is charged once and picked, and it holds no
/// lease: it takes no id of the engine's counter. No stage reads the
/// count, so its placement owes its send where a pool of that load limit ever
/// named a worker of its list, and none ahead of that. That send is
/// counted to the other binding's load limit by its worker, as a dispatch is.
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
    // No pool of the load limit named a worker of the list: no load limit
    // reads a send over it, and neither pick owes one.
    for _ in 0..2 {
        drop(plain(false));
    }
    assert_eq!(ids(), before, "neither takes an id");
    let own = engine.loaded().members_of(members.lent());
    assert!(own.load_limits[0].get().is_none(), "no whole decision ran");
    let twice = [("capped".to_owned(), 0, [2, 0, 0], 0)];
    assert_eq!(capped_of(engine), twice, "one charge a pick");
    // A request of the load-limited binding is judged: its list staffs the load
    // limits.
    let judged = engine.place(&super::request(-100, 0, lists()));
    let mut judged = judged.expect("a placement");
    let leased = ids();
    assert!(leased > before, "the load limit's own binding is leased");
    assert_eq!(super::load_limits_of(engine), [(0.0, 200.0, 2)]);
    // From there a pick over the list owes its send, and holds no lease.
    let mut later = [plain(true), plain(true)];
    assert_eq!(ids(), leased, "neither takes an id");
    let four = [("capped".to_owned(), 0, [4, 0, 0], 0)];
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

/// The spec of that case: the stock rotation's, whose binding's admission
/// states a load limit over sends, with a binding of the model `plain` ahead of
/// it under the admission `capped`, of rate limits alone.
fn capped_beside_a_load_limit() -> PolicySpec {
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 100 }]);
    let load_limited = admitting(stock("round_robin"), 1, load_limits);
    let mut document = super::beside_a_plain_model(load_limited);
    let capped = json!({
        "rate_limits": [{ "requests_per_minute": 600 }],
    });
    let capped: Admission = serde_json::from_value(capped).expect("a well-formed admission");
    document.admissions.insert("capped".to_owned(), capped);
    document.bindings[0].admission = Some("capped".to_owned());
    document
}

/// What each limit counted under the document `engine` runs: its
/// admission, its place in that admission's list, its counts by the
/// series' three results, and the counters it holds.
fn capped_of(engine: &InProcess) -> Vec<(String, usize, [u64; 3], usize)> {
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

/// That spec with a third binding, of the model `free`, which names no
/// admission: one pick decides its place for every request, so the placing
/// call asks first for a place that owes its send. A request of `free` is
/// picked there, ahead of its maker, and charged nothing. No pool of the
/// load limit named a worker of its list, so it owes no send. The list of the
/// charged place keeps a word that names no pick by itself, so its request
/// is asked its decision behind that word, and the decision's pass is
/// asked no pick: the request is made, charged once and leased, as before.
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
    let none = [("capped".to_owned(), 0, [0; 3], 0)];
    assert_eq!(capped_of(engine), none, "no charge");
    // The first request finds the list's word, and the second reads it.
    let capped = PublishedList::new(Arc::clone(&list));
    for requests in 1..=2 {
        let request = PlaceRequest::of("plain", WorkerLists::Single(capped.lent()));
        let placed = engine.place(&request).expect("a placement");
        assert!(placed.owes_events(), "its lease's words are owed");
        let once = [("capped".to_owned(), 0, [requests, 0, 0], 0)];
        assert_eq!(capped_of(engine), once, "one charge a request");
    }
    assert!(ids() > before, "each decision is leased");
    let own = engine.loaded().members_of(capped.lent());
    assert!(own.load_limits[0].get().is_some(), "a whole decision ran");
}

/// The requests of that case under `document`, behind one of the model
/// `other` where the document names a place of another kind for it.
fn charged_once(document: &PolicySpec, other: Option<&str>) {
    let engine = hosted(document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    if let Some(model) = other {
        let request = PlaceRequest::of(model, WorkerLists::Single(members.lent()));
        drop(engine.place(&request).expect("a placement"));
        assert_eq!(limits_of(engine), [([0; 3], 0)], "no charge");
    }
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
    assert!(engine.place(&request).is_err(), "no worker can be sent to");
    assert_eq!(limits_of(engine), [([1, 0, 0], 1)], "one charge");
}

/// The charge is the binding's: under a spec of two bindings that one
/// pick decides, a request of the binding that names the limit is picked
/// and charged, and a request of the other is picked and charged nothing.
#[test]
fn a_pick_charges_the_binding_that_names_the_limit_alone() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"turns":{"filter":["healthy","not-overloaded","not-tried"],
          "pick":"round-robin"}},
        "admissions":{"batch":{
          "rate_limits":[{"requests_per_minute":600}]}},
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
    assert_eq!(limits_of(engine), [([2, 0, 0], 0)]);
}

/// A limit beside a place that a fact of the request finds: under a spec
/// of two bindings that one pick decides, where the first asks a prompt's
/// size in its `match` and the other names the limit, neither word of a
/// pick holds. A pick under the binding a request finds charges nothing,
/// so the call asks a decision first. A request of the binding that names
/// the limit is charged by its decision, once, and a request of the other
/// is charged nothing.
#[test]
fn a_limit_beside_a_matched_place_is_charged_by_its_decision() {
    const LONG: [u32; 8] = [7; 8];
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"turns":{"filter":["healthy","not-overloaded","not-tried"],
          "pick":"round-robin"}},
        "admissions":{"batch":{
          "rate_limits":[{"requests_per_minute":600}]}},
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
    assert_eq!(limits_of(engine), [([3, 0, 0], 1)], "one charge each");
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
    assert_eq!(limits_of(engine), [([3, 0, 0], 1)], "none more");
}

/// The upkeep's pass drops the counters that have filled again: behind a
/// minute with no request, the limit holds no counter.
#[test]
fn the_engines_upkeep_drops_the_counters_that_have_filled_again() {
    let limits = json!([{ "requests_per_minute": 60 }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for tenant in ["a", "b", "c"] {
        let request = asked(Some(tenant), 0, WorkerLists::Single(members.lent()));
        drop(engine.place(&request).expect("a placement"));
    }
    assert_eq!(limits_of(engine), [([3, 0, 0], 3)]);
    engine.admitted_swept(Instant::now());
    assert_eq!(
        limits_of(engine),
        [([3, 0, 0], 3)],
        "a request fills again in a second"
    );
    engine.admitted_swept(Instant::now() + Duration::from_secs(61));
    assert_eq!(limits_of(engine), [([3, 0, 0], 0)]);
}

/// The page shows what each limit counted, under a limit's two families:
/// a row for each result, a count of zero too, and the counters it holds.
/// A document of rate limits alone shows none of the families of a load limit.
#[test]
fn a_page_shows_what_each_limit_counted() {
    let limits = json!([
        { "requests_per_minute": 1 },
        { "requests_per_minute": 600 },
    ]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for (tenant, passes) in [(Some("a"), true), (Some("a"), false), (None, true)] {
        let request = asked(tenant, 0, WorkerLists::Single(members.lent()));
        assert_eq!(engine.place(&request).is_ok(), passes);
    }
    let mut page = String::new();
    engine.render_series(&mut page);
    let requests = "smg_policy_admission_rate_limit_requests_total";
    let counters = "smg_policy_admission_rate_limit_counters";
    for row in [
        format!(r#"{requests}{{admission="batch",rate_limit="0",result="passed"}} 2"#),
        format!(
            r#"{requests}{{admission="batch",rate_limit="0",result="refused",amount="requests"}} 1"#
        ),
        format!(r#"{requests}{{admission="batch",rate_limit="0",result="past-bound"}} 0"#),
        format!(r#"{requests}{{admission="batch",rate_limit="1",result="passed"}} 2"#),
        format!(
            r#"{requests}{{admission="batch",rate_limit="1",result="refused",amount="requests"}} 0"#
        ),
        format!(r#"{requests}{{admission="batch",rate_limit="1",result="past-bound"}} 0"#),
        // The tenant's counter: the shared budget is none of the table's.
        format!(r#"{counters}{{admission="batch",rate_limit="0"}} 1"#),
        format!(r#"{counters}{{admission="batch",rate_limit="1"}} 1"#),
    ] {
        let times = page.lines().filter(|line| **line == row).count();
        assert_eq!(times, 1, "{row}: {page}");
    }
    // Two limit families, the shed, the count of hosts and the two spec
    // families.
    assert_eq!(page.matches("# TYPE ").count(), 6, "{page}");
    // The shed's head of two lines and its row, the count's head of two
    // lines and its row, then the spec's two heads of two lines, its
    // gauge's row and its two counts.
    assert_eq!(page.lines().count(), 2 * 2 + 2 * 3 + 2 + 3 + 3 + 7, "{page}");
}

/// A ready worker at `place` of a case's list whose registration carries
/// `labels`.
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

/// The engine of a document whose one binding lists the label `tier=gold`
/// under the crate's own rotation and names an admission of `limits`
/// alone, with a list whose second worker alone carries the label.
fn labelled_under(limits: &str) -> (&'static InProcess, Arc<[Arc<dyn Worker>]>) {
    labelled_picked(r#""pick":"round-robin""#, limits)
}

/// [`labelled_under`] for a profile that picks as `pick` writes, the
/// rows of its profile behind its filter.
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

/// A binding that lists labels may name an admission of limits alone: a
/// limit reads no pool, so it asks nothing of the workers the labels
/// hold. Each request of the binding is charged once, and goes to a
/// worker that carries the label.
///
/// Under one of the crate's own pickers no request of it is made: the
/// call charges the request, and then picks among the labelled workers.
#[test]
fn a_binding_that_lists_labels_is_charged_under_an_admission_of_limits_alone() {
    let (engine, list) = labelled_under(r#"{"requests_per_minute":3}"#);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..3 {
        let request = asked(None, 0, WorkerLists::Single(members.lent()));
        let placement = engine.place(&request).expect("a placement");
        let carries = Arc::ptr_eq(&placement.worker, &list[1]);
        assert!(carries, "the worker that carries the label");
    }
    assert_eq!(
        limits_of(engine),
        [([3, 0, 0], 0)],
        "each request is charged once"
    );
    // The labels stand beside the charge, and no pick decides every worker.
    let document = engine.in_force();
    assert!(!document.spec.engine().picks_charged() && !document.first_ask.picks_charged);
    assert!(document.picks_labelled && document.first_ask.charges_labelled);
    let own = engine.loaded().members_of(members.lent());
    assert!(own.load_limits[0].get().is_none(), "no whole decision ran");
    // The list keeps the place's word apart from an uncharged place's.
    assert!(own.labelled(&document.spec, MODEL).is_none());
    let word = own.labelled_charged(&document.spec, MODEL);
    assert!(word.is_some(), "charged ahead of its pick");
}

/// A limit refuses a request of a labelled place ahead of its
/// pick, by the limit's shed. A request whose pick keeps nobody is made:
/// its whole decision names its shed and charges nothing more.
#[test]
fn a_labelled_request_is_refused_ahead_of_its_pick_and_charged_once() {
    let limit = r#"{"requests_per_minute":1}"#;
    let (engine, list) = labelled_under(limit);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    drop(engine.place(&asked(None, 0, lists)).expect("a placement"));
    let refused = engine.place(&asked(None, 0, lists)).err();
    assert!(
        matches!(refused, Some(Unplaced::Shed { .. })),
        "{refused:?}"
    );
    assert_eq!(limits_of(engine), [([1, 1, 0], 0)]);
    let own = engine.loaded().members_of(members.lent());
    assert!(own.load_limits[0].get().is_none(), "no whole decision ran");

    let (engine, list) = labelled_under(r#"{"requests_per_minute":9}"#);
    let members = PublishedList::new(Arc::clone(&list));
    list[1].set_status(WorkerStatus::NotReady);
    let request = asked(None, 0, WorkerLists::Single(members.lent()));
    assert!(engine.place(&request).is_err(), "no worker can be sent to");
    assert_eq!(limits_of(engine), [([1, 0, 0], 0)], "one charge");
}

/// Each of the crate's own pickers that pick among a part of a list
/// decides a labelled place under a limit by one pick: its request is
/// charged once, ahead of the pick, and none is made. A request whose pick
/// keeps nobody is made, and its whole decision charges nothing more.
#[test]
fn a_labelled_place_is_charged_ahead_of_its_pick_under_each_own_picker() {
    for pick in ["round-robin", "random", "passthrough"] {
        let picked = format!(r#""pick":"{pick}""#);
        let limit = r#"{"requests_per_minute":3}"#;
        let (engine, list) = labelled_picked(&picked, limit);
        let members = PublishedList::new(Arc::clone(&list));
        for _ in 0..3 {
            let request = asked(None, 0, WorkerLists::Single(members.lent()));
            let placement = engine.place(&request).expect("a placement");
            let carries = Arc::ptr_eq(&placement.worker, &list[1]);
            assert!(carries, "{pick}: the worker that carries the label");
        }
        assert_eq!(limits_of(engine), [([3, 0, 0], 0)], "{pick}");
        let document = engine.in_force();
        assert!(document.picks_labelled && document.first_ask.charges_labelled);
        let own = engine.loaded().members_of(members.lent());
        let whole = own.load_limits[0].get().is_some();
        assert!(!whole, "{pick}: no whole decision ran");
        assert!(own.labelled(&document.spec, MODEL).is_none(), "{pick}");
        let word = own.labelled_charged(&document.spec, MODEL);
        assert!(word.is_some(), "{pick}: charged ahead of its pick");

        let limit = r#"{"requests_per_minute":9}"#;
        let (engine, list) = labelled_picked(&picked, limit);
        let members = PublishedList::new(Arc::clone(&list));
        list[1].set_status(WorkerStatus::NotReady);
        let request = asked(None, 0, WorkerLists::Single(members.lent()));
        assert!(engine.place(&request).is_err(), "{pick}: nobody to send to");
        assert_eq!(limits_of(engine), [([1, 0, 0], 0)], "{pick}");
    }
}

/// A labelled place under a limit whose profile's picker is none of those
/// three keeps its whole decision, which charges its request once.
#[test]
fn a_labelled_place_under_another_picker_is_decided_whole_under_a_limit() {
    let limit = r#"{"requests_per_minute":2}"#;
    let ranked = r#""score":["least-requests"],"pick":"best""#;
    let (engine, list) = labelled_picked(ranked, limit);
    let members = PublishedList::new(Arc::clone(&list));
    let request = asked(None, 0, WorkerLists::Single(members.lent()));
    let placement = engine.place(&request).expect("a placement");
    let carries = Arc::ptr_eq(&placement.worker, &list[1]);
    assert!(carries, "the worker that carries the label");
    assert_eq!(limits_of(engine), [([1, 0, 0], 0)], "one charge");
    let document = engine.in_force();
    assert!(!document.spec.engine().charges_labelled());
    assert!(!document.first_ask.charges_labelled);
    let own = engine.loaded().members_of(members.lent());
    assert!(own.load_limits[0].get().is_some(), "a whole decision ran");
    assert!(own.labelled_charged(&document.spec, MODEL).is_none());
}
