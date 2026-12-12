//! The cases of the true-up at the engine over worker lists: under a limit
//! of tokens a request's lease tells its end, and a good end that states
//! its counts settles the limits that charged the request. The cases of a
//! request that an admission holds stand with the hold's
//! (tests/unit/engine/in_process/hold/limits), and the arithmetic's with
//! the counters' (tests/unit/engine/framework/limits).

use super::*;
use crate::{
    engine::{
        framework::{
            admission::booked::tests::charged,
            limits::{Answer, TENANTS},
        },
        in_process::unplaced::Unplaced,
        records::worker_id,
    },
    tracking::{
        lease::{Outcome, Side, TransportClass},
        Placed, Placement, RequestEnd,
    },
};

/// One limit by admission in `enforce`: sixty tokens a minute, so a token
/// fills again in a second.
fn sixty() -> Value {
    json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }])
}

/// A good end that states `tokens_in` tokens of its prompt and
/// `tokens_out` of its answer.
fn good(tokens_in: u32, tokens_out: u32) -> Outcome {
    Outcome {
        tokens_in,
        tokens_out,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

/// The tokens that the first limit of the admission `batch` has spent
/// under the document `engine` runs, and how many requests its engine
/// keeps the word of a charge for.
fn stands(engine: &InProcess) -> (f64, usize) {
    stands_at(engine, 0)
}

/// [`stands`] under a document whose binding at `binding` names the
/// admission `batch`.
fn stands_at(engine: &InProcess, binding: u32) -> (f64, usize) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let admitted = admitted.expect("an admission is on");
    let spent = admitted.limits_of(binding)[0].spent(0);
    (spent.expect("a limit by admission"), charged(admitted))
}

/// Holds that `spent` stands at `tokens`, less what the refill gave back
/// since: these cases run on the engine's own clock, and five seconds of
/// it give five tokens back.
#[track_caller]
fn about(spent: f64, tokens: f64) {
    let stands = (tokens - 5.0..=tokens).contains(&spent);
    assert!(stands, "{spent} tokens are spent, not about {tokens}");
}

/// One request of no tenant over `members`, of a body that its host sizes
/// at `body_tokens` tokens.
fn sized(members: &PublishedList, body_tokens: u32) -> PlaceRequest<'_> {
    PlaceRequest {
        body_tokens,
        ..asked(None, 0, WorkerLists::Single(members.lent()))
    }
}

/// What stands behind one request of forty tokens whose placement `ends`
/// says the end of, under an engine of its own ([`stands`]).
fn after(ends: impl FnOnce(Placement<'_>)) -> (f64, usize) {
    let engine = hosted(&limiting(stock("round_robin"), 1, sixty()));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let placed = engine.place(&sized(&members, 40));
    ends(placed.expect("the budget has room"));
    stands(engine)
}

/// A good end that states its counts settles the limit: the output's
/// tokens and the prompt's true count, less the charge. A request that
/// took less than its charge gives the rest back, and the next request
/// finds that room. A long answer leaves a debt, and the next request is
/// refused until the refill has paid it. The word of a charge stands from
/// the decision to the end, and no longer.
#[test]
fn a_good_end_gives_back_or_leaves_a_debt() {
    let engine = hosted(&limiting(stock("round_robin"), 1, sixty()));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut placed = engine.place(&sized(&members, 40)).expect("room");
    let (spent, kept) = stands(engine);
    about(spent, 40.0);
    assert_eq!(kept, 1, "the word stands until the end");
    placed.sent(Side::Single);
    assert_eq!(stands(engine).1, 1);
    // A prompt of ten tokens and an answer of five: 25 under the charge.
    placed.ended(Side::Single, good(10, 5));
    let (spent, kept) = stands(engine);
    about(spent, 15.0);
    assert_eq!(kept, 0, "the end took the word");
    drop(placed);
    about(stands(engine).0, 15.0);

    // Forty more fit the sixty now. The answer runs to a hundred tokens.
    let mut placed = engine.place(&sized(&members, 40)).expect("room again");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(40, 100));
    about(stands(engine).0, 155.0);
    // Ten tokens lack a hundred and five: as many seconds of refill.
    let refused = engine.place(&sized(&members, 10)).map(drop);
    let Err(Unplaced::Shed {
        emptied_by,
        retry_after_secs,
        ..
    }) = refused
    else {
        panic!("a budget in debt has no room: {refused:?}");
    };
    assert_eq!(emptied_by, "admission-limit");
    assert!(
        (95..=105).contains(&retry_after_secs),
        "{retry_after_secs} seconds"
    );
    assert_eq!(
        limits_of(engine),
        [([2, 1, 0, 0, 0], 1)],
        "an end counts no answer"
    );
}

/// A host that keeps its placement's side tells the request's end through
/// a handle of the request's guard, as a gateway's route does, and that
/// end trues the limit up. No stage of the stock document takes an
/// outcome: its limit of tokens alone asks the host for the end. So the
/// placement owes its events, the handle is full, and the counts stated
/// through it are the end's. The end is said once the guard and the handle
/// are gone.
#[test]
fn an_end_stated_through_the_guards_handle_trues_the_limit_up() {
    let engine = hosted(&limiting(stock("round_robin"), 1, sixty()));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let placement = engine.place(&sized(&members, 40)).expect("room");
    assert!(placement.owes_events(), "the limit asks for the end");
    let worker = Arc::clone(&placement.worker);
    let side = Box::new(placement.kept().sides().0);
    let placed = Placed::by_engine(worker, Some(side), None);
    assert!(placed.tells_end());
    let guard = placed.guard(None);
    let end = RequestEnd::of(&guard);
    assert!(!end.is_empty(), "a limit of tokens takes the end");
    // A prompt of ten tokens and an answer of five: 25 under the charge.
    end.add_tokens(10, 5);
    end.report(200, || true);
    let (spent, kept) = stands(engine);
    about(spent, 40.0);
    assert_eq!(kept, 1, "the end waits for the guard and the handle");
    drop((placed, guard, end));
    let (spent, kept) = stands(engine);
    about(spent, 15.0);
    assert_eq!(kept, 0, "the end took the word");
}

/// The charge stands at every other end. An end that failed keeps it, and
/// so does a good end that states neither count. A good end that states
/// its output and no prompt takes the output, and the prompt's charge
/// stands. A request given up ahead of its send keeps its charge, and so
/// does one given up behind it. Each takes the word: no record is left.
#[test]
fn an_end_that_is_not_good_or_states_no_count_keeps_the_charge() {
    let failed = Outcome {
        tokens_in: 10,
        tokens_out: 5,
        ..Outcome::reported(500, TransportClass::ServerError)
    };
    let ended = |outcome: Outcome| {
        after(move |mut placed| {
            placed.sent(Side::Single);
            placed.ended(Side::Single, outcome);
        })
    };
    let (spent, kept) = ended(failed);
    about(spent, 40.0);
    assert_eq!(kept, 0, "a failed end takes the word untrued");
    let (spent, kept) = ended(good(0, 0));
    about(spent, 40.0);
    assert_eq!(kept, 0);
    about(ended(good(0, 30)).0, 70.0);
    // The placement leaves at the closure's end, with no send said.
    let (spent, kept) = after(|_given_up| {});
    about(spent, 40.0);
    assert_eq!(kept, 0, "a release takes the word untrued");
    let (spent, kept) = after(|mut placed| placed.sent(Side::Single));
    about(spent, 40.0);
    assert_eq!(kept, 0, "and so does a send that is given up");
}

/// A pair is charged once and trued up once, at its decode side's end:
/// that side states the request's tokens. The prefill's end leaves the
/// word where it stands, under the pair's lease.
#[test]
fn a_pair_is_trued_up_at_its_decodes_end() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&limiting(presets, 1, sixty()));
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
    let request = PlaceRequest {
        body_tokens: 40,
        ..asked(None, 0, WorkerLists::Pair(lists))
    };
    let mut placed = engine.place(&request).expect("the budget has room");
    assert_eq!(stands(engine).1, 1, "one word a pair");
    placed.sent(Side::Prefill);
    placed.ended(Side::Prefill, good(10, 0));
    let (spent, kept) = stands(engine);
    about(spent, 40.0);
    assert_eq!(kept, 1, "the prefill states no token of the request");
    placed.sent(Side::Decode);
    placed.ended(Side::Decode, good(10, 5));
    let (spent, kept) = stands(engine);
    about(spent, 15.0);
    assert_eq!(kept, 0);
}

/// A lease that an earlier document issued is not trued up: its charge
/// stands as the request stated it. The counter crosses the pushed
/// document by its admission's name and its limit's place, and the word
/// of the charge went with the earlier document's engine.
#[test]
fn a_lease_of_an_earlier_document_keeps_its_charge() {
    let engine = hosted(&limiting(stock("round_robin"), 1, sixty()));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut placed = engine.place(&sized(&members, 40)).expect("room");
    placed.sent(Side::Single);
    let next = applied(&limiting(stock("round_robin"), 2, sixty()));
    engine.apply(next).expect("a number above the standing one");
    let (spent, kept) = stands(engine);
    about(spent, 40.0);
    assert_eq!(kept, 0, "the next document's engine keeps no word of it");
    placed.ended(Side::Single, good(10, 5));
    about(stands(engine).0, 40.0);
    // A request that the next document decides is trued up under it.
    let mut placed = engine.place(&sized(&members, 10)).expect("room");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(10, 20));
    about(stands(engine).0, 70.0);
}

/// A retry charges nothing, and takes the word made again where it names
/// a worker it tried: that attempt was placed, so it was charged. A retry
/// that states no size settles its output alone, and the first attempt's
/// charge stands for its prompt. A retry that names no worker follows a
/// refusal, which charged nothing: it takes no word, and its end is not
/// read.
#[test]
fn a_retry_that_names_a_tried_worker_is_trued_up_by_the_word_made_again() {
    let engine = hosted(&limiting(stock("round_robin"), 1, sixty()));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut failed = engine.place(&sized(&members, 40)).expect("room");
    let tried = [worker_id(&*failed.worker)];
    failed.sent(Side::Single);
    let unavailable = Outcome::reported(503, TransportClass::ServerError);
    failed.ended(Side::Single, unavailable);
    about(stands(engine).0, 40.0);

    let retry = PlaceRequest {
        attempt: 1,
        tried: &tried,
        ..sized(&members, 0)
    };
    let mut again = engine.place(&retry).expect("no limit judges a retry");
    assert!(
        !Arc::ptr_eq(&again.worker, &failed.worker),
        "the other worker"
    );
    assert_eq!(
        limits_of(engine),
        [([1, 0, 0, 0, 0], 1)],
        "a retry charges nothing"
    );
    let (spent, kept) = stands(engine);
    about(spent, 40.0);
    assert_eq!(kept, 1, "the word made again");
    again.sent(Side::Single);
    again.ended(Side::Single, good(50, 30));
    let (spent, kept) = stands(engine);
    about(spent, 70.0);
    assert_eq!(kept, 0);

    let unnamed = PlaceRequest {
        attempt: 1,
        ..sized(&members, 0)
    };
    let mut placed = engine.place(&unnamed).expect("no limit judges a retry");
    assert_eq!(stands(engine).1, 0, "no word for a retry behind a refusal");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(50, 30));
    about(stands(engine).0, 70.0);
}

/// A retry that states its size is never given tokens back, under the
/// document of its first attempt too: the engine is told nothing of that
/// attempt but the worker it tried. Its end under its size leaves the
/// first attempt's charge whole, and its end beyond its size takes the
/// rest.
#[test]
fn a_retry_is_given_nothing_back_and_pays_what_it_used_beyond_its_size() {
    let engine = hosted(&limiting(stock("round_robin"), 1, sixty()));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut failed = engine.place(&sized(&members, 40)).expect("room");
    let tried = [worker_id(&*failed.worker)];
    failed.sent(Side::Single);
    let unavailable = Outcome::reported(503, TransportClass::ServerError);
    failed.ended(Side::Single, unavailable);
    let retried = |end: Outcome| {
        let retry = PlaceRequest {
            attempt: 1,
            tried: &tried,
            ..sized(&members, 40)
        };
        let mut again = engine.place(&retry).expect("no limit judges a retry");
        again.sent(Side::Single);
        again.ended(Side::Single, end);
        stands(engine)
    };
    // A prompt of ten tokens and an answer of five: 25 under the size.
    let (spent, kept) = retried(good(10, 5));
    about(spent, 40.0);
    assert_eq!(kept, 0, "the end took the word");
    // A prompt of fifty tokens and an answer of ten: twenty beyond it.
    about(retried(good(50, 10)).0, 60.0);
}

/// A limit by tenant trues up its tenant's own counter: what a request
/// gives back is room for that tenant's next one.
#[test]
fn a_limit_by_tenant_trues_up_its_tenants_counter() {
    let limits = json!([{ "by": "tenant", "tokens_per_minute": 60, "mode": "enforce" }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |tenant: &'static str| {
        engine.place(&PlaceRequest {
            tenant: Some(tenant),
            ..sized(&members, 40)
        })
    };
    let mut first = place("a").expect("the tenant's budget has room");
    first.sent(Side::Single);
    assert!(place("a").is_err(), "forty of the tenant's sixty are spent");
    first.ended(Side::Single, good(10, 5));
    assert!(place("a").is_ok(), "twenty-five came back");
    assert!(place("b").is_ok(), "another tenant's budget is its own");
    assert_eq!(limits_of(engine), [([3, 1, 0, 0, 0], 2)]);
}

/// A retry's end gives back nothing that another request of its tenant
/// took. The table of a limit by tenant is full, so a new tenant's first
/// attempt passes uncounted, and fails. The upkeep drops the counters that
/// have filled again, and another request of the tenant is charged forty
/// of the tenant's sixty tokens. The retry names the worker it tried,
/// charges nothing, and ends at ten tokens and five. A retry's word takes
/// alone, so it is given nothing back: the other request's forty stand,
/// and thirty-five more do not fit.
#[test]
fn a_retry_behind_an_uncounted_pass_gives_back_nothing_of_another_requests_charge() {
    let limits = json!([{ "by": "tenant", "tokens_per_minute": 60, "mode": "enforce" }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let of_late = |body_tokens: u32| PlaceRequest {
        tenant: Some("late"),
        ..sized(&members, body_tokens)
    };
    // As many other tenants as the table counts took one token each, at
    // the clock's zero.
    let full = u64::try_from(TENANTS).expect("a count that fits");
    {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        let limit = &admitted.expect("an admission is on").limits_of(0)[0];
        for other in 1..=full {
            let other = other.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            assert_eq!(limit.charge(other, 1, 0, |_| ()), Answer::Passed);
        }
    }
    let first = engine.place(&of_late(40));
    let mut failed = first.expect("a full table judges no new tenant");
    assert_eq!(
        limits_of(engine),
        [([full, 0, 0, 0, 1], TENANTS)],
        "the first attempt passed uncounted"
    );
    let tried = [worker_id(&*failed.worker)];
    failed.sent(Side::Single);
    let unavailable = Outcome::reported(503, TransportClass::ServerError);
    failed.ended(Side::Single, unavailable);
    engine.admitted_swept(Instant::now() + Duration::from_secs(120));
    assert_eq!(limits_of(engine)[0].1, 0, "every counter has filled again");

    let other = engine.place(&of_late(40));
    let _other = other.expect("the tenant's whole budget");
    let retry = PlaceRequest {
        attempt: 1,
        tried: &tried,
        ..of_late(40)
    };
    let mut again = engine.place(&retry).expect("no limit judges a retry");
    again.sent(Side::Single);
    again.ended(Side::Single, good(10, 5));
    let refused = engine.place(&of_late(35)).map(drop);
    assert!(refused.is_err(), "forty of the sixty stand: {refused:?}");
    assert_eq!(limits_of(engine), [([full + 1, 1, 0, 0, 1], 1)]);
}

/// A retry's end gives back nothing from a limit that began to count
/// tokens behind its first attempt. That attempt stood under a document
/// that limits requests alone, and failed. A push states an amount of
/// tokens at the limit's place, and another request takes forty of its
/// sixty. The retry names the worker it tried, charges nothing, and ends
/// at ten tokens and five. No limit of tokens charged its request, so
/// nothing comes back: the other request's forty stand.
#[test]
fn a_retry_gets_nothing_back_from_a_limit_of_tokens_that_a_push_brought() {
    let requests = json!([{ "by": "admission", "requests_per_minute": 600, "mode": "enforce" }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, requests));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut failed = engine.place(&sized(&members, 40)).expect("room");
    let tried = [worker_id(&*failed.worker)];
    failed.sent(Side::Single);
    let unavailable = Outcome::reported(503, TransportClass::ServerError);
    failed.ended(Side::Single, unavailable);

    let next = applied(&limiting(stock("round_robin"), 2, sixty()));
    engine.apply(next).expect("a number above the standing one");
    let _other = engine.place(&sized(&members, 40)).expect("room");
    about(stands(engine).0, 40.0);
    let retry = PlaceRequest {
        attempt: 1,
        tried: &tried,
        ..sized(&members, 40)
    };
    let mut again = engine.place(&retry).expect("no limit judges a retry");
    again.sent(Side::Single);
    again.ended(Side::Single, good(10, 5));
    about(stands(engine).0, 40.0);
}

/// A request that is charged and placed nowhere keeps its charge and
/// leaves no record: no lease is issued for it, so no word would end one.
#[test]
fn a_request_that_is_charged_and_placed_nowhere_leaves_no_record() {
    let engine = hosted(&limiting(stock("round_robin"), 1, sixty()));
    let list = pool(2);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let unplaced = engine.place(&sized(&members, 40)).map(drop);
    assert!(unplaced.is_err(), "no worker is ready: {unplaced:?}");
    let (spent, kept) = stands(engine);
    about(spent, 40.0);
    assert_eq!(kept, 0);
}

/// A document says once, where it is applied, whether a limit of an
/// admission that is on counts tokens. Under one that does, each request
/// keeps the word of its charge while it is out. Under a limit of requests
/// alone no word is kept, and the engine reads no end.
#[test]
fn a_document_that_states_no_limit_of_tokens_keeps_no_word() {
    let out = |limits: Value| {
        let engine = hosted(&limiting(stock("round_robin"), 1, limits));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let mut placed = engine.place(&sized(&members, 40)).expect("room");
        placed.sent(Side::Single);
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        let kept = charged(admitted.expect("an admission is on"));
        placed.ended(Side::Single, good(10, 5));
        (document.settles, kept)
    };
    let requests = json!([{ "by": "admission", "requests_per_minute": 60, "mode": "enforce" }]);
    assert_eq!(out(requests), (false, 0));
    assert_eq!(out(sixty()), (true, 1));
}

/// A place that one pick or one draw decides but for a limit takes no
/// such road under a limit of tokens: the pick of a request that a limit
/// of tokens charges takes a lease, whose end trues it up. So no charged
/// pick and no charged draw stands, the request is made, and the word of
/// its charge is kept behind its whole decision. The placing call still
/// asks a place first where one pick decides every single place: the pick
/// ahead names no charged place. Where a draw decides, it asks a decision
/// first.
#[test]
fn a_place_under_a_limit_of_tokens_takes_its_whole_decision() {
    let firsts = [SingleFirst::Place, SingleFirst::Decision];
    for (stage, first) in ["round_robin", "power_of_two"].into_iter().zip(firsts) {
        let engine = hosted(&limiting(stock(stage), 1, sixty()));
        let document = engine.in_force();
        assert!(document.settles, "{stage}");
        assert!(
            !document.first_ask.picks_charged && !document.first_ask.draws_charged,
            "{stage}"
        );
        assert_eq!(document.single_first, first, "{stage}");
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let mut placed = engine.place(&sized(&members, 40)).expect("room");
        assert_eq!(stands(engine).1, 1, "{stage}: the word is kept");
        placed.sent(Side::Single);
        placed.ended(Side::Single, good(10, 5));
        let (spent, kept) = stands(engine);
        about(spent, 15.0);
        assert_eq!(kept, 0, "{stage}: the end took the word");
    }
}

/// Beside a place of another kind the decision's pass picks a charged
/// place ahead of its request's making, under a limit of requests
/// (`a_plain_request_under_a_limit_alone_is_picked_and_charged`). Under a
/// limit of tokens it notes no such pick, beside a place whose stage takes
/// a word on a lease too: the charge ahead of a pick keeps no word. So
/// the request is made, the word of its charge is kept behind its whole
/// decision, and its end trues the limit up.
#[test]
fn a_charged_place_beside_another_is_made_and_trued_up_under_a_limit_of_tokens() {
    for document in [mixed(sixty()), heard(sixty())] {
        let engine = hosted(&document);
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let mut placed = engine.place(&sized(&members, 40)).expect("room");
        // The charged binding stands second, behind the other place's.
        assert_eq!(stands_at(engine, 1).1, 1, "the word is kept");
        placed.sent(Side::Single);
        placed.ended(Side::Single, good(10, 5));
        let (spent, kept) = stands_at(engine, 1);
        about(spent, 15.0);
        assert_eq!(kept, 0, "the end took the word");
        let in_force = engine.in_force();
        assert!(in_force.settles);
        let words = (
            in_force.first_ask.picks_charged,
            in_force.first_ask.notes_charged,
        );
        assert_eq!(words, (false, false), "no charged pick, noted or not");
    }
}

/// No limit charges a request whose binding names no admission, so no end
/// trues it up. Under a spec of two bindings that one pick decides, where
/// the second names a limit of tokens, a request of the first keeps its
/// bare place by the pick ahead, as under no limit of tokens: no request
/// is made, no lease is issued and no word is kept. A request of the
/// second takes its whole decision and a lease.
#[test]
fn a_binding_that_names_no_admission_keeps_its_bare_place_under_a_limit_of_tokens() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"turns":{"filter":["healthy","not-overloaded","not-tried"],
          "pick":"round-robin"}},
        "admissions":{"batch":{
          "rate_limits":[{"by":"admission","tokens_per_minute":600}]}},
        "bindings":[
          {"match":{"model":"free"},"profile":"turns"},
          {"match":{"model":"*"},"profile":"turns","admission":"batch"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = hosted(&document);
    let in_force = engine.in_force();
    assert!(in_force.settles && !in_force.leases_or_samples);
    assert_eq!(in_force.single_first, SingleFirst::Place);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    let judged = || {
        let own = engine.loaded().members_of(members.lent());
        own.load_limits[0].get().is_some()
    };
    // The words the engine keeps of its requests' charges.
    let words = || {
        let admitted = in_force.spec.engine().admitted();
        charged(admitted.expect("an admission is on"))
    };
    for _ in 0..3 {
        let free = engine.place(&PlaceRequest::of("free", lists));
        let free = free.expect("a placement");
        assert!(!free.owes_events(), "a bare place holds no lease");
        drop(free);
    }
    assert!(!judged(), "no whole decision ran over the list");
    assert_eq!(words(), 0, "no word is kept for a bare place");
    let charged = engine.place(&PlaceRequest::of(MODEL, lists));
    let charged = charged.expect("a placement");
    assert!(
        charged.owes_events(),
        "a charged request's pick takes a lease"
    );
    assert!(judged(), "a charged request is made");
    assert_eq!(words(), 1);
    drop(charged);
    assert_eq!(words(), 0, "its release took the word");
    assert_eq!(limits_of(engine), [([1, 0, 0, 0, 0], 1)]);
}

const ONE_PICK: &str = "one pick of the picker `round-robin`";
const LABELLED_PICK: &str = "one pick of the picker `round-robin` among the workers that carry \
                             its binding's labels";
const DRAW: &str =
    "the workers that the picker `round-robin` draws, in a list of 16 workers or more";
const LABELLED_PASS: &str = "every worker that carries its binding's labels";

#[track_caller]
fn check_pick(host: &'static InProcess, model: &str, profile: &str, expected: &str) {
    let members = PublishedList::new(Arc::new([
        carrying(0, &[]),
        carrying(1, &[("tier", "gold")]),
    ]));
    let request = PlaceRequest {
        model,
        ..asked(None, 0, WorkerLists::Single(members.lent()))
    };
    drop(host.place(&request).expect("a placement"));
    let document = host.in_force();
    let spec = &document.spec;
    let said = spec.worker_reads().to_string();
    let label = format!("- {profile}, single: ");
    let mut rows = said.lines().filter_map(|row| row.strip_prefix(&label));
    let row = rows.next().expect("the binding's profile has a row");
    assert!(rows.next().is_none(), "{said}");
    // On two workers a draw falls back to a whole decision, which reads the list's load limits.
    let own = host.loaded().members_of(members.lent());
    assert_eq!(
        row.starts_with(ONE_PICK),
        own.load_limits[0].get().is_none(),
        "{model} under {:?}: {row}",
        document.single_first
    );
    assert!(row.starts_with(expected), "{model}: {row}");
}

#[test]
fn the_engines_rows_of_a_charged_place_follow_its_limit() {
    let requests = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    let plain = limiting(stock("round_robin"), 1, requests.clone());
    let tokens = limiting(stock("round_robin"), 1, sixty());
    let mut sampled = plain.clone();
    sampled.explain.sample = 1;
    let cases = [
        (plain, ONE_PICK, LABELLED_PICK),
        (tokens, DRAW, LABELLED_PASS),
        (sampled, DRAW, LABELLED_PASS),
        (heard(requests), ONE_PICK, LABELLED_PASS),
    ];
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities()
        .holding_labels();
    for (mut document, charged, labelled) in cases {
        let turns = document.profiles["round_robin"].clone();
        document.profiles.insert("gold".into(), turns);
        let mut gold = document
            .bindings
            .last()
            .cloned()
            .expect("a charged binding");
        gold.matcher.model = "gold".into();
        gold.profile = Some("gold".into());
        gold.labels = vec!["tier=gold".into()];
        document.view.labels.clone_from(&gold.labels);
        document.bindings.insert(0, gold);

        let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
        let host = hosted_as(applied.expect("the document validates"));
        check_pick(host, MODEL, "round_robin", charged);
        check_pick(host, "gold", "gold", labelled);
    }
}

#[test]
fn a_charged_pick_depends_on_what_the_placing_call_asks_first() {
    let mut counted = capped_beside_a_load_limit();
    let mut free = counted.bindings[0].clone();
    free.matcher.model = "free".into();
    free.admission = None;
    let turns = counted.profiles["round_robin"].clone();
    counted.profiles.insert("limited".into(), turns);
    counted.bindings[0].profile = Some("limited".into());

    let mut owing = counted.clone();
    owing.bindings.insert(0, free);
    let mut target = owing.clone();
    target.view.routing_key = stock("consistent_hashing").view.routing_key;
    for (document, first, expected) in [
        (counted, SingleFirst::Decision, ONE_PICK),
        (owing, SingleFirst::Owing, DRAW),
        (target, SingleFirst::Target, ONE_PICK),
    ] {
        let host = hosted(&document);
        let in_force = host.in_force();
        assert_eq!(in_force.single_first, first);
        assert!(in_force.first_ask.notes_charged);
        check_pick(host, "plain", "limited", expected);
    }
}
