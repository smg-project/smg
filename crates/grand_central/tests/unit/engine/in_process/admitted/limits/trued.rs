//! For a first attempt placed under the same spec through completion, the engine keeps the
//! token charge under the lease. A successful end reporting both counts settles the charging
//! limits against actual prompt and output tokens. Unused tokens return to the budget.
//! Debt can block requests until refill. Held requests: `in_process/hold/limits`; the
//! counters: `framework/limits` (in `tests/unit/engine`).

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

fn sixty() -> Value {
    json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }])
}

fn good(tokens_in: u32, tokens_out: u32) -> Outcome {
    Outcome {
        tokens_in,
        tokens_out,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

fn stands(engine: &InProcess) -> (f64, usize) {
    stands_at(engine, 0)
}

/// For a binding naming `batch`, return tokens spent by its first limit and the number of
/// charge records the engine holds.
fn stands_at(engine: &InProcess, binding: u32) -> (f64, usize) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let admitted = admitted.expect("an admission is on");
    let spent = admitted.limits_of(binding)[0].spent(0);
    (spent.expect("a limit by admission"), charged(admitted))
}

/// Allow five seconds of refill on the engine clock at one token per second.
#[track_caller]
fn about(spent: f64, tokens: f64) {
    let stands = (tokens - 5.0..=tokens).contains(&spent);
    assert!(stands, "{spent} tokens are spent, not about {tokens}");
}

fn sized(members: &PublishedList, body_tokens: u32) -> PlaceRequest<'_> {
    PlaceRequest {
        body_tokens,
        ..asked(None, 0, WorkerLists::Single(members.lent()))
    }
}

fn after(ends: impl FnOnce(Placement<'_>)) -> (f64, usize) {
    let engine = hosted(&limiting(stock("round_robin"), 1, sixty()));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let placed = engine.place(&sized(&members, 40));
    ends(placed.expect("the budget has room"));
    stands(engine)
}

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
    placed.ended(Side::Single, good(10, 5));
    let (spent, kept) = stands(engine);
    about(spent, 15.0);
    assert_eq!(kept, 0, "the end took the word");
    drop(placed);
    about(stands(engine).0, 15.0);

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

/// Here only the token limit needs the outcome. As on a gateway route, the guard and its
/// handle must both drop before the reported counts settle the charge.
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

/// Failure, release before or after dispatch, or success with neither count leaves the charge
/// but clears the record. Success with output alone adds it to the original prompt charge.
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
    let (spent, kept) = after(|_given_up| {});
    about(spent, 40.0);
    assert_eq!(kept, 0, "a release takes the word untrued");
    let (spent, kept) = after(|mut placed| placed.sent(Side::Single));
    about(spent, 40.0);
    assert_eq!(kept, 0, "and so does a send that is given up");
}

/// Decode reports the pair's usage, so prefill completion must leave the charge record intact.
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

/// With the same admission name, position and key, the counter survives this push. The charge
/// record stays with the old engine, so its lease cannot adjust the new spec's counter.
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
    let mut placed = engine.place(&sized(&members, 10)).expect("room");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(10, 20));
    about(stands(engine).0, 70.0);
}

/// A retry naming a tried worker gets a new record. Without a stated size it settles only
/// output. No tried worker signals a refusal, so the retry gets no record.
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

/// Even under the same spec, a tried worker alone cannot prove the original charge. A sized
/// retry with that record pays for usage above its size but gets no refund below it.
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
    let (spent, kept) = retried(good(10, 5));
    about(spent, 40.0);
    assert_eq!(kept, 0, "the end took the word");
    about(retried(good(50, 10)).0, 60.0);
}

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

/// A full table lets a new tenant pass uncounted. After a sweep drops refilled counters,
/// the tenant's new counter reflects another request.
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
    // Each of the other tenants spends one token at clock zero.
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

/// The first attempt spent only a request. The new token budget holds another request's charge.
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

/// An unplaced request here gets no lease to clear a charge record. The charge still stands.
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

/// Applying the spec sets `settles` for active token limits. Request limits alone need no end.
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

/// With the stock rotation here, the call still tries `Place` first because one pick would
/// otherwise suffice for every single place. The token charge requires a whole decision.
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

/// Charging ahead of a pick would lose the record, even if another stage takes lease events.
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
