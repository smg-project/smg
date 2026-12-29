use std::{cell::Cell, time::Duration};

use smg_worker::identity::basic::Worker;

use super::{
    super::{
        put_out::{put_out, putting_out},
        validated, FIRST, MODEL,
    },
    *,
};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        decision::LimitAmount,
        framework::{
            admission::booked::tests::charged as kept_words,
            limits::{Answer, TENANTS},
        },
        in_process::tickets::Rooms,
    },
    stages::registry::StageRegistry,
    tracking::lease::{Outcome, TransportClass, DISPATCH_TTL},
};

fn sixty(document: PolicySpec, load_limits: Value, queue_size: u16) -> PolicySpec {
    let mut document = holding(document, 1, load_limits, queue_size);
    let limits = json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    document
}

fn good(tokens_in: u32, tokens_out: u32) -> Outcome {
    Outcome {
        tokens_in,
        tokens_out,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

/// Allow five seconds of refill on the engine clock.
#[track_caller]
fn spent(engine: &InProcess, tokens: f64) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let limits = admitted.expect("an admission is on").limits_of(0);
    let spent = limits[0].spent(0).expect("a limit by admission");
    let stands = (tokens - 5.0..=tokens).contains(&spent);
    assert!(stands, "{spent} tokens are spent, not about {tokens}");
}

/// Booked parts and requests with a retained charge word, respectively.
fn kept(engine: &InProcess) -> (usize, usize) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    (
        held(engine).1,
        kept_words(admitted.expect("an admission is on")),
    )
}

#[test]
fn a_held_request_keeps_its_part_and_its_charge_under_one_key() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&sixty(stock("round_robin"), load_limits, 8));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |body_tokens: u32| {
        engine.place(&PlaceRequest {
            body_tokens,
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
    };
    let mut placed = place(40).expect("room on the load limit and in the budget");
    assert_eq!(kept(engine), (1, 1), "the part and the word");
    placed.sent(Side::Single);
    assert_eq!(
        (held(engine).0, kept(engine)),
        (vec![1.0], (0, 1)),
        "the send ends the booking, and the word stands"
    );
    placed.ended(Side::Single, good(10, 5));
    assert_eq!(kept(engine), (0, 0), "the end takes the word");
    spent(engine, 15.0);

    let given_up = place(10).expect("room on the load limit and in the budget");
    assert_eq!((held(engine).0, kept(engine)), (vec![2.0], (1, 1)));
    drop(given_up);
    assert_eq!(
        (held(engine).0, kept(engine)),
        (vec![1.0], (0, 0)),
        "one release ends both"
    );
    spent(engine, 25.0);
}

#[tokio::test]
async fn a_tickets_turn_is_trued_up_by_the_word_made_again() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&sixty(stock("round_robin"), load_limits, 1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |body_tokens: u32, ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            body_tokens,
            ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };
    let fitted: Vec<_> = (0..2).map(|_| place(5, None).expect("room")).collect();
    assert_eq!(kept(engine), (2, 2));
    let waits = place(20, None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    let full = place(5, None).map(|_| ());
    assert!(
        matches!(
            full,
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                ..
            })
        ),
        "the admission holds one ticket: {full:?}"
    );
    assert_eq!(kept(engine), (2, 2), "a ticket and a shed leave no word");
    spent(engine, 35.0);

    drop(fitted);
    assert_eq!(kept(engine), (0, 0));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let mut placed = place(20, Some(ticket)).expect("its turn came");
    assert_eq!(charged(engine), 4, "a ticket's turn charges nothing");
    assert_eq!(
        kept(engine),
        (1, 1),
        "the turn's booking, and the word made again"
    );
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(20, 60));
    assert_eq!(kept(engine), (0, 0));
    spent(engine, 95.0);
}

async fn turned_and_ended(pushed: bool, end: Outcome) -> &'static InProcess {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&sixty(stock("round_robin"), load_limits.clone(), 1));
    freeze(engine);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |body_tokens: u32, ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            body_tokens,
            ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };
    let fitted: Vec<_> = (0..2).map(|_| place(5, None).expect("room")).collect();
    let waits = place(20, None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    if pushed {
        let mut next = sixty(stock("round_robin"), load_limits, 1);
        next.generation = 2;
        let applied = engine.apply(validated(&next));
        applied.expect("a number above the standing");
    }
    drop(fitted);
    engine.sweep(Instant::now());
    let turned = tokio::time::timeout(Duration::from_secs(5), engine.turn(ticket));
    assert_eq!(turned.await.ok(), Some(Turn::Now), "its turn came");
    let mut placed = place(20, Some(ticket)).expect("its turn came");
    placed.sent(Side::Single);
    placed.ended(Side::Single, end);
    assert_eq!(kept(engine), (0, 0));
    engine
}

#[tokio::test]
async fn a_ticket_that_waited_across_a_push_refunds_a_carried_over_limit() {
    for pushed in [false, true] {
        for (end, tokens) in [(good(5, 5), 20.0), (good(20, 10), 40.0)] {
            spent_at(turned_and_ended(pushed, end).await, 0, 0, tokens);
        }
    }
}

#[tokio::test]
async fn a_put_back_of_a_ticket_that_waited_across_a_push_is_given_nothing_back() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let document = |number: u64| {
        let mut document = putting_out(sixty(stock("round_robin"), load_limits.clone(), 4));
        document.generation = number;
        document
    };
    let engine = hosted(&document(1));
    let issued_under = Rooms::number(&*engine.in_force());
    let members = PublishedList::new(pool(2));
    let asked = |priority: i32, body_tokens: u32, ticket: Option<Ticket>| PlaceRequest {
        body_tokens,
        ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
    };
    let place = |priority: i32, body_tokens: u32, ticket: Option<Ticket>| {
        let request = asked(priority, body_tokens, ticket);
        engine.preemptible(|| engine.place(&request))
    };
    let fitted: Vec<_> = (0..2).map(|_| place(-100, 5, None)).collect();
    let [opens, ticket] = [5, 20].map(|body_tokens| {
        let (waits, _) = place(-100, body_tokens, None);
        let Err(Unplaced::Held(ticket)) = waits.map(|_| ()) else {
            panic!("the load limit is full: the request takes a ticket");
        };
        ticket
    });
    let pushed = engine.apply(validated(&document(2)));
    pushed.expect("a number above the standing");
    assert_ne!(Rooms::number(&*engine.in_force()), issued_under);
    drop(fitted);

    // The new load limits count no workers until a request asks for a list. The first turn
    // therefore books nothing and leaves no listing. Its request lets the next turn book room.
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(opens).await, Turn::Now);
    let (opened, unlisted) = place(-100, 5, Some(opens));
    assert!(unlisted.is_none(), "a turn with nothing booked");
    drop(opened.expect("its turn came"));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let (turned, turned_wait) = place(-100, 20, Some(ticket));
    let turned = turned.expect("its turn came");
    let turned_wait = turned_wait.expect("listed where it takes its turn up");
    let plain = asked(-100, 5, None);
    let plain = engine.place(&plain).expect("room");
    let (arrival, _) = place(-5, 5, None);
    let Err(Unplaced::Held(arrived)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    let Some(Unplaced::Held(back)) = put_out(&turned_wait) else {
        panic!("the request that took its turn up is put back");
    };

    let turn = engine.turn(back);
    drop((turned, turned_wait));
    assert_eq!(engine.turn(arrived).await, Turn::Now);
    let (arrival, _) = place(-5, 5, Some(arrived));
    drop(arrival.expect("its turn came"));
    engine.sweep(Instant::now());
    assert_eq!(turn.await, Turn::Now);
    assert_eq!(
        engine.tickets.turned_under(back.id, MODEL, FIRST),
        Some(issued_under),
        "the document that issued its first ticket"
    );
    let (again, _) = place(-100, 20, Some(back));
    let mut again = again.expect("its turn came");
    again.sent(Side::Single);
    again.ended(Side::Single, good(5, 5));
    spent(engine, 45.0);
    drop(plain);
}

#[tokio::test]
async fn a_request_put_out_at_its_good_end_is_trued_up_once() {
    use crate::engine::in_process::tickets::tests::at_the_file;

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Host {
        EndsFirst,
        EndsUncounted,
        AsksFirst,
        Keeps,
    }
    let hosts = [
        Host::EndsFirst,
        Host::EndsUncounted,
        Host::AsksFirst,
        Host::Keeps,
    ];
    let played = hosts
        .into_iter()
        .flat_map(|host| [(host, (5, 5)), (host, (30, 10))])
        .flat_map(|(host, end)| [(host, end, false), (host, end, true)])
        .filter(|&(host, _, swept)| !swept || host != Host::Keeps);
    for (host, (tokens_in, tokens_out), swept) in played {
        // The two other requests cost ten tokens. The 30-token charge tests refunds and overruns.
        let once = 10.0 + f64::from(tokens_in + tokens_out);
        let load_limits =
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
        let engine = hosted(&putting_out(sixty(stock("round_robin"), load_limits, 4)));
        freeze(engine);
        let members = PublishedList::new(pool(2));
        let place = |priority: i32, body_tokens: u32, ticket: Option<Ticket>| {
            let request = PlaceRequest {
                body_tokens,
                ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
            };
            engine.preemptible(|| engine.place(&request))
        };
        let (stays, stays_wait) = place(-100, 5, None);
        let (out, out_wait) = place(-100, 30, None);
        let mut out = out.expect("room");
        let out_wait = out_wait.expect("a band under the queue is listed");
        out.sent(Side::Single);
        let (arrival, _) = place(-5, 5, None);
        let Err(Unplaced::Held(arrived)) = arrival.map(|_| ()) else {
            panic!("the load limit is full: the arrival takes a ticket");
        };
        spent_at(engine, 0, 0, 40.0);

        let asked = (host == Host::AsksFirst).then(|| put_out(&out_wait));
        let stated = if host == Host::EndsUncounted {
            good(0, 0)
        } else {
            good(tokens_in, tokens_out)
        };
        out.ended(Side::Single, stated);
        assert!(!out_wait.first_byte(), "an arrival put it out first");
        let trued = matches!(host, Host::EndsFirst | Host::Keeps);
        let stands = if trued { once } else { 40.0 };
        spent_at(engine, 0, 0, stands);
        if host == Host::Keeps {
            drop(out_wait);
            spent_at(engine, 0, 0, once);
            continue;
        }
        let back = asked.unwrap_or_else(|| put_out(&out_wait));
        let Some(Unplaced::Held(back)) = back else {
            panic!("a request that sent no byte is put back: {host:?}");
        };
        let turn = engine.turn(back);
        drop(out_wait);
        assert_eq!(engine.turn(arrived).await, Turn::Now);
        let (arrival, _) = place(-5, 5, Some(arrived));
        drop(arrival.expect("its turn came"));

        engine.sweep(Instant::now());
        assert_eq!(turn.await, Turn::Now);
        let back = if swept {
            let mut sends = Vec::new();
            for worker in members.workers().iter() {
                let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
                let unqueued = PlaceRequest {
                    admits: Some(&admits),
                    ..request(0, 0, None, WorkerLists::Single(members.lent()))
                };
                for _ in 0..2 {
                    let mut send = engine.place(&unqueued).expect("no queue holds it").kept();
                    send.sent(Side::Single);
                    sends.push(send);
                }
            }
            at_the_file(move || engine.sweep(Instant::now() + DISPATCH_TTL));
            let (waits, _) = place(-100, 30, Some(back));
            let Err(Unplaced::Held(next)) = waits.map(|_| ()) else {
                panic!("the workers took other sends since its turn came: {host:?}");
            };
            assert_ne!(next.id, back.id, "the sweep took its ticket: {host:?}");
            spent_at(engine, 0, 0, stands);
            drop(sends);
            engine.sweep(Instant::now());
            assert_eq!(engine.turn(next).await, Turn::Now);
            next
        } else {
            back
        };
        let (again, _) = place(-100, 30, Some(back));
        let mut again = again.expect("its turn came");
        again.sent(Side::Single);
        again.ended(Side::Single, good(tokens_in, tokens_out));
        spent_at(engine, 0, 0, once);
        drop((stays, stays_wait, out));
    }
}

#[test]
fn a_put_back_that_files_no_ticket_leaves_the_charge_to_its_own_end() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&putting_out(sixty(stock("round_robin"), load_limits, 4)));
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, body_tokens: u32| {
        let request = PlaceRequest {
            body_tokens,
            ..request(priority, 0, None, WorkerLists::Single(members.lent()))
        };
        engine.preemptible(|| engine.place(&request))
    };
    let (stays, stays_wait) = place(-100, 5);
    let (out, out_wait) = place(-100, 30);
    let mut out = out.expect("room");
    let out_wait = out_wait.expect("a band under the queue is listed");
    out.sent(Side::Single);
    let (arrival, _) = place(-5, 5);
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "the load limit is full: the arrival takes a ticket"
    );
    spent(engine, 40.0);

    engine.tickets.close(&*engine.in_force(), Instant::now());
    let refused = put_out(&out_wait).expect("an arrival put it out");
    assert!(
        !matches!(refused, Unplaced::Held(_)),
        "a closed hold files no ticket: {refused:?}"
    );
    out.ended(Side::Single, good(5, 5));
    spent(engine, 20.0);
    drop((stays, stays_wait, out, out_wait));
}

#[tokio::test]
async fn a_put_back_that_no_limit_charged_states_the_document_that_listed_it() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
    let mut elsewhere = document.bindings[0].clone();
    elsewhere.matcher.model = "elsewhere".into();
    document.bindings.insert(0, elsewhere);
    let limits = json!({
        "rate_limits": [{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }],
    });
    let limits: Admission = serde_json::from_value(limits).expect("a well-formed admission");
    document.admissions.insert("limited".to_owned(), limits);
    document.bindings[0].admission = Some("limited".to_owned());
    let engine = hosted(&document);
    let listed_under = Rooms::number(&*engine.in_force());
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = PlaceRequest {
            body_tokens: 30,
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        };
        engine.preemptible(|| engine.place(&request))
    };
    let (stays, stays_wait) = place(-100, None);
    let (out, out_wait) = place(-100, None);
    let mut out = out.expect("room");
    let out_wait = out_wait.expect("a band under the queue is listed");
    out.sent(Side::Single);
    let (arrival, _) = place(-5, None);
    let Err(Unplaced::Held(arrived)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };

    out.ended(Side::Single, good(5, 5));
    let Some(Unplaced::Held(back)) = put_out(&out_wait) else {
        panic!("a request that sent no byte is put back");
    };
    let turn = engine.turn(back);
    drop(out_wait);
    assert_eq!(engine.turn(arrived).await, Turn::Now);
    let (arrival, _) = place(-5, Some(arrived));
    drop(arrival.expect("its turn came"));
    engine.sweep(Instant::now());
    assert_eq!(turn.await, Turn::Now);
    assert_eq!(
        engine.tickets.turned_under(back.id, MODEL, FIRST),
        Some(listed_under),
        "the document that listed the request, and no word of a charge"
    );
    drop((stays, stays_wait, out));
}

#[tokio::test]
async fn a_tickets_turn_behind_an_uncounted_pass_gives_back_nothing_of_another_requests_charge() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = holding(stock("round_robin"), 1, load_limits, 1);
    let limits = json!([{ "by": "tenant", "tokens_per_minute": 60, "mode": "enforce" }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |tenant: Option<&'static str>, priority: i32, ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            tenant,
            body_tokens: 40,
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };
    let fitted: Vec<_> = ["fill-a", "fill-b"]
        .into_iter()
        .map(|who| place(Some(who), -100, None).expect("room"))
        .collect();
    {
        let in_force = engine.in_force();
        let admitted = in_force.spec.engine().admitted();
        let limit = &admitted.expect("an admission is on").limits_of(0)[0];
        for other in 1..=u64::try_from(TENANTS - 2).expect("a count that fits") {
            let other = other.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            assert_eq!(limit.charge(other, 1, 0, |_| ()), Answer::Passed);
        }
    }
    let waits = place(Some("late"), -100, None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("a full table judges no new tenant, and the load limit is full: {waits:?}");
    };
    engine.admitted_swept(Instant::now() + Duration::from_secs(120));
    let other = place(Some("late"), 0, None);
    let _other = other.expect("the tenant's budget, in a band that is not held");
    drop(fitted);
    engine.sweep(Instant::now());
    let turned = tokio::time::timeout(Duration::from_secs(5), engine.turn(ticket));
    assert_eq!(turned.await.ok(), Some(Turn::Now), "its turn came");
    let mut placed = place(Some("late"), -100, Some(ticket)).expect("its turn came");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(10, 5));
    let refused = place(Some("late"), 0, None).map(|_| ());
    assert!(refused.is_err(), "forty of the sixty stand: {refused:?}");
}

#[test]
fn a_calls_later_ask_is_trued_up_by_the_word_made_again() {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = in_order(sixty(stock("random"), load_limits, 8));
    let list = pool(14);
    for worker in &list[..8] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    for priority in [-100, 0] {
        let request = PlaceRequest {
            body_tokens: 20,
            ..request(priority, 0, None, WorkerLists::Single(members.lent()))
        };
        let mut placed = engine.place(&request).expect("a placement");
        assert!(
            Arc::ptr_eq(&placed.worker, &list[8]),
            "the third decision's first target"
        );
        assert_eq!(
            kept(engine),
            (0, 1),
            "the picks given up left no word, and the pick that stands keeps one: band {priority}"
        );
        placed.sent(Side::Single);
        placed.ended(Side::Single, good(5, 5));
        assert_eq!(kept(engine), (0, 0), "band {priority}");
    }
    assert_eq!(charged(engine), 2, "one charge a call");
    spent(engine, 20.0);
}

#[test]
fn a_later_decodes_word_waits_for_its_own_end_or_leaves_with_its_prefill() {
    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = sixty(presets, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&document);
    let sides: &'static Sides = Box::leak(Box::new(Sides::two()));
    let request = |priority: i32| PlaceRequest {
        priority,
        body_tokens: 5,
        ..sides.request(true)
    };
    let held_band = request(-100);

    let mut sent = engine.place(&held_band).expect("room");
    assert!(sent.decode_chosen(), "the decode is decided later");
    assert_eq!(kept(engine), (1, 1), "both parts book, and one word");
    sent.sent(Side::Prefill);
    sent.sent(Side::Decode);
    sent.ended(Side::Prefill, good(5, 0));
    assert_eq!(kept(engine), (0, 1), "the word waits for the decode's end");
    sent.ended(Side::Decode, good(5, 3));
    assert_eq!(kept(engine), (0, 0));
    spent(engine, 8.0);

    for (priority, booked, stands) in [(-100, 1, 16.0), (0, 0, 24.0)] {
        let asking = request(priority);
        let mut asked = engine.place(&asking).expect("room");
        assert_eq!(kept(engine), (booked, 1), "band {priority}");
        asked.sent(Side::Prefill);
        assert_eq!(asked.decode_again(&asking), Ok(()));
        asked.ended(Side::Prefill, good(5, 0));
        assert_eq!(
            kept(engine),
            (0, 1),
            "the word waits for the decode's end: band {priority}"
        );
        asked.sent(Side::Decode);
        asked.ended(Side::Decode, good(5, 3));
        assert_eq!(kept(engine), (0, 0), "band {priority}");
        spent(engine, stands);
    }

    let mut ended = engine.place(&held_band).expect("room");
    ended.sent(Side::Prefill);
    assert_eq!(kept(engine), (1, 1), "the chosen decode books on");
    ended.ended(Side::Prefill, good(5, 0));
    assert_eq!(kept(engine), (0, 0), "the prefill's end takes the word");
    drop(ended);
    spent(engine, 29.0);

    let (mut prefill, decode) = engine.place(&held_band).expect("room").sides();
    prefill.sent();
    drop(decode.expect("a pair's second side"));
    assert_eq!(kept(engine), (1, 1), "no word was said of the decode");
    drop(prefill);
    assert_eq!(kept(engine), (0, 0), "the prefill's end takes the word");
    spent(engine, 34.0);
}

#[test]
fn a_decode_call_that_takes_no_decode_keeps_the_word_for_the_chosen_decode() {
    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = sixty(presets, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&document);
    let sides: &'static Sides = Box::leak(Box::new(Sides::two()));
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let request = PlaceRequest {
        priority: -100,
        body_tokens: 5,
        admits: Some(&admits),
        ..sides.request(true)
    };
    let asked_in_vain = || {
        let mut pair = engine.place(&request).expect("room");
        pair.sent(Side::Prefill);
        refuses.set(true);
        let asked = pair.decode_again(&request);
        refuses.set(false);
        assert_eq!(asked, Err(Unplaced::NoWorkers));
        assert!(pair.decode_chosen(), "the pair stands as before the call");
        pair
    };

    let mut sent = asked_in_vain();
    assert_eq!(kept(engine), (1, 1), "the part and the word stand again");
    sent.sent(Side::Decode);
    sent.ended(Side::Prefill, good(5, 0));
    assert_eq!(kept(engine), (0, 1), "the word waits for the decode's end");
    sent.ended(Side::Decode, good(5, 3));
    assert_eq!(kept(engine), (0, 0));
    spent(engine, 8.0);

    let ended = asked_in_vain();
    assert_eq!(kept(engine), (1, 1));
    drop(ended);
    assert_eq!(kept(engine), (0, 0), "the prefill's last word takes it");
    spent(engine, 13.0);
}

#[test]
fn a_controllers_single_request_leaves_its_word_with_its_thread() {
    use crate::engine::in_process::hold::take_unfiled;

    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&sixty(stock("round_robin"), load_limits, 8));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let asked = |seed: u64, body_tokens: u32| {
        let asker = Asker {
            ticket: None,
            wait_left: None,
            minted_under: 3 << LeaseId::MINTED_UNDER,
            holds: true,
            gateway: GatewayId(7),
            body_tokens,
        };
        let mut request = stated();
        request.facts.priority = -100;
        request.facts.seed = seed;
        let asks = Asks {
            members: WorkerLists::Single(members.lent()),
            ..Asks::of(request, None)
        };
        let document = engine.in_force();
        let front = engine.under(&document);
        let decided = front.decide_without_lease_beside(&asks, Some(&asker), Instant::now(), None);
        decided.expect("a decision").0
    };
    let picked = asked(7, 40);
    assert!(picked.pick().is_some(), "{picked:?}");
    assert_eq!(kept(engine), (1, 0), "the part under its seed, and no word");
    spent(engine, 40.0);
    assert!(take_unfiled().any(), "the word waits with this thread");
    assert!(!take_unfiled().any(), "and is taken once");

    let refused = asked(8, 30);
    assert!(refused.pick().is_none(), "{refused:?}");
    assert!(!take_unfiled().any(), "a refusal leaves no word");
}

#[test]
fn a_controllers_pair_leaves_its_word_with_its_thread() {
    use crate::engine::in_process::{hold::take_unfiled, EncodeLists};

    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&sixty(presets, load_limits, 8));
    let sides = Sides::two();
    let encoders = PublishedList::new(pool(1));
    let decided = |seed: u64, three: bool, body_tokens: Option<u32>| {
        let asker = body_tokens.map(|body_tokens| Asker {
            ticket: None,
            wait_left: None,
            minted_under: 3 << LeaseId::MINTED_UNDER,
            holds: true,
            gateway: GatewayId(7),
            body_tokens,
        });
        let pair = PairLists {
            prefill: sides.published[0].lent(),
            decode: sides.published[1].lent(),
            classes: &sides.classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let members = if three {
            WorkerLists::Encode(EncodeLists {
                pair,
                encoders: encoders.lent(),
                encoders_places: None,
                encoders_stalled: &[],
                encoders_held: &[],
                facts: &[],
                prefill_classes: &[],
                prepared_input: false,
            })
        } else {
            WorkerLists::Pair(pair)
        };
        let mut request = stated();
        request.facts.priority = -100;
        request.facts.phase = Phase::Prefill;
        request.facts.seed = seed;
        let asks = Asks {
            members,
            ..Asks::of(request, None)
        };
        let document = engine.in_force();
        let front = engine.under(&document);
        let decided =
            front.decide_without_lease_beside(&asks, asker.as_ref(), Instant::now(), None);
        decided.expect("a decision").0
    };
    let picked = decided(7, false, Some(20));
    assert!(picked.pick().is_some(), "{picked:?}");
    assert_eq!(kept(engine), (1, 0), "the part under its seed, and no word");
    spent(engine, 20.0);
    assert!(take_unfiled().any(), "the word waits with this thread");
    assert!(!take_unfiled().any(), "and is taken once");

    let three = decided(8, true, Some(20));
    assert!(three.pick().is_some(), "{three:?}");
    spent(engine, 40.0);
    assert!(!take_unfiled().any(), "three lists leave no word");

    let own = decided(9, false, None);
    assert!(own.pick().is_some(), "{own:?}");
    assert!(!take_unfiled().any(), "a host's own pair leaves no word");

    let refused = decided(10, false, Some(30));
    assert!(refused.pick().is_none(), "{refused:?}");
    assert!(!take_unfiled().any(), "a refusal leaves no word");
}

#[test]
#[cfg(debug_assertions)]
fn a_second_word_left_with_a_thread_that_took_none_faults_its_decision() {
    use crate::engine::in_process::hold::take_unfiled;

    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&sixty(stock("round_robin"), load_limits, 8));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let asked = |seed: u64| {
        let asker = Asker {
            ticket: None,
            wait_left: None,
            minted_under: 3 << LeaseId::MINTED_UNDER,
            holds: true,
            gateway: GatewayId(7),
            body_tokens: 20,
        };
        let mut request = stated();
        request.facts.priority = -100;
        request.facts.seed = seed;
        let asks = Asks {
            members: WorkerLists::Single(members.lent()),
            ..Asks::of(request, None)
        };
        let document = engine.in_force();
        let front = engine.under(&document);
        let decided = front.decide_without_lease_beside(&asks, Some(&asker), Instant::now(), None);
        decided.map(|(decision, _)| decision)
    };
    let first = asked(7).expect("a decision");
    assert!(first.pick().is_some(), "{first:?}");
    let second = asked(8);
    assert!(
        second.is_err(),
        "the put of a second word fails: {second:?}"
    );
    assert!(take_unfiled().any(), "the first request's word still waits");
    assert!(!take_unfiled().any(), "and no second one stood over it");
}

#[test]
fn a_lease_of_a_document_that_settles_and_lists_ends_both() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let document = sixty(stock("round_robin"), load_limits, 8);
    let engine = hosted(&putting_out(document));
    let members = PublishedList::new(pool(2));
    let request = PlaceRequest {
        body_tokens: 40,
        ..request(-100, 0, None, WorkerLists::Single(members.lent()))
    };
    let (placed, wait) = engine.preemptible(|| engine.place(&request));
    let (mut placed, wait) = (placed.expect("room"), wait.expect("listed"));
    assert_eq!(engine.listings.kept(), 1);
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(10, 5));
    spent(engine, 15.0);
    assert_eq!(
        engine.listings.kept(),
        0,
        "the lease's end ended the listing"
    );
    assert!(wait.first_byte(), "an ended listing passes the first byte");
    drop((placed, wait));
}

fn with_limits(generation: u64, limits: Value) -> PolicySpec {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = holding(stock("round_robin"), generation, load_limits, 4);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    document
}

#[track_caller]
fn spent_at(engine: &InProcess, binding: u32, index: usize, tokens: f64) {
    let document = engine.in_force();
    let admitted = document
        .spec
        .engine()
        .admitted()
        .expect("an admission is on");
    let spent = admitted.limits_of(binding)[index].spent(0);
    assert_eq!(spent, Some(tokens), "tokens spent under limit {index}");
}

/// Stops the refill of the limits of the first two bindings, so a test reads exact balances.
fn freeze(engine: &InProcess) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let admitted = admitted.expect("an admission is on");
    for limit in [0, 1].iter().flat_map(|&at| admitted.limits_of(at)) {
        limit.freeze_refill();
    }
}

#[tokio::test]
async fn a_ticket_that_waited_across_multiple_pushes_refunds_carried_over_limits() {
    let engine = hosted(&with_limits(
        1,
        json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }]),
    ));
    freeze(engine);
    let members = PublishedList::new(pool(2));
    let place = |body_tokens: u32, ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            body_tokens,
            ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };
    let fitted: Vec<_> = (0..2).map(|_| place(5, None).expect("room")).collect();
    let Err(Unplaced::Held(ticket)) = place(20, None).map(|_| ()) else {
        panic!("the load limit is full");
    };
    for (generation, tokens_per_minute, burst_s) in [(2, 120, 30), (3, 90, 60)] {
        let next = with_limits(
            generation,
            json!([{
                "by": "admission",
                "tokens_per_minute": tokens_per_minute,
                "burst_s": burst_s,
                "mode": "enforce"
            }]),
        );
        engine.apply(validated(&next)).expect("later generation");
    }
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let mut placed = place(20, Some(ticket)).expect("its turn came");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(5, 5));
    assert_eq!(kept(engine), (0, 0));
    spent_at(engine, 0, 0, 20.0);
}

#[tokio::test]
async fn a_ticket_across_a_push_refunds_carried_limits_and_not_new_ones() {
    for (end, expected) in [(good(5, 5), [40.0, 20.0]), (good(20, 15), [65.0, 35.0])] {
        let engine = hosted(&with_limits(
            1,
            json!([{ "by": "admission", "tokens_per_minute": 120, "mode": "enforce" }]),
        ));
        freeze(engine);
        let members = PublishedList::new(pool(2));
        let place = |priority: i32, body_tokens: u32, ticket: Option<Ticket>| {
            engine.place(&PlaceRequest {
                body_tokens,
                ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
            })
        };
        let fitted: Vec<_> = (0..2)
            .map(|_| place(-100, 5, None).expect("room"))
            .collect();
        let Err(Unplaced::Held(ticket)) = place(-100, 20, None).map(|_| ()) else {
            panic!("the load limit is full");
        };
        let next = with_limits(
            2,
            json!([
                { "by": "admission", "tokens_per_minute": 120, "mode": "enforce" },
                { "by": "admission", "tokens_per_minute": 120, "mode": "enforce" }
            ]),
        );
        engine.apply(validated(&next)).expect("later generation");
        freeze(engine);
        let _other = place(0, 20, None).expect("room in both limits");
        drop(fitted);
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let mut placed = place(-100, 20, Some(ticket)).expect("its turn came");
        placed.sent(Side::Single);
        placed.ended(Side::Single, end);
        spent_at(engine, 0, 0, expected[0]);
        spent_at(engine, 0, 1, expected[1]);
    }
}

#[tokio::test]
async fn a_ticket_across_a_push_does_not_refund_removed_replaced_or_rebound_limits() {
    let members = PublishedList::new(pool(2));

    let engine = hosted(&with_limits(
        1,
        json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }]),
    ));
    let place = |priority: i32, body_tokens: u32, ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            body_tokens,
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };
    let fitted: Vec<_> = (0..2)
        .map(|_| place(-100, 5, None).expect("room"))
        .collect();
    let Err(Unplaced::Held(ticket)) = place(-100, 20, None).map(|_| ()) else {
        panic!("the load limit is full");
    };
    let dropped = with_limits(
        2,
        json!([{ "by": "admission", "requests_per_minute": 600, "mode": "enforce" }]),
    );
    engine.apply(validated(&dropped)).expect("gen 2");
    let added_back = with_limits(
        3,
        json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }]),
    );
    engine.apply(validated(&added_back)).expect("gen 3");
    freeze(engine);
    let _other = place(0, 30, None).expect("room on fresh token budget");
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let mut placed = place(-100, 20, Some(ticket)).expect("its turn came");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(5, 5));
    spent_at(engine, 0, 0, 30.0);

    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let mut doc1 = holding(stock("round_robin"), 1, load_limits.clone(), 4);
    let limits = json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }]);
    for admission in doc1.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("limits");
    }
    let bulk = doc1.admissions.get("batch").cloned().expect("batch");
    doc1.admissions.insert("bulk".to_owned(), bulk);
    let mut other_binding = doc1.bindings[0].clone();
    other_binding.matcher.model = "other-model".into();
    other_binding.admission = Some("bulk".to_owned());
    doc1.bindings.insert(0, other_binding);
    let rebound = hosted(&doc1);
    freeze(rebound);
    let fitted: Vec<_> = (0..2)
        .map(|_| {
            rebound
                .place(&PlaceRequest {
                    body_tokens: 5,
                    ..request(-100, 0, None, WorkerLists::Single(members.lent()))
                })
                .expect("room")
        })
        .collect();
    let Err(Unplaced::Held(ticket)) = rebound
        .place(&PlaceRequest {
            body_tokens: 20,
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .map(|_| ())
    else {
        panic!("the load limit is full");
    };
    let _spent_on_bulk = rebound
        .place(&PlaceRequest {
            model: "other-model",
            body_tokens: 30,
            ..request(0, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("room on bulk");
    let mut doc2 = doc1;
    doc2.generation = 2;
    doc2.bindings[1].admission = Some("bulk".to_owned());
    rebound.apply(validated(&doc2)).expect("gen 2");
    drop(fitted);
    rebound.sweep(Instant::now());
    assert_eq!(rebound.turn(ticket).await, Turn::Now);
    let mut placed = rebound
        .place(&PlaceRequest {
            body_tokens: 20,
            ..request(-100, 0, Some(ticket), WorkerLists::Single(members.lent()))
        })
        .expect("its turn came");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(5, 5));
    spent_at(rebound, 1, 0, 30.0);

    let kinds = hosted(&with_limits(
        1,
        json!([{ "by": "admission", "output_tokens_per_minute": 60, "mode": "enforce" }]),
    ));
    let fitted: Vec<_> = (0..2)
        .map(|_| {
            kinds
                .place(&PlaceRequest {
                    body_tokens: 5,
                    ..request(-100, 0, None, WorkerLists::Single(members.lent()))
                })
                .expect("room")
        })
        .collect();
    let Err(Unplaced::Held(ticket)) = kinds
        .place(&PlaceRequest {
            body_tokens: 20,
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .map(|_| ())
    else {
        panic!("the load limit is full");
    };
    let added_uncached = with_limits(
        2,
        json!([{
            "by": "admission",
            "output_tokens_per_minute": 60,
            "uncached_tokens_per_minute": 60,
            "mode": "enforce"
        }]),
    );
    kinds.apply(validated(&added_uncached)).expect("gen 2");
    freeze(kinds);
    let _other = kinds
        .place(&PlaceRequest {
            body_tokens: 30,
            ..request(0, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("room");
    drop(fitted);
    kinds.sweep(Instant::now());
    assert_eq!(kinds.turn(ticket).await, Turn::Now);
    let mut placed = kinds
        .place(&PlaceRequest {
            body_tokens: 20,
            ..request(-100, 0, Some(ticket), WorkerLists::Single(members.lent()))
        })
        .expect("its turn came");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(5, 5));
    let uncached = kinds
        .in_force()
        .spec
        .engine()
        .admitted()
        .expect("admitted")
        .limits_of(0)[0]
        .spent_of(0, LimitAmount::UncachedTokens);
    assert_eq!(uncached, Some(30.0));

    let counted = hosted(&with_limits(
        1,
        json!([
            { "by": "admission", "tokens_per_minute": 60, "mode": "enforce" },
            { "by": "admission", "tokens_per_minute": 15, "mode": "count-only" }
        ]),
    ));
    freeze(counted);
    let fitted: Vec<_> = (0..2)
        .map(|_| {
            counted
                .place(&PlaceRequest {
                    body_tokens: 5,
                    ..request(-100, 0, None, WorkerLists::Single(members.lent()))
                })
                .expect("room")
        })
        .collect();
    let Err(Unplaced::Held(ticket)) = counted
        .place(&PlaceRequest {
            body_tokens: 20,
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .map(|_| ())
    else {
        panic!("the load limit is full");
    };
    let next = with_limits(
        2,
        json!([
            { "by": "admission", "tokens_per_minute": 60, "mode": "enforce" },
            { "by": "admission", "tokens_per_minute": 60, "mode": "count-only" }
        ]),
    );
    counted.apply(validated(&next)).expect("gen 2");
    drop(fitted);
    counted.sweep(Instant::now());
    assert_eq!(counted.turn(ticket).await, Turn::Now);
    let mut placed = counted
        .place(&PlaceRequest {
            body_tokens: 20,
            ..request(-100, 0, Some(ticket), WorkerLists::Single(members.lent()))
        })
        .expect("its turn came");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(5, 5));
    spent_at(counted, 0, 0, 20.0);
    spent_at(counted, 0, 1, 10.0);
}

#[tokio::test]
async fn a_cancelled_or_timed_out_ticket_after_a_push_keeps_its_charge() {
    use crate::tracking::lease::ReleaseReason;

    let members = PublishedList::new(pool(2));
    for cancel in [true, false] {
        let mut doc1 = with_limits(
            1,
            json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }]),
        );
        if !cancel {
            for admission in doc1.admissions.values_mut() {
                if let Some(scheduler) = &mut admission.scheduler {
                    scheduler.queues[0].timeout_ms = Some(20);
                }
            }
        }
        let engine = hosted(&doc1);
        freeze(engine);
        let place = |priority: i32, body_tokens: u32, ticket: Option<Ticket>| {
            engine.place(&PlaceRequest {
                body_tokens,
                ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
            })
        };
        let fitted: Vec<_> = (0..2)
            .map(|_| place(-100, 5, None).expect("room"))
            .collect();
        let Err(Unplaced::Held(ticket)) = place(-100, 20, None).map(|_| ()) else {
            panic!("the load limit is full");
        };
        let mut doc2 = doc1;
        doc2.generation = 2;
        engine.apply(validated(&doc2)).expect("gen 2");
        if cancel {
            engine.give_up(ticket, ReleaseReason::ClientGone);
        } else {
            assert!(matches!(engine.turn(ticket).await, Turn::Waited { .. }));
        }
        spent_at(engine, 0, 0, 30.0);
        assert_eq!(kept(engine).1, 0);
        drop(fitted);
        engine.sweep(Instant::now());
        let mut fresh = place(-100, 20, Some(ticket)).expect("treated as new arrival");
        spent_at(engine, 0, 0, 50.0);
        fresh.sent(Side::Single);
        fresh.ended(Side::Single, good(5, 5));
        spent_at(engine, 0, 0, 40.0);
    }
}

#[tokio::test]
async fn a_tenant_ticket_across_a_push_refunds_only_its_charged_tenant() {
    use crate::engine::view::fingerprint;

    let limits = json!([{ "by": "tenant", "tokens_per_minute": 60, "mode": "enforce" }]);
    let doc1 = with_limits(1, limits.clone());
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .holding_requests();
    let applied1 = AppliedSpec::validate_in(&doc1, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied1)));
    let members = PublishedList::new(pool(2));
    let place = |tenant: Option<&'static str>, priority: i32, body_tokens: u32, ticket| {
        engine.place(&PlaceRequest {
            tenant,
            body_tokens,
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };
    let fitted: Vec<_> = (0..2)
        .map(|_| place(None, -100, 5, None).expect("room"))
        .collect();
    let Err(Unplaced::Held(same)) = place(Some("alpha"), -100, 40, None).map(|_| ()) else {
        panic!("alpha queues");
    };
    let Err(Unplaced::Held(switched)) = place(Some("beta"), -100, 40, None).map(|_| ()) else {
        panic!("beta queues");
    };
    let doc2 = with_limits(2, limits);
    let applied2 = AppliedSpec::validate_in(&doc2, &catalog, &[]).expect("validates");
    engine.apply(applied2).expect("gen 2");
    let _gamma = place(Some("gamma"), 0, 40, None).expect("gamma spends 40");
    // A tenant's counter stands from its first charge, so its refill cannot be stopped ahead of it.
    // A missing refund, or one given twice, is off by 15 tokens or more.
    let about = |tenant: &[u8], tokens: f64| {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        let limits = admitted.expect("an admission is on").limits_of(0);
        let spent = limits[0].spent(fingerprint(tenant)).expect("a counter");
        assert!((tokens - 5.0..=tokens).contains(&spent), "{spent}");
    };
    drop(fitted);
    engine.sweep(Instant::now());

    assert_eq!(engine.turn(same).await, Turn::Now);
    let mut placed = place(Some("alpha"), -100, 40, Some(same)).expect("alpha turns");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(10, 5));
    about(b"alpha", 15.0);
    drop((placed, _gamma));
    engine.sweep(Instant::now());

    assert_eq!(engine.turn(switched).await, Turn::Now);
    let mut cross = place(Some("gamma"), -100, 40, Some(switched)).expect("cross-tenant turn");
    cross.sent(Side::Single);
    cross.ended(Side::Single, good(10, 5));
    about(b"gamma", 40.0);
    about(b"beta", 40.0);
}

#[tokio::test]
async fn a_nested_placement_in_a_sized_pair_callback_preserves_the_outer_tickets_refund() {
    use std::borrow::Cow;

    use crate::engine::{PairAdmission, PairLists, Prompt, PromptEntry, TokenKey};

    struct Entry<'a>(&'a [u32]);
    impl PromptEntry for Entry<'_> {
        fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
            Some(TokenKey::of(Cow::Borrowed(self.0), 0))
        }
    }

    struct Nesting<'a> {
        engine: &'static InProcess,
        nested_lists: PairLists<'a>,
        entry: &'a Entry<'a>,
        fired: Cell<bool>,
    }
    impl std::fmt::Debug for Nesting<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Nesting")
        }
    }
    impl PairAdmission for Nesting<'_> {
        fn has_capacity(&self, _: usize) -> bool {
            if !self.fired.replace(true) {
                let nested = PlaceRequest {
                    body_tokens: 10,
                    prompt: Prompt {
                        tokens: Some(self.entry.0),
                        entry: Some(self.entry),
                        ..Prompt::NONE
                    },
                    ..request(0, 0, None, WorkerLists::Pair(self.nested_lists))
                };
                let _ = self.engine.place(&nested);
            }
            true
        }

        fn has_room(&self, _: usize) -> bool {
            true
        }
    }

    const PROMPT: u32 = 4_096;
    let load_limits = json!({
        "prefill": [{ "limit": PROMPT, "metrics": [{ "name": "sent.uncached_tokens" }] }],
        "decode": [{ "limit": 1_000_000, "metrics": [{ "name": "sent.uncached_tokens" }] }],
    });
    let mut doc = holding(
        PolicySpec::pair_presets("cache_aware", "round_robin").expect("presets"),
        1,
        load_limits,
        8,
    );
    let limits = json!([{ "by": "admission", "tokens_per_minute": 200, "mode": "enforce" }]);
    for admission in doc.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("limits");
    }
    let engine = hosted(&doc);
    freeze(engine);
    let sides = Sides::one_prefill();
    let fill_tokens: Vec<u32> = (0..PROMPT).collect();
    let outer_tokens: Vec<u32> = (1_000_000..1_000_000 + PROMPT).collect();
    let nested_tokens: Vec<u32> = (2_000_000..2_000_000 + PROMPT).collect();
    let fill_entry = Entry(&fill_tokens);
    let outer_entry = Entry(&outer_tokens);
    let nested_entry = Entry(&nested_tokens);
    let filled = engine
        .place(&PlaceRequest {
            body_tokens: 10,
            prompt: Prompt {
                tokens: Some(fill_entry.0),
                entry: Some(&fill_entry),
                ..Prompt::NONE
            },
            ..request(-100, 0, None, WorkerLists::Pair(sides.lists()))
        })
        .expect("room on load limit");
    let gate = Nesting {
        engine,
        nested_lists: sides.lists(),
        entry: &nested_entry,
        fired: Cell::new(false),
    };
    let nested_lists = PairLists {
        admission: &gate,
        ..sides.lists()
    };
    let Err(Unplaced::Held(ticket)) = engine
        .place(&PlaceRequest {
            body_tokens: 40,
            prompt: Prompt {
                tokens: Some(outer_entry.0),
                entry: Some(&outer_entry),
                ..Prompt::NONE
            },
            ..request(-100, 0, None, WorkerLists::Pair(nested_lists))
        })
        .map(|_| ())
    else {
        panic!("outer pair request must queue while load limit is full");
    };
    assert!(gate.fired.get(), "nested callback must have run");
    doc.generation = 2;
    engine.apply(validated(&doc)).expect("gen 2");
    drop(filled);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let mut placed = engine
        .place(&PlaceRequest {
            body_tokens: 40,
            prompt: Prompt {
                tokens: Some(outer_entry.0),
                entry: Some(&outer_entry),
                ..Prompt::NONE
            },
            ..request(-100, 0, Some(ticket), WorkerLists::Pair(sides.lists()))
        })
        .expect("outer ticket's turn");
    placed.sent(Side::Prefill);
    placed.sent(Side::Decode);
    placed.ended(Side::Decode, good(5, 5));
    // One fill (10) + nested placement (10) + outer actual usage (10, refunded 30 from 40) = 30.
    spent_at(engine, 0, 0, 30.0);
}

#[tokio::test]
async fn a_turn_that_waits_again_is_refunded_once_by_its_next_turn() {
    use crate::engine::in_process::tickets::tests::at_the_file;

    let limits = json!([{ "by": "admission", "tokens_per_minute": 600, "mode": "enforce" }]);
    for (pushed, swept) in [(false, false), (false, true), (true, false), (true, true)] {
        let engine = hosted(&with_limits(1, limits.clone()));
        freeze(engine);
        let members = PublishedList::new(pool(2));
        let place = |body_tokens: u32, ticket: Option<Ticket>| {
            engine.place(&PlaceRequest {
                body_tokens,
                ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
            })
        };
        let fitted: Vec<_> = (0..2).map(|_| place(5, None).expect("room")).collect();
        let Err(Unplaced::Held(ticket)) = place(20, None).map(|_| ()) else {
            panic!("the load limit is full");
        };
        drop(fitted);
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(ticket).await, Turn::Now);

        let mut sends = Vec::new();
        for worker in members.workers().iter() {
            let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
            let unqueued = PlaceRequest {
                admits: Some(&admits),
                body_tokens: 5,
                ..request(0, 0, None, WorkerLists::Single(members.lent()))
            };
            for _ in 0..2 {
                let mut send = engine.place(&unqueued).expect("no queue holds it").kept();
                send.sent(Side::Single);
                sends.push(send);
            }
        }
        if swept {
            at_the_file(move || engine.sweep(Instant::now() + DISPATCH_TTL));
        }
        let Err(Unplaced::Held(again)) = place(20, Some(ticket)).map(|_| ()) else {
            panic!("the workers took other sends since its turn came");
        };
        assert_eq!(again.id != ticket.id, swept, "it keeps a ticket on file");
        spent_at(engine, 0, 0, 50.0);

        if pushed {
            let next = validated(&with_limits(2, limits.clone()));
            engine.apply(next).expect("gen 2");
        }
        drop(sends);
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(again).await, Turn::Now);
        let mut placed = place(20, Some(again)).expect("its second turn came");
        placed.sent(Side::Single);
        placed.ended(Side::Single, good(5, 5));
        spent_at(engine, 0, 0, 40.0);
    }
}
