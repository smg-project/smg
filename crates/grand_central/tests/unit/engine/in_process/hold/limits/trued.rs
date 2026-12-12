//! The true-up beside the hold: a request that books its part keeps the
//! word of its charge beside its booking, under the same key and the same
//! lock, and a ticket's turn and a call's later ask take the word made
//! again. A pair that sends its decode later keeps its word while the
//! decode stands chosen, and the word goes where the decode goes.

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
        framework::{
            admission::booked::tests::charged as kept_words,
            limits::{Answer, TENANTS},
        },
        in_process::tickets::Rooms,
    },
    stages::registry::StageRegistry,
    tracking::lease::{Outcome, TransportClass},
};

/// `document` as [`holding`] makes it, whose admission states one limit
/// too: sixty tokens a minute by admission, in `enforce`. A token fills
/// again in a second.
fn sixty(document: PolicySpec, load_limits: Value, queue_size: u16) -> PolicySpec {
    let mut document = holding(document, 1, load_limits, queue_size);
    let limits = json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    document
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

/// Holds that the limit of the admission `batch` has spent `tokens` under
/// the document `engine` runs, less what the refill gave back since: these
/// cases run on the engine's own clock, and five seconds of it give five
/// tokens back.
#[track_caller]
fn spent(engine: &InProcess, tokens: f64) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let limits = admitted.expect("an admission is on").limits_of(0);
    let spent = limits[0].spent(0).expect("a limit by admission");
    let stands = (tokens - 5.0..=tokens).contains(&spent);
    assert!(stands, "{spent} tokens are spent, not about {tokens}");
}

/// How many parts stand booked under the document `engine` runs, and how
/// many requests it keeps the word of a charge for.
fn kept(engine: &InProcess) -> (usize, usize) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    (
        held(engine).1,
        kept_words(admitted.expect("an admission is on")),
    )
}

/// A request that books its part and is charged by a limit of tokens keeps
/// the two under one key. The send ends the booking and the word stands.
/// The end takes the word. A request given up ahead of its send ends both
/// by its one release.
#[test]
fn a_held_request_keeps_its_part_and_its_charge_under_one_key() {
    // Two workers of two sends each: the load limit's ceiling is four.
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
    // A prompt of ten tokens and an answer of five: 25 under the charge.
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

/// A request that takes a ticket was charged there, and one that is shed
/// at the hold's cap keeps its charge: neither is issued a lease, and
/// neither leaves a word. The ticket's turn charges nothing and takes the
/// word made again, from the size the request states at its turn: its good
/// end trues the limit up.
#[tokio::test]
async fn a_tickets_turn_is_trued_up_by_the_word_made_again() {
    // Two workers of one send each: the load limit's ceiling is two.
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
    // The prompt held the twenty that were stated, and the answer sixty.
    placed.ended(Side::Single, good(20, 60));
    assert_eq!(kept(engine), (0, 0));
    spent(engine, 95.0);
}

/// The engine behind one ticket's turn that ends with `end`. Two requests
/// of five tokens fill the load limit, and a request of twenty takes a
/// ticket. Where `pushed`, a second document of the same load limits and
/// the same ceiling comes into force while the ticket waits. The load limit
/// then opens, and the ticket's turn states its twenty again.
async fn turned_and_ended(pushed: bool, end: Outcome) -> &'static InProcess {
    // Two workers of one send each: the load limit's ceiling is two.
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&sixty(stock("round_robin"), load_limits.clone(), 1));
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

/// A ticket's turn gives back where the document that issued the ticket
/// is the one in force: its limits charged the request. A ticket that
/// waited across a pushed document takes the word that takes alone, for a
/// limit may have begun to count tokens with the push. Its good end gives
/// nothing back, and what the request used beyond its size is taken as
/// ever. The limit's counter crosses the push with what the three
/// requests were charged: thirty tokens.
#[tokio::test]
async fn a_ticket_that_waited_across_a_push_is_given_nothing_back() {
    // A prompt of five tokens and an answer of five: ten under the size.
    spent(turned_and_ended(false, good(5, 5)).await, 20.0);
    spent(turned_and_ended(true, good(5, 5)).await, 30.0);
    // A prompt of twenty tokens and an answer of ten: ten beyond the size.
    spent(turned_and_ended(true, good(20, 10)).await, 40.0);
}

/// A request that is put back states the document that charged it, across
/// a push too. Its ticket was issued under one document and took its turn
/// under the next, so its listing keeps the first document. An arrival
/// with the right puts the request out under the second. The ticket of its
/// put-back states the first document, as the request's own ticket did:
/// its good end gives nothing back under the second. The limit's counter
/// stands at what the six asks were charged: forty-five tokens.
#[tokio::test]
async fn a_put_back_of_a_ticket_that_waited_across_a_push_is_given_nothing_back() {
    // Two workers of one send each: the load limit's ceiling is two.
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
    // Two requests of five tokens fill the load limit. One of five and one
    // of twenty take tickets under the first document.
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

    // The second document's load limits count no worker until a request
    // asks a list. So the first ticket's turn comes with nothing booked,
    // which lists nobody, and its request asks one. The next pass counts
    // the workers: the second ticket's turn books its part, and its request
    // is listed where it takes the turn up.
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
    // The other place goes to a request whose host took no wait, and an
    // arrival with the right puts the listed one out.
    let plain = asked(-100, 5, None);
    let plain = engine.place(&plain).expect("room");
    let (arrival, _) = place(-5, 5, None);
    let Err(Unplaced::Held(arrived)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    let Some(Unplaced::Held(back)) = put_out(&turned_wait) else {
        panic!("the request that took its turn up is put back");
    };

    // Its host takes the put-back's turn, then stops the request: the room
    // goes to the arrival, and behind its end to the request put back.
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
    // A prompt of five tokens and an answer of five: ten under the size.
    let (again, _) = place(-100, 20, Some(back));
    let mut again = again.expect("its turn came");
    again.sent(Side::Single);
    again.ended(Side::Single, good(5, 5));
    spent(engine, 45.0);
    drop(plain);
}

/// A request that an arrival puts out ahead of its first byte is trued up
/// once, whichever word its host says first. A request of thirty tokens is
/// put out, and its worker's answer ends good in that instant. Four hosts
/// go on from there.
///
/// - One tells the good end, reads that no byte may go, and runs the
///   request again on the ticket of its put-back. The end trues the charge
///   up, and the ticket says so: its turn takes no word of a charge, and
///   the second run's end settles nothing.
/// - One tells a good end that states no count, and runs the request
///   again. That end has nothing to true the charge up by: the request
///   keeps its charge, and the second run's end trues it up.
/// - One asks its wait first, and then tells the good end of the run that
///   was put out. That end keeps the charge, as a give-up keeps it, and the
///   second run's end trues it up.
/// - One keeps the answer: it tells the good end and lets its wait go
///   unasked. The end trues the charge up, as any end.
///
/// Each host is played twice: a run uses ten tokens of the thirty that its
/// request stated, and then forty. The limit's counter stands each time at
/// what two other requests used, five and five, and what one run of this
/// request used. Trued up at both ends, a request that used ten was given
/// twenty tokens back twice. With a word that takes alone, a second run
/// behind a trued end was charged the ten over its size once more.
#[tokio::test]
async fn a_request_put_out_at_its_good_end_is_trued_up_once() {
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
    // What a run states at its good end: ten tokens, or forty.
    let played = hosts
        .into_iter()
        .flat_map(|host| [(host, (5, 5)), (host, (30, 10))]);
    for (host, (tokens_in, tokens_out)) in played {
        // The counter behind the one true-up: the other two requests'
        // ten, and what one run used.
        let once = 10.0 + f64::from(tokens_in + tokens_out);
        // Two workers of one send each: the load limit's ceiling is two.
        let load_limits =
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
        let engine = hosted(&putting_out(sixty(stock("round_robin"), load_limits, 4)));
        let members = PublishedList::new(pool(2));
        let place = |priority: i32, body_tokens: u32, ticket: Option<Ticket>| {
            let request = PlaceRequest {
                body_tokens,
                ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
            };
            engine.preemptible(|| engine.place(&request))
        };
        // A request of five tokens and one of thirty fill the load limit.
        // The second is sent, and an arrival with the right puts it out: it
        // was placed last.
        let (stays, stays_wait) = place(-100, 5, None);
        let (out, out_wait) = place(-100, 30, None);
        let mut out = out.expect("room");
        let out_wait = out_wait.expect("a band under the queue is listed");
        out.sent(Side::Single);
        let (arrival, _) = place(-5, 5, None);
        let Err(Unplaced::Held(arrived)) = arrival.map(|_| ()) else {
            panic!("the load limit is full: the arrival takes a ticket");
        };
        spent(engine, 40.0);

        // The worker's answer ends good, and the room goes to the arrival.
        // The end trues the thirty up, but where the host asked for the
        // ticket of the put-back first, and where the end states no count.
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
        spent(engine, stands);
        if host == Host::Keeps {
            drop(out_wait);
            spent(engine, once);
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

        // The second run ends good, with as many tokens used.
        engine.sweep(Instant::now());
        assert_eq!(turn.await, Turn::Now);
        let (again, _) = place(-100, 30, Some(back));
        let mut again = again.expect("its turn came");
        again.sent(Side::Single);
        again.ended(Side::Single, good(tokens_in, tokens_out));
        spent(engine, once);
        drop((stays, stays_wait, out));
    }
}

/// A put-back that files no ticket leaves the request's charge to the end
/// of the run that was put out. The hold is closed here, so the wait of a
/// request that an arrival put out ends with the refusal: no ticket is
/// filed, and no second run comes. The worker's answer then ends good,
/// with ten tokens used of the thirty charged, and that end trues the
/// charge up. Said ahead of the filing, the ask left the charge to a
/// second run, and that end kept the thirty.
#[test]
fn a_put_back_that_files_no_ticket_leaves_the_charge_to_its_own_end() {
    // Two workers of one send each: the load limit's ceiling is two.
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

/// No word of a charge is said for a request that no limit of tokens
/// charged. Its admission states no limit here, and a binding of another
/// model names an admission that states one, so the document settles
/// charges. The request is put out, its worker's answer ends good with
/// its counts, and its host then runs it again. The ticket of the
/// put-back states the document that listed the request, as any ticket
/// does. Said trued, it took no word at its turn under a later document
/// that began to limit the request's admission.
#[tokio::test]
async fn a_put_back_that_no_limit_charged_states_the_document_that_listed_it() {
    // Two workers of one send each: the load limit's ceiling is two.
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

/// A ticket's turn behind an uncounted pass gives back nothing that
/// another request of its tenant took. The table of a rate limit by tenant is
/// full, so a new tenant's request passes uncounted, and it takes a
/// ticket: its load limit is full. The upkeep drops the counters that have
/// filled again, and another request of the tenant, of a band the
/// admission does not hold, is charged forty of the tenant's sixty
/// tokens. The ticket's turn states its forty again and ends at ten
/// tokens and five. Its word gives back, as a turn's does under the
/// document that issued its ticket, but the shard that passed the tenant
/// uncounted gives it nothing: the other request's forty stand, and forty
/// more do not fit.
#[tokio::test]
async fn a_tickets_turn_behind_an_uncounted_pass_gives_back_nothing_of_another_requests_charge() {
    // Two workers of one send each: the load limit's ceiling is two.
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = holding(stock("round_robin"), 1, load_limits, 1);
    let limits = json!([{ "by": "tenant", "tokens_per_minute": 60, "mode": "enforce" }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    // A host that holds requests and states each one's tenant and band.
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    // One request of forty tokens, of `tenant` and of the band `priority`.
    let place = |tenant: Option<&'static str>, priority: i32, ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            tenant,
            body_tokens: 40,
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };
    // Two requests of no tenant fill the load limit: no rate limit by
    // tenant reads one.
    let fitted: Vec<_> = (0..2)
        .map(|_| place(None, -100, None).expect("room"))
        .collect();
    // As many other tenants as the table counts took one token each, at
    // the clock's zero.
    {
        let in_force = engine.in_force();
        let admitted = in_force.spec.engine().admitted();
        let limit = &admitted.expect("an admission is on").limits_of(0)[0];
        for other in 1..=u64::try_from(TENANTS).expect("a count that fits") {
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

/// A placing call that decides again charges its request once, at its
/// first ask, and each later ask takes the word made again. A pick the
/// call gives up ends its word by its release, and the pick that is sent
/// keeps the word to its end. So it is for a request of a band the
/// admission holds, which books its part at the first ask, and for one of
/// a band it does not. A decision names four workers, and a call makes
/// three.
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
        // A prompt of five tokens and an answer of five: ten under the charge.
        placed.ended(Side::Single, good(5, 5));
        assert_eq!(kept(engine), (0, 0), "band {priority}");
    }
    assert_eq!(charged(engine), 2, "one charge a call");
    spent(engine, 20.0);
}

/// A pair that sends its decode later keeps the word of its charge while
/// the decode stands chosen. A decode that went keeps the word past its
/// prefill's end, whether its send said so or a decode call issued the
/// side: the decode's good end trues the limit up. A decode that never
/// went leaves with its prefill's last word, and the word leaves with it,
/// untrued: one that still stands chosen, and one its host gave up by
/// name, of which no word is said.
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
    // The sides of a split placement outlive the call that placed it.
    let sides: &'static Sides = Box::leak(Box::new(Sides::two()));
    // A pair of five tokens, of the band the admission holds or of one it
    // does not.
    let request = |priority: i32| PlaceRequest {
        priority,
        body_tokens: 5,
        ..sides.request(true)
    };
    let held_band = request(-100);

    // Sent with no call: the send says that the side went.
    let mut sent = engine.place(&held_band).expect("room");
    assert!(sent.decode_chosen(), "the decode is decided later");
    assert_eq!(kept(engine), (1, 1), "both parts book, and one word");
    sent.sent(Side::Prefill);
    sent.sent(Side::Decode);
    sent.ended(Side::Prefill, good(5, 0));
    assert_eq!(kept(engine), (0, 1), "the word waits for the decode's end");
    // A prompt of five tokens and an answer of three: three beyond the
    // charge.
    sent.ended(Side::Decode, good(5, 3));
    assert_eq!(kept(engine), (0, 0));
    spent(engine, 8.0);

    // Issued by a decode call: the call says that the side went. So it is
    // for a pair of a band the admission does not hold, which books no
    // part and keeps its word alone.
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

    // The prefill ends with its decode still chosen: the decode never
    // went, and the word leaves with the prefill.
    let mut ended = engine.place(&held_band).expect("room");
    ended.sent(Side::Prefill);
    assert_eq!(kept(engine), (1, 1), "the chosen decode books on");
    ended.ended(Side::Prefill, good(5, 0));
    assert_eq!(kept(engine), (0, 0), "the prefill's end takes the word");
    drop(ended);
    spent(engine, 29.0);

    // Given up by name while it stood chosen: no word is said of the
    // side, and the prefill's last word takes the word all the same.
    let (mut prefill, decode) = engine.place(&held_band).expect("room").sides();
    prefill.sent();
    drop(decode.expect("a pair's second side"));
    assert_eq!(kept(engine), (1, 1), "no word was said of the decode");
    drop(prefill);
    assert_eq!(kept(engine), (0, 0), "the prefill's end takes the word");
    spent(engine, 34.0);
}

/// A decode call that can send to none of its decodes gives the side it
/// issued up by name, and the pair stands as before the call, its decode
/// chosen again. The word of its charge stands with the chosen ones
/// again. The first decision's decode, sent behind that call, is trued up
/// at its end. A prefill that ends with the decode chosen again takes the
/// word with it, untrued.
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
    // A pair whose prefill was sent, and whose decode call took no decode.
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

    // The first decision's decode goes behind the call, and ends well: a
    // prompt of five tokens and an answer of three, three beyond the
    // charge.
    let mut sent = asked_in_vain();
    assert_eq!(kept(engine), (1, 1), "the part and the word stand again");
    sent.sent(Side::Decode);
    sent.ended(Side::Prefill, good(5, 0));
    assert_eq!(kept(engine), (0, 1), "the word waits for the decode's end");
    sent.ended(Side::Decode, good(5, 3));
    assert_eq!(kept(engine), (0, 0));
    spent(engine, 8.0);

    // The prefill ends with the decode chosen again: the decode never
    // went, and the word leaves with the prefill.
    let ended = asked_in_vain();
    assert_eq!(kept(engine), (1, 1));
    drop(ended);
    assert_eq!(kept(engine), (0, 0), "the prefill's last word takes it");
    spent(engine, 13.0);
}

/// A single request that a controller asks for keeps no word of its charge
/// under its seed, where its booking stands. The word waits with the
/// thread that decided the request, and is taken there once. A request
/// that the limits refuse leaves none.
#[test]
fn a_controllers_single_request_leaves_its_word_with_its_thread() {
    use crate::engine::in_process::hold::take_unfiled;

    // Two workers of two sends each: the load limit's ceiling is four.
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&sixty(stock("round_robin"), load_limits, 8));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    // A request of the held band that states `body_tokens` tokens, as a
    // controller asks for it under the seed `seed`.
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

    // Thirty more are over the sixty: the refusal leaves no word.
    let refused = asked(8, 30);
    assert!(refused.pick().is_none(), "{refused:?}");
    assert!(!take_unfiled().any(), "a refusal leaves no word");
}

/// A pair that a controller asks for keeps no word of its charge under a
/// key, where its booking stands. The word waits with the thread that
/// decided the pair, and is taken there once. No other pair at that entry
/// leaves a word, since no filing would take it: one that hands an encode
/// request's three lists, one of a host's own call, which states no asker,
/// and one that the limits refuse.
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
    // A pair of the held band under the seed `seed`, over the pair's two
    // lists or over an encode request's `three`. A controller asks for it
    // where `body_tokens` states its size, and a host's own call hands it
    // where it states none.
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

    // Three lists are charged as under any other document, and keep no
    // word: no end trues such a request up.
    let three = decided(8, true, Some(20));
    assert!(three.pick().is_some(), "{three:?}");
    spent(engine, 40.0);
    assert!(!take_unfiled().any(), "three lists leave no word");

    // A host's own call states no asker: it files no lease behind this
    // entry.
    let own = decided(9, false, None);
    assert!(own.pick().is_some(), "{own:?}");
    assert!(!take_unfiled().any(), "a host's own pair leaves no word");

    // Thirty more are over the sixty: the refusal leaves no word.
    let refused = decided(10, false, Some(30));
    assert!(refused.pick().is_none(), "{refused:?}");
    assert!(!take_unfiled().any(), "a refusal leaves no word");
}

/// A deciding thread files its pick, or takes the word where it counts a
/// fault, ahead of its next decision. A thread that did neither may leave
/// no second word: a debug build fails that put, and the engine answers
/// the decision as one that faulted. The first request's word still waits,
/// and no second one stands over it.
#[test]
#[cfg(debug_assertions)]
fn a_second_word_left_with_a_thread_that_took_none_faults_its_decision() {
    use crate::engine::in_process::hold::take_unfiled;

    // Two workers of two sends each: the load limit's ceiling is four.
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&sixty(stock("round_robin"), load_limits, 8));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    // A request of the held band that states twenty tokens, as a
    // controller asks for it under the seed `seed`.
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
    // No filing took the first word, and no fault's count.
    let second = asked(8);
    assert!(
        second.is_err(),
        "the put of a second word fails: {second:?}"
    );
    assert!(take_unfiled().any(), "the first request's word still waits");
    assert!(!take_unfiled().any(), "and no second one stood over it");
}

/// A document that states a limit of tokens and lets a queue put a placed
/// request out does both at a lease's end: the limits true the request up,
/// and its listing ends.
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
    // A prompt of ten tokens and an answer of five: 25 under the charge.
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
