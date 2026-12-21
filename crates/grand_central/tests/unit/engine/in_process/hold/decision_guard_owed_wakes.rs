//! Panicking wakers caught across leased `DecisionGuard::drop` and `released` wake paths.

use std::{
    future::Future,
    pin::Pin,
    task::{Context, Poll, Wake, Waker},
};

use smg_worker::identity::basic::WorkerLoadGuard;

use super::{
    in_flight::counting_hosted,
    put_out::{put_out, putting_out},
    *,
};
use crate::{
    engine::framework::admission::booked::tests::charged as kept_words,
    tracking::{Placed, Placement, RequestEnd},
};

struct PanicWaker;

impl Wake for PanicWaker {
    fn wake(self: Arc<Self>) {
        panic!("leased guard wake fault");
    }

    fn wake_by_ref(self: &Arc<Self>) {
        panic!("leased guard wake fault");
    }
}

type TurnFut = Pin<Box<dyn Future<Output = Turn>>>;

fn single_spec(generation: u64) -> PolicySpec {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    holding(stock("round_robin"), generation, load_limits, 8)
}

fn in_flight_spec(generation: u64) -> PolicySpec {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] });
    putting_out(holding(stock("round_robin"), generation, load_limits, 8))
}

fn placed_guard(placement: Placement<'_>) -> WorkerLoadGuard {
    let worker = Arc::clone(&placement.worker);
    let side = Box::new(placement.kept().sides().0);
    Placed::by_engine(worker, Some(side), None).guard(None)
}

fn with_token_rate_limit(mut document: PolicySpec) -> PolicySpec {
    let limits = json!([{ "by": "admission", "tokens_per_minute": 600, "mode": "enforce" }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    document
}

fn charged_words(engine: &InProcess) -> usize {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted().expect("an admission");
    kept_words(admitted)
}

fn place(
    engine: &'static InProcess,
    members: &PublishedList,
    priority: i32,
    body_tokens: u32,
    ticket: Option<Ticket>,
) -> Result<Placement<'static>, Unplaced> {
    let req = PlaceRequest {
        body_tokens,
        ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
    };
    engine.place(&req).map(Placement::kept)
}

fn hold_panicking(
    engine: &'static InProcess,
    members: &PublishedList,
    priority: i32,
    body_tokens: u32,
) -> (Ticket, TurnFut) {
    let Err(Unplaced::Held(ticket)) = place(engine, members, priority, body_tokens, None) else {
        panic!("worker at limit must hold the arrival");
    };
    let waker = Waker::from(Arc::new(PanicWaker));
    let mut cx = Context::from_waker(&waker);
    let mut turn: TurnFut = Box::pin(engine.turn(ticket));
    assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
    (ticket, turn)
}

fn redeem(
    engine: &'static InProcess,
    members: &PublishedList,
    priority: i32,
    body_tokens: u32,
    ticket: Ticket,
    turn: &mut TurnFut,
) {
    let mut noop = Context::from_waker(Waker::noop());
    assert_eq!(turn.as_mut().poll(&mut noop), Poll::Ready(Turn::Now));
    let resumed =
        place(engine, members, priority, body_tokens, Some(ticket)).expect("ticket takes its turn");
    drop(resumed);
}

#[tokio::test]
async fn told_in_line_abandoned_and_released_catch_panicking_wakers() {
    let engine = hosted(&single_spec(1));
    let members = PublishedList::new(pool(1));
    let doc = engine.in_force();
    assert!(!doc.lists && !doc.settles && doc.tells_own() == doc.spec.generation());
    drop(doc);

    let first = place(engine, &members, -100, 0, None).expect("room");
    assert!(first.leased());
    let (t1, mut turn1) = hold_panicking(engine, &members, -100, 0);
    drop(first);
    assert_eq!(engine.unheard(), 1);
    redeem(engine, &members, -100, 0, t1, &mut turn1);

    let mut second = place(engine, &members, -100, 0, None).expect("room");
    assert!(second.leased());
    let (t2, mut turn2) = hold_panicking(engine, &members, -100, 0);
    second
        .lease_mut()
        .expect("leased guard")
        .released(ReleaseReason::ClientGone, Instant::now());
    drop(second);
    assert_eq!(engine.unheard(), 2);
    redeem(engine, &members, -100, 0, t2, &mut turn2);

    let mut third = place(engine, &members, -100, 0, None).expect("room");
    assert!(third.leased());
    third.sent(Side::Single);
    let (t3, mut turn3) = hold_panicking(engine, &members, -100, 0);
    drop(third);
    assert_eq!(engine.unheard(), 3);
    redeem(engine, &members, -100, 0, t3, &mut turn3);
}

#[tokio::test]
async fn told_listed_unsettled_abandoned_and_released_catch_panicking_wakers() {
    let engine = hosted(&putting_out(single_spec(1)));
    let members = PublishedList::new(pool(1));
    let doc = engine.in_force();
    assert!(
        doc.lists && !doc.settles && !doc.settles_alone && doc.tells_own() != doc.spec.generation()
    );
    drop(doc);

    let first = place(engine, &members, -100, 0, None).expect("room");
    assert!(first.leased());
    let (t1, mut turn1) = hold_panicking(engine, &members, -100, 0);
    drop(first);
    assert_eq!(engine.unheard(), 1);
    redeem(engine, &members, -100, 0, t1, &mut turn1);

    let mut second = place(engine, &members, -100, 0, None).expect("room");
    assert!(second.leased());
    let (t2, mut turn2) = hold_panicking(engine, &members, -100, 0);
    second
        .lease_mut()
        .expect("leased guard")
        .released(ReleaseReason::ClientGone, Instant::now());
    drop(second);
    assert_eq!(engine.unheard(), 2);
    redeem(engine, &members, -100, 0, t2, &mut turn2);
}

#[tokio::test]
async fn told_listed_settled_abandoned_and_released_catch_panicking_wakers() {
    let engine = hosted(&putting_out(with_token_rate_limit(single_spec(1))));
    let members = PublishedList::new(pool(1));
    let doc = engine.in_force();
    assert!(
        doc.lists && doc.settles && !doc.settles_alone && doc.tells_own() != doc.spec.generation()
    );
    drop(doc);

    let first = place(engine, &members, -100, 10, None).expect("room");
    assert!(first.leased());
    assert_eq!(charged_words(engine), 1);
    let (t1, mut turn1) = hold_panicking(engine, &members, -100, 10);
    drop(first);
    assert_eq!(engine.unheard(), 1);
    assert_eq!(charged_words(engine), 0);
    redeem(engine, &members, -100, 10, t1, &mut turn1);

    let mut second = place(engine, &members, -100, 10, None).expect("room");
    assert!(second.leased());
    assert_eq!(charged_words(engine), 1);
    let (t2, mut turn2) = hold_panicking(engine, &members, -100, 10);
    second
        .lease_mut()
        .expect("leased guard")
        .released(ReleaseReason::ClientGone, Instant::now());
    drop(second);
    assert_eq!(engine.unheard(), 2);
    assert_eq!(charged_words(engine), 0);
    redeem(engine, &members, -100, 10, t2, &mut turn2);
}

#[tokio::test]
async fn told_listed_preempted_abandoned_and_released_catch_panicking_wakers() {
    let engine = hosted(&putting_out(with_token_rate_limit(single_spec(1))));
    let members = PublishedList::new(pool(1));
    let doc = engine.in_force();
    assert!(doc.lists && doc.settles && !doc.settles_alone);
    drop(doc);

    let (victim, wait) = engine.preemptible(|| place(engine, &members, -100, 10, None));
    let victim = victim.expect("victim places");
    let wait = wait.expect("victim is listed");
    assert!(victim.leased());
    assert_eq!(charged_words(engine), 1);
    let (t1, mut turn1) = hold_panicking(engine, &members, -5, 10);
    assert!(put_out(&wait).is_some());
    drop(victim);
    drop(wait);
    assert_eq!(engine.unheard(), 1);
    assert_eq!(charged_words(engine), 0);
    redeem(engine, &members, -5, 10, t1, &mut turn1);

    let (victim, wait) = engine.preemptible(|| place(engine, &members, -100, 10, None));
    let mut victim = victim.expect("victim places");
    let wait = wait.expect("victim is listed");
    assert!(victim.leased());
    assert_eq!(charged_words(engine), 1);
    let (t2, mut turn2) = hold_panicking(engine, &members, -5, 10);
    assert!(put_out(&wait).is_some());
    victim
        .lease_mut()
        .expect("leased guard")
        .released(ReleaseReason::ClientGone, Instant::now());
    drop((victim, wait));
    assert_eq!(engine.unheard(), 2);
    assert_eq!(charged_words(engine), 0);
    redeem(engine, &members, -5, 10, t2, &mut turn2);
}

#[tokio::test]
async fn told_own_abandoned_and_released_catch_panicking_wakers() {
    let engine = hosted(&with_token_rate_limit(single_spec(1)));
    let members = PublishedList::new(pool(1));
    let doc = engine.in_force();
    assert!(doc.settles_alone && !doc.lists && doc.tells_own() != doc.spec.generation());
    drop(doc);

    let first = place(engine, &members, -100, 10, None).expect("room");
    assert!(first.leased());
    assert_eq!(charged_words(engine), 1);
    let (t1, mut turn1) = hold_panicking(engine, &members, -100, 10);
    drop(first);
    assert_eq!(engine.unheard(), 1);
    assert_eq!(charged_words(engine), 0);
    redeem(engine, &members, -100, 10, t1, &mut turn1);

    let mut second = place(engine, &members, -100, 10, None).expect("room");
    assert!(second.leased());
    assert_eq!(charged_words(engine), 1);
    let (t2, mut turn2) = hold_panicking(engine, &members, -100, 10);
    second
        .lease_mut()
        .expect("leased guard")
        .released(ReleaseReason::ClientGone, Instant::now());
    drop(second);
    assert_eq!(engine.unheard(), 2);
    assert_eq!(charged_words(engine), 0);
    redeem(engine, &members, -100, 10, t2, &mut turn2);

    let mut third = place(engine, &members, -100, 10, None).expect("room");
    assert!(third.leased());
    third.sent(Side::Single);
    let (t3, mut turn3) = hold_panicking(engine, &members, -100, 10);
    drop(third);
    assert_eq!(engine.unheard(), 3);
    assert_eq!(charged_words(engine), 0);
    redeem(engine, &members, -100, 10, t3, &mut turn3);
}

#[tokio::test]
async fn told_apart_abandoned_and_released_catch_panicking_wakers() {
    let engine = hosted(&single_spec(1));
    let members = PublishedList::new(pool(1));

    let mut first = place(engine, &members, -100, 0, None).expect("gen 1 room");
    assert!(first.leased());
    engine
        .apply(validated(&single_spec(2)))
        .expect("applies gen 2");
    assert_eq!(engine.in_force().spec.generation(), 2);
    drop(place(engine, &members, -100, 0, None).expect("gen 2 staffs its pool"));
    first.sent(Side::Single);
    assert_eq!(held(engine), (vec![1.0], 0));
    let (t1, mut turn1) = hold_panicking(engine, &members, -100, 0);
    drop(first);
    assert_eq!(engine.unheard(), 1);
    redeem(engine, &members, -100, 0, t1, &mut turn1);

    let mut second = place(engine, &members, -100, 0, None).expect("gen 2 room");
    assert!(second.leased());
    engine
        .apply(validated(&single_spec(3)))
        .expect("applies gen 3");
    assert_eq!(engine.in_force().spec.generation(), 3);
    drop(place(engine, &members, -100, 0, None).expect("gen 3 staffs its pool"));
    second.sent(Side::Single);
    assert_eq!(held(engine), (vec![1.0], 0));
    let (t2, mut turn2) = hold_panicking(engine, &members, -100, 0);
    second
        .lease_mut()
        .expect("leased guard")
        .released(ReleaseReason::ClientGone, Instant::now());
    drop(second);
    assert_eq!(engine.unheard(), 2);
    redeem(engine, &members, -100, 0, t2, &mut turn2);
}

#[tokio::test]
async fn listed_guard_drop_catches_panicking_wakers() {
    let engine = counting_hosted(&in_flight_spec(1));
    let members = PublishedList::new(pool(1));

    let (first, _wait) = engine.preemptible(|| place(engine, &members, -100, 0, None));
    let guard = placed_guard(first.expect("room"));
    let end = RequestEnd::of(&guard);
    assert!(!end.is_empty());
    let (t1, mut turn1) = hold_panicking(engine, &members, -100, 0);
    drop(guard);
    assert_eq!(engine.unheard(), 1);
    redeem(engine, &members, -100, 0, t1, &mut turn1);
    drop(end);

    let (victim, wait) = engine.preemptible(|| place(engine, &members, -100, 0, None));
    let guard = placed_guard(victim.expect("victim places"));
    let wait = wait.expect("victim is listed");
    let end = RequestEnd::of(&guard);
    assert!(!end.is_empty());
    let (t2, mut turn2) = hold_panicking(engine, &members, -5, 0);
    assert!(put_out(&wait).is_some());
    drop(guard);
    assert_eq!(engine.unheard(), 2);
    redeem(engine, &members, -5, 0, t2, &mut turn2);
    drop((end, wait));
}

#[tokio::test]
async fn wake_owed_in_word_on_replaced_document_catches_panicking_waker() {
    let engine = hosted(&single_spec(1));
    let members = PublishedList::new(pool(1));
    let replaced = engine.in_force();
    engine
        .apply(validated(&single_spec(2)))
        .expect("applies gen 2");

    let mut first = place(engine, &members, -100, 0, None).expect("fills gen 2");
    let key = Key::Seed(first.lease_mut().expect("leased").decision().trace().seed);
    let (ticket, mut turn) = hold_panicking(engine, &members, -100, 0);

    let current = engine.in_force();
    current
        .spec
        .engine()
        .admitted()
        .expect("gen 2 admission")
        .unbook(key, FIRST);
    assert_eq!(engine.unheard(), 0);

    engine.wake_owed_in_word(&replaced);
    assert_eq!(engine.unheard(), 1);
    redeem(engine, &members, -100, 0, ticket, &mut turn);
    drop(first);
}
