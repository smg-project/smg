use std::{collections::HashMap, pin::pin, task::Poll, time::Duration};

use smg_worker::{
    load::state::{one_rank_load_reqs_only, LoadReceiver, LoadSnapshot, TestFeed},
    worker::WorkerLoadResponse,
};

use super::*;
use crate::{
    engine::{
        decision::Shed,
        decision_engine::Request,
        framework::{EncodeItems, EncodePlaced},
        in_process::task::tests::monitor,
        view::Constraints,
        EncodeLists, EncoderFacts,
    },
    store::EncodeHandoff,
    tracking::placement::Placement,
};

fn reports_for(entries: &[(&str, i32)], at: Instant) -> HashMap<String, WorkerLoadResponse> {
    let mut map = HashMap::new();
    for &(addr, runs) in entries {
        let mut report = WorkerLoadResponse {
            sampled_at: Some(at),
            ..one_rank_load_reqs_only(0, 0.0, 0.0)
        };
        report.loads[0].num_running_reqs = runs;
        map.insert(addr.to_owned(), report);
    }
    map
}

fn single_reports(runs: &[i32], at: Instant) -> HashMap<String, WorkerLoadResponse> {
    let urls: Vec<String> = (0..runs.len()).map(url).collect();
    let pairs: Vec<(&str, i32)> = urls
        .iter()
        .zip(runs.iter().copied())
        .map(|(u, r)| (u.as_str(), r))
        .collect();
    reports_for(&pairs, at)
}

fn publish(
    engine: &InProcess,
    feed: &TestFeed,
    channel: &mut LoadReceiver,
    reports: &HashMap<String, WorkerLoadResponse>,
    at: Instant,
) {
    feed.publish(reports);
    let snap = Arc::clone(&channel.borrow_and_update());
    engine.reported(&snap, at);
}

fn single_spec(limit: u32, timeout_ms: u32) -> PolicySpec {
    let metrics = json!([{ "name": "sent.requests" }, { "name": "load.running" }]);
    let load_limits = json!({ "single": [{ "limit": limit, "metrics": metrics }] });
    let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": timeout_ms }]);
    queued(holding(stock("round_robin"), 1, load_limits, 8), queues)
}

fn pair_spec(limit: u32, timeout_ms: u32) -> PolicySpec {
    let metrics = json!([{ "name": "sent.requests" }, { "name": "load.running" }]);
    let load_limits = json!({
        "prefill": [{ "limit": limit, "metrics": metrics.clone() }],
        "decode": [{ "limit": limit, "metrics": metrics }],
    });
    let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": timeout_ms }]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    queued(holding(presets, 1, load_limits, 8), queues)
}

fn aged_replace_spec(sized: bool) -> PolicySpec {
    let load_limits = if sized {
        json!({
            "single": [{
                "limit": 200,
                "metrics": [
                    { "name": "load.running", "multiplier": 100.0 },
                    { "name": "sent.uncached_tokens" }
                ]
            }]
        })
    } else {
        json!({
            "single": [{
                "limit": 2,
                "metrics": [
                    { "name": "load.running" },
                    { "name": "sent.requests" }
                ]
            }]
        })
    };
    let queues = json!([
        { "priority": -100, "size": 4, "timeout_ms": 60_000, "starvation_threshold_ms": 50 },
        { "priority": -1, "size": 4, "timeout_ms": 60_000, "reserved_share": 0.75 },
    ]);
    let mut doc = queued(holding(stock("round_robin"), 1, load_limits, 4), queues);
    doc.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;
    doc
}

fn replace_slice(list: &Arc<[Arc<dyn Worker>]>) -> PublishedList {
    let fresh: Arc<[Arc<dyn Worker>]> = list.iter().cloned().collect();
    PublishedList::new(fresh)
}

fn poll_once<F: std::future::Future>(fut: std::pin::Pin<&mut F>) -> Poll<F::Output> {
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    fut.poll(&mut cx)
}

fn place_single<'a>(
    engine: &'static InProcess,
    members: &'a PublishedList,
    ticket: Option<Ticket>,
) -> Result<Placement<'a>, Unplaced> {
    let req = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
    engine.place(&req)
}

fn place_tokens<'a>(
    engine: &'static InProcess,
    members: &'a PublishedList,
    tokens: &'a [u32],
    ticket: Option<Ticket>,
) -> Result<Placement<'a>, Unplaced> {
    let req = PlaceRequest {
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
    };
    engine.place(&req)
}

fn place_pair<'a>(
    engine: &'static InProcess,
    prefill: &'a PublishedList,
    decode: &'a PublishedList,
    classes: &'a PartnerClasses,
    ticket: Option<Ticket>,
) -> Result<Placement<'a>, Unplaced> {
    let lists = PairLists {
        prefill: prefill.lent(),
        decode: decode.lent(),
        classes,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    };
    let req = request(-100, 0, ticket, WorkerLists::Pair(lists));
    engine.place(&req)
}

fn ask_at(
    engine: &InProcess,
    members: &PublishedList,
    gateway: GatewayId,
    ticket: Option<u64>,
    at: Instant,
) -> Decision {
    let mut asks = Asks::of(stated(), Some(members));
    asks.request.facts.priority = -100;
    asks.request.facts.prompt_tokens = 10;
    let asker = Asker {
        ticket,
        wait_left: None,
        minted_under: LeaseId::OWN,
        holds: true,
        gateway,
        body_tokens: 0,
    };
    let doc = engine.in_force();
    let own = engine.under(&doc).for_ticket(ticket, gateway);
    own.decide_without_lease_beside(&asks, Some(&asker), at, None)
        .expect("decision succeeds")
        .0
}

#[tokio::test]
async fn replacing_a_worker_list_between_requests_keeps_held_tickets_queued_past_limit() {
    let engine = hosted(&single_spec(1, 5_000));
    let workers = pool(1);
    let list1 = PublishedList::new(Arc::clone(&workers));
    let t0 = Instant::now();
    let (feed, mut channel) = monitor(&single_reports(&[1], t0));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    let Err(Unplaced::Held(first)) = place_single(engine, &list1, None).map(|_| ()) else {
        panic!("first request must be held at limit 1");
    };
    let Err(Unplaced::Held(second)) = place_single(engine, &list1, None).map(|_| ()) else {
        panic!("second request must be held behind first");
    };

    let list2 = replace_slice(&workers);
    drop((list1, workers));

    engine.sweep(Instant::now());
    assert_eq!(engine.turn(first).await, Turn::Now);
    let retry = place_single(engine, &list2, Some(first)).map(|_| ());
    let Err(Unplaced::Held(rearmed)) = retry else {
        panic!("replacement list at limit 1 must not release held request past limit: {retry:?}");
    };
    assert_eq!(rearmed.id, first.id);
    assert_eq!(counted(engine, AdmissionResult::Held), 2);
    let mut second_turn = pin!(engine.turn(second));
    assert_eq!(poll_once(second_turn.as_mut()), Poll::Pending);

    let t1 = Instant::now();
    publish(engine, &feed, &mut channel, &single_reports(&[0], t1), t1);
    assert_eq!(engine.turn(rearmed).await, Turn::Now);
    let placed =
        place_single(engine, &list2, Some(rearmed)).expect("booked turn places once room opens");
    assert_eq!(poll_once(second_turn.as_mut()), Poll::Pending);
    drop(placed);
    assert_eq!(second_turn.await, Turn::Now);
}

#[tokio::test]
async fn replacing_a_pair_worker_list_between_requests_keeps_held_pairs_queued() {
    let engine = hosted(&pair_spec(1, 5_000));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let classes = PartnerClasses::number(1, [&[0_u32][..], &[0][..]]);
    let prefill1 = PublishedList::new(Arc::clone(&prefills));
    let decode1 = PublishedList::new(Arc::clone(&decodes));
    let t0 = Instant::now();
    let (feed, mut channel) = monitor(&reports_for(
        &[(prefills[0].url(), 1), (decodes[0].url(), 1)],
        t0,
    ));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    let Err(Unplaced::Held(first)) =
        place_pair(engine, &prefill1, &decode1, &classes, None).map(|_| ())
    else {
        panic!("first pair must be held at limit 1");
    };
    let Err(Unplaced::Held(second)) =
        place_pair(engine, &prefill1, &decode1, &classes, None).map(|_| ())
    else {
        panic!("second pair must be held behind first");
    };

    let prefill2 = replace_slice(&prefills);
    let decode2 = replace_slice(&decodes);
    drop((prefill1, decode1, prefills, decodes));

    engine.sweep(Instant::now());
    assert_eq!(engine.turn(first).await, Turn::Now);
    let retry = place_pair(engine, &prefill2, &decode2, &classes, Some(first)).map(|_| ());
    let Err(Unplaced::Held(rearmed)) = retry else {
        panic!("replacement pair lists at limit 1 must keep pair held: {retry:?}");
    };
    assert_eq!(rearmed.id, first.id);
    let mut second_turn = pin!(engine.turn(second));
    assert_eq!(poll_once(second_turn.as_mut()), Poll::Pending);

    let t1 = Instant::now();
    let idle = reports_for(
        &[
            (prefill2.workers()[0].url(), 0),
            (decode2.workers()[0].url(), 0),
        ],
        t1,
    );
    publish(engine, &feed, &mut channel, &idle, t1);
    assert_eq!(engine.turn(rearmed).await, Turn::Now);
    let placed = place_pair(engine, &prefill2, &decode2, &classes, Some(rearmed))
        .expect("booked pair places");
    assert_eq!(poll_once(second_turn.as_mut()), Poll::Pending);
    drop(placed);
    assert_eq!(second_turn.await, Turn::Now);
}

#[tokio::test]
async fn replacing_a_worker_list_preserves_ticket_deadline_when_still_full_and_when_late_with_room()
{
    let engine = hosted(&single_spec(1, 1_000));
    let workers = pool(1);
    let list1 = PublishedList::new(Arc::clone(&workers));
    let t0 = Instant::now();
    let (feed, mut channel) = monitor(&single_reports(&[1], t0));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    let Decision::Queue(first) = ask_at(engine, &list1, GatewayId::LOCAL, None, t0) else {
        panic!("first request must be held");
    };
    let t400 = t0 + Duration::from_millis(400);
    let list2 = replace_slice(&workers);
    drop((list1, workers));
    engine.sweep(t400);
    assert_eq!(
        engine
            .turn(Ticket {
                id: first.ticket,
                max_wait_micros: first.max_wait_micros,
            })
            .await,
        Turn::Now
    );

    let Decision::Queue(rearmed) =
        ask_at(engine, &list2, GatewayId::LOCAL, Some(first.ticket), t400)
    else {
        panic!("rearmed ticket must stay held");
    };
    assert_eq!(rearmed.ticket, first.ticket);
    assert_eq!(rearmed.max_wait_micros, 600_000);

    // Late retry past original deadline must expire rather than book newly freed room.
    let engine2 = hosted(&single_spec(1, 1_000));
    let workers2 = pool(1);
    let list2a = PublishedList::new(Arc::clone(&workers2));
    let s0 = Instant::now();
    let (feed2, mut channel2) = monitor(&single_reports(&[1], s0));
    engine2.reported(&Arc::clone(&channel2.borrow_and_update()), s0);
    let Decision::Queue(late) = ask_at(engine2, &list2a, GatewayId::LOCAL, None, s0) else {
        panic!("first request must be held");
    };
    let s500 = s0 + Duration::from_millis(500);
    let Decision::Queue(behind) = ask_at(engine2, &list2a, GatewayId::LOCAL, None, s500) else {
        panic!("second request must be held");
    };

    let s900 = s0 + Duration::from_millis(900);
    let list2b = replace_slice(&workers2);
    drop((list2a, workers2));
    engine2.sweep(s900);
    assert_eq!(
        engine2
            .turn(Ticket {
                id: late.ticket,
                max_wait_micros: late.max_wait_micros,
            })
            .await,
        Turn::Now
    );

    let s1100 = s0 + Duration::from_millis(1_100);
    publish(
        engine2,
        &feed2,
        &mut channel2,
        &single_reports(&[0], s1100),
        s1100,
    );
    let retry = ask_at(engine2, &list2b, GatewayId::LOCAL, Some(late.ticket), s1100);
    let Decision::Queue(expired) = retry else {
        panic!("late list-ask retry past deadline must not pass: {retry:?}");
    };
    assert_eq!(expired.ticket, late.ticket);
    assert_eq!(expired.max_wait_micros, 0);
    assert!(matches!(
        engine2
            .turn(Ticket {
                id: expired.ticket,
                max_wait_micros: 0,
            })
            .await,
        Turn::Waited { .. }
    ));
    assert_eq!(
        engine2
            .turn(Ticket {
                id: behind.ticket,
                max_wait_micros: behind.max_wait_micros,
            })
            .await,
        Turn::Now
    );
    assert!(matches!(
        ask_at(
            engine2,
            &list2b,
            GatewayId::LOCAL,
            Some(behind.ticket),
            s1100
        ),
        Decision::Pick(_)
    ));
    drop((feed, feed2));
}

#[tokio::test]
async fn replacing_a_worker_list_under_exhausted_rate_limit_does_not_recharge() {
    let mut doc = single_spec(1, 5_000);
    doc.admissions
        .get_mut("batch")
        .expect("batch admission")
        .rate_limits = serde_json::from_value(json!([{
        "by": "admission",
        "requests_per_minute": 1,
        "mode": "enforce"
    }]))
    .expect("valid request rate limit");
    let engine = hosted(&doc);
    let workers = pool(1);
    let list1 = PublishedList::new(Arc::clone(&workers));
    let t0 = Instant::now();
    let (feed, mut channel) = monitor(&single_reports(&[1], t0));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    let Err(Unplaced::Held(first)) = place_single(engine, &list1, None).map(|_| ()) else {
        panic!("first request must be held after paying rate limit");
    };

    let list2 = replace_slice(&workers);
    drop((list1, workers));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(first).await, Turn::Now);

    let retry = place_single(engine, &list2, Some(first)).map(|_| ());
    let Err(Unplaced::Held(rearmed)) = retry else {
        panic!("retry must not shed FlowLimit or pass past limit: {retry:?}");
    };
    assert_eq!(rearmed.id, first.id);

    let t1 = Instant::now();
    publish(engine, &feed, &mut channel, &single_reports(&[0], t1), t1);
    assert_eq!(engine.turn(rearmed).await, Turn::Now);
    let placed = place_single(engine, &list2, Some(rearmed));
    assert!(
        placed.is_ok(),
        "booked turn must reuse initial rate-limit payment: {:?}",
        placed.err()
    );
}

#[tokio::test]
async fn closing_admission_during_list_ask_retry_refuses_without_passing_or_recharging() {
    let tokens = [1_u32; 10];
    for sized in [false, true] {
        let mut doc = if sized {
            let load_limits = json!({
                "single": [{
                    "limit": 100,
                    "metrics": [
                        { "name": "load.running", "multiplier": 100.0 },
                        { "name": "sent.uncached_tokens" }
                    ]
                }]
            });
            let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 5_000 }]);
            queued(holding(stock("round_robin"), 1, load_limits, 8), queues)
        } else {
            single_spec(1, 5_000)
        };
        doc.admissions
            .get_mut("batch")
            .expect("batch admission")
            .rate_limits = serde_json::from_value(json!([{
            "by": "admission",
            "requests_per_minute": 1,
            "mode": "enforce"
        }]))
        .expect("valid request rate limit");

        let engine = hosted(&doc);
        let workers = pool(1);
        let list1 = PublishedList::new(Arc::clone(&workers));
        let t0 = Instant::now();
        let (feed, mut channel) = monitor(&single_reports(&[1], t0));
        engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

        let Err(Unplaced::Held(first)) = place_tokens(engine, &list1, &tokens, None).map(|_| ())
        else {
            panic!("sized={sized}: request must be held");
        };

        let list2 = replace_slice(&workers);
        drop((list1, workers));
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(first).await, Turn::Now);

        engine.close_admission();
        let t1 = Instant::now();
        publish(engine, &feed, &mut channel, &single_reports(&[0], t1), t1);

        let retry = place_tokens(engine, &list2, &tokens, Some(first)).map(|_| ());
        assert!(
            matches!(
                retry,
                Err(Unplaced::Shed {
                    reason: ShedReason::PolicyDeclined,
                    emptied_by: ADMISSION_CLOSED,
                    ..
                })
            ),
            "sized={sized}: retry behind close must refuse as ADMISSION_CLOSED even when room opens: {retry:?}"
        );
        assert_eq!(counted(engine, AdmissionResult::Closed), 0);
    }
}

#[test]
fn a_starved_ticket_supplying_a_replacement_list_takes_reserved_headroom() {
    for sized in [false, true] {
        let engine = hosted(&aged_replace_spec(sized));
        let workers = pool(1);
        let list1 = PublishedList::new(Arc::clone(&workers));
        let t0 = Instant::now();
        let (feed, mut channel) = monitor(&single_reports(&[1], t0));
        engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

        let Decision::Queue(first) = ask_at(engine, &list1, GatewayId::LOCAL, None, t0) else {
            panic!("sized={sized}: band -100 must be held at load 1");
        };

        let list2 = replace_slice(&workers);
        drop((list1, workers));
        let t60 = t0 + Duration::from_millis(60);
        engine.sweep(t60);

        let decision = ask_at(engine, &list2, GatewayId::LOCAL, Some(first.ticket), t60);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "sized={sized}: starved ticket supplying replacement list must take reserved headroom: {decision:?}"
        );
        drop((feed, channel));
    }
}

#[tokio::test]
async fn replacing_with_an_empty_worker_list_wakes_all_held_tickets() {
    let engine = hosted(&single_spec(1, 5_000));
    let workers = pool(1);
    let list1 = PublishedList::new(Arc::clone(&workers));
    let t0 = Instant::now();
    let (feed, mut channel) = monitor(&single_reports(&[1], t0));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    let Err(Unplaced::Held(first)) = place_single(engine, &list1, None).map(|_| ()) else {
        panic!("first must be held");
    };
    let Err(Unplaced::Held(second)) = place_single(engine, &list1, None).map(|_| ()) else {
        panic!("second must be held");
    };

    drop((list1, workers));
    let empty = PublishedList::new(pool(0));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(first).await, Turn::Now);

    let mut second_turn = pin!(engine.turn(second));
    assert_eq!(poll_once(second_turn.as_mut()), Poll::Pending);

    assert!(matches!(
        place_single(engine, &empty, Some(first)).map(|_| ()),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
    assert_eq!(
        poll_once(second_turn.as_mut()),
        Poll::Ready(Turn::Now),
        "empty replacement list must wake remaining held tickets immediately"
    );
    assert!(matches!(
        place_single(engine, &empty, Some(second)).map(|_| ()),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
    drop((feed, channel));
}

#[test]
fn a_controller_list_ask_retry_rearms_without_recharging_or_bypassing_close() {
    let mut doc = single_spec(1, 5_000);
    doc.admissions
        .get_mut("batch")
        .expect("batch admission")
        .rate_limits = serde_json::from_value(json!([{
        "by": "admission",
        "requests_per_minute": 1,
        "mode": "enforce"
    }]))
    .expect("valid request rate limit");
    let engine = hosted(&doc);
    let workers = pool(1);
    let list1 = PublishedList::new(Arc::clone(&workers));
    let t0 = Instant::now();
    let (feed, mut channel) = monitor(&single_reports(&[1], t0));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    let gw = GatewayId(7);
    let turns = engine.tickets.turned_of(gw);
    let Decision::Queue(first) = ask_at(engine, &list1, gw, None, t0) else {
        panic!("controller request must be held");
    };

    let list2 = replace_slice(&workers);
    drop((list1, workers));
    let t100 = t0 + Duration::from_millis(100);
    engine.sweep(t100);
    assert_eq!(
        turns.take(),
        vec![first.ticket],
        "remote gateway must receive list-ask wake on Turned"
    );

    let Decision::Queue(rearmed) = ask_at(engine, &list2, gw, Some(first.ticket), t100) else {
        panic!("controller retry on full replacement list must stay held without FlowLimit shed");
    };
    assert_eq!(rearmed.ticket, first.ticket);
    assert_eq!(rearmed.max_wait_micros, 4_900_000);

    // Replace again, close admission before retry, then free worker: must still refuse Closed.
    let list3 = replace_slice(list2.workers());
    drop(list2);
    let t200 = t0 + Duration::from_millis(200);
    engine.sweep(t200);
    assert_eq!(turns.take(), vec![first.ticket]);
    engine.close_admission();
    let t300 = t0 + Duration::from_millis(300);
    publish(
        engine,
        &feed,
        &mut channel,
        &single_reports(&[0], t300),
        t300,
    );
    let closed = ask_at(engine, &list3, gw, Some(first.ticket), t300);
    assert!(
        matches!(
            closed,
            Decision::Shed(Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: ADMISSION_CLOSED,
                ..
            })
        ),
        "controller retry behind close must refuse ADMISSION_CLOSED: {closed:?}"
    );
}

#[tokio::test]
async fn swept_expired_list_ask_preserves_pushed_retry_hint() {
    let mut doc1 = single_spec(1, 1_000);
    doc1.admissions
        .get_mut("batch")
        .expect("batch admission")
        .scheduler
        .as_mut()
        .expect("scheduler")
        .retry_after_s = Some(serde_json::from_value(json!({ "min": 1, "max": 1 })).unwrap());
    let engine = hosted(&doc1);
    let workers = pool(1);
    let list1 = PublishedList::new(Arc::clone(&workers));
    let t0 = Instant::now();
    let (_feed, mut channel) = monitor(&single_reports(&[1], t0));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    let Decision::Queue(first) = ask_at(engine, &list1, GatewayId::LOCAL, None, t0) else {
        panic!("first request must be held");
    };

    let mut doc2 = single_spec(1, 1_000);
    doc2.generation = 2;
    doc2.admissions
        .get_mut("batch")
        .expect("batch admission")
        .scheduler
        .as_mut()
        .expect("scheduler")
        .retry_after_s = Some(serde_json::from_value(json!({ "min": 30, "max": 30 })).unwrap());
    engine.apply(validated(&doc2)).expect("apply pushed spec");

    let list2 = replace_slice(&workers);
    drop((list1, workers));
    let t900 = t0 + Duration::from_millis(900);
    engine.sweep(t900);
    assert_eq!(
        engine
            .turn(Ticket {
                id: first.ticket,
                max_wait_micros: first.max_wait_micros,
            })
            .await,
        Turn::Now
    );

    let t1100 = t0 + Duration::from_millis(1_100);
    let Decision::Queue(expired) =
        ask_at(engine, &list2, GatewayId::LOCAL, Some(first.ticket), t1100)
    else {
        panic!("expired list-ask retry must return zero-budget hold");
    };
    assert_eq!(expired.max_wait_micros, 0);

    let turn = engine.turn(Ticket {
        id: expired.ticket,
        max_wait_micros: 0,
    });
    engine.sweep(t1100 + Duration::from_secs(10));
    assert_eq!(
        turn.await,
        Turn::Waited {
            retry_after_secs: 30
        }
    );
}

#[tokio::test]
async fn best_fit_list_replace_rearms_when_no_worker_fits_and_places_when_room_opens() {
    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [
                { "name": "load.running" },
                { "name": "sent.uncached_tokens" }
            ]
        }]
    });
    let queues = json!([{
        "priority": -1,
        "size": 8,
        "timeout_ms": 5_000,
        "order": "best-fit",
        "starvation_threshold_ms": 4_000
    }]);
    let doc = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = hosted(&doc);
    let workers = pool(2);
    let list1 = PublishedList::new(Arc::clone(&workers));
    let t0 = Instant::now();
    let (feed, mut channel) = monitor(&single_reports(&[100, 100], t0));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    let tokens = [1_u32; 50];
    let Err(Unplaced::Held(first)) = place_tokens(engine, &list1, &tokens, None).map(|_| ()) else {
        panic!("50-token request must be held when workers are full");
    };

    let list2 = replace_slice(&workers);
    drop((list1, workers));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(first).await, Turn::Now);

    let t1 = Instant::now();
    publish(
        engine,
        &feed,
        &mut channel,
        &single_reports(&[60, 60], t1),
        t1,
    );
    let retry = place_tokens(engine, &list2, &tokens, Some(first)).map(|_| ());
    let Err(Unplaced::Held(rearmed)) = retry else {
        panic!("best-fit list-ask retry must stay held when no replacement worker fits: {retry:?}");
    };
    assert_eq!(rearmed.id, first.id);

    let t2 = Instant::now();
    publish(
        engine,
        &feed,
        &mut channel,
        &single_reports(&[40, 60], t2),
        t2,
    );
    assert_eq!(engine.turn(rearmed).await, Turn::Now);
    place_tokens(engine, &list2, &tokens, Some(rearmed)).expect("places once worker has 60 free");
}

#[tokio::test]
async fn empty_replacement_decode_pool_wakes_all_held_pairs() {
    let load_limits = json!({
        "prefill": [{
            "limit": 1,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.running" }]
        }],
        "decode": [{
            "limit": 1,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.running" }]
        }],
        "encode": [{
            "limit": 1,
            "metrics": [{ "name": "load.running" }]
        }]
    });
    let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 5_000 }]);
    let presets =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("epd presets");
    let engine = hosted(&queued(holding(presets, 1, load_limits, 8), queues));

    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let encoders = side("encoder", WorkerType::Regular, 1);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let prefill1 = PublishedList::new(Arc::clone(&prefills));
    let decode1 = PublishedList::new(Arc::clone(&decodes));
    let encoder1 = PublishedList::new(Arc::clone(&encoders));
    let t0 = Instant::now();
    let (_feed, mut channel) = monitor(&reports_for(
        &[
            (prefills[0].url(), 1),
            (decodes[0].url(), 0),
            (encoders[0].url(), 0),
        ],
        t0,
    ));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    let place_epd = |p: &PublishedList,
                     d: &PublishedList,
                     e: &PublishedList,
                     c: &PartnerClasses,
                     ticket: Option<Ticket>| {
        let lists = EncodeLists {
            pair: PairLists {
                prefill: p.lent(),
                decode: d.lent(),
                classes: c,
                admission: &Open,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            },
            encoders: e.lent(),
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: &[EncoderFacts {
                class: 1,
                handoff: EncodeHandoff::Rendezvous,
                references: false,
            }],
            prefill_classes: &[1],
            prepared_input: false,
        };
        engine
            .place(&request(-100, 0, ticket, WorkerLists::Encode(lists)))
            .map(|_| ())
    };

    let Err(Unplaced::Held(first)) = place_epd(&prefill1, &decode1, &encoder1, &classes, None)
    else {
        panic!("first pair must be held while prefill is full");
    };
    let Err(Unplaced::Held(second)) = place_epd(&prefill1, &decode1, &encoder1, &classes, None)
    else {
        panic!("second pair must be held behind first");
    };

    let prefill2 = replace_slice(&prefills);
    let empty_encoders = PublishedList::new(pool(0));
    drop((prefill1, prefills, encoder1, encoders));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(first).await, Turn::Now);
    let mut second_turn = pin!(engine.turn(second));
    assert_eq!(poll_once(second_turn.as_mut()), Poll::Pending);

    let retry_empty_enc = place_epd(&prefill2, &decode1, &empty_encoders, &classes, Some(first));
    let Err(Unplaced::Held(rearmed)) = retry_empty_enc else {
        panic!("empty replacement encoder list must keep pair held: {retry_empty_enc:?}");
    };
    assert_eq!(rearmed.id, first.id);
    assert_eq!(poll_once(second_turn.as_mut()), Poll::Pending);

    let prefill3 = replace_slice(prefill2.workers());
    let empty_decodes = PublishedList::new(pool(0));
    let empty_classes = PartnerClasses::number(0, [&[][..]]);
    drop((prefill2, decode1, decodes));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(rearmed).await, Turn::Now);

    let retry_empty_dec = place_epd(
        &prefill3,
        &empty_decodes,
        &empty_encoders,
        &empty_classes,
        Some(rearmed),
    );
    assert!(
        matches!(
            retry_empty_dec,
            Err(Unplaced::Shed {
                reason: ShedReason::NoEndpoints,
                ..
            })
        ),
        "empty replacement report-only decode pool must shed NoEndpoints: {retry_empty_dec:?}"
    );
    assert_eq!(
        poll_once(second_turn.as_mut()),
        Poll::Ready(Turn::Now),
        "empty replacement report-only decode pool must wake remaining held pairs immediately"
    );
    assert!(matches!(
        place_epd(
            &prefill3,
            &empty_decodes,
            &empty_encoders,
            &empty_classes,
            Some(second),
        ),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
}

#[test]
fn starved_list_ask_retry_takes_reserved_headroom_after_earlier_request_staffed_list() {
    for sized in [false, true] {
        let engine = hosted(&aged_replace_spec(sized));
        let workers = pool(1);
        let list1 = PublishedList::new(Arc::clone(&workers));
        let t0 = Instant::now();
        let (_feed, mut channel) = monitor(&single_reports(&[1], t0));
        engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

        let Decision::Queue(first) = ask_at(engine, &list1, GatewayId::LOCAL, None, t0) else {
            panic!("sized={sized}: band -100 must be held at load 1");
        };

        let list2 = replace_slice(&workers);
        drop((list1, workers));
        let t30 = t0 + Duration::from_millis(30);
        engine.sweep(t30);

        let t40 = t0 + Duration::from_millis(40);
        let Decision::Queue(second) = ask_at(engine, &list2, GatewayId::LOCAL, None, t40) else {
            panic!("sized={sized}: second low-band arrival at 40ms must staff list2 and queue");
        };
        assert_ne!(second.ticket, first.ticket);

        let t60 = t0 + Duration::from_millis(60);
        let decision = ask_at(engine, &list2, GatewayId::LOCAL, Some(first.ticket), t60);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "sized={sized}: starved retry on cached replacement list must take reserved headroom: {decision:?}"
        );
    }
}

#[tokio::test]
async fn overlapping_empty_decode_list_does_not_release_held_pairs_before_decode_registers() {
    let load_limits = json!({
        "prefill": [{
            "limit": 1,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.running" }]
        }],
        "decode": [{
            "limit": 1,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.running" }]
        }]
    });
    let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 5_000 }]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    let engine = hosted(&queued(holding(presets, 1, load_limits, 8), queues));

    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let empty_classes = PartnerClasses::number(0, [&[][..]]);
    let prefill1 = PublishedList::new(Arc::clone(&prefills));
    let empty_decode = PublishedList::new(pool(0));
    let decode1 = PublishedList::new(Arc::clone(&decodes));
    let t0 = Instant::now();
    let (_feed, mut channel) = monitor(&reports_for(
        &[(prefills[0].url(), 1), (decodes[0].url(), 0)],
        t0,
    ));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    assert!(matches!(
        place_pair(engine, &prefill1, &empty_decode, &empty_classes, None),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));

    let Err(Unplaced::Held(first)) = place_pair(engine, &prefill1, &decode1, &classes, None) else {
        panic!("first pair must be held while prefill is full");
    };
    let Err(Unplaced::Held(second)) = place_pair(engine, &prefill1, &decode1, &classes, None)
    else {
        panic!("second pair must be held behind first");
    };
    let mut first_turn = pin!(engine.turn(first));
    let mut second_turn = pin!(engine.turn(second));
    assert_eq!(poll_once(first_turn.as_mut()), Poll::Pending);
    assert_eq!(poll_once(second_turn.as_mut()), Poll::Pending);

    let prefill2 = replace_slice(&prefills);
    let decode2 = replace_slice(&decodes);
    drop((prefill1, prefills, decode1, decodes));

    let arrival = place_pair(engine, &prefill2, &decode2, &classes, None);
    let Err(Unplaced::Held(third)) = arrival else {
        panic!("arrival on fresh nonempty lists must stay held while prefill is full: {arrival:?}");
    };
    assert_eq!(
        poll_once(first_turn.as_mut()),
        Poll::Pending,
        "registering prefill before decode must not release first held pair"
    );
    assert_eq!(
        poll_once(second_turn.as_mut()),
        Poll::Pending,
        "registering prefill before decode must not release second held pair"
    );

    let prefill3 = replace_slice(prefill2.workers());
    drop((prefill2, decode2));
    assert!(matches!(
        place_pair(engine, &prefill3, &empty_decode, &empty_classes, None),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
    assert_eq!(
        poll_once(first_turn.as_mut()),
        Poll::Ready(Turn::Now),
        "cached empty decode list must still wake held pairs immediately once populated decode drops"
    );
    assert_eq!(poll_once(second_turn.as_mut()), Poll::Ready(Turn::Now));
    assert_eq!(engine.turn(third).await, Turn::Now);
}

#[tokio::test]
async fn overlapping_empty_decode_list_does_not_release_held_epd_pairs_on_encoders_ask() {
    let load_limits = json!({
        "prefill": [{
            "limit": 1,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.running" }]
        }],
        "decode": [{
            "limit": 1,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.running" }]
        }],
        "encode": [{
            "limit": 1,
            "metrics": [{ "name": "load.running" }]
        }]
    });
    let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 5_000 }]);
    let presets =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("epd presets");
    let engine = hosted(&queued(holding(presets, 1, load_limits, 8), queues));

    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let encoders = side("encoder", WorkerType::Regular, 1);
    let prefill_url = prefills[0].url().to_owned();
    let decode_url = decodes[0].url().to_owned();
    let encoder_url = encoders[0].url().to_owned();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let empty_classes = PartnerClasses::number(0, [&[][..]]);
    let prefill1 = PublishedList::new(Arc::clone(&prefills));
    let empty_decode = PublishedList::new(pool(0));
    let decode1 = PublishedList::new(Arc::clone(&decodes));
    let encoder1 = PublishedList::new(Arc::clone(&encoders));
    let t0 = Instant::now();
    let (feed, mut channel) = monitor(&reports_for(
        &[(&prefill_url, 1), (&decode_url, 0), (&encoder_url, 0)],
        t0,
    ));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    let place_epd = |p: &PublishedList,
                     d: &PublishedList,
                     e: &PublishedList,
                     c: &PartnerClasses,
                     ticket: Option<Ticket>| {
        let lists = EncodeLists {
            pair: PairLists {
                prefill: p.lent(),
                decode: d.lent(),
                classes: c,
                admission: &Open,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            },
            encoders: e.lent(),
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: &[EncoderFacts {
                class: 1,
                handoff: EncodeHandoff::Rendezvous,
                references: false,
            }],
            prefill_classes: &[1],
            prepared_input: false,
        };
        engine
            .place(&request(-100, 0, ticket, WorkerLists::Encode(lists)))
            .map(|_| ())
    };

    assert!(matches!(
        place_epd(&prefill1, &empty_decode, &encoder1, &empty_classes, None),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));

    let Err(Unplaced::Held(first)) = place_epd(&prefill1, &decode1, &encoder1, &classes, None)
    else {
        panic!("first epd pair must be held while prefill is full");
    };
    let mut first_turn = pin!(engine.turn(first));
    assert_eq!(poll_once(first_turn.as_mut()), Poll::Pending);

    let prefill2 = replace_slice(&prefills);
    let decode2 = replace_slice(&decodes);
    let encoder2 = replace_slice(&encoders);
    drop((prefill1, prefills, decode1, decodes, encoder1, encoders));

    let arrival = place_epd(&prefill2, &decode2, &encoder2, &classes, None);
    assert!(
        matches!(arrival, Err(Unplaced::Held(_))),
        "epd request with fresh lists must stay held while prefill is full: {arrival:?}"
    );
    assert_eq!(
        poll_once(first_turn.as_mut()),
        Poll::Pending,
        "asking fresh encoder list before pair must not release held epd pair"
    );

    let t1 = Instant::now();
    publish(
        engine,
        &feed,
        &mut channel,
        &reports_for(
            &[(&prefill_url, 0), (&decode_url, 0), (&encoder_url, 0)],
            t1,
        ),
        t1,
    );
    assert_eq!(poll_once(first_turn.as_mut()), Poll::Ready(Turn::Now));
    place_epd(&prefill2, &decode2, &encoder2, &classes, Some(first))
        .expect("held epd pair places once prefill capacity opens");
}

#[tokio::test]
async fn overlapping_empty_decode_list_does_not_release_when_prefill_opens_but_decode_stays_full() {
    let engine = hosted(&pair_spec(1, 5_000));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let empty_classes = PartnerClasses::number(0, [&[][..]]);
    let prefill1 = PublishedList::new(Arc::clone(&prefills));
    let empty_decode = PublishedList::new(pool(0));
    let decode1 = PublishedList::new(Arc::clone(&decodes));
    let t0 = Instant::now();
    let (_feed, mut channel) = monitor(&reports_for(
        &[(prefills[0].url(), 0), (decodes[0].url(), 1)],
        t0,
    ));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    assert!(matches!(
        place_pair(engine, &prefill1, &empty_decode, &empty_classes, None),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));

    let Err(Unplaced::Held(first)) = place_pair(engine, &prefill1, &decode1, &classes, None) else {
        panic!("first pair must be held while decode is full");
    };
    let mut first_turn = pin!(engine.turn(first));
    assert_eq!(poll_once(first_turn.as_mut()), Poll::Pending);

    let prefill2 = replace_slice(&prefills);
    let decode2 = replace_slice(&decodes);
    drop((prefill1, prefills, decode1, decodes));

    let arrival = place_pair(engine, &prefill2, &decode2, &classes, None);
    assert!(
        matches!(arrival, Err(Unplaced::Held(_))),
        "arrival on free prefill and full decode must stay held: {arrival:?}"
    );
    assert_eq!(
        poll_once(first_turn.as_mut()),
        Poll::Pending,
        "free prefill joining before full decode must not wake held pair"
    );
}

#[tokio::test]
async fn joining_another_models_list_wakes_other_models_newly_empty_pool() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 5_000 }]);
    let engine = hosted(&queued(
        holding(stock("round_robin"), 1, load_limits, 8),
        queues,
    ));
    let empty_a = PublishedList::new(pool(0));
    assert!(matches!(
        engine.place(&request(-100, 0, None, WorkerLists::Single(empty_a.lent()))),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));

    let workers_a = pool(1);
    let list_a = PublishedList::new(Arc::clone(&workers_a));
    let _busy = engine
        .place(&request(-100, 0, None, WorkerLists::Single(list_a.lent())))
        .expect("first model-a request fills the single slot");
    let Err(Unplaced::Held(waiting_a)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(list_a.lent())))
    else {
        panic!("second model-a request must wait while model-a is full");
    };
    let mut turn_a = pin!(engine.turn(waiting_a));
    assert_eq!(poll_once(turn_a.as_mut()), Poll::Pending);

    drop((list_a, workers_a));

    let workers_b: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker("http://model-b-0:8000", "model-b")]);
    let list_b = PublishedList::new(workers_b);
    let req_b = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(list_b.lent()))
    };
    let _placed_b = engine
        .place(&req_b)
        .expect("model-b places with no waiters on its own pool");

    assert_eq!(
        poll_once(turn_a.as_mut()),
        Poll::Ready(Turn::Now),
        "joining model-b must wake model-a's newly empty pool immediately"
    );
    assert!(matches!(
        engine.place(&request(
            -100,
            0,
            Some(waiting_a),
            WorkerLists::Single(empty_a.lent()),
        )),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
}

#[tokio::test]
async fn overlapping_empty_decode_list_does_not_release_held_epd_pairs_on_encoder_reopen() {
    let load_limits = json!({
        "prefill": [{
            "limit": 1,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.running" }]
        }],
        "decode": [{
            "limit": 1,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.running" }]
        }],
        "encode": [{
            "limit": 1,
            "metrics": [{ "name": "load.running" }]
        }]
    });
    let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 5_000 }]);
    let presets =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("epd presets");
    let engine = hosted(&queued(holding(presets, 1, load_limits, 8), queues));

    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let encoders = side("encoder", WorkerType::Regular, 1);
    let prefill_url = prefills[0].url().to_owned();
    let decode_url = decodes[0].url().to_owned();
    let encoder_url = encoders[0].url().to_owned();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let empty_classes = PartnerClasses::number(0, [&[][..]]);
    let prefill1 = PublishedList::new(Arc::clone(&prefills));
    let empty_decode = PublishedList::new(pool(0));
    let decode1 = PublishedList::new(Arc::clone(&decodes));
    let encoder1 = PublishedList::new(Arc::clone(&encoders));
    let t0 = Instant::now();
    let (_feed, mut channel) = monitor(&reports_for(
        &[(&prefill_url, 1), (&decode_url, 0), (&encoder_url, 1)],
        t0,
    ));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    fn build_lists<'a>(
        p: &'a PublishedList,
        d: &'a PublishedList,
        e: &'a PublishedList,
        c: &'a PartnerClasses,
    ) -> EncodeLists<'a> {
        EncodeLists {
            pair: PairLists {
                prefill: p.lent(),
                decode: d.lent(),
                classes: c,
                admission: &Open,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            },
            encoders: e.lent(),
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: &[EncoderFacts {
                class: 1,
                handoff: EncodeHandoff::Rendezvous,
                references: false,
            }],
            prefill_classes: &[1],
            prepared_input: false,
        }
    }

    assert!(matches!(
        engine.place(&request(
            -100,
            0,
            None,
            WorkerLists::Encode(build_lists(
                &prefill1,
                &empty_decode,
                &encoder1,
                &empty_classes
            )),
        )),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
    let Err(Unplaced::Held(first)) = engine.place(&request(
        -100,
        0,
        None,
        WorkerLists::Encode(build_lists(&prefill1, &decode1, &encoder1, &classes)),
    )) else {
        panic!("first epd pair must wait while prefill and encoder are full");
    };
    let mut first_turn = pin!(engine.turn(first));
    assert_eq!(poll_once(first_turn.as_mut()), Poll::Pending);

    let prefill2 = replace_slice(&prefills);
    let decode2 = replace_slice(&decodes);
    let encoder2 = replace_slice(&encoders);
    drop((prefill1, prefills, decode1, decodes, encoder1, encoders));

    let t1 = Instant::now();
    let clear_encoder = LoadSnapshot::from_loads_for_test(vec![
        (
            prefill_url.clone(),
            reports_for(&[(&prefill_url, 1)], t1)[&prefill_url].clone(),
        ),
        (
            decode_url.clone(),
            reports_for(&[(&decode_url, 0)], t1)[&decode_url].clone(),
        ),
        (
            encoder_url.clone(),
            reports_for(&[(&encoder_url, 0)], t1)[&encoder_url].clone(),
        ),
    ]);
    let mut req = Request {
        id: b"",
        facts: RequestFacts {
            model: MODEL,
            phase: Phase::Prefill,
            priority: -100,
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
    let mut placed = EncodePlaced::new();
    let lists2 = build_lists(&prefill2, &decode2, &encoder2, &classes);
    let decision = lists2.decide(
        engine,
        Some(&clear_encoder),
        t1,
        &mut req,
        EncodeItems::default(),
        &mut placed,
    );
    assert!(
        decision.pick().is_some(),
        "unleased text-only epd decision should return a pick: {decision:?}"
    );
    assert_eq!(
        poll_once(first_turn.as_mut()),
        Poll::Pending,
        "clearing encoder mark on text-only epd arrival must not release held pair"
    );
    let mut counted = Vec::new();
    engine.admission_load_limits(|ll| counted.push(ll.workers));
    assert_eq!(counted, [1, 1, 1], "all three replacement pools registered");
}

#[tokio::test]
async fn overlapping_empty_decode_list_does_not_release_held_first_fit_epd_pairs_on_encoders_ask() {
    let load_limits = json!({
        "prefill": [{
            "limit": 100,
            "metrics": [
                { "name": "load.running", "multiplier": 100.0 },
                { "name": "sent.uncached_tokens" }
            ]
        }],
        "decode": [{
            "limit": 1,
            "metrics": [{ "name": "sent.requests" }, { "name": "load.running" }]
        }],
        "encode": [{
            "limit": 1,
            "metrics": [{ "name": "load.running" }]
        }]
    });
    let queues = json!([{
        "priority": -1,
        "size": 8,
        "timeout_ms": 5_000,
        "order": "first-fit",
        "starvation_threshold_ms": 500
    }]);
    let presets =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("epd presets");
    let engine = hosted(&queued(holding(presets, 1, load_limits, 8), queues));

    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let encoders = side("encoder", WorkerType::Regular, 1);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let empty_classes = PartnerClasses::number(0, [&[][..]]);
    let prefill1 = PublishedList::new(Arc::clone(&prefills));
    let empty_decode = PublishedList::new(pool(0));
    let decode1 = PublishedList::new(Arc::clone(&decodes));
    let encoder1 = PublishedList::new(Arc::clone(&encoders));
    let t0 = Instant::now();
    let (_feed, mut channel) = monitor(&reports_for(
        &[
            (prefills[0].url(), 1),
            (decodes[0].url(), 0),
            (encoders[0].url(), 0),
        ],
        t0,
    ));
    engine.reported(&Arc::clone(&channel.borrow_and_update()), t0);

    let tokens = [1_u32; 50];
    let place_sized_epd =
        |p: &PublishedList, d: &PublishedList, e: &PublishedList, c: &PartnerClasses| {
            let lists = EncodeLists {
                pair: PairLists {
                    prefill: p.lent(),
                    decode: d.lent(),
                    classes: c,
                    admission: &Open,
                    prefill_places: None,
                    decode_places: None,
                    prefill_stalled: &[],
                    prefill_held: &[],
                    decode_stalled: &[],
                    decode_held: &[],
                },
                encoders: e.lent(),
                encoders_places: None,
                encoders_stalled: &[],
                encoders_held: &[],
                facts: &[EncoderFacts {
                    class: 1,
                    handoff: EncodeHandoff::Rendezvous,
                    references: false,
                }],
                prefill_classes: &[1],
                prepared_input: false,
            };
            let req = PlaceRequest {
                priority: -100,
                prompt: Prompt {
                    tokens: Some(&tokens),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
            };
            engine.place(&req).map(|_| ())
        };

    assert!(matches!(
        place_sized_epd(&prefill1, &empty_decode, &encoder1, &empty_classes),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
    let Err(Unplaced::Held(first)) = place_sized_epd(&prefill1, &decode1, &encoder1, &classes)
    else {
        panic!("first-fit epd pair must wait while prefill is full");
    };
    let mut first_turn = pin!(engine.turn(first));
    assert_eq!(poll_once(first_turn.as_mut()), Poll::Pending);

    // Keep full prefill1 alive while decode1 drops and encoder2 + decode2 join.
    let decode2 = replace_slice(&decodes);
    let encoder2 = replace_slice(&encoders);
    drop((decode1, decodes, encoder1, encoders));

    let arrival = place_sized_epd(&prefill1, &decode2, &encoder2, &classes);
    assert!(
        matches!(arrival, Err(Unplaced::Held(_))),
        "first-fit epd arrival must stay held while prefill1 is full: {arrival:?}"
    );
    assert_eq!(
        poll_once(first_turn.as_mut()),
        Poll::Pending,
        "encoder join with live first-fit prefill must not release held pair before decode registers"
    );
    let mut counted = Vec::new();
    engine.admission_load_limits(|ll| counted.push(ll.workers));
    assert_eq!(counted, [1, 1, 1], "all three pools remain registered");
}
