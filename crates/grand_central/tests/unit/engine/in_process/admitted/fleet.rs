//! The cases of several gateways in front of one fleet of workers, each
//! with its own engine under `share: auto` and no controller between
//! them: what the fleet as a whole passes of a load limit's room and of a
//! rate limit's budget while the count of gateways holds, when one dies,
//! when one joins and when they read different reports.

use std::{
    future::Future,
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Waker},
    time::Instant,
};

use serde_json::json;
use smg_worker::identity::basic::Worker;

use super::{
    ended::reported_each,
    limits::among_hosts,
    load_limits_of, pool, request,
    shared::{auto, count, passing, staffed},
};
use crate::{
    engine::{
        in_process::{lists::PublishedList, task::tests::MODEL, InProcess, WorkerLists},
        DecisionEngine, PlaceRequest, Ticket, Turn, Unplaced,
    },
    tracking::{lease::Side, Placement},
};

/// One gateway: its engine, its own handles of the fleet's two workers, and its list of them.
struct Gateway {
    engine: &'static InProcess,
    workers: Arc<[Arc<dyn Worker>]>,
    members: PublishedList,
}

/// `gateways` engines under `share: auto` over two workers of 24 room, each told `hosts`.
fn fleet(gateways: usize, hosts: u32) -> Vec<Gateway> {
    let gateway = |_| {
        let engine = auto();
        let (workers, members) = staffed(engine);
        engine.set_hosts(count(hosts));
        engine.sweep(Instant::now());
        Gateway {
            engine,
            workers,
            members,
        }
    };
    (0..gateways).map(gateway).collect()
}

/// Each of `readers` reads a report of each worker: every request of `flying` on it.
fn the_fleets_report(readers: &[Gateway], flying: &[Vec<Placement<'_>>]) {
    let on = |worker: &Arc<dyn Worker>| {
        let placed = flying.iter().flatten();
        let on = placed.filter(|placement| placement.worker.url() == worker.url());
        i32::try_from(on.count()).expect("a count of requests")
    };
    for reader in readers {
        reported_each(reader.engine, &reader.workers, on);
    }
}

/// The count of the fleet's requests in flight.
fn in_flight(flying: &[Vec<Placement<'_>>]) -> usize {
    flying.iter().map(Vec::len).sum()
}

/// Each gateway's requests until one is held, at most one past `most`, in the order of `gateways`.
fn each_passing(gateways: &[Gateway], most: usize) -> Vec<Vec<Placement<'_>>> {
    gateways
        .iter()
        .map(|gateway| passing(gateway.engine, &gateway.members, most))
        .collect()
}

/// Four gateways at four hosts on one report: 7 each, at most C + N = 28, then a full room.
#[test]
fn a_fleet_at_its_count_holds_the_room_and_one_request_a_gateway() {
    let gateways = fleet(4, 4);
    let flying = each_passing(&gateways, 7);
    let passed: Vec<_> = flying.iter().map(Vec::len).collect();
    assert_eq!(passed, [7, 7, 7, 7], "a quarter of 24 and one more: C + N");
    the_fleets_report(&gateways, &flying);
    for gateway in &gateways {
        assert_eq!(load_limits_of(gateway.engine), [(28.0, 24.0, 2)]);
        gateway.engine.sweep(Instant::now());
        assert_eq!(passing(gateway.engine, &gateway.members, 0).len(), 0);
    }
}

/// One of four dies with its 7 running: the three left reach 6 each over the 17 left.
#[tokio::test]
async fn the_gateways_left_when_one_dies_take_its_part_behind_the_reports() {
    let gateways = fleet(4, 4);
    let mut flying = each_passing(&gateways, 7);
    let first = &gateways[0];
    let place = |ticket: Option<Ticket>| {
        let request = PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(first.members.lent()))
        };
        first.engine.place(&request)
    };
    let waits = place(None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the part is used up: {waits:?}");
    };
    let mut turn = pin!(first.engine.turn(ticket));
    let mut idle = Context::from_waker(Waker::noop());
    let left = &gateways[..3];
    for gateway in left {
        gateway.engine.set_hosts(count(3));
    }
    the_fleets_report(left, &flying);
    for gateway in left {
        gateway.engine.sweep(Instant::now());
    }
    let waiting = first.engine.tickets.waiting();
    let waiting = waiting.iter().map(|(_, tickets)| *tickets).sum::<u32>();
    assert_eq!(waiting, 1, "the room is full: the ticket waits");
    for gateway in &left[1..] {
        assert_eq!(passing(gateway.engine, &gateway.members, 0).len(), 0);
    }
    // The requests of the three end. Those of the fourth run on.
    for placed in &mut flying[..3] {
        placed.clear();
    }
    assert!(
        turn.as_mut().poll(&mut idle).is_pending(),
        "no turn ahead of the report"
    );
    the_fleets_report(left, &flying);
    let turn = turn.as_mut().poll(&mut idle);
    assert_eq!(
        turn,
        Poll::Ready(Turn::Now),
        "the report turns it: a third of 17"
    );
    let mut turned = place(Some(ticket)).expect("its turn came");
    turned.sent(Side::Single);
    flying[0].push(turned);
    for (at, gateway) in left.iter().enumerate() {
        let most = 6 - flying[at].len();
        flying[at].extend(passing(gateway.engine, &gateway.members, most));
        assert_eq!(flying[at].len(), 6, "a third of 17, and one more");
    }
    assert_eq!(
        in_flight(&flying),
        25,
        "the fourth's 7 and 18, under C + N - 1 = 27"
    );
}

/// The three left turn to three hosts before a report states the dead one's 7: 34 of 24.
#[test]
fn a_dead_gateways_sends_that_no_report_states_overfill_the_room() {
    let gateways = fleet(4, 4);
    let mut flying = each_passing(&gateways, 7);
    for (at, gateway) in gateways[..3].iter().enumerate() {
        gateway.engine.set_hosts(count(3));
        gateway.engine.sweep(Instant::now());
        assert_eq!(
            load_limits_of(gateway.engine),
            [(7.0, 24.0, 2)],
            "its own 7"
        );
        let more = passing(gateway.engine, &gateway.members, 2);
        assert_eq!(more.len(), 2, "a third of 24 and one more, 7 out");
        flying[at].extend(more);
    }
    assert_eq!(
        in_flight(&flying),
        34,
        "C + N of the three, and the dead one's 7"
    );
    the_fleets_report(&gateways[..3], &flying);
    for gateway in &gateways[..3] {
        assert_eq!(load_limits_of(gateway.engine), [(34.0, 24.0, 2)]);
        assert_eq!(passing(gateway.engine, &gateway.members, 0).len(), 0);
    }
}

/// Two gateways on different reports pass 13 + 6 and 13: 32 of 24, over C + N = 26.
#[test]
fn gateways_that_read_different_reports_overfill_the_room() {
    let gateways = fleet(2, 2);
    let mut flying = vec![passing(gateways[0].engine, &gateways[0].members, 13)];
    assert_eq!(flying[0].len(), 13, "a half of 24 and one more");
    // The first reads a report of its own 13. The second's timer has not fired.
    the_fleets_report(&gateways[..1], &flying);
    flying.push(passing(gateways[1].engine, &gateways[1].members, 13));
    assert_eq!(
        flying[1].len(),
        13,
        "a half of 24 and one more, on the report of 0"
    );
    let more = passing(gateways[0].engine, &gateways[0].members, 6);
    assert_eq!(more.len(), 6, "a half of the 11 left and one more");
    flying[0].extend(more);
    assert_eq!(
        in_flight(&flying),
        32,
        "13 + 6 over a report of 13, 13 over one of 0"
    );
    the_fleets_report(&gateways, &flying);
    for gateway in &gateways {
        assert_eq!(passing(gateway.engine, &gateway.members, 0).len(), 0);
    }
}

/// A fourth joins while three read three: 9, 9, 9 and 7, C + C/N + N = 34, until the turn.
#[test]
fn a_gateway_that_joins_overfills_the_room_by_its_part_until_the_count_turns() {
    let mut gateways = fleet(3, 3);
    gateways.extend(fleet(1, 4));
    let mut flying = each_passing(&gateways, 9);
    let passed: Vec<_> = flying.iter().map(Vec::len).collect();
    assert_eq!(
        passed,
        [9, 9, 9, 7],
        "a third of 24 and one more, and a quarter"
    );
    the_fleets_report(&gateways, &flying);
    for gateway in &gateways[..3] {
        gateway.engine.set_hosts(count(4));
    }
    for gateway in &gateways {
        gateway.engine.sweep(Instant::now());
        assert_eq!(
            load_limits_of(gateway.engine),
            [(34.0, 24.0, 2)],
            "none taken back"
        );
        assert_eq!(passing(gateway.engine, &gateway.members, 0).len(), 0);
    }
    // Once the overfill drains and a fresh report is read, C + N holds.
    for placed in &mut flying {
        placed.clear();
    }
    the_fleets_report(&gateways, &flying);
    for (at, gateway) in gateways.iter().enumerate() {
        flying[at].extend(passing(gateway.engine, &gateway.members, 7));
        assert_eq!(flying[at].len(), 7, "a quarter of 24, and one more");
    }
}

/// One over the rate amount of these cases, twelve a minute: no gateway's part reaches it.
const PAST_THE_AMOUNT: usize = 13;

/// An engine under twelve requests a minute in `enforce`, share `auto`, told `hosts`.
fn budgeted(hosts: u32) -> (&'static InProcess, PublishedList) {
    let limits = json!([{ "by": "admission", "requests_per_minute": 12, "mode": "enforce" }]);
    let engine = among_hosts(limits);
    engine.set_hosts(count(hosts));
    engine.sweep(Instant::now());
    (engine, PublishedList::new(pool(2)))
}

/// Places up to `most` requests until the limit sheds one: the count placed.
fn charged(engine: &'static InProcess, members: &PublishedList, most: usize) -> usize {
    let asks = request(0, 0, WorkerLists::Single(members.lent()));
    for placed in 0..most {
        match engine.place(&asks) {
            Ok(placement) => drop(placement),
            Err(Unplaced::Shed {
                emptied_by: "admission-limit",
                ..
            }) => return placed,
            Err(other) => panic!("neither placed nor shed by the limit: {other:?}"),
        }
    }
    most
}

/// A rate limit has no shared report: after a death the fleet passes 15 of 12 that minute.
#[test]
fn the_gateways_left_when_one_dies_take_its_part_of_a_rate_limit_at_the_upkeep() {
    let gateways: Vec<_> = (0..4).map(|_| budgeted(4)).collect();
    for (engine, members) in &gateways {
        assert_eq!(
            charged(engine, members, PAST_THE_AMOUNT),
            3,
            "a quarter of 12"
        );
    }
    for (engine, members) in &gateways[..3] {
        engine.set_hosts(count(3));
        assert_eq!(
            charged(engine, members, PAST_THE_AMOUNT),
            0,
            "ahead of the upkeep"
        );
        engine.sweep(Instant::now());
        let more = charged(engine, members, PAST_THE_AMOUNT);
        assert_eq!(more, 1, "a third of 12 with 3 spent: 15 in the minute");
    }
}

/// Twelve a minute at five hosts is 2.4 a host: the part passes two whole requests.
#[test]
fn a_rate_limits_part_under_a_count_is_its_whole_requests() {
    let (engine, members) = budgeted(5);
    let passed = charged(engine, &members, PAST_THE_AMOUNT);
    assert_eq!(passed, 2, "12 over 5 is 2.4: two whole requests");
}

/// A fourth joins a rate limit at four while three read three: each part shrinks at the turn.
#[test]
fn a_gateway_that_joins_a_rate_limit_shrinks_the_parts_at_the_upkeep() {
    let old: Vec<_> = (0..3).map(|_| budgeted(3)).collect();
    for (engine, members) in &old {
        assert_eq!(charged(engine, members, 2), 2);
    }
    let (joined, members) = budgeted(4);
    assert_eq!(
        charged(joined, &members, PAST_THE_AMOUNT),
        3,
        "a quarter of 12"
    );
    for (engine, members) in &old[..2] {
        let more = charged(engine, members, PAST_THE_AMOUNT);
        assert_eq!(more, 2, "a third of 12 with 2 spent, under A + A/N = 15");
    }
    for (engine, _) in &old {
        engine.set_hosts(count(4));
        engine.sweep(Instant::now());
    }
    for (engine, members) in &old[..2] {
        let more = charged(engine, members, PAST_THE_AMOUNT);
        assert_eq!(more, 0, "4 spent, a bucket of 3");
    }
    let (engine, members) = &old[2];
    let more = charged(engine, members, PAST_THE_AMOUNT);
    assert_eq!(more, 1, "a quarter of 12 with 2 spent");
}
