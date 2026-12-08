//! A band's queue orders that choose among the tickets that fit, in a
//! gateway: one case an order. The cases of `fifo` and `first-fit` stand in
//! the family's root, and these file their requests as those do: a load
//! limit of ten tokens on one worker, a queue of two tickets, and requests
//! that state their size by their tokens. The case of `tenant-fair` files
//! three requests of two tenants, so its queue takes three tickets, and
//! each request states its tenant.

use super::*;

/// Two requests in the queue of the band -100, the first of `first` tokens
/// and the second of `second`. Two requests of five and of four tokens are
/// placed ahead of them, so that one token of the load limit's ten stays
/// free and neither fits. The answer is the two placements, and the two
/// waits in the order of their tickets. The end of the second placement
/// leaves five tokens free.
fn two_behind_nine(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    [first, second]: [usize; 2],
) -> ([Placed; 2], [Turning; 2]) {
    let stays = ask_sized(registry, policies, 5, None).expect("room for five tokens");
    let leaves = ask_sized(registry, policies, 4, None).expect("room for four more");
    let waits = [first, second].map(|size| {
        let hold = RequestHold::default();
        assert!(ask_sized(registry, policies, size, Some(&hold)).is_err());
        turn(hold, policies).expect("the request waits")
    });
    ([stays, leaves], waits)
}

/// Under `best-fit` the request that leaves the least room goes first. A
/// request of two tokens waits, and one of five behind it. Room opens for
/// five tokens, and both fit: the first would leave three of them free, and
/// the later one none. The later one's turn comes past the band's first
/// ticket, and it is placed with its ticket. The first waits on: no room is
/// left. Under `first-fit` the same two go the other way: the band's first
/// ticket takes its turn, and the later request waits on, since three
/// tokens are left.
#[tokio::test(start_paused = true)]
async fn under_best_fit_the_request_that_leaves_the_least_room_goes_first() {
    let (registry, policies) = ordered("best-fit");
    let ([_stays, leaves], [mut small, snug]) = two_behind_nine(&registry, &policies, [2, 5]);
    drop(leaves);
    let hold = snug.await.expect("the tighter request's turn comes");
    let waits = futures::poll!(&mut small).is_pending();
    assert!(waits, "the band's first ticket waits: no room is left");
    let placed = ask_sized(&registry, &policies, 5, Some(&hold));
    assert!(placed.is_ok(), "the request is placed at its turn");

    let (registry, policies) = ordered("first-fit");
    let ([_stays, leaves], [small, mut snug]) = two_behind_nine(&registry, &policies, [2, 5]);
    drop(leaves);
    let _turn = small.await.expect("the first ticket's turn comes");
    let waits = futures::poll!(&mut snug).is_pending();
    assert!(waits, "under first-fit the later request waits on");
}

/// The tenant whose two requests come first in the case of `tenant-fair`.
const ONE: &str = "auth:one";

/// The tenant whose one request comes behind them.
const OTHER: &str = "auth:other";

/// [`ordered`] on three tickets: the queue of the band -100 takes three,
/// and so does the scheduler's cap over every queue.
fn ordered_on_three(order: &str) -> (Arc<WorkerRegistry>, PolicyRegistry) {
    let mut text = serde_json::to_value(ordered_spec(order)).expect("the spec's text");
    let scheduler = &mut text["admissions"]["batch"]["scheduler"];
    scheduler["size"] = 3.into();
    scheduler["queues"][1]["size"] = 3.into();
    let document = serde_json::from_value(text).expect("a spec whose queue takes three tickets");
    single_under(&document)
}

/// One ask of the gateway's engine for a request of the tenant `tenant` in
/// the band -100 whose prompt is two tokens, with `hold` lent.
fn ask_two_as(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    tenant: &str,
    hold: &RequestHold,
) -> Result<Placed, SingleMiss> {
    let inputs = PlacementInputs {
        tokens: Some(&IDS[..2]),
        hold: Some(hold),
        ..PlacementInputs::default()
    };
    let stated = move || caller(tenant, -100);
    select_single(registry, policies, MODEL, POOL, None, inputs, stated)
}

/// Three requests of two tokens in the queue of the band -100: two of the
/// tenant [`ONE`], then one of the tenant [`OTHER`]. Two requests of five
/// and of four tokens are placed ahead of them, so that one token of the
/// load limit's ten stays free and none of the three fits. The answer is
/// the two placements, and the three waits in the order of their tickets.
/// The end of the second placement leaves five tokens free: room for two of
/// the three.
fn two_tenants_behind_nine(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
) -> ([Placed; 2], [Turning; 3]) {
    let stays = ask_sized(registry, policies, 5, None).expect("room for five tokens");
    let leaves = ask_sized(registry, policies, 4, None).expect("room for four more");
    let waits = [ONE, ONE, OTHER].map(|tenant| {
        let hold = RequestHold::default();
        assert!(ask_two_as(registry, policies, tenant, &hold).is_err());
        turn(hold, policies).expect("the request waits")
    });
    ([stays, leaves], waits)
}

/// Under `tenant-fair` a band's tenants take turns. Two requests of one
/// tenant wait, and one of another tenant behind them, each of two tokens.
/// Room opens for two of the three. The first tenant's first request takes
/// its turn, and then the other tenant's: it goes past the first tenant's
/// second request, which waits on. Both are placed with their tickets.
/// Under `first-fit` the same three go by arrival: the first tenant's two
/// take their turns, and the other tenant's request waits on. The case
/// states each request's tenant itself, as [`ask_as`] does: it runs no
/// route's reading of one.
#[tokio::test(start_paused = true)]
async fn under_tenant_fair_another_tenants_request_goes_ahead_of_a_tenants_second_one() {
    let (registry, policies) = ordered_on_three("tenant-fair");
    let ([_stays, leaves], [first, mut second, other]) =
        two_tenants_behind_nine(&registry, &policies);
    drop(leaves);
    let first = first.await.expect("the first tenant's turn comes");
    let other = other.await.expect("the other tenant's turn comes");
    let waits = futures::poll!(&mut second).is_pending();
    assert!(waits, "the first tenant's second request waits on");
    let placed = ask_two_as(&registry, &policies, ONE, &first);
    assert!(
        placed.is_ok(),
        "the first tenant's request is placed at its turn"
    );
    let placed = ask_two_as(&registry, &policies, OTHER, &other);
    assert!(
        placed.is_ok(),
        "the other tenant's request is placed at its turn"
    );

    let (registry, policies) = ordered_on_three("first-fit");
    let ([_stays, leaves], [first, second, mut other]) =
        two_tenants_behind_nine(&registry, &policies);
    drop(leaves);
    let _first = first.await.expect("the first ticket's turn comes");
    let _second = second.await.expect("the second ticket's turn comes");
    let waits = futures::poll!(&mut other).is_pending();
    assert!(waits, "under first-fit the other tenant's request waits on");
}
