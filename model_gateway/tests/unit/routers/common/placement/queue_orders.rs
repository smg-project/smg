//! A band's queue orders that choose among the tickets that fit, in a
//! gateway: one case an order for a `single` request. The cases of `fifo`
//! and `first-fit` stand in the family's root, and these file their
//! requests as those do: a load limit of ten tokens on one worker, a queue
//! of two tickets, and requests that state their size by their tokens. The
//! case of `tenant-fair` files three requests of two tenants, so its queue
//! takes three tickets, and each request states its tenant.
//!
//! Four more cases file pairs, on a `pd-pair` binding whose load limit
//! reads the prefill workers: one each of `first-fit`, `best-fit` and
//! `tenant-fair`, and one of a queue's threshold, where a band's starved
//! pair goes ahead of a higher band's.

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

/// [`ordered_spec`] on three tickets: the queue of the band -100 takes
/// three, and so does the scheduler's cap over every queue.
fn ordered_spec_on_three(order: &str) -> PolicySpec {
    let mut text = serde_json::to_value(ordered_spec(order)).expect("the spec's text");
    let scheduler = &mut text["admissions"]["batch"]["scheduler"];
    scheduler["size"] = 3.into();
    scheduler["queues"][1]["size"] = 3.into();
    serde_json::from_value(text).expect("a spec whose queue takes three tickets")
}

/// [`single_under`] the spec of [`ordered_spec_on_three`] with `order`.
fn ordered_on_three(order: &str) -> (Arc<WorkerRegistry>, PolicyRegistry) {
    single_under(&ordered_spec_on_three(order))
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

/// `document` on a `pd-pair` binding: its bindings are the pair's of
/// [`holding_spec`], and its load limit reads the prefill workers.
fn on_a_pair(mut document: PolicySpec) -> PolicySpec {
    document.bindings = holding_spec(60_000, true).bindings;
    let batch = document.admissions.get_mut("batch");
    let batch = batch.expect("the spec's admission");
    let listed = batch.load_limits.remove("single").expect("the single role");
    batch.load_limits.insert("prefill".to_owned(), listed);
    document
}

/// A gateway's one prefill and one decode, its policies under `document`
/// on a `pd-pair` binding ([`on_a_pair`]), and the index of its pairs.
fn pair_under(document: PolicySpec) -> (Arc<WorkerRegistry>, PolicyRegistry, Arc<PdPairIndex>) {
    let registry = Arc::new(one_pair());
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    policies.set_engine(engine_under(&registry, &on_a_pair(document)));
    let pairs = pairs_of(&registry, &policies);
    (registry, policies, pairs)
}

/// One ask of the gateway's engine for a pair of the tenant `tenant` in
/// the band -100 whose prompt is `size` tokens, with `hold` lent. An empty
/// `tenant` states none.
fn ask_pair_sized(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    pairs: &PdPairIndex,
    (tenant, size): (&str, usize),
    hold: Option<&RequestHold>,
) -> Result<PlacedPair, Box<PairFailure>> {
    let inputs = PlacementInputs {
        tokens: Some(&IDS[..size]),
        hold,
        ..PlacementInputs::default()
    };
    let stated = move || caller(tenant, -100);
    select_pair(
        registry, policies, MODEL, pairs, None, None, inputs, stated, None,
    )
}

/// Pairs in the queue of the band -100, each of a tenant and of a size in
/// tokens. Two pairs of five and of four tokens are placed ahead of them,
/// so that one token of the load limit's ten stays free and none of them
/// fits. The answer is the two placements, and the waits in the order of
/// their tickets. The end of the second placement leaves five tokens free.
fn pairs_behind_nine<const N: usize>(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    pairs: &PdPairIndex,
    waiting: [(&str, usize); N],
) -> ([PlacedPair; 2], [Turning; N]) {
    let ask = |of: (&str, usize), hold: Option<&RequestHold>| {
        ask_pair_sized(registry, policies, pairs, of, hold)
    };
    let stays = ask(("", 5), None).expect("room for five tokens");
    let leaves = ask(("", 4), None).expect("room for four more");
    let waits = waiting.map(|of| {
        let hold = RequestHold::default();
        assert!(ask(of, Some(&hold)).is_err());
        turn(hold, policies).expect("the pair waits")
    });
    ([stays, leaves], waits)
}

/// Under `first-fit` a small pair is placed while a large one of its band
/// waits. A pair of eight tokens waits, and one of two behind it. Room
/// opens for the small pair alone, under the queue's threshold: its turn
/// comes past the band's first ticket, and it is placed with its ticket.
/// The large pair still waits.
#[tokio::test(start_paused = true)]
async fn under_first_fit_a_small_pair_is_placed_while_a_large_one_waits() {
    let (registry, policies, pairs) = pair_under(ordered_spec("first-fit"));
    let ([_stays, leaves], [mut large, small]) =
        pairs_behind_nine(&registry, &policies, &pairs, [("", 8), ("", 2)]);
    drop(leaves);
    let hold = small.await.expect("the small pair's turn comes");
    let waits = futures::poll!(&mut large).is_pending();
    assert!(waits, "the large pair still waits");
    let placed = ask_pair_sized(&registry, &policies, &pairs, ("", 2), Some(&hold));
    assert!(placed.is_ok(), "the small pair is placed at its turn");
}

/// Under `best-fit` the pair that leaves the least room goes first. A pair
/// of two tokens waits, and one of five behind it. Room opens for five
/// tokens, and both fit: the first would leave three of them free, and the
/// later one none. The later one's turn comes past the band's first
/// ticket, and it is placed with its ticket. The first waits on: no room
/// is left.
#[tokio::test(start_paused = true)]
async fn under_best_fit_the_pair_that_leaves_the_least_room_goes_first() {
    let (registry, policies, pairs) = pair_under(ordered_spec("best-fit"));
    let ([_stays, leaves], [mut small, snug]) =
        pairs_behind_nine(&registry, &policies, &pairs, [("", 2), ("", 5)]);
    drop(leaves);
    let hold = snug.await.expect("the tighter pair's turn comes");
    let waits = futures::poll!(&mut small).is_pending();
    assert!(waits, "the band's first ticket waits: no room is left");
    let placed = ask_pair_sized(&registry, &policies, &pairs, ("", 5), Some(&hold));
    assert!(placed.is_ok(), "the tighter pair is placed at its turn");
}

/// Under `tenant-fair` a band's tenants take turns with their pairs too.
/// Two pairs of one tenant wait, and one of another tenant behind them,
/// each of two tokens. Room opens for two of the three. The first tenant's
/// first pair takes its turn, and then the other tenant's: it goes past
/// the first tenant's second pair, which waits on. Both are placed with
/// their tickets. The case states each pair's tenant itself, as
/// [`ask_pair_as`] does: it runs no route's reading of one.
#[tokio::test(start_paused = true)]
async fn under_tenant_fair_another_tenants_pair_goes_ahead_of_a_tenants_second_one() {
    let (registry, policies, pairs) = pair_under(ordered_spec_on_three("tenant-fair"));
    let waiting = [(ONE, 2), (ONE, 2), (OTHER, 2)];
    let ([_stays, leaves], [first, mut second, other]) =
        pairs_behind_nine(&registry, &policies, &pairs, waiting);
    drop(leaves);
    let first = first.await.expect("the first tenant's turn comes");
    let other = other.await.expect("the other tenant's turn comes");
    let waits = futures::poll!(&mut second).is_pending();
    assert!(waits, "the first tenant's second pair waits on");
    let placed = ask_pair_sized(&registry, &policies, &pairs, (ONE, 2), Some(&first));
    assert!(placed.is_ok(), "the first tenant's pair is placed");
    let placed = ask_pair_sized(&registry, &policies, &pairs, (OTHER, 2), Some(&other));
    assert!(placed.is_ok(), "the other tenant's pair is placed");
}

/// A band's starved pair is tried first past its threshold. The admission
/// holds every band up to zero behind the one send of the pair's prefill
/// worker, and its queue of the band -100 alone gives it a threshold of ten
/// seconds. A pair of that band and one of the band zero each take a
/// ticket. Room opens under the threshold, and the higher band's pair goes
/// first: the band -100 still waits. A second pair of the band zero takes
/// a ticket, and the case's clock passes the threshold while the send is
/// kept. Room then opens again, and the starved pair takes it ahead of the
/// higher band's, which still waits. The starved pair is placed with its
/// ticket, and the engine's page counts that ticket once under the end
/// `aged`, and under no turn.
#[tokio::test(start_paused = true)]
async fn a_starved_pair_of_a_band_is_tried_first_past_its_threshold() {
    let words = serde_json::json!({ "starvation_threshold_ms": 10_000 });
    let (registry, policies, pairs) = pair_under(banded_spec(words));
    let ask =
        |band: i32, hold: &RequestHold| ask_pair_as(&registry, &policies, &pairs, ("", band), hold);
    let held = |band: i32| {
        let hold = RequestHold::default();
        assert!(ask(band, &hold).is_err());
        turn(hold, &policies).expect("the pair waits")
    };
    let first = ask(-100, &RequestHold::default()).expect("the load limit has room");
    let mut low = held(-100);
    let high = held(0);
    drop(first);
    let hold = high.await.expect("the higher band's turn comes");
    let waits = futures::poll!(&mut low).is_pending();
    assert!(waits, "under its threshold the lower band waits");
    let placed = ask(0, &hold).expect("the higher band is placed at its turn");

    let mut next = held(0);
    // A second past the threshold: under a paused clock a ticket's age
    // reads a moment short of the time slept.
    tokio::time::sleep(Duration::from_secs(11)).await;
    drop(placed);
    let hold = low.await.expect("the starved pair's turn comes");
    let waits = futures::poll!(&mut next).is_pending();
    assert!(waits, "the higher band's pair still waits");
    let placed = ask(-100, &hold);
    assert!(placed.is_ok(), "the starved pair is placed at its turn");
    assert_eq!(ended(&policies, "aged"), 1, "the ticket's end is aged");
    assert_eq!(ended(&policies, "turn"), 0, "and no turn");
}
