//! A band's queue orders that choose among the tickets that fit, in a
//! gateway: one case an order. The cases of `fifo` and `first-fit` stand in
//! the family's root, and these file their requests as those do: a load
//! limit of ten tokens on one worker, a queue of two tickets, and requests
//! that state their size by their tokens.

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
