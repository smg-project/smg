//! A dispatch said two documents after its decision.

use std::time::Instant;

use super::{sends_to, stock_anew, stock_delayed, DecisionGuard, GatewayId, InProcess};
use crate::engine::in_process::{
    lists::PublishedList,
    single::tests::{pool, request, Asks},
    task::tests::stock,
};

/// A send said behind two later documents, for a decision the first made,
/// is counted once by the count in force, whichever document built it.
#[test]
fn a_send_said_two_documents_on_is_counted_once_by_the_count_in_force() {
    let pairs = [
        (stock_delayed("least_load", 2), stock("least_load", 3)),
        (stock("least_load", 2), stock_delayed("least_load", 3)),
        (stock_anew("least_load", 2), stock_delayed("least_load", 3)),
        // The second document's count, kept by the third with its stages.
        (
            stock_delayed("least_load", 2),
            stock_delayed("least_load", 3),
        ),
        // The first document's count and stages, kept by both.
        (stock("least_load", 2), stock("least_load", 3)),
    ];
    for (at, (second, third)) in pairs.into_iter().enumerate() {
        let engine = InProcess::new(stock("least_load", 1));
        let members = PublishedList::new(pool(2));
        let asks = Asks::of(request(), Some(&members));
        let now = Instant::now();
        let decided = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now);
        let mut first = decided.expect("a decision");
        let sent_to = first.take(0).expect("the first target");
        for later in [second, third] {
            engine
                .apply(later)
                .expect("a number above the standing one");
        }
        assert_eq!(sends_to(&engine, &sent_to), 0, "pair {at}: not said yet");
        first.dispatched(now);
        assert_eq!(sends_to(&engine, &sent_to), 1, "pair {at}: once");
    }
}
