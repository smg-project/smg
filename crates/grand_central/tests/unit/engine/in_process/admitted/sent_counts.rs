//! A send counts on its load limit once, from its send to its end, whatever ends it.

use serde_json::json;

use super::{
    admitting,
    ended::{asked, sent, swept},
    hosted, load_limits_of, pool, request, stock,
};
use crate::{
    engine::in_process::{lists::PublishedList, InProcess, WorkerLists},
    tracking::lease::{Outcome, Side, TransportClass},
};

/// Two workers under `sent.requests` alone, 100 each, asked once. A test keeps one send
/// standing on each, so a send taken twice or without being counted shows on its worker.
fn two_workers() -> (&'static InProcess, PublishedList) {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&admitting(stock("round_robin"), 1, load_limits));
    let members = PublishedList::new(pool(2));
    asked(engine, &members);
    (engine, members)
}

#[test]
fn each_end_takes_its_send_from_the_load_limit_once() {
    let ends = [
        (
            "a good end",
            Some(Outcome::reported(200, TransportClass::Ok)),
        ),
        (
            "a failed end",
            Some(Outcome::reported(500, TransportClass::ServerError)),
        ),
        (
            "a cancel",
            Some(Outcome::reported(499, TransportClass::Cancelled)),
        ),
        ("a cut stream", None),
    ];
    for (name, end) in ends {
        let (engine, members) = two_workers();
        let standing = [sent(engine, &members, 0), sent(engine, &members, 0)];
        let mut ending = sent(engine, &members, 0);
        swept(engine);
        assert_eq!(
            load_limits_of(engine),
            [(3.0, 200.0, 2)],
            "{name}: three sends"
        );
        if let Some(outcome) = end {
            ending.ended(Side::Single, outcome);
            swept(engine);
            assert_eq!(
                load_limits_of(engine),
                [(2.0, 200.0, 2)],
                "{name}: its end takes it"
            );
            ending.ended(Side::Single, outcome);
        }
        drop(ending);
        swept(engine);
        assert_eq!(
            load_limits_of(engine),
            [(2.0, 200.0, 2)],
            "{name}: the other sends still count, and no end takes them"
        );
        drop(standing);
        swept(engine);
        assert_eq!(
            load_limits_of(engine),
            [(0.0, 200.0, 2)],
            "{name}: all three ended"
        );
    }
}

#[test]
fn an_end_said_before_its_send_counts_the_send_once_and_takes_it() {
    let (engine, members) = two_workers();
    let standing = [sent(engine, &members, 0), sent(engine, &members, 0)];
    let asked = request(0, 0, WorkerLists::Single(members.lent()));
    let mut failed = engine.place(&asked).expect("a placement");
    failed.ended(
        Side::Single,
        Outcome::reported(502, TransportClass::ConnectFailed),
    );
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 200.0, 2)],
        "the end counts the send before it takes it"
    );
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "the send ended at its word"
    );
    drop(failed);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "its drop takes nothing more"
    );
    drop(standing);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

#[test]
fn a_placement_let_go_unsent_leaves_no_send_on_the_load_limit() {
    let (engine, members) = two_workers();
    let standing = [sent(engine, &members, 0), sent(engine, &members, 0)];
    for _ in 0..3 {
        let asked = request(0, 0, WorkerLists::Single(members.lent()));
        drop(engine.place(&asked).expect("a placement"));
    }
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "no drop counts a send, and none takes one"
    );
    drop(standing);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}
