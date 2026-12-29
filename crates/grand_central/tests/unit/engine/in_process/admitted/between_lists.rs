use super::*;
use crate::engine::{
    decision_engine::DecisionEngine, framework::admission::edges::tests::logged,
    in_process::task::tests::publish_reports, Unplaced,
};

const COUNTS_NONE: &str = "an admission's load limit counts no worker";
const COUNTS_AGAIN: &str = "an admission's load limit counts a worker again";

fn limited() -> &'static InProcess {
    let load_limits = json!({
        "single": [{
            "limit": 4,
            "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
        }],
    });
    let engine = hosted(&admitting(stock("round_robin"), 1, load_limits));
    idle_reports(engine);
    engine
}

fn idle_reports(engine: &InProcess) {
    let idle = |at| (url(at), one_rank_load_reqs_only(0, 0.0, 0.0));
    publish_reports(engine, &(0..2).map(idle).collect());
}

fn listed(workers: &[usize]) -> PublishedList {
    let ready = |&at: &usize| ready_worker(&url(at), MODEL);
    PublishedList::new(workers.iter().map(ready).collect())
}

/// A pick that its host has not sent keeps the load limit, so no pass can retire it.
#[test]
fn a_join_or_a_leave_writes_no_line_and_shows_no_row_until_the_next_request() {
    for (change, before, after) in [
        ("a leave", &[0, 1][..], &[0][..]),
        ("a join", &[0], &[0, 1]),
        ("a replacement", &[0], &[1]),
    ] {
        for keeps in [false, true] {
            let case = format!("{change}, a pick unsent: {keeps}");
            let engine = limited();
            let list = listed(before);
            let pick = engine.place(&request(-100, 0, WorkerLists::Single(list.lent())));
            let pick = keeps.then_some(pick.expect("room").kept());
            drop(list);
            let counts = load_limits_of(engine)[0].2;
            assert_eq!(counts as usize, before.len(), "{case}: ahead of the pass");
            let said = logged(|| engine.sweep(Instant::now()));
            assert_eq!(said, "", "{case}: the workers that stay are ready");
            assert_eq!(load_limits_of(engine), [], "{case}: no list to count");
            drop(pick);

            let list = listed(after);
            let asks = request(-100, 0, WorkerLists::Single(list.lent()));
            let said = logged(|| drop(engine.place(&asks).expect("room")));
            assert_eq!(said, "", "{case}: nothing was lost, so nothing returns");
            let workers = after.len() as u32;
            let row = (0.0, 4.0 * f64::from(workers), workers);
            assert_eq!(load_limits_of(engine), [row], "{case}: the next request");
        }
    }
}

#[test]
fn a_report_between_the_list_of_a_worker_that_left_and_the_next_pass_writes_no_line() {
    let engine = limited();
    let list = listed(&[0]);
    let left = Arc::clone(&list.workers()[0]);
    drop(engine.place(&request(-100, 0, WorkerLists::Single(list.lent()))));
    assert_eq!(load_limits_of(engine), [(0.0, 4.0, 1)]);
    left.set_status(WorkerStatus::NotReady);
    drop(list);
    let said = logged(|| idle_reports(engine));
    assert_eq!(said, "", "another worker can stand in the next list");
    assert_eq!(load_limits_of(engine), [], "ahead of the pass too");
}

#[test]
fn a_load_limit_that_warned_says_its_return_once_across_a_list_that_went() {
    let engine = limited();
    let list = listed(&[0]);
    list.workers()[0].set_status(WorkerStatus::NotReady);
    let mut held = None;
    let said = logged(|| {
        let placed = engine.place(&request(-100, 0, WorkerLists::Single(list.lent())));
        held = placed.map(drop).err();
        engine.sweep(Instant::now());
    });
    assert!(matches!(held, Some(Unplaced::Held(_))), "it waits");
    assert_eq!(said.matches(COUNTS_NONE).count(), 1, "{said}");
    assert_eq!(said.lines().count(), 1, "{said}");
    assert_eq!(load_limits_of(engine), [(0.0, 0.0, 0)], "its list stands");

    drop(list);
    let said = logged(|| {
        engine.sweep(Instant::now());
        idle_reports(engine);
    });
    assert_eq!(said, "", "the ticket keeps the load limit");
    assert_eq!(load_limits_of(engine), []);

    let list = listed(&[1]);
    let asks = request(-100, 1, WorkerLists::Single(list.lent()));
    let said = logged(|| drop(engine.place(&asks).expect("room")));
    assert_eq!(said.matches(COUNTS_AGAIN).count(), 1, "{said}");
    assert_eq!(said.lines().count(), 1, "{said}");
    assert_eq!(load_limits_of(engine), [(0.0, 4.0, 1)]);
}
