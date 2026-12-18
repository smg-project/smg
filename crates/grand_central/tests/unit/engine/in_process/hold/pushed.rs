//! The cases of a load limit that reads a reported value across a pushed
//! spec, fed by the engine's own task.

use std::collections::HashMap;

use smg_worker::{load::state::one_rank_load_reqs_only, worker::WorkerLoadResponse};

use super::*;
use crate::engine::in_process::task::tests::{monitor, spawned};

/// One report a worker of the list, sampled now: the worker at each place
/// states that many running requests.
fn stating(runs: &[i32]) -> HashMap<String, WorkerLoadResponse> {
    let sampled_at = Some(tokio::time::Instant::now().into_std());
    let report = |&runs: &i32| {
        let mut report = WorkerLoadResponse {
            sampled_at,
            ..one_rank_load_reqs_only(0, 0.0, 0.0)
        };
        report.loads[0].num_running_reqs = runs;
        report
    };
    let stated = runs.iter().map(report).enumerate();
    stated.map(|(at, report)| (url(at), report)).collect()
}

/// The cases' load limit: what each worker reports as running, and what
/// this host sent it since. Two requests a worker.
fn running_and_sent() -> Value {
    let metrics = json!([{ "name": "sent.requests" }, { "name": "load.running" }]);
    json!({ "single": [{ "limit": 2, "metrics": metrics }] })
}

/// `document` whose reports stay fresh for a minute.
fn fresh(mut document: PolicySpec) -> PolicySpec {
    document.view.max_report_age_ms = Some(60_000);
    document
}

/// A request right behind a pushed spec is judged on the last report. The
/// later spec's load limits count no worker until a request asks a list of
/// the model, and that ask reads each worker its report of the snapshot the
/// engine's task keeps at hand: the one its host published before the push.
/// So the request has room where that report leaves room, with no report
/// and no upkeep between the push and the request. The load limit then
/// reads the report's figure and the sends behind it, the one sent before
/// the push among them.
#[tokio::test(start_paused = true)]
async fn a_request_right_behind_a_pushed_spec_is_judged_on_the_last_report() {
    // Two workers of two requests each: the load limit's ceiling is four.
    let document = |number| fresh(holding(stock("round_robin"), number, running_and_sent(), 8));
    let engine = hosted(&document(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    // The last report before the push: one request runs, on the first worker.
    let (feed, channel) = monitor(&stating(&[1, 0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let mut before = place().expect("room beside the one that runs");
    before.sent(Side::Single);
    assert_eq!(held(engine), (vec![2.0], 0), "the report's one and a send");

    engine
        .apply(validated(&document(2)))
        .expect("a number above the standing");
    assert_eq!(
        held(engine).0,
        Vec::<f64>::new(),
        "no request asked the later load limits yet"
    );
    let mut behind = place().expect("judged on the report from before the push");
    behind.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![3.0], 0),
        "the report's one, the send from before the push and this one"
    );
    // The ceiling is that report's workers': one more fits, and the next waits.
    let last = place().expect("the fourth part");
    let waits = place().map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "the load limit is full: {waits:?}"
    );
    drop((before, behind, last, feed));
    task.abort();
}

/// Behind a spec that read no load report the same holds. The task kept
/// the newest snapshot of the host's channel under that spec too, though
/// no decision of it read one. So a request right behind the push that
/// turns a load limit on finds the report published before the push, with
/// no upkeep between the two. The load limit reads the report's figure
/// beside the request's own send, and hands out the room that report
/// leaves.
#[tokio::test(start_paused = true)]
async fn behind_a_spec_that_read_no_report_a_request_is_judged_on_the_last_report() {
    let mut plain = stock("round_robin");
    plain.generation = 1;
    let engine = hosted(&plain);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    // The last report before the push: one request runs, on the first worker.
    let (feed, channel) = monitor(&stating(&[1, 0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };

    // Two workers of two requests each: the load limit's ceiling is four.
    let later = fresh(holding(stock("round_robin"), 2, running_and_sent(), 8));
    engine
        .apply(validated(&later))
        .expect("a number above the standing");
    let mut behind = place().expect("judged on the report from before the push");
    behind.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![2.0], 0),
        "the report's one and this send"
    );
    // The ceiling is that report's workers': two more fit, and the next waits.
    let more = [place(), place()].map(|placed| placed.expect("a part the report leaves"));
    let waits = place().map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "the load limit is full: {waits:?}"
    );
    drop((behind, more, feed));
    task.abort();
}
