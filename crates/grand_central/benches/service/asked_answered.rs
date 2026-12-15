//! Gateway thread instructions for placement by a loopback controller. Each process runs
//! one `policy_asked_placing/<cell>/<workers>` cell on a single request thread.
//! For accepted requests, dispatch under the controller's lease and report outcomes
//! only after all placements.
//!
//! ```text
//! asked_answered --requests <n> --workers <n> [--limit counted|refused] --bench
//! ```
//!
//! - `answered` (default) has no token limit.
//! - `counted` charges body tokens at the controller's decision in `count-only` mode.
//!   The budget covers the run.
//! - `refused` enforces one token per minute. Each body exceeds the limit, so retrying
//!   cannot help and there is no placement to end.
//!
//! Use Callgrind with `--toggle-collect='*asked_answered::placed*'` and
//! `'*asked_answered::ended*'`, or just `'*asked_answered::turned_away*'` for refusals.
//! Divide the instruction difference between two run lengths by the difference in requests.
//! This excludes the parked wait, link tasks and controller threads.

#![expect(
    clippy::expect_used,
    clippy::print_stdout,
    reason = "a bench binary: it stops on a broken setup and prints its result"
)]

#[path = "asked_placing/host.rs"]
mod host;

use std::{
    env,
    future::Future,
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
    thread,
    time::Duration,
};

use host::{dialed, serve, serve_fleet, Host, MODEL};
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{PlaceRequest, Refusal, Role, WorkerLists},
    tracking::{Outcome, PlacementSide, TransportClass},
};

/// Allow ample time for loopback even under Callgrind.
const WAIT: Duration = Duration::from_secs(60);

/// The tokens a request of a cell under a limit states of its body.
const BODY: u32 = 64;

fn limited(refuses: bool) -> AppliedSpec {
    let (amount, mode) = if refuses {
        (1, "enforce")
    } else {
        (u32::MAX, "count-only")
    };
    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = 1;
    let mut written = serde_json::to_value(&document).expect("the document serializes");
    let limit = serde_json::json!({ "by": "admission", "tokens_per_minute": amount, "mode": mode });
    written["admissions"] = serde_json::json!({ "batch": { "rate_limits": [limit] } });
    written["bindings"][0]["admission"] = "batch".into();
    let document: PolicySpec = serde_json::from_value(written).expect("a well-formed document");
    AppliedSpec::validate(&document).expect("the document validates")
}

struct Unpark(thread::Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// The waker must unpark the calling thread.
fn waited<T>(future: impl Future<Output = T>, waker: &Waker) -> T {
    let mut context = Context::from_waker(waker);
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(answer) = future.as_mut().poll(&mut context) {
            return answer;
        }
        thread::park();
    }
}

#[inline(never)]
fn placed(host: &Host, waker: &Waker) -> Box<PlacementSide> {
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    let asked = host
        .engine
        .place_asked(&host.link, &host.objects, &request, WAIT);
    let placement = waited(asked, waker).place(&request);
    let placement = placement.expect("the controller's pick holds");
    assert_eq!(placement.profile, "controller", "the controller placed it");
    let mut side = Box::new(placement.kept().sides().0);
    side.sent();
    side
}

#[inline(never)]
fn placed_under_a_limit(host: &Host, waker: &Waker) -> Box<PlacementSide> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    request.body_tokens = BODY;
    let asked = host
        .engine
        .place_asked(&host.link, &host.objects, &request, WAIT);
    let placement = waited(asked, waker).place(&request);
    let placement = placement.expect("the controller's pick holds");
    assert_eq!(placement.profile, "controller", "the controller placed it");
    let mut side = Box::new(placement.kept().sides().0);
    side.sent();
    side
}

#[inline(never)]
fn turned_away(host: &Host, waker: &Waker) {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    request.body_tokens = BODY;
    let asked = host
        .engine
        .place_asked(&host.link, &host.objects, &request, WAIT);
    let refused = waited(asked, waker).place(&request).err();
    let refusal = refused.and_then(|refused| refused.refusal());
    let limit = Refusal::Limit { retry_after: None };
    assert_eq!(refusal, Some(limit), "the limit refuses the request");
}

#[inline(never)]
fn ended(side: Box<PlacementSide>) {
    let end = side.side_end();
    end.reported(Outcome::reported(200, TransportClass::Ok));
    drop(side);
}

fn main() {
    let (mut requests, mut workers) = (4_000_usize, 8_usize);
    let mut limit = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut word = || args.next();
        let number = |word: Option<String>| word.and_then(|value| value.parse::<usize>().ok());
        match arg.as_str() {
            "--requests" => requests = number(word()).expect("a count of requests"),
            "--workers" => workers = number(word()).expect("a count of workers"),
            "--limit" => limit = word(),
            // What `cargo bench` hands every target.
            _ => {}
        }
    }
    assert!(requests < 32_768, "a run stays under half the frame queue");
    let refuses = limit.as_deref().map(|limit| {
        let known = matches!(limit, "counted" | "refused");
        assert!(known, "a limit is counted or refused");
        limit == "refused"
    });
    let served = match refuses {
        Some(refuses) => serve_fleet(limited(refuses), vec![Role::Single; workers]),
        None => serve(workers),
    };
    let (dials, link) = dialed(served.addr);
    let (host, rows) = Host::over(workers, link);
    assert_eq!(rows, served.rows, "one numbering of the workers");
    let sides: Vec<_> = {
        // The link's runtime times the wait for an answer.
        let _timed = dials.enter();
        let waker = Waker::from(Arc::new(Unpark(thread::current())));
        match refuses {
            None => (0..requests).map(|_| placed(&host, &waker)).collect(),
            Some(false) => {
                let sized = |_| placed_under_a_limit(&host, &waker);
                (0..requests).map(sized).collect()
            }
            Some(true) => {
                (0..requests).for_each(|_| turned_away(&host, &waker));
                Vec::new()
            }
        }
    };
    let answered = sides.len();
    sides.into_iter().for_each(ended);
    let cell = match refuses {
        None => "answered",
        Some(false) => "counted",
        Some(true) => "refused",
    };
    println!("policy_asked_placing/{cell}/{workers} requests={requests} answered={answered}");
    served.stop();
    dials.block_on(host.link.closed());
    assert!(!host.link.stands(), "the session ended");
}
