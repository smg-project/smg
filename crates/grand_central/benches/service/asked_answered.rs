//! The asked placing where the controller answers, as a gateway under a
//! controller pays it. Not a criterion target: one run is one process, and
//! a cell is read by its instructions.
//!
//! A host under a controller places a request by one call in two halves
//! (`InProcess::place_asked`, then `Asked::place`). This bench runs the
//! road on which the controller decides, over a link to a controller the
//! bench serves on loopback (`host`, the module the `asked_placing` bench
//! stands on too). The controller holds the host's workers as rows of its
//! own, ready, under the same preset, and the host's holder knows them by
//! the same ids. Each request states a wait: it is asked over the link,
//! waited for on its own thread, and placed on the controller's pick. A
//! host of the gateway's shape then keeps the placement's side and says
//! its dispatch under the lease. Behind the request's answer it reports
//! the outcome through a handle on the side's end and lets both go.
//!
//! - `policy_asked_placing/answered/<workers>`: one thread of requests
//!   over that many workers. Every request is asked, answered and placed,
//!   then every request is ended. The line names the requests.
//! - `policy_asked_placing/counted/<workers>` (`--limit counted`): the
//!   same under a spec whose admission states a limit of tokens in
//!   `count-only`, with a budget no run spends. Each request states the size
//!   of its body, and the controller charges it where it decides the ask.
//! - `policy_asked_placing/refused/<workers>` (`--limit refused`): under a
//!   limit of one token a minute in `enforce`. Each request states a
//!   larger body, so the controller refuses every ask, and the host reads
//!   a limit's refusal that no retry helps (`Unplaced::refusal`). Nothing
//!   is placed, and nothing is ended.
//!
//! ```text
//! asked_answered --requests <n> --workers <n> [--limit counted|refused] --bench
//! ```
//!
//! The cell is read under Callgrind with the collection held to the two
//! functions of a request (`--toggle-collect='*asked_answered::placed*'`
//! and `'*asked_answered::ended*'`; a refused cell's one function is
//! `'*asked_answered::turned_away*'`), over two run lengths: the difference
//! of the two counts over the difference of the requests is what one more
//! request executes on its own thread, before its answer and behind it.
//! The controller's threads and the link's tasks stand outside it, and so
//! does the wait for an answer: the thread is parked across it. A run
//! stays under half the link's frame queue, 32,768 requests.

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

/// The wait a request states for its controller's answer: one no answer on
/// loopback nears, under an instruction counter too.
const WAIT: Duration = Duration::from_secs(60);

/// The tokens a request of a cell under a limit states of its body.
const BODY: u32 = 64;

/// The controller's document of a cell under a limit: the preset's, whose
/// first binding names an admission of one limit of tokens. Where it
/// `refuses`, the limit is one token a minute in `enforce`, which no body
/// of [`BODY`] tokens fits. Else it is in `count-only`, with a budget no run
/// spends.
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
    written["admissions"] =
        serde_json::json!({ "batch": { "enabled": true, "rate_limits": [limit] } });
    written["bindings"][0]["admission"] = "batch".into();
    let document: PolicySpec = serde_json::from_value(written).expect("a well-formed document");
    AppliedSpec::validate(&document).expect("the document validates")
}

/// The waker of a thread that waits for an answer parked: a wake unparks
/// it.
struct Unpark(thread::Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// What `future` answers, waited for on this thread: the thread is parked
/// between two polls, and `waker` unparks it.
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

/// One request before its answer, as a host of the gateway's shape places
/// it under a controller that answers: asked over the link, waited for on
/// this thread, and placed on the controller's pick. The host keeps the
/// side and says its dispatch, under the lease.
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

/// [`placed`] for a request that states the size of its body, which its
/// controller charges a limit of tokens.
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

/// One request that its controller refuses under a limit: asked over the
/// link, waited for on this thread, and read as the limit's refusal that
/// no retry helps. Nothing is placed.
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

/// One request behind its answer: its outcome reported through a handle on
/// the side's end, and the side and the handle let go.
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
    // The cell: under no limit, or under one that the controller counts or
    // refuses by.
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
    // A pick names a row of the controller's, and the host's holder reads
    // it as a row of its own: the two number the workers alike.
    assert_eq!(rows, served.rows, "one numbering of the workers");
    let sides: Vec<_> = {
        // An answer's wait is timed on the link's runtime, and its wake
        // unparks this thread.
        let _timed = dials.enter();
        let waker = Waker::from(Arc::new(Unpark(thread::current())));
        match refuses {
            None => (0..requests).map(|_| placed(&host, &waker)).collect(),
            Some(false) => {
                let sized = |_| placed_under_a_limit(&host, &waker);
                (0..requests).map(sized).collect()
            }
            // A refused request is placed nowhere: no side is kept.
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
    // The controller's stop ends the link's session.
    served.stop();
    dials.block_on(host.link.closed());
    assert!(!host.link.stands(), "the session ended");
}
