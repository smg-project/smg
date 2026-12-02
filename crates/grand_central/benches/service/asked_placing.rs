//! The asked placing where the host's own engine decides, as a gateway
//! under a controller pays it. Not a criterion target: one run is one
//! process, and a cell is read by its instructions.
//!
//! A host under a controller places a request by one call in two halves
//! (`InProcess::place_asked`, then `Asked::place`). This bench runs the
//! road on which the host's own engine decides: each request states no
//! wait, so nothing of it is asked, over a link to a controller the bench
//! serves on loopback. A host of the gateway's shape then keeps the
//! placement's side where an event is owed (`Placement::owes_events`) and
//! says its dispatch. Behind the request's answer it reports the outcome
//! through a handle on the side's end and lets both go. Where nothing is
//! owed it takes the worker and lets the placement go.
//!
//! - `policy_asked_placing/self_placed/<workers>`: one thread of
//!   requests over that many workers, each with a row its holder knows.
//!   Every request is placed, then every request is ended. The line names
//!   the session, the requests and how many of them owed an event.
//!
//! ```text
//! asked_placing --requests <n> --workers <n> --session <word> --bench
//! ```
//!
//! `--session` says what stands on the link: `stands`, a session at every
//! placement and at every end (the default); `ended`, a session at every
//! placement and none at any end, so each end a placement tells is dropped
//! at the link's door; `none`, no session at any placement, so no
//! placement is made to tell; `counted`, as `stands`, over a controller
//! that holds a row for each worker, so it records each end it is told on
//! that worker's circuit breaker.
//!
//! The cell is read under Callgrind with the collection held to the two
//! functions of a request (`--toggle-collect='*asked_placing::placed*'`
//! and `'*asked_placing::ended*'`), over two run lengths: the difference
//! of the two counts over the difference of the requests is what one more
//! request executes on its own thread, before its answer and behind it.
//! The controller's threads and the link's writer stand outside it. A run
//! stays under half the link's frame queue, 32,768 requests, so that every
//! end the placements tell is taken.
//!
//! What the controller executes for one told end is read in the `counted`
//! cell, with the collection held to its session's arm of a `Completed`
//! frame (`--toggle-collect='*controller::session::completed'`): the
//! instructions inside it over the ends it read, which the calls of the
//! holder's lookup count. The cell ends its session by a frame the
//! controller refuses by name, a second `Hello`, behind the last end: the
//! controller has read every end by then.
//!
//! The road where the controller answers has a program of its own
//! (`asked_answered`), over the same host and controller (`host`): a
//! second caller of the two halves here would change how this cell's one
//! caller is compiled, and with it the cell's count.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "a bench binary: it stops on a broken setup and prints its result"
)]

#[path = "asked_placing/host.rs"]
mod host;

use std::{
    env,
    future::Future,
    pin::pin,
    task::{Context, Poll, Waker},
    time::Duration,
};

use host::{dialed, serve, Host, MODEL};
use smg_grand_central::{
    engine::{PlaceRequest, WorkerLists},
    service::proto::{gateway_frame::Frame, Hello},
    tracking::{Outcome, PlacementSide, TransportClass},
};

/// What `future` answers at its first poll: a request that states no wait
/// asks nothing, and its first half answers at once.
fn at_once<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    match pin!(future).poll(&mut context) {
        Poll::Ready(answer) => answer,
        Poll::Pending => panic!("a request that states no wait asks nothing"),
    }
}

/// One request before its answer, as a host of the gateway's shape places
/// it: the side it keeps, with its dispatch said, where an event is owed.
#[inline(never)]
fn placed(host: &Host) -> Option<Box<PlacementSide>> {
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    let asked = host
        .engine
        .place_asked(&host.link, &host.objects, &request, Duration::ZERO);
    let placement = at_once(asked).place(&request);
    let placement = placement.expect("the host's own engine places the request");
    if !placement.owes_events() {
        return None;
    }
    let mut side = Box::new(placement.kept().sides().0);
    side.sent();
    Some(side)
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
    let (mut requests, mut workers) = (10_000_usize, 8_usize);
    let mut session = "stands".to_owned();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut number = || args.next().and_then(|value| value.parse::<usize>().ok());
        match arg.as_str() {
            "--requests" => requests = number().expect("a count of requests"),
            "--workers" => workers = number().expect("a count of workers"),
            "--session" => session = args.next().expect("stands, counted, ended or none"),
            // What `cargo bench` hands every target.
            _ => {}
        }
    }
    assert!(requests < 32_768, "a run stays under half the frame queue");
    let known = ["stands", "counted", "ended", "none"].contains(&session.as_str());
    assert!(known, "no session word {session}");
    // A controller that is asked nothing holds no worker. Where its cost
    // of a told end is counted it holds a row for each, numbered as the
    // host's: an end the host tells then names a worker it holds.
    let held = if session == "counted" { workers } else { 0 };
    let served = serve(held);
    assert_eq!(served.rows.len(), held, "the controller's rows");
    let (dials, link) = dialed(served.addr);
    let (host, rows) = Host::over(workers, link);
    assert!(held == 0 || rows == served.rows, "numbered alike");
    // The controller's stop ends the link's session.
    let mut serving = Some(served);
    let mut end_session = || {
        if let Some(served) = serving.take() {
            served.stop();
            dials.block_on(host.link.closed());
            assert!(!host.link.stands(), "the session ended");
        }
    };
    if session == "none" {
        end_session();
    }
    let sides: Vec<_> = (0..requests).filter_map(|_| placed(&host)).collect();
    let owed = sides.len();
    if session == "ended" {
        end_session();
    }
    sides.into_iter().for_each(ended);
    if session == "counted" {
        // The controller reads each end ahead of the frame behind it, and
        // ends the session at a second Hello: every end was read by then.
        host.link.queue_frame(Frame::Hello(Hello::default()));
        dials.block_on(host.link.closed());
    }
    println!(
        "policy_asked_placing/self_placed/{workers} session={session} requests={requests} owed={owed}"
    );
    end_session();
}
