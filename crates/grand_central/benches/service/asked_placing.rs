//! Gateway thread instructions for local placement under a loopback controller.
//! One process runs `policy_asked_placing/self_placed/<workers>` with one request thread.
//! Place all requests before reporting outcomes. As in the gateway, keep a side
//! and report dispatch only when the placement owes events. Otherwise the gateway
//! can take the worker and drop the placement.
//!
//! ```text
//! asked_placing --requests <n> --workers <n> --session <word> --bench
//! ```
//!
//! - `stands` (default) keeps the session through placement and completion.
//! - `ended` closes it between the two, so the link drops each end.
//! - `none` closes it before placement, so no placement owes events.
//! - `counted` keeps it open as in `stands`. Only here does the controller hold worker
//!   rows and record reported ends on each worker's circuit breaker.
//!
//! Use Callgrind with `--toggle-collect='*asked_placing::placed*'` and
//! `'*asked_placing::ended*'`. Divide the instruction difference between two run lengths by the
//! difference in requests. This excludes the controller threads and link writer.
//! Stay below half the frame queue so it has room for every end.
//!
//! For controller cost in `counted`, use `--toggle-collect='*controller::session::completed'`.
//! Divide instructions by holder lookups, one per end read.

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

/// A zero wait sends no ask, so the first poll must be ready.
fn at_once<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    match pin!(future).poll(&mut context) {
        Poll::Ready(answer) => answer,
        Poll::Pending => panic!("a request that states no wait asks nothing"),
    }
}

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
    let held = if session == "counted" { workers } else { 0 };
    let served = serve(held);
    assert_eq!(served.rows.len(), held, "the controller's rows");
    let (dials, link) = dialed(served.addr);
    let (host, rows) = Host::over(workers, link);
    assert!(held == 0 || rows == served.rows, "numbered alike");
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
        // The controller rejects a second Hello only after reading all preceding ends.
        host.link.queue_frame(Frame::Hello(Hello::default()));
        dials.block_on(host.link.closed());
    }
    println!(
        "policy_asked_placing/self_placed/{workers} session={session} requests={requests} owed={owed}"
    );
    end_session();
}
