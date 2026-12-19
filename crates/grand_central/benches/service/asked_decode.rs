//! Gateway thread instructions for taking the controller's decode after prefill.
//! Each process runs `policy_asked_placing/decode_taken/<workers>` with one request thread.
//! `--requests` counts measured pairs and `--workers` counts workers per side.
//!
//! ```text
//! asked_decode --requests <n> --workers <n> --bench
//! ```
//!
//! Use Callgrind with `--toggle-collect='*asked_decode::placed*'`. Divide the instruction
//! difference between two run lengths by the difference in measured pairs. Only the second half
//! (`PlacementSide::decode_placed`) counts. Initial placement, `decode_asked`, both waits,
//! the extra pair in `ordered`, link tasks and controller threads are outside collection.
//!
//! Fixed request order and round robin on both sides let equal-length runs across builds
//! visit the same positions in both lists.

#![expect(
    clippy::expect_used,
    clippy::print_stdout,
    reason = "a bench binary: it stops on a broken setup and prints its result"
)]

#[expect(
    dead_code,
    reason = "this bench serves a pair's fleet: the fleet of single workers serves the asked placing's two benches"
)]
#[path = "asked_placing/host.rs"]
mod host;

use std::{
    env,
    sync::Arc,
    time::{Duration, Instant},
};

use host::{dialed, serve_fleet, Host, MODEL};
use smg_grand_central::{
    document::{AppliedSpec, DecodePick, PolicySpec},
    engine::{
        DecodeAsked, PairAdmission, PairLists, PartnerClasses, PlaceRequest, PublishedList, Role,
        WorkerLists,
    },
    tracking::{Outcome, Placement, PlacementSide, Side, TransportClass},
    worker_host::Members,
};
use smg_worker::identity::basic::Worker;
use tokio::runtime::Runtime;

/// Allow ample time for loopback even under Callgrind.
const WAIT: Duration = Duration::from_secs(60);

fn later() -> AppliedSpec {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = presets.expect("presets of this build");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    AppliedSpec::validate(&document).expect("the document validates")
}

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

/// The first answer must name only the prefill. Local placement would measure a different path.
fn chosen<'a>(host: &Host, dials: &Runtime, request: &PlaceRequest<'a>) -> Placement<'a> {
    let asked = host
        .engine
        .place_asked(&host.link, &host.objects, request, WAIT);
    let placement = dials.block_on(asked).place(request);
    let placement = placement.expect("the controller's pair holds");
    assert_eq!(placement.profile, "controller", "the controller placed it");
    assert!(placement.decode_chosen(), "the decode is picked later");
    placement
}

/// Call after dispatching the measured prefill. A decode call on the decide stream can
/// overtake dispatch on the session stream and be refused, leaving the decode chosen.
/// In place of the gateway's prefill work, retry on a second pair. Once its decode is
/// accepted, session ordering guarantees the controller has read both dispatches.
fn ordered(host: &Host, dials: &Runtime, request: &PlaceRequest<'_>) {
    let mut pair = chosen(host, dials, request);
    pair.sent(Side::Prefill);
    let until = Instant::now() + WAIT;
    loop {
        let asked = dials.block_on(pair.decode_asked(&host.objects, request, WAIT));
        if pair.decode_placed(asked, request).is_ok() {
            break;
        }
        assert!(
            pair.decode_chosen(),
            "a call refused leaves the decode chosen"
        );
        assert!(
            Instant::now() < until,
            "the controller takes the decode call"
        );
    }
    pair.sent(Side::Decode);
    pair.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    pair.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
}

#[inline(never)]
fn placed(
    decode: &mut PlacementSide,
    asked: DecodeAsked<'_, Members>,
    request: &PlaceRequest<'_>,
) -> Arc<dyn Worker> {
    let taken = decode.decode_placed(asked, request);
    taken.expect("the answer's decode holds")
}

fn main() {
    let (mut requests, mut workers) = (1_024_usize, 8_usize);
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut number = || args.next().and_then(|value| value.parse::<usize>().ok());
        match arg.as_str() {
            "--requests" => requests = number().expect("a count of pairs"),
            "--workers" => workers = number().expect("a count of workers a side"),
            // What `cargo bench` hands every target.
            _ => {}
        }
    }
    let mut roles = vec![Role::Prefill; workers];
    roles.resize(2 * workers, Role::Decode);
    let served = serve_fleet(later(), roles.clone());
    let (dials, link) = dialed(served.addr);
    let (host, rows) = Host::of(later(), &roles, link);
    assert_eq!(rows, served.rows, "one numbering of the workers");
    let (prefills, decodes) = host.list.lent().workers.split_at(workers);
    let prefills: Arc<[Arc<dyn Worker>]> = prefills.iter().cloned().collect();
    let decodes: Arc<[Arc<dyn Worker>]> = decodes.iter().cloned().collect();
    let prefills = PublishedList::with_summary(
        Arc::clone(&prefills),
        smg_worker::runtime::PoolRoutingSummary::from_workers(&prefills),
    );
    let decodes = PublishedList::with_summary(
        Arc::clone(&decodes),
        smg_worker::runtime::PoolRoutingSummary::from_workers(&decodes),
    );
    // The host's own word of a pair: every prefill with every decode.
    let every: Vec<u32> = (0..).take(workers).collect();
    let classes = PartnerClasses::number(workers, (0..workers).map(|_| &every[..]));
    let ok = || Outcome::reported(200, TransportClass::Ok);
    for _ in 0..requests {
        let lists = PairLists::of(prefills.lent(), decodes.lent(), &classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists));
        request.decode_again = true;
        let (mut prefill, decode) = chosen(&host, &dials, &request).kept().sides();
        let mut decode = decode.expect("a pair's decode side");
        prefill.sent();
        ordered(&host, &dials, &request);
        let asked = dials.block_on(decode.decode_asked(&host.objects, &request, WAIT));
        drop(placed(&mut decode, asked, &request));
        decode.sent();
        prefill.side_end().reported(ok());
        decode.side_end().reported(ok());
        drop((prefill, decode));
    }
    println!("policy_asked_placing/decode_taken/{workers} requests={requests}");
    served.stop();
    dials.block_on(host.link.closed());
    assert!(!host.link.stands(), "the session ended");
}
