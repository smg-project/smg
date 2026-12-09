//! A pair's decode asked again where the controller answers, as a gateway
//! under a controller pays it. Not a criterion target: one run is one
//! process, and a cell is read by its instructions.
//!
//! A host under a controller asks a pair's decode again behind its prefill
//! by one call in two halves, on the decode side it keeps
//! (`PlacementSide::decode_asked`, then `PlacementSide::decode_placed`).
//! This bench runs the road on which the call's answer names a decode that
//! holds, over a link to a controller the bench serves on loopback
//! (`host`, the module the `asked_placing` bench stands on). The
//! controller holds the host's prefills and decodes as rows of its own,
//! ready, under a pair's presets, and the host's holder knows them by the
//! same ids. The host's document picks a pair's decode behind its prefill:
//! each pair states the later decode and is answered its prefill alone.
//!
//! - `policy_asked_placing/decode_taken/<workers>`: one thread of pairs
//!   over that many prefills and as many decodes. Each pair is asked and
//!   placed, its prefill's dispatch is said, its decode is asked again and
//!   waited for, and the second half takes the answer's decode. Its
//!   decode's dispatch is then said and both sides are ended. The line
//!   names the pairs.
//!
//! ```text
//! asked_decode --requests <n> --workers <n> --bench
//! ```
//!
//! The cell is read under Callgrind with the collection held to the second
//! half (`--toggle-collect='*asked_decode::placed*'`), over two run
//! lengths: the difference of the two counts over the difference of the
//! pairs is what one more second half executes. A pair's first placing,
//! its decode call's first half and both waits are the cell's setup: they
//! stand outside it, with the controller's threads and the link's tasks.
//! The controller places by turns and the bench asks in one order: two
//! builds run at one length walk the same places of both lists.
//!
//! **The order.** A controller takes a decode call once it has read the
//! prefill's dispatch. The dispatch rides the session's stream and the
//! call the decide stream, so a call asked right behind the dispatch can
//! arrive first: it is then refused, and the decode stands chosen again.
//! A gateway's prefill runs between the two. Here a second pair stands
//! there: its prefill's dispatch is said behind the counted pair's, and
//! its decode is asked until a call takes it ([`ordered`]). A controller
//! reads a session's words in their order: once it holds the second
//! pair's prefill, it holds the counted pair's, and that pair's one call
//! is in turn. The second pair is setup, and the cell reads none of it.
//!
//! The cell stands in a program of its own, as the asked placing's two do
//! (`asked_placing`, `asked_answered`): a second caller of a call's halves
//! beside a cell would change how that cell's one caller is compiled.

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

/// The wait a call states for its controller's answer: one no answer on
/// loopback nears, under an instruction counter too.
const WAIT: Duration = Duration::from_secs(60);

/// The document of the bench's controller and of its host: a pair placed
/// by turns on each side, its decode picked behind its prefill.
fn later() -> AppliedSpec {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = presets.expect("presets of this build");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    AppliedSpec::validate(&document).expect("the document validates")
}

/// A pair's host with no limit of its own: every prefill has capacity and
/// every decode a room.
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

/// One pair asked over the link and placed by its controller's answer,
/// which names its prefill alone: its decode stands chosen.
fn chosen<'a>(host: &Host, dials: &Runtime, request: &PlaceRequest<'a>) -> Placement<'a> {
    let asked = host
        .engine
        .place_asked(&host.link, &host.objects, request, WAIT);
    let placement = dials.block_on(asked).place(request);
    let placement = placement.expect("the controller's pair holds");
    // A pair the host's own engine placed would be counted by the local
    // road: the run stops on one.
    assert_eq!(placement.profile, "controller", "the controller placed it");
    assert!(placement.decode_chosen(), "the decode is picked later");
    placement
}

/// A second pair whose prefill's dispatch is said now, and whose decode is
/// asked until a call takes it: the controller then holds every dispatch
/// the session said ahead of that one (the module's words on the order).
/// The pair is ended here.
fn ordered(host: &Host, dials: &Runtime, request: &PlaceRequest<'_>) {
    let mut pair = chosen(host, dials, request);
    pair.sent(Side::Prefill);
    // A controller that never takes the call ends the run by name.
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

/// The decode call's second half on the decode side a host keeps: the
/// decode the answer names, taken. The one function the cell is read by.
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
    // The prefills, then the decodes: one numbering on both ends.
    let mut roles = vec![Role::Prefill; workers];
    roles.resize(2 * workers, Role::Decode);
    let served = serve_fleet(later(), roles.clone());
    let (dials, link) = dialed(served.addr);
    let (host, rows) = Host::of(later(), &roles, link);
    assert_eq!(rows, served.rows, "one numbering of the workers");
    let (prefills, decodes) = host.list.lent().workers.split_at(workers);
    let prefills = PublishedList::new(prefills.iter().cloned().collect());
    let decodes = PublishedList::new(decodes.iter().cloned().collect());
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
    // The controller's stop ends the link's session.
    served.stop();
    dials.block_on(host.link.closed());
    assert!(!host.link.stands(), "the session ended");
}
