//! A gateway that loses its controller, or never reaches it: its own
//! engine decides alone, under the spec and the count of gateways that it
//! holds.

use super::*;
use crate::service::client::Link;

/// The controller pushes [`AUTO`] beside a count of four gateways, then its
/// session ends and no controller returns. The engine keeps that document
/// and that count through the outage: it decides alone at a quarter of
/// each limit, and awaits no count.
#[tokio::test(start_paused = true)]
async fn a_gateway_that_lost_its_controller_keeps_its_last_spec_and_count() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = StageRegistry::builtin().stating_hosts();
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        engine.apply(spec)
    }));
    peer.counting(TERM, 4, Some(member(6, AUTO.as_bytes(), "yaml")));
    assert_eq!(answered(&mut peer, &mut reading).await, taken(6));
    engine.upkeep(Instant::now());
    assert_eq!(runs(&engine), (2, digest_of(AUTO)), "the pushed spec");
    assert!(!engine.awaits_hosts(), "the count came with the push");

    peer.end_session().await;
    tokio::time::sleep(Peer::grace() * 10).await;
    polled(&mut reading).await;
    engine.upkeep(Instant::now());
    assert_eq!(runs(&engine), (2, digest_of(AUTO)), "the last spec stands");
    assert_eq!(hosts(&engine), 4, "the last count stands");
    let admitted = engine.spec().engine().admitted().map(|on| on.hosts());
    assert_eq!(admitted, Some(4), "the amounts stand at a quarter");
    assert!(!engine.awaits_hosts(), "no outage keeps a request out");
}

/// A gateway whose controller never answers runs the spec it started under,
/// whose `share: auto` reads as one host alone: no count is stated, and the
/// engine awaits none, however long the outage.
#[tokio::test(start_paused = true)]
async fn a_gateway_that_never_reached_its_controller_is_one_host_alone() {
    let engine = InProcess::new(validated(AUTO, 1));
    let catalog = StageRegistry::builtin().stating_hosts();
    let link = Link::idle();
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        engine.apply(spec)
    }));
    polled(&mut reading).await;
    tokio::time::sleep(Duration::from_secs(600)).await;
    polled(&mut reading).await;
    engine.upkeep(Instant::now());
    assert_eq!(runs(&engine).0, 1, "the spec it started under");
    assert_eq!(*link.gateways().borrow(), 0, "no count read");
    assert_eq!(hosts(&engine), 0, "no count stated");
    assert!(!engine.awaits_hosts(), "one host alone");
}
