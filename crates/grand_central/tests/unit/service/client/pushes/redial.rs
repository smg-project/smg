//! A gateway whose link is dialed again: each new session pushes a spec behind its welcome.

use super::*;

/// Identical and renumbered repeats across redials ack without reapplying, and a new spec applies.
#[tokio::test]
async fn a_session_dialed_again_costs_no_generation_and_another_spec_goes_in_force() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let (catalog, puts) = (stock(), AtomicUsize::new(0));
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        puts.fetch_add(1, Relaxed);
        engine.apply(spec)
    }));
    push(&peer, 5, RANDOM.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(5));
    let in_force = runs(&engine);

    peer.end_session().await;
    assert_eq!(next_hello(&mut peer).await.generation, 5);
    push(&peer, 5, RANDOM.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(5));
    assert_eq!(runs(&engine), in_force, "the redial spent no generation");
    assert_eq!(puts.load(Relaxed), 1);

    peer.end_session().await;
    assert_eq!(next_hello(&mut peer).await.generation, 5);
    push(&peer, 6, RANDOM.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(6));
    assert_eq!(runs(&engine), in_force, "a new number spent no generation");
    assert_eq!(puts.load(Relaxed), 1);

    peer.end_session().await;
    assert_eq!(
        next_hello(&mut peer).await.generation,
        6,
        "the number of a take that applied nothing"
    );
    push(&peer, 6, LEAST_LOAD.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(6));
    assert_eq!(runs(&engine), (3, digest_of(LEAST_LOAD)));
    assert_eq!(puts.load(Relaxed), 2);
}
