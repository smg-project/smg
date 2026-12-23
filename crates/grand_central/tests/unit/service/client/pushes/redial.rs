use super::*;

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

#[tokio::test]
async fn a_delayed_ack_from_an_ended_session_is_not_sent_on_a_redialed_session() {
    use std::sync::mpsc;

    use tokio::{runtime::Handle, sync::oneshot, task};

    let engine = Arc::new(InProcess::new(validated(LEAST_LOAD, 1)));
    let catalog = stock();
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();

    let (entered_tx, entered_rx) = oneshot::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let mut entered = Some(entered_tx);
    let runtime = Handle::current();
    let reader_engine = Arc::clone(&engine);
    let reader = task::spawn_blocking(move || {
        runtime.block_on(async move {
            let put_engine = Arc::clone(&reader_engine);
            let pushes = apply_pushes(&link, &reader_engine, &catalog, &[], move |_, spec| {
                if let Some(tx) = entered.take() {
                    let _ = tx.send(());
                    release_rx.recv().expect("released");
                }
                put_engine.apply(spec)
            });
            tokio::select! {
                biased;
                _ = stop_rx => {}
                () = pushes => {}
            }
        });
    });

    push(&peer, 2, RANDOM.as_bytes(), "yaml");
    timeout(WAIT, entered_rx)
        .await
        .expect("entered put")
        .expect("sender alive");

    peer.end_session().await;
    let _hello = next_hello(&mut peer).await;
    push(&peer, 2, NO_SUCH_PICKER.as_bytes(), "yaml");

    release_tx.send(()).expect("release put");
    let first = timeout(WAIT, peer.reports.next())
        .await
        .expect("an answer on the redialed session");
    let Some(gateway_frame::Frame::SpecAck(ack)) = first.and_then(|frame| frame.frame) else {
        panic!("expected SpecAck on redialed session");
    };
    assert_eq!(ack.generation, 2);
    assert!(
        !ack.accepted,
        "stale acceptance from prior session leaked onto redialed session: {ack:?}"
    );

    let _ = stop_tx.send(());
    reader.await.expect("reader joined");
}
