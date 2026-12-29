use super::*;

#[tokio::test]
async fn flush_aborts_delivers_stream_drop_abort_before_client_drop() {
    for iteration in 0..10 {
        let id = format!("flush-{iteration}");
        let (client, mut engine, _ns) = connect().await;
        let stream = client
            .submit(EngineCoreRequest {
                request_id: id.clone(),
                prompt_token_ids: Some(vec![1, 2, 3]),
                ..EngineCoreRequest::default()
            })
            .await
            .unwrap();
        match tokio::time::timeout(Duration::from_secs(2), engine.recv()).await {
            Ok(Ok(EngineInbound::Add(req))) => assert_eq!(req.request_id, id),
            other => panic!("iteration {iteration}: expected Add, got {other:?}"),
        }

        drop(stream);
        client.flush_aborts().await;
        drop(client);

        match tokio::time::timeout(Duration::from_secs(2), engine.recv()).await {
            Ok(Ok(EngineInbound::Abort(ids))) => assert_eq!(ids, vec![id]),
            other => panic!("iteration {iteration}: expected Abort, got {other:?}"),
        }
    }
}

#[tokio::test]
async fn flush_aborts_returns_immediately_when_dispatcher_is_dead() {
    let (client, mut engine, _ns) = connect().await;
    let mut closed = client.closed();
    engine
        .send_output(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), closed.wait_for(|&c| c))
        .await
        .expect("client should close on ENGINE_CORE_DEAD")
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while !client.inner.abort_tx.is_closed() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("dispatcher should exit after ENGINE_CORE_DEAD");

    tokio::time::timeout(Duration::from_secs(2), client.flush_aborts())
        .await
        .expect("flush_aborts must not hang once dispatcher stops");
    assert!(!client.is_alive());
}

#[tokio::test]
async fn flush_aborts_returns_immediately_when_writer_is_dead() {
    let (client, engine, _ns) = connect().await;
    let mut closed = client.closed();
    drop(engine);
    tokio::time::timeout(Duration::from_secs(2), closed.wait_for(|&c| c))
        .await
        .expect("client should close on peer disconnect")
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while !client.inner.input_tx.is_closed() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("input writer should exit after peer disconnect");
    assert!(
        !client.inner.abort_tx.is_closed(),
        "the dispatcher must still run so the flush reaches the dead writer"
    );

    tokio::time::timeout(Duration::from_secs(2), client.flush_aborts())
        .await
        .expect("flush_aborts must not hang once input writer stops");
    assert!(!client.is_alive());
}

#[tokio::test]
async fn flush_aborts_returns_on_client_close_while_writer_is_blocked() {
    let (client, mut engine, _ns) = connect().await;
    let stream = client
        .submit(EngineCoreRequest {
            request_id: "blocked-writer".to_string(),
            prompt_token_ids: Some(vec![1, 2, 3]),
            ..EngineCoreRequest::default()
        })
        .await
        .unwrap();
    match tokio::time::timeout(Duration::from_secs(2), engine.recv()).await {
        Ok(Ok(EngineInbound::Add(req))) => assert_eq!(req.request_id, "blocked-writer"),
        other => panic!("expected Add, got {other:?}"),
    }

    let gate = Arc::new(tokio::sync::Barrier::new(2));
    crate::transport::SEND_GATE.set(Some(gate.clone()));
    drop(stream);
    tokio::time::timeout(Duration::from_secs(2), gate.wait())
        .await
        .expect("input writer should park at SEND_GATE");

    {
        let flush_fut = client.flush_aborts();
        tokio::pin!(flush_fut);
        assert!(
            flush_fut.as_mut().now_or_never().is_none(),
            "flush_aborts must stay pending while the writer is blocked"
        );
        tokio::task::yield_now().await;
        assert!(
            flush_fut.as_mut().now_or_never().is_none(),
            "flush_aborts must remain pending after the dispatcher forwards the flush"
        );

        engine
            .send_output(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), &mut flush_fut)
            .await
            .expect("flush_aborts must finish on client closure before SEND_GATE is released");
    }
    assert!(!client.is_alive());
    assert!(
        !client.inner.input_tx.is_closed(),
        "input writer must still be parked at SEND_GATE when flush_aborts completes"
    );

    tokio::time::timeout(Duration::from_secs(2), gate.wait())
        .await
        .expect("releasing SEND_GATE should unblock the input writer");
    drop(client);
}

#[tokio::test]
async fn flush_aborts_advances_zero_virtual_time_when_paused() {
    let (client, _engine, _ns) = connect().await;
    tokio::time::pause();
    let before = Instant::now();
    client.flush_aborts().await;
    assert_eq!(before.elapsed(), Duration::ZERO);
}
