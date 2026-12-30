use super::*;

impl AppState {
    pub(super) fn new(cfg: Arc<Config>, name: &str, bootstrap_port: Option<u16>) -> Self {
        let ops = AdminOps::register(name);
        Self {
            cfg,
            engine: None,
            concurrency: ops.start_http_listener(),
            ops,
            overrides: None,
            bootstrap_port,
        }
    }
}

#[tokio::test]
async fn a_request_counts_at_most_once_until_its_answer() {
    for (attempts, expected) in [(0, 0), (1, 1), (2, 1)] {
        let state = Arc::new(AppState::new(Arc::default(), "http:admission", None));
        let answer = async |_: Arc<AppState>, _: Incoming, request: &mut RequestGuard| {
            for _ in 0..attempts {
                request.admit();
            }
            assert_eq!(state.concurrency.in_flight(), expected);
            StatusCode::OK.into_response()
        };
        let _ = receive(Arc::clone(&state), HeaderMap::new(), Bytes::new(), answer).await;
        assert_eq!(state.concurrency.in_flight(), 0);
        assert_eq!(state.ops.status()["peak_in_flight"], expected);
    }
}

#[tokio::test(start_paused = true)]
async fn normal_json_and_drained_sse_responses_dispatch_no_engine_abort() {
    for (sse, armed_unfired) in [(false, false), (true, false), (false, true), (true, true)] {
        let engine = Engine::spawn(engine::EngineParams::default());
        engine.pause();
        let (tx, mut rx) = mpsc::unbounded_channel();
        engine.submit(NewRequest {
            request_id: "live-on-engine".to_string(),
            prompt_token_ids: vec![1; 16],
            max_new: 4,
            choice: 0,
            events: tx,
        });
        tokio::time::timeout(Duration::from_secs(5), engine.restart_publisher())
            .await
            .expect("queued on paused engine")
            .expect("applied");
        assert_eq!((engine.fault_status().restarts, engine.in_flight()), (1, 1));

        let mut state = AppState::new(
            Arc::default(),
            &format!("http:guard-finish-{sse}-{armed_unfired}"),
            None,
        );
        state.engine = Some(engine.clone());
        let state = Arc::new(state);
        let response = receive(
            Arc::clone(&state),
            HeaderMap::new(),
            Bytes::new(),
            async move |_, _, request| {
                let fired = armed_unfired.then(|| Arc::new(AtomicBool::new(false)));
                request.track_engine("live-on-engine".to_string(), fired);
                if sse {
                    let body = Body::from_stream(stream::iter([Ok::<_, io::Error>(
                        Bytes::from_static(b"data: ok\n\ndata: [DONE]\n\n"),
                    )]));
                    Response::builder()
                        .header(CONTENT_TYPE, "text/event-stream")
                        .body(body)
                        .expect("sse response")
                } else {
                    Json(json!({"ok": true})).into_response()
                }
            },
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = tokio::time::timeout(
            Duration::from_secs(5),
            axum::body::to_bytes(response.into_body(), usize::MAX),
        )
        .await
        .expect("body drained")
        .expect("no stream error");
        assert!(!bytes.is_empty());

        tokio::time::timeout(Duration::from_secs(5), engine.restart_publisher())
            .await
            .expect("fenced after response drop")
            .expect("applied");
        assert_eq!(engine.fault_status().restarts, 2);
        assert_eq!(
            engine.in_flight(),
            1,
            "sse={sse} armed_unfired={armed_unfired}: normal completion must not abort the tracked engine request"
        );
        assert!(
            rx.try_recv().is_err(),
            "sse={sse} armed_unfired={armed_unfired}: tracked request must not receive an abort event"
        );
    }
}
