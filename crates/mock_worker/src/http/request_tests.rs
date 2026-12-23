use super::*;

impl AppState {
    pub(super) fn new(cfg: Arc<Config>, name: &str, bootstrap_port: Option<u16>) -> Self {
        let ops = AdminOps::register(name);
        Self {
            cfg,
            engine: None,
            concurrency: ops.start_http_listener(),
            ops,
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
