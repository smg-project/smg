use super::{super::super::tests::assert_delivered_error, *};
use crate::middleware::edge_body::read_buffered_at_edge;

const CANCEL: &str = "/v1/responses/resp_1/cancel";
const INFO: &str = "/get_server_info";

async fn bodyless_head(
    peer: &mut Peer,
    response: &mut (impl Future<Output = Response> + Unpin),
    method: Method,
    path: &str,
) -> (HeaderMap, SendResponse<Bytes>) {
    let (request, reply) = peer.receive_head(response, method, path).await;
    let (parts, mut body) = request.into_parts();
    while let Some(chunk) = body.data().await {
        assert!(chunk.unwrap().is_empty());
    }
    (parts.headers, reply)
}

fn reply(mut out: SendResponse<Bytes>, status: StatusCode, bytes: &'static [u8]) {
    let mut head = http::Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "text/plain");
    if status == StatusCode::SERVICE_UNAVAILABLE {
        head = head.header("x-smg-error-code", "worker_draining");
    }
    out.send_response(head.body(()).unwrap(), false)
        .unwrap()
        .send_data(Bytes::from_static(bytes), true)
        .unwrap();
}

fn status_of(router: &Router, peer: &Peer, status: WorkerStatus) {
    let registry = &router.worker_registry;
    let id = registry.get_id_by_url(&peer.url).unwrap();
    registry.transition_status(&id, status).unwrap();
}

#[tokio::test]
async fn proxy_uses_the_captured_registration() {
    timeout(LIMIT, async {
        let mut peer = Peer::listen("m").await;
        let worker = peer.builder().api_key("worker-key").build();
        let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![worker]);
        let selected = router.select_first_worker(None).unwrap();
        let old = selection::gate(&selected);
        let captured = || selected.proxy_get(&router, "get_server_info", None, vec![]);
        let empty = || Request::new(Body::empty());
        let mut send = std::pin::pin!(router.health_generate(empty()));
        let (headers, out) =
            bodyless_head(&mut peer, &mut send, Method::GET, "/health_generate").await;
        assert!(!headers.contains_key("authorization"));
        reply(out, StatusCode::OK, b"healthy");
        assert_eq!(send.await.status(), StatusCode::OK);

        for removed in [false, true] {
            if removed {
                rejoin(&router.worker_registry, &peer.url);
                assert_eq!(old.state(), Drained);
                assert!(!Arc::ptr_eq(old, &peer.gate(&router)));
            } else {
                status_of(&router, &peer, WorkerStatus::Draining);
            }
            let before = peer.arrivals.load(Ordering::SeqCst);
            let (answer, rows) = holds::with_rows(RESENDS, async {
                tokio::select! {
                    biased;
                    _ = peer.requests.recv() => panic!("stale GET reached the worker"),
                    answer = captured() => answer,
                }
            })
            .await;
            assert_refused(answer).await;
            assert!(rows.is_empty(), "{rows:?}");
            assert_eq!(peer.arrivals.load(Ordering::SeqCst), before);
            if !removed {
                status_of(&router, &peer, WorkerStatus::Ready);
                let mut resumed = std::pin::pin!(captured());
                let (_, out) = bodyless_head(&mut peer, &mut resumed, Method::GET, INFO).await;
                reply(out, StatusCode::OK, b"resumed");
                assert_eq!(resumed.await.status(), StatusCode::OK);
            }
        }
        let request = Request::builder()
            .header("authorization", "Bearer caller")
            .header("x-request-id", "get-1")
            .header("x-smg-request-id", "private")
            .body(Body::empty())
            .unwrap();
        let mut send = std::pin::pin!(router.get_server_info(request));
        let (headers, out) = bodyless_head(&mut peer, &mut send, Method::GET, INFO).await;
        assert_eq!(headers["authorization"], "Bearer caller");
        assert_eq!(headers.get_all("authorization").iter().count(), 1);
        assert_eq!(headers["x-request-id"], "get-1");
        assert!(!headers.contains_key("x-smg-request-id"));
        reply(out, StatusCode::OK, b"info");
        assert_eq!(send.await.status(), StatusCode::OK);
        let mut send = std::pin::pin!(router.get_model_info(empty()));
        let (headers, out) =
            bodyless_head(&mut peer, &mut send, Method::GET, "/get_model_info").await;
        assert!(!headers.contains_key("authorization"));
        reply(out, StatusCode::OK, b"model");
        assert_eq!(send.await.status(), StatusCode::OK);
        assert_eq!(peer.arrivals.load(Ordering::SeqCst), 4);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_provider_can_receive_an_initial_get_but_not_a_fenced_workers_fallback() {
    timeout(LIMIT, async {
        let original = Peer::listen("m").await;
        let mut provider = Peer::listen("m").await;
        let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![original.worker()]);
        let selected = router.select_first_worker(None).unwrap();
        router.worker_registry.register(Arc::new(
            provider.builder().runtime_type(RuntimeType::External).build(),
        )).unwrap();
        status_of(&router, &original, WorkerStatus::Draining);

        let headers = vec![("authorization".to_owned(), "Bearer local".to_owned())];
        tokio::select! {
            _ = provider.requests.recv() => panic!("a local GET went to the provider"),
            answer = selected.proxy_get(&router, "get_server_info", None, headers) => assert_refused(answer).await,
        }
        router.worker_registry.remove_by_url(&original.url).unwrap();
        let request = Request::builder()
            .header("authorization", "Bearer provider")
            .body(Body::empty()).unwrap();
        let mut send = std::pin::pin!(router.get_server_info(request));
        let (headers, out) = bodyless_head(&mut provider, &mut send, Method::GET, INFO).await;
        assert_eq!(headers["authorization"], "Bearer provider");
        reply(out, StatusCode::OK, b"info");
        assert_eq!(send.await.status(), StatusCode::OK);
        assert_eq!(provider.arrivals.load(Ordering::SeqCst), 1);
    }).await.unwrap();
}

#[tokio::test]
async fn proxy_reselects_after_pause_or_unpublished_replacement() {
    use futures_util::FutureExt;

    for replace in [false, true] {
        timeout(LIMIT, async {
            let mut original = Peer::listen("m").await;
            let mut alternate = Peer::listen("m").await;
            let mut provider = Peer::listen("m").await;
            let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![original.worker()]);
            let registry = &router.worker_registry;
            let selected = router.select_first_worker(None).unwrap();
            registry.register(Arc::new(
                provider.builder().runtime_type(RuntimeType::External).build(),
            )).unwrap();
            let headers = vec![("authorization".to_owned(), "Bearer local".to_owned())];
            let mut send =
                std::pin::pin!(selected.proxy_get(&router, "get_server_info", None, headers));
            let winner = if replace {
                let id = registry.get_id_by_url(&original.url).unwrap();
                registry.batch_membership_atomic(2, || {
                    assert!(registry.replace(&id, Arc::new(original.worker())));
                    assert!(send.as_mut().now_or_never().is_none());
                    assert_eq!(original.arrivals.load(Ordering::SeqCst), 0);
                });
                &mut original
            } else {
                status_of(&router, &original, WorkerStatus::Draining);
                registry.register(Arc::new(alternate.worker())).unwrap();
                &mut alternate
            };
            let gate = winner.gate(&router);
            let (headers, out) = tokio::select! {
                _ = provider.requests.recv() => panic!("provider selected instead of a local fallback"),
                head = bodyless_head(winner, &mut send, Method::GET, INFO) => head,
            };
            assert_eq!(headers["authorization"], "Bearer local");
            registry.remove_by_url(&winner.url).unwrap();
            assert_eq!(gate.state(), Stopped);
            reply(out, StatusCode::OK, b"fresh");
            let response = send.await;
            assert_eq!(response.status(), StatusCode::OK);
            drop(response);
            assert_eq!(gate.state(), Drained);
            assert_eq!(
                original.arrivals.load(Ordering::SeqCst),
                usize::from(replace)
            );
            assert_eq!(
                alternate.arrivals.load(Ordering::SeqCst),
                usize::from(!replace)
            );
        })
        .await
        .unwrap();
    }
}

#[test]
fn unpublished_replacement_waits_at_most_250ms() {
    // The atomic batch cannot cross an await. Drive its reader on a paused clock
    // inside the synchronous callback, with publication held until it returns.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .unwrap();
    let _entered = runtime.enter();
    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024,
        vec![plain_worker("http://a:8000")],
    );
    let registry = &router.worker_registry;
    let selected = router.select_first_worker(None).unwrap();
    let worker = selected.target();
    let id = registry.get_id_by_url(worker.url()).unwrap();
    let reselect = || selected.can_reselect(registry, UNKNOWN_MODEL_ID, None, worker);
    let mut waiting = std::pin::pin!(reselect());
    registry.batch_membership_atomic(2, || {
        assert!(registry.replace(&id, Arc::new(plain_worker(worker.url()))));
        assert!(selected.reserve().is_err());
        runtime.block_on(async {
            let start = tokio::time::Instant::now();
            assert!(!timeout(Duration::from_secs(1), reselect()).await.unwrap());
            assert_eq!(start.elapsed(), Duration::from_millis(250));
            assert!(poll!(&mut waiting).is_pending());
        });
    });
    // Publication wakes the second waiter without another deadline passing.
    runtime.block_on(async {
        let start = tokio::time::Instant::now();
        assert!(waiting.await);
        assert_eq!(start.elapsed(), Duration::ZERO);
    });
}

#[tokio::test]
async fn published_alternative_never_waits_for_a_batched_replacement() {
    use futures_util::FutureExt;

    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024,
        vec![plain_worker("http://a:8000"), plain_worker("http://b:8000")],
    );
    let registry = &router.worker_registry;
    let selected = router.select_first_worker(None).unwrap();
    let worker = selected.target();
    let id = registry.get_id_by_url(worker.url()).unwrap();
    registry.batch_membership_atomic(2, || {
        assert!(registry.replace(&id, Arc::new(plain_worker(worker.url()))));
        assert!(selected.reserve().is_err());
        assert_eq!(
            selected
                .can_reselect(registry, UNKNOWN_MODEL_ID, None, worker)
                .now_or_never(),
            Some(true)
        );
    });
}

#[tokio::test]
async fn proxy_holds_the_capped_answer() {
    for (end, limit) in [
        (End::Complete, WINDOW + 1),
        (End::Complete, WINDOW),
        (End::ReadError, WINDOW + 1),
        (End::Cancel, WINDOW + 1),
    ] {
        timeout(LIMIT, async {
            let mut peer = Peer::listen("m").await;
            let router = streaming_router(PolicyConfig::RoundRobin, limit, vec![peer.worker()]);
            let gate = peer.gate(&router);
            let mut send = Box::pin(router.get_server_info(Request::new(Body::empty())));
            let (_, mut out) = bodyless_head(&mut peer, &mut send, Method::GET, INFO).await;
            router.worker_registry.remove_by_url(&peer.url).unwrap();
            assert_eq!(gate.state(), Stopped);
            let head = http::Response::builder()
                .status(StatusCode::CREATED)
                .header(CONTENT_TYPE, "text/plain")
                .body(())
                .unwrap();
            let mut upstream = out.send_response(head, false).unwrap();
            read_window(&mut upstream, &mut send).await;
            assert_eq!(gate.state(), Stopped);
            match end {
                End::Cancel => {
                    drop(send);
                    assert_eq!(gate.state(), Drained);
                    return;
                }
                End::ReadError => upstream.send_reset(h2::Reason::INTERNAL_ERROR),
                End::Complete => upstream.send_data(Bytes::from_static(b"}"), true).unwrap(),
            }
            let answer = send.await;
            if matches!(end, End::Complete) && limit > WINDOW {
                assert_eq!(answer.status(), StatusCode::CREATED);
                assert_eq!(answer.headers()[CONTENT_TYPE], "text/plain");
                let bytes = read_buffered_at_edge(answer, &gate);
                assert_eq!(bytes.len(), WINDOW + 1);
                assert_eq!(bytes[0], b'{');
                assert!(bytes[1..WINDOW].iter().all(|&b| b == b' '));
                assert_eq!(bytes[WINDOW], b'}');
            } else {
                let code = if limit == WINDOW {
                    "upstream_response_too_large"
                } else {
                    "read_response_body_failed"
                };
                assert_delivered_error(answer, &gate, code);
            }
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn bodyless_retry_reserves_again() {
    for cancel in [false, true] {
        for (fence_first, succeed) in [(false, true), (false, false), (true, false)] {
            timeout(LIMIT, async {
                let mut peer = Peer::listen("m").await;
                let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![peer.worker()]);
                let gate = peer.gate(&router);
                let tenant = TenantRequestMeta::new(TenantKey::new("tenant"));
                let (method, path) = if cancel {
                    (Method::POST, CANCEL)
                } else {
                    (Method::GET, INFO)
                };
                let (answer, rows) = holds::with_rows("smg_", async {
                    let mut send = std::pin::pin!(async {
                        let request = Request::builder()
                            .header("x-request-id", "same-request")
                            .header("authorization", "Bearer caller")
                            .body(Body::empty())
                            .unwrap();
                        if cancel {
                            router
                                .cancel_response(Some(request.headers()), &tenant, "resp_1")
                                .await
                        } else {
                            router.get_server_info(request).await
                        }
                    });
                    let (headers, mut first) =
                        bodyless_head(&mut peer, &mut send, method.clone(), path).await;
                    assert_eq!(headers["x-request-id"], "same-request");
                    assert_eq!(headers["authorization"], "Bearer caller");
                    if fence_first {
                        router.worker_registry.remove_by_url(&peer.url).unwrap();
                        assert_eq!(gate.state(), Stopped);
                    }
                    first.send_reset(h2::Reason::REFUSED_STREAM);
                    if !fence_first {
                        let (retry_headers, mut retry) =
                            bodyless_head(&mut peer, &mut send, method, path).await;
                        assert_eq!(retry_headers, headers);
                        router.worker_registry.remove_by_url(&peer.url).unwrap();
                        assert_eq!(gate.state(), Stopped);
                        if succeed {
                            reply(retry, StatusCode::OK, b"ok");
                        } else {
                            retry.send_reset(h2::Reason::REFUSED_STREAM);
                        }
                    }
                    tokio::select! {
                        biased;
                        _ = peer.requests.recv() => panic!("unexpected additional attempt"),
                        answer = send => answer,
                    }
                })
                .await;
                assert_eq!(
                    peer.arrivals.load(Ordering::SeqCst),
                    if fence_first { 1 } else { 2 }
                );
                if fence_first {
                    assert!(holds::rows_of(&rows, RESENDS).is_empty());
                } else {
                    assert_one(&rows, RESENDS, "http");
                }
                for family in [WORKER_REQUESTS, BREAKER, WORKER_ERRORS] {
                    assert!(holds::rows_of(&rows, family).is_empty(), "{rows:?}");
                }
                if succeed {
                    assert_eq!(answer.status(), StatusCode::OK);
                    assert_eq!(read_buffered_at_edge(answer, &gate), "ok");
                } else {
                    assert_eq!(answer.status(), StatusCode::BAD_GATEWAY);
                    assert_eq!(
                        extract_error_code_from_response(&answer),
                        "call_upstream_request_error"
                    );
                    assert_eq!(gate.state(), Drained);
                }
            })
            .await
            .unwrap();
        }
    }
}

#[tokio::test]
async fn cancel_skips_only_fenced_branches() {
    for (kind, external, status) in [
        (WorkerType::Regular, false, StatusCode::OK),
        (WorkerType::Regular, false, StatusCode::NOT_FOUND),
        (WorkerType::Regular, false, StatusCode::SERVICE_UNAVAILABLE),
        (WorkerType::Decode, false, StatusCode::NOT_FOUND),
        (WorkerType::Regular, true, StatusCode::OK),
    ] {
        timeout(LIMIT, async {
            let a = Peer::listen("a").await;
            let mut b = Peer::listen("b").await;
            let tracked = kind == WorkerType::Regular && !external;
            let mut builder = b.builder().worker_type(kind);
            if external {
                builder = builder.runtime_type(RuntimeType::External);
            }
            let router = streaming_router(
                PolicyConfig::RoundRobin,
                1024,
                vec![a.worker(), builder.build()],
            );
            let tenant = TenantRequestMeta::new(TenantKey::new("tenant"));
            status_of(&router, &a, WorkerStatus::Draining);
            let gate = tracked.then(|| b.gate(&router));
            if tracked {
                status_of(&router, &b, WorkerStatus::Draining);
                assert_refused(router.cancel_response(None, &tenant, "resp_1").await).await;
                assert_eq!(a.arrivals.load(Ordering::SeqCst), 0);
                assert_eq!(b.arrivals.load(Ordering::SeqCst), 0);
                status_of(&router, &b, WorkerStatus::Ready);
            }
            let mut send = std::pin::pin!(router.cancel_response(None, &tenant, "resp_1"));
            let (_, out) = bodyless_head(&mut b, &mut send, Method::POST, CANCEL).await;
            if let Some(gate) = &gate {
                router.worker_registry.remove_by_url(&b.url).unwrap();
                assert_eq!(gate.state(), Stopped);
            }
            reply(out, status, b"from B");
            let answer = send.await;
            assert_eq!(answer.status(), status);
            assert!(!answer.headers().contains_key("x-smg-error-code"));
            let bytes = match gate {
                Some(gate) => read_buffered_at_edge(answer, &gate),
                None => to_bytes(answer.into_body(), 1024).await.unwrap(),
            };
            assert_eq!(bytes, "from B");
            assert_eq!(a.arrivals.load(Ordering::SeqCst), 0);
            assert_eq!(b.arrivals.load(Ordering::SeqCst), 1);
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn cancel_releases_losers_and_prefers_a_refusal_to_a_miss() {
    for (first, limit) in [
        (StatusCode::OK, WINDOW + 1),
        (StatusCode::OK, WINDOW),
        (StatusCode::NOT_FOUND, WINDOW + 1),
    ] {
        timeout(LIMIT, async {
            let mut a = Peer::listen("a").await;
            let mut b = Peer::listen("b").await;
            let router = streaming_router(
                PolicyConfig::RoundRobin,
                limit,
                vec![a.worker(), b.worker()],
            );
            let (gate_a, gate_b) = (a.gate(&router), b.gate(&router));
            let tenant = TenantRequestMeta::new(TenantKey::new("tenant"));
            let mut send = std::pin::pin!(router.cancel_response(None, &tenant, "resp_1"));
            let (_, mut head_a) = bodyless_head(&mut a, &mut send, Method::POST, CANCEL).await;
            let (_, head_b) = bodyless_head(&mut b, &mut send, Method::POST, CANCEL).await;
            router.worker_registry.remove_by_url(&a.url).unwrap();
            router.worker_registry.remove_by_url(&b.url).unwrap();
            assert_eq!(gate_a.state(), Stopped);
            assert_eq!(gate_b.state(), Stopped);
            let head = http::Response::builder().status(first).body(()).unwrap();
            let mut upstream = head_a.send_response(head, false).unwrap();
            read_window(&mut upstream, &mut send).await;
            assert_eq!(gate_a.state(), Stopped);
            upstream.send_data(Bytes::from_static(b"}"), true).unwrap();
            if first.is_success() {
                let answer = send.await;
                assert_eq!(gate_b.state(), Drained, "the losing head is still withheld");
                if limit == WINDOW {
                    assert_delivered_error(answer, &gate_a, "upstream_response_too_large");
                } else {
                    assert_eq!(answer.status(), StatusCode::OK);
                    assert_eq!(read_buffered_at_edge(answer, &gate_a).len(), WINDOW + 1);
                }
                drop(head_b);
            } else {
                reply(head_b, StatusCode::CONFLICT, b"last miss");
                let answer = send.await;
                assert_eq!(gate_a.state(), Drained);
                assert_eq!(answer.status(), StatusCode::CONFLICT);
                assert_eq!(read_buffered_at_edge(answer, &gate_b), "last miss");
            }
        })
        .await
        .unwrap();
    }
}
