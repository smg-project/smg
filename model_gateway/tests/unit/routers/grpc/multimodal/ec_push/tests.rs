use tokio::sync::{mpsc, oneshot};

use super::*;

mod drop_no_runtime_tests;

#[test]
fn the_encoders_copy_of_the_prompt_mints_one_transfer_id_per_media_hash() {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;
    let mut original = vllm::GenerateRequest {
        request_id: "req-1".into(),
        stream: true,
        kv_transfer_params_json: Some("{}".into()),
        mm_inputs: Some(vllm::MultimodalInputs {
            mm_hashes: vec!["a".into(), "b".into()],
            ..Default::default()
        }),
        ..Default::default()
    };
    let encoder: Arc<dyn Worker> =
        Arc::new(BasicWorkerBuilder::new("grpc://127.0.0.1:9000").build());
    let (request, params) = encoder_request(
        &mut original,
        encoder.as_ref(),
        Some("tcp://127.0.0.1:9001"),
    );
    assert!(request.request_id.starts_with("req-1-encode-"));
    assert!(!request.stream);
    assert!(request.kv_transfer_params.is_none() && request.kv_transfer_params_json.is_none());
    let sampling = request.sampling_params.expect("sampling params");
    assert_eq!(
        (sampling.max_tokens, sampling.n, sampling.ignore_eos),
        (Some(1), 1, true)
    );
    assert_eq!(params["consumer_zmq"], "tcp://127.0.0.1:9001");
    assert_eq!(params["ec_items"].as_array().map(Vec::len), Some(2));
    assert_eq!(
        request.ec_transfer_params_json.as_deref(),
        Some(params.to_string().as_str())
    );
    let (request, params) = encoder_request(&mut original, encoder.as_ref(), None);
    assert_eq!(params, json!({}));
    assert_eq!(request.ec_transfer_params_json.as_deref(), Some("{}"));
}

#[tokio::test]
async fn a_dead_ec_push_encoder_cools_down_and_a_reset_leaves_it_in() {
    use smg_grpc_client::VllmEngineClient;
    use smg_worker::{
        identity::basic::{ConnectionMode, WorkerType},
        runtime::StallReason,
        test_support::no_health_check,
        worker::RuntimeType,
    };

    use crate::routers::grpc::{
        backend_client::{BackendClient, BasicWorkerBuilder},
        client::GrpcClient,
        testing::{peer_ending, PeerEnd},
    };

    for (end, should_cool) in [(PeerEnd::Dies, true), (PeerEnd::ResetsTheStream, false)] {
        let url = peer_ending(end).await;
        let client = VllmEngineClient::connect(&url).await.expect("connect");
        let encoder: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&url)
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .health_config(no_health_check())
                .engine_connection(BackendClient::Grpc(GrpcClient::Vllm(client)))
                .build(),
        );
        let plan = PushEncodePlan {
            encoder: Arc::clone(&encoder),
            destination: None,
            fanout: None,
        };
        let mut req = ProtoGenerateRequest::Vllm(Box::default());
        let result = plan
            .encode_on(&encoder, &mut req, CountAtSend::default())
            .await;
        assert!(result.is_err(), "{end:?}");
        assert_eq!(encoder.is_available(), !should_cool, "{end:?}");
        assert_eq!(
            encoder.stall_reason(),
            should_cool.then_some(StallReason::Unreachable),
            "{end:?}"
        );
    }
}

fn completion(handles: &str) -> vllm::GenerateComplete {
    vllm::GenerateComplete {
        media_identity: Some(vllm::MediaIdentity {
            prompt_token_ids: vec![1, 2, 3],
            mm_inputs: Some(vllm::MultimodalInputs {
                mm_hashes: vec!["h".into(), "h".into()],
                mm_placeholders: vec![
                    vllm::PlaceholderRange {
                        offset: 1,
                        length: 1,
                    },
                    vllm::PlaceholderRange {
                        offset: 2,
                        length: 1,
                    },
                ],
                ..Default::default()
            }),
            ..Default::default()
        }),
        ec_transfer_params_json: Some(handles.into()),
        ..Default::default()
    }
}

fn request() -> ProtoGenerateRequest {
    ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                input_ids: vec![42],
                ..Default::default()
            },
        )),
        media_refs: Some(vllm::MediaRefs::default()),
        ..Default::default()
    }))
}

/// An external-DP servicer's only endpoint can occupy any global rank slot.
#[test]
fn managed_rank_address() {
    let addrs = vec![String::new(), "tcp://prefill:9002".into()];
    assert_eq!(consumer_address(&addrs, None), Some("tcp://prefill:9002"));
    assert_eq!(
        consumer_address(&addrs, Some(1)),
        Some("tcp://prefill:9002")
    );
    assert_eq!(consumer_address(&addrs, Some(0)), None);
    assert_eq!(consumer_address(&["a".into(), "b".into()], None), None);
}

#[test]
fn mooncake_requires_a_destination() {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;
    for connector in ["ECCPUConnector", "ECMooncakeConnector"] {
        let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:9000")
            .label("ec_connector", connector)
            .build();
        assert_eq!(
            push_destination(&worker).is_err(),
            connector == "ECMooncakeConnector"
        );
    }
    for addrs in ["[]", "invalid", r#"["tcp://unused:9001"]"#] {
        let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:9000")
            .label("ec_connector", "ECCPUConnector")
            .label("ec_zmq_addrs", addrs)
            .build();
        assert!(push_destination(&worker).unwrap().is_none());
    }
    let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:9000")
        .label("ec_connector", "ECMooncakeConnector")
        .label("ec_zmq_addrs", r#"["tcp://127.0.0.1:9001"]"#)
        .build();
    assert_eq!(
        push_destination(&worker).unwrap().as_deref(),
        Some("tcp://127.0.0.1:9001")
    );
}

#[test]
fn pull_handles_are_validated_before_rewriting() {
    for handles in [
        "[]",
        "bad",
        "{}",
        r#"{"other":{"peer_host":"e","peer_port":1}}"#,
        r#"{"h":{}}"#,
        r#"{"h":{"peer_host":"e"}}"#,
        r#"{"h":{"peer_host":"e","peer_port":0}}"#,
    ] {
        let mut request = request();
        assert!(apply_completion(
            &mut request,
            completion(handles),
            &mut json!({}),
            "ECCPUConnector"
        )
        .is_err());
        assert!(request.has_vllm_media_refs());
    }
    let mut request = request();
    let handles = r#"{"h":{"peer_host":"host","peer_port":9000,"size_bytes":128}}"#;
    apply_completion(
        &mut request,
        completion(handles),
        &mut json!({}),
        "ECCPUConnector",
    )
    .unwrap();
    assert!(!request.has_vllm_media_refs());
    let ProtoGenerateRequest::Vllm(request) = request else {
        panic!("expected a vLLM request")
    };
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&request.ec_transfer_params_json.unwrap())
            .unwrap(),
        serde_json::from_str::<serde_json::Value>(handles).unwrap()
    );
}

#[test]
fn push_preserves_duplicate_ids_and_rejects_bad_metadata() {
    let mut params = json!({"consumer_zmq":"tcp://p:9000", "ec_items":[{"transfer_id":"one"},{"transfer_id":"two"}]});
    let mut request = request();
    let mut bad = completion(r#"{"h":{"transfer_id":"two"}}"#);
    bad.media_identity
        .as_mut()
        .unwrap()
        .prompt_token_ids
        .clear();
    assert!(apply_completion(&mut request, bad, &mut params, "ECMooncakeConnector").is_err());
    assert!(request.has_vllm_media_refs());
    apply_completion(
        &mut request,
        completion(r#"{"h":{"transfer_id":"two"}}"#),
        &mut params,
        "ECMooncakeConnector",
    )
    .unwrap();
    let ProtoGenerateRequest::Vllm(request) = request else {
        panic!("expected a vLLM request")
    };
    let handles: serde_json::Value =
        serde_json::from_str(&request.ec_transfer_params_json.unwrap()).unwrap();
    assert_eq!(
        handles["ec_items"],
        json!([{"transfer_id":"one","mm_hash":"h"},{"transfer_id":"two","mm_hash":"h"}])
    );
}

#[tokio::test]
async fn a_refused_dial_to_the_encoder_is_answered_without_its_address() {
    use smg_grpc_client::tokenspeed_proto as ts;
    use smg_worker::test_support::RefusedAddress;

    // An encoder the gateway reached once and that is gone, on a port
    // that stays taken after it: the port refuses from then on.
    let address = RefusedAddress::reserve();
    let listener = address.listen();
    let url = format!("http://127.0.0.1:{}", address.port());
    let channel = smg_grpc_client::connect_channel(&url)
        .await
        .expect("the encoder listens");
    let (connection, _) = listener.accept().await.expect("the gateway's connection");
    drop(connection);
    drop(listener);
    // A first call may still go out on the connection that was closed; the call after it dials.
    let mut client = ts::token_speed_scheduler_client::TokenSpeedSchedulerClient::new(channel);
    let refused = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        for _ in 0..8 {
            let status = client
                .health_check(tonic::Request::new(ts::HealthCheckRequest {}))
                .await
                .expect_err("the encoder is gone");
            if smg_grpc_client::dial_failure_without_peer(&status).is_some() {
                return Some(status);
            }
        }
        None
    })
    .await
    .expect("every call ends");
    let status = refused.expect("a call dials and is refused");
    assert!(status.message().contains("127.0.0.1"), "{status:?}");

    let response = encode_start_failure(&status);
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("drain body");
    let error: serde_json::Value = serde_json::from_slice(&body).expect("a JSON body");
    assert_eq!(error["error"]["code"], "ec_encode_failed", "{error}");
    let message = error["error"]["message"].as_str().expect("a message");
    assert!(message.contains("refused"), "{message}");
    assert!(
        !message.contains("127.0.0.1") && !message.contains(&address.port().to_string()),
        "the answer names the encoder's address: {message}"
    );
}

#[tokio::test]
async fn dropped_push_releases_every_shard() {
    use zeromq::{Socket, SocketRecv, SocketSend};
    for reject_first in [false, true] {
        let mut first = zeromq::RepSocket::new();
        let addr = first.bind("tcp://127.0.0.1:0").await.unwrap().to_string();
        let mut second = zeromq::RepSocket::new();
        let other = second.bind("tcp://127.0.0.1:0").await.unwrap().to_string();
        let ports: Vec<u16> = [&addr, &other]
            .iter()
            .map(|a| a.rsplit_once(':').unwrap().1.parse().unwrap())
            .collect();
        let serve = async {
            let message = first.recv().await.unwrap();
            let message: serde_json::Value =
                serde_json::from_slice(message.get(0).unwrap()).unwrap();
            assert_eq!(message["op"], "peers");
            first
                .send(
                    json!({"ok":true,"result":{"ports":ports}})
                        .to_string()
                        .into(),
                )
                .await
                .unwrap();
            for (shard, socket) in [&mut first, &mut second].into_iter().enumerate() {
                for id in ["one", "two"] {
                    let message = socket.recv().await.unwrap();
                    let message: serde_json::Value =
                        serde_json::from_slice(message.get(0).unwrap()).unwrap();
                    assert_eq!(
                        message,
                        json!({"op":"cancel","transfer_id":id,"reservation_id":""})
                    );
                    socket
                    .send(
                        json!({"ok": !(reject_first && shard == 0 && id == "one"),"result":{"cancelled":true}})
                            .to_string()
                            .into(),
                    )
                    .await
                    .unwrap();
                }
            }
        };
        let cleanup = PushCleanup::new(
            &json!({"consumer_zmq":addr,"ec_items":[{"transfer_id":"one"},{"transfer_id":"two"}]}),
        );
        drop(cleanup);
        tokio::time::timeout(std::time::Duration::from_secs(5), serve)
            .await
            .unwrap();
    }
}

#[test]
fn the_encoders_copy_takes_the_ids_and_media_without_copying_them() {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;
    let mut original = vllm::GenerateRequest {
        request_id: "req-1".into(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: "describe".into(),
                input_ids: vec![11, 9, 12],
            },
        )),
        media_refs: Some(vllm::MediaRefs {
            items: vec![vllm::MediaRef {
                url: "data:image/png;base64,AAAA".into(),
                ..Default::default()
            }],
        }),
        sampling_params: Some(vllm::SamplingParams {
            max_tokens: Some(64),
            stop: vec!["end".into()],
            ..Default::default()
        }),
        kv_transfer_params_json: Some("{}".into()),
        ..Default::default()
    };
    let Some(vllm::generate_request::Input::Tokenized(prompt)) = &original.input else {
        panic!("a tokenized prompt");
    };
    let ids = prompt.input_ids.as_ptr();
    let url = original.media_refs.as_ref().expect("references").items[0]
        .url
        .as_ptr();
    let encoder: Arc<dyn Worker> =
        Arc::new(BasicWorkerBuilder::new("grpc://127.0.0.1:9000").build());
    let (request, _) = encoder_request(&mut original, encoder.as_ref(), None);
    let Some(vllm::generate_request::Input::Tokenized(prompt)) = &request.input else {
        panic!("a tokenized prompt");
    };
    assert_eq!(prompt.input_ids, [11, 9, 12]);
    assert_eq!(prompt.original_text, "describe");
    assert_eq!(prompt.input_ids.as_ptr(), ids, "the ids are moved in");
    let refs = request.media_refs.as_ref().expect("references");
    assert_eq!(refs.items[0].url, "data:image/png;base64,AAAA");
    assert_eq!(refs.items[0].url.as_ptr(), url, "the url is moved in");
    let sampling = original
        .sampling_params
        .expect("the original's sampling params");
    assert_eq!(sampling.max_tokens, Some(64));
    assert_eq!(sampling.stop, ["end"]);
    assert_eq!(original.kv_transfer_params_json.as_deref(), Some("{}"));
}

fn frame_vllm(resp: &vllm::GenerateResponse) -> bytes::Bytes {
    use prost::Message as _;
    let payload = resp.encode_to_vec();
    let mut framed = Vec::with_capacity(5 + payload.len());
    framed.push(0);
    framed.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    framed.extend_from_slice(&payload);
    bytes::Bytes::from(framed)
}

async fn start_vllm_encoder(
    reply: vllm::GenerateResponse,
) -> (
    String,
    mpsc::UnboundedSender<()>,
    oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
) {
    use smg_grpc_client::h2;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let url = format!("grpc://{}", listener.local_addr().expect("addr"));
    let (drop_tx, mut drop_rx) = mpsc::unbounded_channel::<()>();
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only vllm encoder peer")]
    let task = tokio::spawn(async move {
        let framed = frame_vllm(&reply);
        loop {
            let io = tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => match accepted {
                    Ok((io, _)) => io,
                    Err(_) => break,
                },
            };
            let Ok(mut conn) = h2::server::handshake(io).await else {
                continue;
            };
            loop {
                tokio::select! {
                    _ = &mut stop_rx => return,
                    Some(()) = drop_rx.recv() => break,
                    next = conn.accept() => {
                        let Some(Ok((_req, mut respond))) = next else { break };
                        let head = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("response");
                        let mut send = respond.send_response(head, false).expect("headers");
                        send.send_data(framed.clone(), false).expect("data");
                        let mut trailers = http::HeaderMap::new();
                        trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                        send.send_trailers(trailers).expect("trailers");
                    }
                }
            }
        }
    });
    (url, drop_tx, stop_tx, task)
}

fn complete_reply(
    tokens: Vec<u32>,
    hash: &str,
    offset: u32,
    length: u32,
    port: u16,
) -> vllm::GenerateResponse {
    vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Complete(
            vllm::GenerateComplete {
                finish_reason: "stop".into(),
                media_identity: Some(vllm::MediaIdentity {
                    prompt_token_ids: tokens,
                    mm_inputs: Some(vllm::MultimodalInputs {
                        mm_hashes: vec![hash.into()],
                        mm_placeholders: vec![vllm::PlaceholderRange { offset, length }],
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ec_transfer_params_json: Some(
                    json!({ hash: { "peer_host": "127.0.0.1", "peer_port": port } }).to_string(),
                ),
                ..Default::default()
            },
        )),
    }
}

#[tokio::test]
async fn push_encoder_redial_decoded_completion_clears_transport_failure_including_fanout() {
    use std::time::Duration;

    use smg_grpc_client::common_proto::Modality;
    use smg_worker::{
        health::{
            circuit_breaker::{CircuitBreakerConfig, CircuitState},
            liveness,
        },
        runtime::StallReason,
        worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerType},
    };

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    fn encoder_worker(url: &str) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .label("ec_connector", "ECCPUConnector")
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..Default::default()
                })
                .build(),
        )
    }

    async fn wait_for_pending(rt: &smg_worker::runtime::WorkerRuntime) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while !rt.transport_failure_pending() && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            rt.transport_failure_pending(),
            "disconnect must arm pending failure"
        );
    }

    let (url_a, drop_a, stop_a, peer_a) =
        start_vllm_encoder(complete_reply(vec![1, 100, 101, 2, 3], "ha", 1, 2, 9001)).await;
    let (url_b, drop_b, stop_b, peer_b) =
        start_vllm_encoder(complete_reply(vec![1, 2, 200, 201, 3], "hb", 2, 2, 9002)).await;

    let enc_a = encoder_worker(&url_a);
    let enc_b = encoder_worker(&url_b);
    let rt_a = enc_a.runtime_state().expect("rt_a");
    let rt_b = enc_b.runtime_state().expect("rt_b");

    let single_req = || {
        ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: "enc-single".into(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    input_ids: vec![1, 99, 2, 3],
                    ..Default::default()
                },
            )),
            media_refs: Some(vllm::MediaRefs {
                items: vec![vllm::MediaRef {
                    modality: Modality::Image as i32,
                    ..Default::default()
                }],
            }),
            ..Default::default()
        }))
    };

    let mut req = single_req();
    PushEncodePlan {
        encoder: Arc::clone(&enc_a),
        destination: None,
        fanout: None,
    }
    .encode(&mut req, CountAtSend::default())
    .await
    .expect("initial single encode ok");
    assert!(!rt_a.transport_failure_pending());

    drop_a.send(()).expect("drop enc_a connection");
    wait_for_pending(&rt_a).await;

    let mut req = single_req();
    PushEncodePlan {
        encoder: Arc::clone(&enc_a),
        destination: None,
        fanout: None,
    }
    .encode(&mut req, CountAtSend::default())
    .await
    .expect("redialed single encode ok");
    assert!(
        !rt_a.transport_failure_pending(),
        "successful single push-encoder redial must clear transport_failure_pending"
    );
    assert_eq!(enc_a.stall_reason(), None);

    let mut fanout_req = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
        request_id: "enc-fanout-init".into(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                input_ids: vec![1, 99, 2, 99, 3],
                ..Default::default()
            },
        )),
        media_refs: Some(vllm::MediaRefs {
            items: vec![
                vllm::MediaRef {
                    modality: Modality::Image as i32,
                    ..Default::default()
                },
                vllm::MediaRef {
                    modality: Modality::Image as i32,
                    ..Default::default()
                },
            ],
        }),
        ..Default::default()
    }));
    PushEncodePlan {
        encoder: Arc::clone(&enc_a),
        destination: None,
        fanout: Some(ImageFanout {
            anchor: 99,
            assignments: vec![
                EncodeWorkerAssignment {
                    item_index: 0,
                    worker: Arc::clone(&enc_a),
                },
                EncodeWorkerAssignment {
                    item_index: 1,
                    worker: Arc::clone(&enc_b),
                },
            ],
        }),
    }
    .encode(&mut fanout_req, CountAtSend::default())
    .await
    .expect("initial fanout encode ok");

    drop_a.send(()).expect("drop enc_a");
    drop_b.send(()).expect("drop enc_b");
    wait_for_pending(&rt_a).await;
    wait_for_pending(&rt_b).await;

    let wait =
        (liveness::budgets().stall + Duration::from_millis(50)).saturating_sub(rt_b.contact_age());
    tokio::time::sleep(wait).await;
    liveness::on_contact_failed(&enc_b, "primary transport");
    enc_b.record_circuit_breaker_outcome(false);
    assert_eq!(enc_b.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(enc_b.circuit_breaker_state(), CircuitState::Open);

    let mut fanout_req = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
        request_id: "enc-fanout-redial".into(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                input_ids: vec![1, 99, 2, 99, 3],
                ..Default::default()
            },
        )),
        media_refs: Some(vllm::MediaRefs {
            items: vec![
                vllm::MediaRef {
                    modality: Modality::Image as i32,
                    ..Default::default()
                },
                vllm::MediaRef {
                    modality: Modality::Image as i32,
                    ..Default::default()
                },
            ],
        }),
        ..Default::default()
    }));
    PushEncodePlan {
        encoder: Arc::clone(&enc_a),
        destination: None,
        fanout: Some(ImageFanout {
            anchor: 99,
            assignments: vec![
                EncodeWorkerAssignment {
                    item_index: 0,
                    worker: Arc::clone(&enc_a),
                },
                EncodeWorkerAssignment {
                    item_index: 1,
                    worker: Arc::clone(&enc_b),
                },
            ],
        }),
    }
    .encode(&mut fanout_req, CountAtSend::default())
    .await
    .expect("redialed fanout encode ok");

    assert!(
        !rt_a.transport_failure_pending(),
        "fanout worker A must clear transport_failure_pending on decoded completion"
    );
    assert!(
        !rt_b.transport_failure_pending(),
        "fanout worker B must clear transport_failure_pending on decoded completion"
    );
    assert_eq!(enc_a.stall_reason(), None);
    assert_eq!(enc_b.stall_reason(), None);
    assert_eq!(enc_b.circuit_breaker_state(), CircuitState::Closed);

    let _ = stop_a.send(());
    let _ = stop_b.send(());
    let _ = peer_a.await;
    let _ = peer_b.await;
}

#[tokio::test]
async fn push_encode_counts_single_and_fanout_dispatches_and_skips_unconnected_encoders() {
    use openai_protocol::model_card::ModelCard;
    use smg_grpc_client::common_proto::Modality;
    use smg_worker::worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerType};

    use crate::{
        observability::metrics::test_support::worker_requests_total,
        routers::grpc::backend_client::BasicWorkerBuilder,
    };

    const MODEL: &str = "push-encode-counter-model";
    let push_req = |id: &str, input_ids: Vec<u32>, images: usize| {
        ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: id.into(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    input_ids,
                    ..Default::default()
                },
            )),
            media_refs: (images > 0).then(|| vllm::MediaRefs {
                items: (0..images)
                    .map(|_| vllm::MediaRef {
                        modality: Modality::Image as i32,
                        ..Default::default()
                    })
                    .collect(),
            }),
            ..Default::default()
        }))
    };

    let (url_a, _drop_a, stop_a, peer_a) =
        start_vllm_encoder(complete_reply(vec![1, 100, 101, 2, 3], "ha", 1, 2, 9001)).await;
    let (url_b, _drop_b, stop_b, peer_b) =
        start_vllm_encoder(complete_reply(vec![1, 2, 200, 201, 3], "hb", 2, 2, 9002)).await;
    let (url_err, _drop_err, stop_err, peer_err) = start_vllm_encoder(vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Complete(
            vllm::GenerateComplete {
                finish_reason: "error".into(),
                ..Default::default()
            },
        )),
    })
    .await;

    let make_encoder = |url: &str, mode: ConnectionMode| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Encode)
                .connection_mode(mode)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new(MODEL))
                .label("ec_connector", "ECCPUConnector")
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    };
    let enc_a = make_encoder(&url_a, ConnectionMode::Grpc);
    let enc_b = make_encoder(&url_b, ConnectionMode::Grpc);
    let enc_err = make_encoder(&url_err, ConnectionMode::Grpc);
    let unconnected = make_encoder("http://push-unconnected:30000", ConnectionMode::Http);

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let guard = metrics::set_default_local_recorder(&recorder);

    PushEncodePlan {
        encoder: Arc::clone(&enc_a),
        destination: None,
        fanout: None,
    }
    .encode(
        &mut push_req("push-single", vec![1, 99, 2, 3], 1),
        CountAtSend::default(),
    )
    .await
    .expect("single push encode succeeds");

    PushEncodePlan {
        encoder: Arc::clone(&enc_a),
        destination: None,
        fanout: Some(ImageFanout {
            anchor: 99,
            assignments: vec![
                EncodeWorkerAssignment {
                    item_index: 0,
                    worker: Arc::clone(&enc_a),
                },
                EncodeWorkerAssignment {
                    item_index: 1,
                    worker: Arc::clone(&enc_b),
                },
            ],
        }),
    }
    .encode(
        &mut push_req("push-fanout", vec![1, 99, 2, 99, 3], 2),
        CountAtSend::default(),
    )
    .await
    .expect("fanout push encode succeeds");

    let err_res = PushEncodePlan {
        encoder: Arc::clone(&enc_err),
        destination: None,
        fanout: None,
    }
    .encode(
        &mut push_req("push-error", vec![1, 99, 2], 1),
        CountAtSend::default(),
    )
    .await;
    assert!(err_res.is_err(), "error reply from push encoder must fail");

    let unconn_res = PushEncodePlan {
        encoder: Arc::clone(&unconnected),
        destination: None,
        fanout: None,
    }
    .encode(
        &mut push_req("push-unconn", vec![1, 99, 2], 0),
        CountAtSend::default(),
    )
    .await;
    assert!(unconn_res.is_err(), "unconnected push encoder must fail");

    let rendered = handle.render();
    drop(guard);

    assert_eq!(
        worker_requests_total(&rendered, enc_a.url(), MODEL),
        2,
        "enc_a must count 1 single-E + 1 fanout push:\n{rendered}"
    );
    assert_eq!(
        worker_requests_total(&rendered, enc_b.url(), MODEL),
        1,
        "enc_b must count 1 fanout push:\n{rendered}"
    );
    assert_eq!(
        worker_requests_total(&rendered, enc_err.url(), MODEL),
        1,
        "enc_err must still count a dispatched push RPC that completes with finish_reason=error:\n{rendered}"
    );
    assert_eq!(
        worker_requests_total(&rendered, unconnected.url(), MODEL),
        0,
        "unconnected push encoder must stay zero:\n{rendered}"
    );

    let _ = stop_a.send(());
    let _ = stop_b.send(());
    let _ = stop_err.send(());
    let _ = peer_a.await;
    let _ = peer_b.await;
    let _ = peer_err.await;
}
