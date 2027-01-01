use serde_json::json;

use super::*;

mod load_and_warmup_bounds;

fn test_config() -> EncoderConfig {
    EncoderConfig {
        max_active: 4,
        max_cpu: 2,
        execution_capacity: 1,
        max_images: 4,
        max_control_bytes: 1024,
        max_queued_control_bytes: 0,
        max_cpu_work_bytes: None,
        control_listen: String::new(),
        native_commands: String::new(),
        native_events: String::new(),
        model_path: "model".into(),
        tokenizer_path: "tok".into(),
        served_model_name: "model".into(),
        model_type: "qwen3_vl".into(),
        mm_item_limits: String::new(),
        item_cache_bytes: None,
        max_image_items: None,
        max_image_items_source: None,
        partial_cache_hit: true,
        capabilities: Capabilities {
            role: "encoder".into(),
            model_revision: "rev1".into(),
            processor_contract: "smg-image-grid-v1".into(),
            embedding_dtype: "bfloat16".into(),
            kv_backend: "mooncake".into(),
            embedding_backend: "mooncake".into(),
            topology_contract: "single-host-tp1".into(),
            receive_endpoint: "http://127.0.0.1:9000".into(),
            tp_size: 1,
            ..Default::default()
        },
    }
}

fn encode_request(id: &str) -> EncodeRequest {
    EncodeRequest {
        req_id: id.into(),
        mm_items: vec!["data:image/png;base64,AA==".into()],
        num_parts: 1,
        part_idx: 0,
        prefill_host: "127.0.0.1".into(),
        embedding_port: vec![],
        item_options: vec![],
        modality: String::new(),
    }
}

fn counting_compact_processor(calls: Arc<AtomicUsize>) -> EncoderProcessor {
    Arc::new(move |_modality, items, _| {
        calls.fetch_add(1, Ordering::SeqCst);
        let count = items.len();
        Box::pin(async move {
            let hashes = (0..count).map(|i| format!("{i:064x}")).collect();
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: vec![NativeBatchMeta {
                        pixel_dtype: "bfloat16".into(),
                        pixel_shape: vec![4 * count as u32, 1],
                        pixel_offset: 0,
                        pixel_nbytes: 8 * count,
                        grid_thw: vec![[1, 2, 2]; count],
                        placeholder_lengths: vec![4; count],
                        second_per_grid_ts: None,
                        second_per_grid_shape: Vec::new(),
                        video_timestamps: None,
                        item_hashes: hashes,
                    }],
                    shm_name: None,
                    shm_nbytes: 0,
                    shm_guard: None,
                    inline_pixels: Some(Bytes::from(vec![0u8; 8 * count])),
                },
                embedding_tokens: 4 * count as u64,
            })
        })
    })
}

async fn recv_cmd(pull: &mut PullSocket) -> Value {
    let message = tokio::time::timeout(Duration::from_secs(2), pull.recv())
        .await
        .expect("timed out waiting for encoder IPC command")
        .unwrap();
    serde_json::from_slice(&message.into_vec()[0]).unwrap()
}

struct EncoderHarness {
    _dir: tempfile::TempDir,
    commands_endpoint: String,
    runtime: Arc<EncoderRuntime>,
    pull: Option<PullSocket>,
    push: PushSocket,
}

impl EncoderHarness {
    async fn start_with_config(
        config: EncoderConfig,
        connect_pull: bool,
        cancel_grace: Duration,
        processor: Option<EncoderProcessor>,
    ) -> Self {
        Self::start_with_heartbeat(
            config,
            connect_pull,
            cancel_grace,
            processor,
            DEFAULT_HEARTBEAT,
        )
        .await
    }

    async fn start_with_heartbeat(
        config: EncoderConfig,
        connect_pull: bool,
        cancel_grace: Duration,
        processor: Option<EncoderProcessor>,
        heartbeat: HeartbeatConfig,
    ) -> Self {
        Self::start_with_timeouts(
            config,
            connect_pull,
            cancel_grace,
            SINGLEFLIGHT_WAIT_CAP,
            processor,
            heartbeat,
        )
        .await
    }

    async fn start_with_timeouts(
        config: EncoderConfig,
        connect_pull: bool,
        cancel_grace: Duration,
        singleflight_wait_cap: Duration,
        processor: Option<EncoderProcessor>,
        heartbeat: HeartbeatConfig,
    ) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let commands = format!("ipc://{}/commands.sock", dir.path().display());
        let events = format!("ipc://{}/events.sock", dir.path().display());
        let channel_cap = config.max_active.saturating_mul(16).clamp(64, 65536);
        let link =
            NativeEncoderLink::bind_with_heartbeat(&commands, &events, channel_cap, heartbeat)
                .await
                .unwrap();
        let pull = if connect_pull {
            let mut pull = PullSocket::new();
            pull.connect(&commands).await.unwrap();
            Some(pull)
        } else {
            None
        };
        let mut push = PushSocket::new();
        push.connect(&events).await.unwrap();
        let processor = processor.unwrap_or_else(|| {
            Arc::new(|_, _, _| {
                Box::pin(async { Ok(EncoderArtifact::legacy(Bytes::from_static(b"pixels"), 4)) })
            })
        });
        let runtime = EncoderRuntime::with_timeouts(
            config,
            link,
            processor,
            cancel_grace,
            singleflight_wait_cap,
        )
        .unwrap();
        assert!(!runtime.ready());
        Self {
            _dir: dir,
            commands_endpoint: commands,
            runtime,
            pull,
            push,
        }
    }

    async fn start(
        connect_pull: bool,
        cancel_grace: Duration,
        processor: Option<EncoderProcessor>,
    ) -> Self {
        Self::start_with_config(test_config(), connect_pull, cancel_grace, processor).await
    }

    async fn send_reply(&mut self, value: Value) {
        let bytes = serde_json::to_vec(&value).unwrap();
        self.push
            .send(ZmqMessage::from(Bytes::from(bytes)))
            .await
            .unwrap();
    }

    async fn wait_for(&self, mut pred: impl FnMut() -> bool) {
        for _ in 0..50 {
            if pred() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    async fn mark_ready(&mut self) {
        self.send_reply(json!({"ready": true})).await;
        self.wait_for(|| self.runtime.ready()).await;
        assert!(self.runtime.ready());
    }

    async fn start_ready(config: EncoderConfig, processor: EncoderProcessor) -> Self {
        let mut h =
            Self::start_with_config(config, true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
        h.mark_ready().await;
        h
    }

    async fn recv(&mut self) -> Value {
        recv_cmd(self.pull.as_mut().unwrap()).await
    }

    async fn reply_released(&mut self, cmd: &Value, resident: Option<Value>) {
        let mut result = json!({"released": true});
        if let Some(keys) = resident {
            result["cache_resident"] = keys;
        }
        self.send_reply(json!({"sequence": cmd["sequence"], "result": result}))
            .await;
    }

    fn spawn_items(&self, id: &str, items: &[&str]) -> tokio::task::JoinHandle<Result<(), Status>> {
        let mut req = encode_request(id);
        if !items.is_empty() {
            req.mm_items = items.iter().map(|&url| url.to_owned()).collect();
        }
        let rt = self.runtime.clone();
        tokio::spawn(async move { rt.encode(req, Duration::from_secs(5)).await })
    }

    fn spawn_video(
        &self,
        id: &str,
        items: &[&str],
        details: &[&str],
    ) -> tokio::task::JoinHandle<Result<(), Status>> {
        let req = video_request(id, items, details);
        let rt = self.runtime.clone();
        tokio::spawn(async move { rt.encode(req, Duration::from_secs(5)).await })
    }

    fn inflight_len(&self) -> usize {
        self.runtime.pre_decode_cache.lock().unwrap().inflight.len()
    }
}

#[tokio::test]
async fn cancel_releases_queued_immediately_and_inflight_only_after_receipt() {
    let mut h = EncoderHarness::start(true, CANCEL_RECEIPT_GRACE, None).await;
    let early = h
        .runtime
        .encode(encode_request("early-req"), Duration::from_secs(5))
        .await
        .unwrap_err();
    assert_eq!(early.code(), tonic::Code::Unavailable);
    assert!(h.runtime.fatal_error().is_none());
    h.mark_ready().await;

    let h1 = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("req-1"), Duration::from_secs(5))
                .await
        }
    });
    let exec1 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(exec1["operation"], "execute");

    let h2 = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            let mut req = encode_request("req-2");
            req.mm_items = vec!["data:image/png;base64,req-2".into()];
            rt.encode(req, Duration::from_secs(5)).await
        }
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(h.runtime.loads(), (1, 1));
    h2.abort();
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(h.runtime.loads(), (1, 0));
    let forget2 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(forget2["operation"], "forget");
    assert_eq!(forget2["rid"], "req-2");

    // Cancelling in-flight req-1 sends cancel wakeup but retains slot until released=true.
    h1.abort();
    let cancel1 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(cancel1["operation"], "cancel");
    assert_eq!(cancel1["rid"], "req-1");
    assert_eq!(h.runtime.loads().0, 1);

    // Unconfirmed release drains runtime and retains the owner.
    h.send_reply(json!({"sequence": exec1["sequence"], "result": {"released": false}}))
        .await;
    h.wait_for(|| h.runtime.fatal_error().is_some()).await;
    assert!(!h.runtime.ready());
    assert!(h.runtime.fatal_error().is_some());
    assert_eq!(h.runtime.loads().0, 1);
}

#[tokio::test]
async fn cpu_memory_is_shared_and_returns_on_native_release() {
    let config = EncoderConfig {
        max_cpu_work_bytes: Some(100),
        ..test_config()
    };
    let processor: EncoderProcessor = Arc::new(|_, _, memory| {
        Box::pin(async move {
            memory.reserve(60)?;
            Ok(EncoderArtifact::legacy(Bytes::from_static(b"pixels"), 4))
        })
    });
    let mut h =
        EncoderHarness::start_with_config(config, true, CANCEL_RECEIPT_GRACE, Some(processor))
            .await;
    h.mark_ready().await;
    let task = tokio::spawn({
        let runtime = h.runtime.clone();
        async move {
            runtime
                .encode(encode_request("cpu"), Duration::from_secs(5))
                .await
        }
    });
    let execute = recv_cmd(h.pull.as_mut().unwrap()).await;
    task.abort();
    let cancel = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(cancel["operation"], "cancel");

    let other = h.runtime.cpu_memory();
    assert_eq!(
        other.reserve(41).unwrap_err().code(),
        tonic::Code::ResourceExhausted
    );
    other.reserve(40).unwrap();
    other.reserve_handoff(10).unwrap();
    assert_eq!(
        other.reserve_handoff(41).unwrap_err().code(),
        tonic::Code::ResourceExhausted
    );
    other.reserve_handoff(40).unwrap();
    other.reserve_handoff(10).unwrap();
    let concurrent = h.runtime.cpu_memory();
    concurrent.reserve(30).unwrap();
    drop(concurrent);
    drop(other);
    h.send_reply(json!({"sequence": execute["sequence"], "result": {"released": true}}))
        .await;
    h.wait_for(|| h.runtime.loads() == (0, 0)).await;
    h.runtime.cpu_memory().reserve(100).unwrap();
}

#[tokio::test]
async fn unsent_command_releases_slot_without_quarantine() {
    let mut h = EncoderHarness::start(false, CANCEL_RECEIPT_GRACE, None).await;
    h.mark_ready().await;

    let err = h
        .runtime
        .encode(encode_request("unsent-req"), Duration::from_secs(5))
        .await
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::Unavailable);
    assert!(
        h.runtime.ready(),
        "unsent command must not quarantine encoder"
    );
    assert!(h.runtime.fatal_error().is_none());
    assert_eq!(h.runtime.loads(), (0, 0));
}

#[tokio::test]
async fn cancel_receipt_timeout_quarantines_and_recovers_on_late_release() {
    let mut h = EncoderHarness::start(true, Duration::from_millis(80), None).await;
    h.mark_ready().await;

    let handle = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("stuck-req"), Duration::from_secs(5))
                .await
        }
    });
    let exec = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(exec["operation"], "execute");

    handle.abort();
    let cancel = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(cancel["operation"], "cancel");

    h.wait_for(|| !h.runtime.ready()).await;
    assert!(!h.runtime.ready());
    assert!(h.runtime.fatal_error().is_none());
    assert_eq!(h.runtime.loads().0, 1);

    let rejected = h
        .runtime
        .encode(encode_request("while-quarantined"), Duration::from_secs(5))
        .await
        .unwrap_err();
    assert_eq!(rejected.code(), tonic::Code::Unavailable);

    h.send_reply(
        json!({"sequence": exec["sequence"], "result": {"released": true, "error": "cancelled"}}),
    )
    .await;
    h.wait_for(|| h.runtime.ready() && h.runtime.loads().0 == 0)
        .await;
    assert!(h.runtime.ready());
    assert!(h.runtime.fatal_error().is_none());
    assert_eq!(h.runtime.loads(), (0, 0));
}

#[tokio::test]
async fn unconfirmed_release_receipt_marks_fatal_and_retains_slot() {
    let config = EncoderConfig {
        max_cpu_work_bytes: Some(100),
        ..test_config()
    };
    let processor: EncoderProcessor = Arc::new(|_, _, memory| {
        Box::pin(async move {
            memory.reserve(60)?;
            Ok(EncoderArtifact::legacy(Bytes::from_static(b"pixels"), 4))
        })
    });
    let mut h =
        EncoderHarness::start_with_config(config, true, Duration::from_millis(80), Some(processor))
            .await;
    h.mark_ready().await;

    let handle = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("unconfirmed-req"), Duration::from_secs(5))
                .await
        }
    });
    let exec = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(exec["operation"], "execute");

    handle.abort();
    let cancel = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(cancel["operation"], "cancel");

    h.wait_for(|| !h.runtime.ready()).await;
    assert!(!h.runtime.ready());
    assert!(h.runtime.fatal_error().is_none());

    h.send_reply(
        json!({"sequence": exec["sequence"], "result": {"released": false, "error": "busy"}}),
    )
    .await;
    h.wait_for(|| h.runtime.fatal_error().is_some()).await;
    assert!(!h.runtime.ready());
    assert!(h.runtime.fatal_error().is_some());
    assert_eq!(h.runtime.loads().0, 1);
    let remaining = h.runtime.cpu_memory();
    assert_eq!(
        remaining.reserve(41).unwrap_err().code(),
        tonic::Code::ResourceExhausted
    );
    remaining.reserve(40).unwrap();
}

#[tokio::test]
async fn forget_unowned_protects_live_owner_and_notifies_while_draining() {
    let mut h = EncoderHarness::start(true, CANCEL_RECEIPT_GRACE, None).await;
    h.mark_ready().await;

    let _live = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("req-live"), Duration::from_secs(5))
                .await
        }
    });
    let pull = h.pull.as_mut().unwrap();
    let exec = recv_cmd(pull).await;
    assert_eq!(exec["operation"], "execute");
    assert_eq!(exec["rid"], "req-live");

    let mut malformed = encode_request("req-live");
    malformed.mm_items.clear();
    let err = h
        .runtime
        .encode(malformed, Duration::from_secs(5))
        .await
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::InvalidArgument);
    assert!(
        tokio::time::timeout(Duration::from_millis(80), pull.recv())
            .await
            .is_err(),
        "malformed duplicate rid must not emit forget while owner is live"
    );

    h.runtime.drain();
    let err = h
        .runtime
        .encode(encode_request("req-draining"), Duration::from_secs(5))
        .await
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::Unavailable);
    let mut saw_forget = false;
    for _ in 0..2 {
        let cmd = recv_cmd(pull).await;
        if cmd["operation"] == "forget" && cmd["rid"] == "req-draining" {
            saw_forget = true;
            break;
        }
    }
    assert!(saw_forget, "expected forget notification while draining");
}

#[tokio::test]
async fn item_options_forward_to_processor_and_reject_mismatches() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_proc = seen.clone();
    let processor: EncoderProcessor = Arc::new(move |modality, items, _| {
        seen_proc.lock().unwrap().push((modality, items));
        Box::pin(async { Ok(EncoderArtifact::legacy(Bytes::from_static(b"pixels"), 4)) })
    });
    let mut h = EncoderHarness::start(true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
    h.mark_ready().await;

    for (rid, mutate) in [
        (
            "bad-len",
            Box::new(|r: &mut EncodeRequest| {
                r.item_options = vec![ep::ImageOption::default(); 2];
            }) as Box<dyn FnOnce(&mut EncodeRequest)>,
        ),
        (
            "bad-detail",
            Box::new(|r: &mut EncodeRequest| {
                r.item_options.push(ep::ImageOption {
                    detail: "bogus".into(),
                });
            }),
        ),
        (
            "bad-modality",
            Box::new(|r: &mut EncodeRequest| r.modality = "audio".into()),
        ),
        (
            "video-bad-detail",
            Box::new(|r: &mut EncodeRequest| {
                r.modality = "video".into();
                r.item_options.push(ep::ImageOption {
                    detail: "bogus".into(),
                });
            }),
        ),
    ] {
        let mut req = encode_request(rid);
        mutate(&mut req);
        assert_eq!(
            h.runtime
                .encode(req, Duration::from_secs(5))
                .await
                .unwrap_err()
                .code(),
            tonic::Code::InvalidArgument,
            "{rid}"
        );
        let forget = recv_cmd(h.pull.as_mut().unwrap()).await;
        assert_eq!(forget["operation"], "forget");
        assert_eq!(forget["rid"], rid);
    }
    assert!(seen.lock().unwrap().is_empty());

    let req = EncodeRequest {
        req_id: "opts-ok".into(),
        mm_items: vec![
            "https://example.test/a.png".into(),
            "https://example.test/b.png".into(),
        ],
        num_parts: 2,
        part_idx: 0,
        prefill_host: "127.0.0.1".into(),
        embedding_port: vec![],
        item_options: vec![
            ep::ImageOption {
                detail: "high".into(),
            },
            ep::ImageOption {
                detail: "default".into(),
            },
        ],
        modality: "image".into(),
    };
    let task = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(req, Duration::from_secs(5)).await }
    });
    let exec = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(
        (
            &exec["operation"],
            &exec["modality"],
            &exec["num_parts"],
            &exec["part_idx"]
        ),
        (&json!("execute"), &json!("image"), &json!(2), &json!(0))
    );
    h.send_reply(json!({"sequence": exec["sequence"], "result": {"released": true}}))
        .await;
    task.await.unwrap().unwrap();

    let video_req = EncodeRequest {
        req_id: "video-ok".into(),
        mm_items: vec!["https://example.test/clip.mp4".into()],
        num_parts: 2,
        part_idx: 1,
        prefill_host: "127.0.0.1".into(),
        embedding_port: vec![],
        item_options: vec![ep::ImageOption {
            detail: "low".into(),
        }],
        modality: "video".into(),
    };
    let video_task = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(video_req, Duration::from_secs(5)).await }
    });
    let video_exec = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(
        (
            &video_exec["operation"],
            &video_exec["modality"],
            &video_exec["num_parts"],
            &video_exec["part_idx"],
            &video_exec["item_count"]
        ),
        (
            &json!("execute"),
            &json!("video"),
            &json!(2),
            &json!(1),
            &json!(1)
        )
    );
    h.send_reply(json!({"sequence": video_exec["sequence"], "result": {"released": true}}))
        .await;
    video_task.await.unwrap().unwrap();

    assert_eq!(
        seen.lock().unwrap().as_slice(),
        &[
            (
                EncoderModality::Image,
                vec![
                    EncoderMediaItem {
                        url: "https://example.test/a.png".into(),
                        detail: Some("high".into()),
                    },
                    EncoderMediaItem {
                        url: "https://example.test/b.png".into(),
                        detail: Some("default".into()),
                    },
                ],
            ),
            (
                EncoderModality::Video,
                vec![EncoderMediaItem {
                    url: "https://example.test/clip.mp4".into(),
                    detail: Some("low".into()),
                }],
            ),
        ]
    );
}

#[tokio::test]
async fn compact_artifact_and_pre_decode_cache_hit_skips_processor() {
    let calls = Arc::new(AtomicUsize::new(0));
    let processor = counting_compact_processor(calls.clone());
    let mut h = EncoderHarness::start(true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
    h.mark_ready().await;

    let t1 = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("cold-1"), Duration::from_secs(5))
                .await
        }
    });
    let cmd1 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(cmd1["artifact_v2"]["kind"], "compact");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let resident_key = "11".repeat(32);
    h.send_reply(json!({
        "sequence": cmd1["sequence"],
        "result": {"released": true, "cache_resident": [resident_key]}
    }))
    .await;
    t1.await.unwrap().unwrap();

    let t2 = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("warm-2"), Duration::from_secs(5))
                .await
        }
    });
    let cmd2 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(cmd2["artifact_v2"]["kind"], "cache_hit");
    assert_eq!(cmd2["artifact_v2"]["item_keys"], json!([resident_key]));
    assert_eq!(cmd2["artifact_v2"]["grid_thw"], json!([[1, 2, 2]]));
    assert_eq!(cmd2["artifact_v2"]["token_counts"], json!([4]));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    h.send_reply(json!({"sequence": cmd2["sequence"], "result": {"released": true}}))
        .await;
    t2.await.unwrap().unwrap();

    let mut diff_opt = encode_request("diff-opt-3");
    diff_opt.item_options.push(ep::ImageOption {
        detail: "high".into(),
    });
    let t3 = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(diff_opt, Duration::from_secs(5)).await }
    });
    let cmd3 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(cmd3["artifact_v2"]["kind"], "compact");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    h.send_reply(json!({"sequence": cmd3["sequence"], "result": {"released": true}}))
        .await;
    t3.await.unwrap().unwrap();

    let mut http_req = encode_request("http-4");
    http_req.mm_items = vec!["https://example.test/img.png".into()];
    let http_req4 = http_req.clone();
    let t4 = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(http_req4, Duration::from_secs(5)).await }
    });
    let cmd4 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(cmd4["artifact_v2"]["kind"], "compact");
    h.send_reply(json!({
        "sequence": cmd4["sequence"],
        "result": {"released": true, "cache_resident": ["22".repeat(32)]}
    }))
    .await;
    t4.await.unwrap().unwrap();

    http_req.req_id = "http-5".into();
    let t5 = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(http_req, Duration::from_secs(5)).await }
    });
    let cmd5 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(cmd5["artifact_v2"]["kind"], "compact");
    assert_eq!(calls.load(Ordering::SeqCst), 4);
    h.send_reply(json!({"sequence": cmd5["sequence"], "result": {"released": true}}))
        .await;
    t5.await.unwrap().unwrap();
}

#[tokio::test]
async fn a_host_whose_item_cache_is_off_keeps_no_pre_decode_entry() {
    let calls = Arc::new(AtomicUsize::new(0));
    let processor = counting_compact_processor(calls.clone());
    let mut config = test_config();
    config.item_cache_bytes = Some(0);
    let mut h =
        EncoderHarness::start_with_config(config, true, CANCEL_RECEIPT_GRACE, Some(processor))
            .await;
    h.mark_ready().await;

    // Both requests carry the same inline image and each receipt names a resident key. A host
    // that reports no item cache keeps no entry for it, so the second request is decoded again.
    for (rid, decodes) in [("off-1", 1), ("off-2", 2)] {
        let task = tokio::spawn({
            let rt = h.runtime.clone();
            async move { rt.encode(encode_request(rid), Duration::from_secs(5)).await }
        });
        let cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
        assert_eq!(cmd["artifact_v2"]["kind"], "compact");
        assert_eq!(calls.load(Ordering::SeqCst), decodes);
        h.send_reply(json!({
            "sequence": cmd["sequence"],
            "result": {"released": true, "cache_resident": ["11".repeat(32)]}
        }))
        .await;
        task.await.unwrap().unwrap();
    }
}

#[test]
fn item_cache_bytes_reads_a_whole_number_or_null_and_refuses_the_rest() {
    let read = |key: Option<Value>| {
        let mut text = json!({
            "max_active": 4, "max_cpu": 2, "execution_capacity": 1, "max_images": 4,
            "max_control_bytes": 1024,
        });
        if let Some(value) = key {
            text["item_cache_bytes"] = value;
        }
        serde_json::from_str::<EncoderConfig>(&text.to_string())
            .map(|config| config.item_cache_bytes)
    };
    assert_eq!(read(None).unwrap(), None);
    assert_eq!(read(Some(Value::Null)).unwrap(), None);
    assert_eq!(read(Some(json!(0))).unwrap(), Some(0));
    assert_eq!(read(Some(json!(16_777_216))).unwrap(), Some(16_777_216));
    for refused in [json!(-1), json!(1.5), json!("x"), json!(true)] {
        let shown = refused.to_string();
        assert!(
            read(Some(refused)).is_err(),
            "{shown} is refused at the parse"
        );
    }
}

#[tokio::test]
async fn pre_decode_cache_eviction_and_race_miss_fallback_to_full_decode() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_proc = calls.clone();
    let processor: EncoderProcessor = Arc::new(move |_, _, _| {
        calls_proc.fetch_add(1, Ordering::SeqCst);
        Box::pin(async {
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: vec![NativeBatchMeta {
                        pixel_dtype: "bfloat16".into(),
                        pixel_shape: vec![4, 1],
                        pixel_offset: 0,
                        pixel_nbytes: 8,
                        grid_thw: vec![[1, 2, 2]],
                        placeholder_lengths: vec![4],
                        second_per_grid_ts: None,
                        second_per_grid_shape: Vec::new(),
                        video_timestamps: None,
                        item_hashes: vec!["aa".repeat(32)],
                    }],
                    shm_name: None,
                    shm_nbytes: 0,
                    shm_guard: None,
                    inline_pixels: Some(Bytes::from_static(&[0u8; 8])),
                },
                embedding_tokens: 4,
            })
        })
    });
    let mut h = EncoderHarness::start(true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
    h.mark_ready().await;

    let resident_key = "ab".repeat(32);
    let t1 = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("seed"), Duration::from_secs(5))
                .await
        }
    });
    let cmd1 = recv_cmd(h.pull.as_mut().unwrap()).await;
    h.send_reply(json!({
        "sequence": cmd1["sequence"],
        "result": {"released": true, "cache_resident": [resident_key]}
    }))
    .await;
    t1.await.unwrap().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let t2 = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("race-req"), Duration::from_secs(5))
                .await
        }
    });
    let probe = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(probe["artifact_v2"]["kind"], "cache_hit");
    assert_eq!(probe["rid"], "race-req");
    h.send_reply(json!({
        "sequence": probe["sequence"],
        "result": {"released": true, "cache_miss": true, "cache_evicted": [resident_key]}
    }))
    .await;

    let fallback = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(fallback["artifact_v2"]["kind"], "compact");
    assert_eq!(fallback["rid"], "race-req");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    h.send_reply(json!({
        "sequence": fallback["sequence"],
        "result": {"released": true, "cache_resident": [resident_key]}
    }))
    .await;
    t2.await.unwrap().unwrap();

    let t3 = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("evict-trig"), Duration::from_secs(5))
                .await
        }
    });
    let hit3 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(hit3["artifact_v2"]["kind"], "cache_hit");
    h.send_reply(json!({
        "sequence": hit3["sequence"],
        "result": {"released": true, "cache_evicted": [resident_key]}
    }))
    .await;
    t3.await.unwrap().unwrap();

    let t4 = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("post-evict"), Duration::from_secs(5))
                .await
        }
    });
    let miss4 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(miss4["artifact_v2"]["kind"], "compact");
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    h.send_reply(json!({"sequence": miss4["sequence"], "result": {"released": true}}))
        .await;
    t4.await.unwrap().unwrap();
}

#[tokio::test]
async fn shm_guard_unlinks_after_release_and_on_unsent_error() {
    let dir = tempfile::tempdir().unwrap();
    let path1 = dir.path().join("smg-epd-test-1");
    std::fs::write(&path1, b"pixel-bytes").unwrap();
    let path1_proc = path1.clone();
    let processor: EncoderProcessor = Arc::new(move |_, _, _| {
        let p = path1_proc.clone();
        Box::pin(async move {
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: vec![NativeBatchMeta {
                        pixel_dtype: "bfloat16".into(),
                        pixel_shape: vec![4, 1],
                        pixel_offset: 0,
                        pixel_nbytes: 8,
                        grid_thw: vec![[1, 2, 2]],
                        placeholder_lengths: vec![4],
                        second_per_grid_ts: None,
                        second_per_grid_shape: Vec::new(),
                        video_timestamps: None,
                        item_hashes: vec!["cc".repeat(32)],
                    }],
                    shm_name: Some("smg-epd-test-1".into()),
                    shm_nbytes: 8,
                    shm_guard: Some(ShmGuard::new(p)),
                    inline_pixels: None,
                },
                embedding_tokens: 4,
            })
        })
    });
    let mut h = EncoderHarness::start(true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
    h.mark_ready().await;

    let task = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("shm-ok"), Duration::from_secs(5))
                .await
        }
    });
    let cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(cmd["artifact_v2"]["shm_name"], "smg-epd-test-1");
    assert!(path1.exists(), "SHM file must stay alive while in-flight");
    h.send_reply(json!({"sequence": cmd["sequence"], "result": {"released": true}}))
        .await;
    task.await.unwrap().unwrap();
    assert!(
        !path1.exists(),
        "ShmGuard must unlink SHM file after release"
    );
}

#[test]
fn pre_decode_cache_compacts_evicted_order_entries_under_churn() {
    let mut cache = PreDecodeCache::new(4);
    for i in 0u32..50 {
        let mut src = [0u8; 32];
        src[..4].copy_from_slice(&i.to_le_bytes());
        let key = format!("{i:064x}");
        cache.insert(
            src,
            CachedSourceMeta {
                item_key_hex: key.clone(),
                grid_thw: [1, 2, 2],
                token_count: 4,
            },
        );
        cache.evict_item_keys([key.as_str()]);
    }
    assert!(cache.by_source.is_empty());
    assert!(
        cache.order.len() <= cache.max_entries * 2,
        "order queue must stay bounded under LRU churn (len={})",
        cache.order.len()
    );
}

#[tokio::test]
async fn burst_128_queues_behind_execution_capacity_without_resource_exhausted() {
    let mut cfg = test_config();
    cfg.max_active = 256;
    cfg.execution_capacity = 8;
    cfg.max_cpu = 8;
    let mut h = EncoderHarness::start_with_config(cfg, true, CANCEL_RECEIPT_GRACE, None).await;
    h.mark_ready().await;

    let mut tasks = Vec::with_capacity(128);
    for idx in 0..128 {
        let rt = h.runtime.clone();
        tasks.push(tokio::spawn(async move {
            let mut req = encode_request(&format!("burst-{idx}"));
            req.mm_items = vec![format!("data:image/png;base64,burst-{idx:04x}")];
            rt.encode(req, Duration::from_secs(10)).await
        }));
    }

    h.wait_for(|| {
        let (running, waiting) = h.runtime.loads();
        running + waiting == 128
    })
    .await;
    let (running, waiting) = h.runtime.loads();
    assert_eq!(running + waiting, 128);
    assert!(
        running <= 8,
        "running {running} exceeded execution_capacity=8"
    );
    assert!(
        waiting >= 120,
        "expected queued waiters, got waiting={waiting}"
    );

    let mut completed = 0usize;
    let mut in_flight: Vec<u64> = Vec::new();
    let mut peak_inflight = 0usize;
    while completed < 128 {
        while in_flight.len() < 8 && completed + in_flight.len() < 128 {
            let cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
            assert_eq!(cmd["operation"], "execute");
            in_flight.push(cmd["sequence"].as_u64().unwrap());
            peak_inflight = peak_inflight.max(in_flight.len());
        }
        let (r, _) = h.runtime.loads();
        assert!(r <= 8, "running {r} exceeded execution_capacity=8");
        for seq in in_flight.drain(..) {
            h.send_reply(json!({"sequence": seq, "result": {"released": true}}))
                .await;
            completed += 1;
        }
    }
    assert_eq!(peak_inflight, 8);

    for task in tasks {
        task.await.unwrap().expect("burst request must succeed");
    }
    assert_eq!(h.runtime.loads(), (0, 0));
}

#[tokio::test]
async fn queue_enforces_hard_bound_and_releases_on_cancel_or_deadline() {
    let mut h = EncoderHarness::start(true, CANCEL_RECEIPT_GRACE, None).await;
    h.mark_ready().await;

    let h1 = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("q-1"), Duration::from_secs(5))
                .await
        }
    });
    let exec1 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(exec1["operation"], "execute");

    let h2 = h.spawn_items("q-2", &["data:image/png;base64,q-2"]);
    let h3 = h.spawn_items("q-3", &["data:image/png;base64,q-3"]);
    let h4 = h.spawn_items("q-4", &["data:image/png;base64,q-4"]);
    h.wait_for(|| h.runtime.loads() == (1, 3)).await;
    assert_eq!(h.runtime.loads(), (1, 3));

    let overflow = h
        .runtime
        .encode(encode_request("q-5-full"), Duration::from_secs(5))
        .await
        .unwrap_err();
    assert_eq!(overflow.code(), tonic::Code::ResourceExhausted);
    let forget_full = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(forget_full["operation"], "forget");
    assert_eq!(forget_full["rid"], "q-5-full");

    h2.abort();
    h3.abort();
    h.wait_for(|| h.runtime.loads() == (1, 1)).await;
    assert_eq!(h.runtime.loads(), (1, 1));
    let mut cancel_forgets = Vec::new();
    for _ in 0..2 {
        let cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
        assert_eq!(cmd["operation"], "forget");
        cancel_forgets.push(cmd["rid"].as_str().unwrap().to_owned());
    }
    cancel_forgets.sort();
    assert_eq!(cancel_forgets, vec!["q-2", "q-3"]);

    let h_short = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            let mut req = encode_request("q-3-short");
            req.mm_items = vec!["data:image/png;base64,q-3-short".into()];
            rt.encode(req, Duration::from_millis(60)).await
        }
    });
    let err_short = h_short.await.unwrap().unwrap_err();
    assert_eq!(err_short.code(), tonic::Code::DeadlineExceeded);
    h.wait_for(|| h.runtime.loads() == (1, 1)).await;
    assert_eq!(h.runtime.loads(), (1, 1));
    let forget_short = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(forget_short["operation"], "forget");
    assert_eq!(forget_short["rid"], "q-3-short");

    h.send_reply(json!({"sequence": exec1["sequence"], "result": {"released": true}}))
        .await;
    h1.await.unwrap().unwrap();
    let exec4 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(exec4["operation"], "execute");
    assert_eq!(exec4["rid"], "q-4");
    h.send_reply(json!({"sequence": exec4["sequence"], "result": {"released": true}}))
        .await;
    h4.await.unwrap().unwrap();
    assert_eq!(h.runtime.loads(), (0, 0));
}

#[tokio::test]
async fn admit_accepts_multi_encoder_part_counts_up_to_max_images() {
    let mut h = EncoderHarness::start(true, CANCEL_RECEIPT_GRACE, None).await;
    h.mark_ready().await;

    let mut req = encode_request("part-3-of-4");
    req.num_parts = 4;
    req.part_idx = 3;
    let task = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(req, Duration::from_secs(5)).await }
    });
    let exec = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(
        (&exec["num_parts"], &exec["part_idx"]),
        (&json!(4), &json!(3))
    );
    h.send_reply(json!({"sequence": exec["sequence"], "result": {"released": true}}))
        .await;
    task.await.unwrap().unwrap();

    for (rid, num_parts, part_idx) in [("zero", 0, 0), ("oob-idx", 4, 4), ("too-many", 5, 0)] {
        let mut bad = encode_request(rid);
        bad.num_parts = num_parts;
        bad.part_idx = part_idx;
        assert_eq!(
            h.runtime
                .encode(bad, Duration::from_secs(5))
                .await
                .unwrap_err()
                .code(),
            tonic::Code::InvalidArgument,
            "{rid}"
        );
    }
}

#[tokio::test]
async fn encoder_enforces_shared_queued_control_byte_budget() {
    let mut config = test_config();
    config.max_active = 8;
    config.execution_capacity = 1;
    config.max_control_bytes = 2048;
    let large_req = |id: &str| EncodeRequest {
        req_id: id.into(),
        mm_items: vec![format!("data:image/png;base64,{}", "A".repeat(400))],
        num_parts: 1,
        part_idx: 0,
        prefill_host: "127.0.0.1".into(),
        embedding_port: vec![],
        item_options: vec![],
        modality: "image".into(),
    };
    let req_len = large_req("r1").encoded_len();
    config.max_queued_control_bytes = req_len + 16;

    let mut h = EncoderHarness::start_with_config(config, true, Duration::from_secs(1), None).await;
    h.mark_ready().await;
    let r1 = {
        let rt = h.runtime.clone();
        tokio::spawn(async move { rt.encode(large_req("r1"), Duration::from_secs(5)).await })
    };
    let r1_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;

    // r2 queues behind r1, consuming almost all of max_queued_control_bytes.
    let r2 = {
        let rt = h.runtime.clone();
        tokio::spawn(async move { rt.encode(large_req("r2"), Duration::from_secs(5)).await })
    };
    tokio::time::sleep(Duration::from_millis(30)).await;

    let err = h
        .runtime
        .encode(large_req("r3"), Duration::from_secs(5))
        .await
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::ResourceExhausted);
    assert!(err.message().contains("queued control"));

    h.send_reply(json!({"sequence": r1_cmd["sequence"], "result": {"released": true}}))
        .await;
    r1.await.unwrap().unwrap();
    let mut r2_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    while r2_cmd["operation"] == "forget" {
        r2_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    }
    assert_eq!(r2_cmd["rid"], "r2");

    let r3 = {
        let rt = h.runtime.clone();
        tokio::spawn(async move { rt.encode(large_req("r3"), Duration::from_secs(5)).await })
    };
    h.send_reply(json!({"sequence": r2_cmd["sequence"], "result": {"released": true}}))
        .await;
    r2.await.unwrap().unwrap();
    let r3_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    h.send_reply(json!({"sequence": r3_cmd["sequence"], "result": {"released": true}}))
        .await;
    r3.await.unwrap().unwrap();
}

#[tokio::test]
async fn utf8_multibyte_url_does_not_panic_or_leak_admission_slot() {
    let item = EncoderMediaItem {
        url: "ééé".into(),
        detail: None,
    };
    assert_eq!(compute_source_key(EncoderModality::Image, &item), None);

    let processor: EncoderProcessor = Arc::new(|_, _, _| {
        Box::pin(async { Err(Status::invalid_argument("malformed media url")) })
    });
    let mut h = EncoderHarness::start(true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
    h.mark_ready().await;

    let mut req = encode_request("utf8-bad");
    req.mm_items = vec!["ééé".into()];
    let err = h
        .runtime
        .encode(req, Duration::from_secs(5))
        .await
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::InvalidArgument);
    assert_eq!(h.runtime.loads(), (0, 0));
}

#[tokio::test]
async fn late_not_sent_after_cancel_timeout_clears_quarantine_without_draining() {
    // Without a connected pull socket, commands.send retries ReturnToSender for ~95ms
    // before emitting NativeCallError::NotSent. Using a shorter cancel_grace forces
    // the quarantine path first, then resolves late with NotSent.
    let mut h = EncoderHarness::start(false, Duration::from_millis(20), None).await;
    h.mark_ready().await;

    let handle = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("late-not-sent"), Duration::from_secs(5))
                .await
        }
    });
    h.wait_for(|| h.runtime.loads().0 == 1).await;
    tokio::time::sleep(Duration::from_millis(15)).await;
    handle.abort();

    h.wait_for(|| !h.runtime.ready()).await;
    assert!(h.runtime.fatal_error().is_none());

    h.wait_for(|| h.runtime.ready() && h.runtime.loads() == (0, 0))
        .await;
    assert!(h.runtime.ready());
    assert!(h.runtime.fatal_error().is_none());
    assert_eq!(h.runtime.loads(), (0, 0));
}

#[test]
fn pre_decode_cache_generation_prevents_stale_eviction_after_reinsert() {
    let mut cache = PreDecodeCache::new(2);
    let k_a = [1u8; 32];
    let k_b = [2u8; 32];
    let k_c = [3u8; 32];
    let meta = |hex: &str| CachedSourceMeta {
        item_key_hex: hex.into(),
        grid_thw: [1, 2, 2],
        token_count: 1,
    };
    cache.insert(k_a, meta("aa"));
    cache.evict_item_keys(["aa"]);
    cache.insert(k_b, meta("bb"));
    cache.insert(k_a, meta("aa"));
    // At capacity 2 with order [(a,0-stale), (b,1), (a,2)], inserting c must skip
    // the stale (a,0) entry, evict b, and keep the freshly re-inserted a.
    cache.insert(k_c, meta("cc"));
    assert_eq!(cache.lookup_partial(&[Some(k_a)]).0.len(), 1);
    assert!(cache.lookup_partial(&[Some(k_b)]).0.is_empty());
    assert_eq!(cache.lookup_partial(&[Some(k_c)]).0.len(), 1);
}

#[tokio::test]
async fn admit_takes_a_part_of_two_under_an_image_bound_of_one() {
    let config = EncoderConfig {
        max_images: 1,
        ..test_config()
    };
    let mut h = EncoderHarness::start_with_config(config, true, CANCEL_RECEIPT_GRACE, None).await;
    h.mark_ready().await;

    let mut req = encode_request("part-1-of-2");
    req.num_parts = 2;
    req.part_idx = 1;
    let task = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(req, Duration::from_secs(5)).await }
    });
    let exec = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(
        (&exec["num_parts"], &exec["part_idx"]),
        (&json!(2), &json!(1))
    );
    h.send_reply(json!({"sequence": exec["sequence"], "result": {"released": true}}))
        .await;
    task.await.unwrap().unwrap();

    let mut third = encode_request("part-0-of-3");
    third.num_parts = 3;
    assert_eq!(
        h.runtime
            .encode(third, Duration::from_secs(5))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::InvalidArgument
    );
}

#[tokio::test]
async fn preprocessing_media_fault_preserves_trailers_and_notifies_forget() {
    let processor: EncoderProcessor = Arc::new(|_, _, _| {
        Box::pin(async {
            let status = smg_grpc_client::stamp_media_code(
                smg_grpc_client::WorkerMediaFault::Client.stamp(Status::invalid_argument(
                    "Video preprocessing failed: expected aspect ratio < 200:1",
                )),
                "invalid_multimodal_request",
            );
            Err(status)
        })
    });
    let mut h = EncoderHarness::start(true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
    h.mark_ready().await;

    let err = h
        .runtime
        .encode(encode_request("mm-fault-1"), Duration::from_secs(5))
        .await
        .expect_err("preprocessing media fault must fail encode");
    assert_eq!(err.code(), tonic::Code::InvalidArgument);
    assert!(
        err.message().contains("expected aspect ratio < 200:1"),
        "{err:?}"
    );
    assert_eq!(
        smg_grpc_client::WorkerMediaFault::from_status(&err),
        Some(smg_grpc_client::WorkerMediaFault::Client)
    );
    assert_eq!(
        smg_grpc_client::media_code(&err),
        Some("invalid_multimodal_request")
    );

    let cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(cmd["operation"], "forget");
    assert_eq!(cmd["rid"], "mm-fault-1");
    assert_eq!(h.runtime.loads(), (0, 0));
}

#[test]
fn encoder_server_prepare_warmup_image_runs_before_ready_and_releases_budget() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config();
    cfg.control_listen = "127.0.0.1:0".into();
    cfg.native_commands = format!("ipc://{}/commands.sock", dir.path().display());
    cfg.native_events = format!("ipc://{}/events.sock", dir.path().display());
    cfg.max_cpu_work_bytes = Some(1024);

    let shm_file = dir.path().join("smg-epd-warmup.bin");
    std::fs::write(&shm_file, [1u8; 8]).unwrap();
    let shm_path = shm_file.clone();
    let calls = Arc::new(AtomicUsize::new(0));
    let seen_calls = calls.clone();
    let processor: EncoderProcessor = Arc::new(move |modality, items, memory| {
        seen_calls.fetch_add(1, Ordering::SeqCst);
        let shm_path = shm_path.clone();
        Box::pin(async move {
            assert_eq!(modality, EncoderModality::Image);
            assert_eq!(items.len(), 1);
            memory.reserve(64)?;
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: vec![NativeBatchMeta {
                        pixel_dtype: "bfloat16".into(),
                        pixel_shape: vec![4, 1],
                        pixel_offset: 0,
                        pixel_nbytes: 8,
                        grid_thw: vec![[1, 2, 2]],
                        placeholder_lengths: vec![4],
                        second_per_grid_ts: None,
                        second_per_grid_shape: Vec::new(),
                        video_timestamps: None,
                        item_hashes: vec!["aa".repeat(32)],
                    }],
                    shm_name: Some("smg-epd-warmup.bin".into()),
                    shm_nbytes: 8,
                    shm_guard: Some(ShmGuard::new(shm_path)),
                    inline_pixels: None,
                },
                embedding_tokens: 4,
            })
        })
    });

    let server = EncoderServer::start(cfg, processor).unwrap();
    assert!(
        !server.runtime.ready(),
        "server must remain not-ready before Python connects"
    );

    let (artifact, memory) = server
        .prepare_warmup_image("data:image/png;base64,AA==".into(), Duration::from_secs(5))
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(artifact.embedding_tokens, 4);
    assert_eq!(server.active(), 0);
    assert_eq!(
        server
            .runtime
            .pre_decode_cache
            .lock()
            .unwrap()
            .by_source
            .len(),
        0
    );
    assert_eq!(server.runtime.cpu_budget.used.load(Ordering::Acquire), 64);
    assert!(
        shm_file.exists(),
        "SHM file stays live while ShmGuard is held"
    );

    match artifact.payload {
        EncoderPayload::Compact {
            batches,
            shm_name,
            shm_nbytes,
            shm_guard,
            inline_pixels,
        } => {
            let meta = compact_artifact_v2(shm_name.as_deref(), shm_nbytes, &batches);
            assert_eq!(meta["kind"], "compact");
            assert_eq!(meta["shm_name"], "smg-epd-warmup.bin");
            assert_eq!(meta["batches"].as_array().unwrap().len(), 1);
            assert!(inline_pixels.is_none());
            drop(shm_guard);
        }
        EncoderPayload::LegacyProto(_) => panic!("expected compact warmup artifact"),
    }
    assert!(
        !shm_file.exists(),
        "dropping ShmGuard must unlink warmup SHM file"
    );

    drop(memory);
    assert_eq!(server.runtime.cpu_budget.used.load(Ordering::Acquire), 0);

    let empty_err = server
        .prepare_warmup_image(String::new(), Duration::from_secs(1))
        .err()
        .unwrap();
    assert_eq!(empty_err.code(), tonic::Code::InvalidArgument);

    let zero_timeout_err = server
        .prepare_warmup_image("data:image/png;base64,AA==".into(), Duration::ZERO)
        .err()
        .unwrap();
    assert_eq!(zero_timeout_err.code(), tonic::Code::DeadlineExceeded);

    server.drain();
    let drained_err = server
        .prepare_warmup_image("data:image/png;base64,AA==".into(), Duration::from_secs(1))
        .err()
        .unwrap();
    assert_eq!(drained_err.code(), tonic::Code::Cancelled);

    server.stop(Duration::from_secs(2)).unwrap();
}

#[test]
fn encoder_server_prepare_warmup_image_times_out_when_processor_stalls() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config();
    cfg.control_listen = "127.0.0.1:0".into();
    cfg.native_commands = format!("ipc://{}/commands.sock", dir.path().display());
    cfg.native_events = format!("ipc://{}/events.sock", dir.path().display());
    cfg.max_cpu = 1;
    cfg.max_cpu_work_bytes = Some(1024);

    let shm_file = dir.path().join("smg-epd-warmup-late-timeout.bin");
    std::fs::write(&shm_file, [1u8; 8]).unwrap();
    let shm_path = shm_file.clone();
    let (started_tx, started_rx) = sync_channel(1);
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let release_rx = Arc::new(Mutex::new(Some(release_rx)));
    let processor: EncoderProcessor = Arc::new(move |_, _, memory| {
        let shm_path = shm_path.clone();
        let started_tx = started_tx.clone();
        let rx = release_rx.lock().unwrap().take().unwrap();
        Box::pin(async move {
            memory.reserve(256)?;
            let _ = started_tx.send(());
            let _ = rx.await;
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: Vec::new(),
                    shm_name: Some("smg-epd-warmup-late-timeout.bin".into()),
                    shm_nbytes: 8,
                    shm_guard: Some(ShmGuard::new(shm_path)),
                    inline_pixels: None,
                },
                embedding_tokens: 4,
            })
        })
    });

    let server = EncoderServer::start(cfg, processor).unwrap();
    let err = server
        .prepare_warmup_image(
            "data:image/png;base64,AA==".into(),
            Duration::from_millis(50),
        )
        .err()
        .unwrap();
    assert_eq!(err.code(), tonic::Code::DeadlineExceeded);
    started_rx.recv_timeout(Duration::from_secs(1)).unwrap();

    assert_eq!(
        server.active(),
        1,
        "server.active() must report in-flight warmup preprocessing so shutdown stays bounded"
    );
    assert_eq!(
        server.runtime.cpu.available_permits(),
        0,
        "CPU permit must stay held until in-flight warmup preprocessing finishes"
    );
    assert_eq!(
        server.runtime.cpu_budget.used.load(Ordering::Acquire),
        256,
        "CPU byte reservation must stay held until in-flight warmup preprocessing finishes"
    );

    release_tx.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while server.active() != 0
        || server.runtime.cpu.available_permits() == 0
        || server.runtime.cpu_budget.used.load(Ordering::Acquire) != 0
        || shm_file.exists()
    {
        assert!(
            std::time::Instant::now() < deadline,
            "late warmup completion must release CPU permit, byte budget, and SHM file"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    server.stop(Duration::from_secs(2)).unwrap();
}

#[test]
fn encoder_server_prepare_warmup_image_cancels_promptly_on_drain() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config();
    cfg.control_listen = "127.0.0.1:0".into();
    cfg.native_commands = format!("ipc://{}/commands.sock", dir.path().display());
    cfg.native_events = format!("ipc://{}/events.sock", dir.path().display());
    cfg.max_cpu = 1;
    cfg.max_cpu_work_bytes = Some(1024);

    let shm_file = dir.path().join("smg-epd-warmup-late-drain.bin");
    std::fs::write(&shm_file, [1u8; 8]).unwrap();
    let shm_path = shm_file.clone();
    let (started_tx, started_rx) = sync_channel(1);
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let release_rx = Arc::new(Mutex::new(Some(release_rx)));
    let processor: EncoderProcessor = Arc::new(move |_, _, memory| {
        let shm_path = shm_path.clone();
        let started_tx = started_tx.clone();
        let rx = release_rx.lock().unwrap().take().unwrap();
        Box::pin(async move {
            memory.reserve(128)?;
            let _ = started_tx.send(());
            let _ = rx.await;
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: Vec::new(),
                    shm_name: Some("smg-epd-warmup-late-drain.bin".into()),
                    shm_nbytes: 8,
                    shm_guard: Some(ShmGuard::new(shm_path)),
                    inline_pixels: None,
                },
                embedding_tokens: 4,
            })
        })
    });

    let server = Arc::new(EncoderServer::start(cfg, processor).unwrap());
    let drainer = server.clone();
    let drain_thread = std::thread::spawn(move || {
        started_rx.recv().unwrap();
        drainer.drain();
    });

    let before = std::time::Instant::now();
    let err = server
        .prepare_warmup_image("data:image/png;base64,AA==".into(), Duration::from_secs(5))
        .err()
        .unwrap();
    assert_eq!(err.code(), tonic::Code::Cancelled);
    assert!(
        before.elapsed() < Duration::from_secs(2),
        "drain must cancel in-flight warmup preprocessing promptly"
    );
    drain_thread.join().unwrap();

    assert_eq!(server.active(), 1);
    assert_eq!(server.runtime.cpu.available_permits(), 0);
    assert_eq!(server.runtime.cpu_budget.used.load(Ordering::Acquire), 128);

    release_tx.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while server.active() != 0
        || server.runtime.cpu.available_permits() == 0
        || server.runtime.cpu_budget.used.load(Ordering::Acquire) != 0
        || shm_file.exists()
    {
        assert!(
            std::time::Instant::now() < deadline,
            "drained warmup completion must release CPU permit, byte budget, and SHM file"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    server.stop(Duration::from_secs(2)).unwrap();
}

#[test]
fn encoder_server_prepare_warmup_image_does_not_start_processor_after_deadline() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config();
    cfg.control_listen = "127.0.0.1:0".into();
    cfg.native_commands = format!("ipc://{}/commands.sock", dir.path().display());
    cfg.native_events = format!("ipc://{}/events.sock", dir.path().display());
    cfg.max_cpu = 1;

    let calls = Arc::new(AtomicUsize::new(0));
    let seen_calls = calls.clone();
    let processor: EncoderProcessor = Arc::new(move |_, _, _| {
        seen_calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move { Err(Status::internal("processor must not run past deadline")) })
    });

    let server = EncoderServer::start(cfg, processor).unwrap();
    let held_permit = server.runtime.cpu.clone().try_acquire_owned().unwrap();
    let err = server
        .prepare_warmup_image(
            "data:image/png;base64,AA==".into(),
            Duration::from_millis(50),
        )
        .err()
        .unwrap();
    assert_eq!(err.code(), tonic::Code::DeadlineExceeded);

    drop(held_permit);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "expired warmup waiting for CPU permit must not start processor after deadline"
    );
    assert_eq!(server.active(), 0);
    assert_eq!(server.runtime.cpu.available_permits(), 1);
    server.stop(Duration::from_secs(2)).unwrap();
}

#[test]
fn encoder_rank_record_stamps_single_rank_mask() {
    use crate::load_stream::RankedLoads;

    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config();
    cfg.control_listen = "127.0.0.1:0".into();
    cfg.native_commands = format!("ipc://{}/commands.sock", dir.path().display());
    cfg.native_events = format!("ipc://{}/events.sock", dir.path().display());
    let server = EncoderServer::start(
        cfg,
        Arc::new(|_, _, _| Box::pin(async { Err(Status::unimplemented("unused")) })),
    )
    .unwrap();
    let service = EncoderService {
        runtime: server.runtime.clone(),
    };
    let record = service.rank_record(0).expect("rank 0 record");
    assert_eq!(record.dp_rank_count, None);
    assert_eq!(record.dp_rank_mask, Some(0b1));
    assert!(service.rank_record(1).is_none());
    server.stop(Duration::from_secs(2)).unwrap();
}

#[tokio::test]
async fn encoder_service_forwards_trace_headers_across_paths_and_drops_oversized() {
    use smg_grpc_client::sglang_encoder_proto::sglang_encoder_client::SglangEncoderClient;

    const TRACEPARENT: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    let expected_json = json!({
        "traceparent": TRACEPARENT,
        "tracestate": "vendor=a",
    });

    // 1. gRPC EncoderService::encode -> ZMQ execute command carries extracted trace_headers,
    //    omits them when absent, and drops oversized trace metadata without failing the RPC.
    let dir = tempfile::tempdir().unwrap();
    let commands = format!("ipc://{}/commands.sock", dir.path().display());
    let events = format!("ipc://{}/events.sock", dir.path().display());
    let cfg = EncoderConfig {
        control_listen: "127.0.0.1:0".into(),
        native_commands: commands.clone(),
        native_events: events.clone(),
        max_control_bytes: 1024,
        ..test_config()
    };
    let server = EncoderServer::start(
        cfg,
        counting_compact_processor(Arc::new(AtomicUsize::new(0))),
    )
    .unwrap();
    let mut pull = PullSocket::new();
    pull.connect(&commands).await.unwrap();
    let mut push = PushSocket::new();
    push.connect(&events).await.unwrap();
    push.send(ZmqMessage::from(Bytes::from(
        serde_json::to_vec(&json!({"ready": true})).unwrap(),
    )))
    .await
    .unwrap();
    let ready_deadline = Instant::now() + Duration::from_secs(2);
    while !server.runtime.ready() {
        assert!(
            Instant::now() < ready_deadline,
            "encoder did not become ready"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let client = SglangEncoderClient::new(
        crate::testing::grpc_channel(server.thread.address().to_string()).await,
    );

    // Cold traced request
    let mut req = Request::new(encode_request("grpc-traced"));
    req.set_timeout(Duration::from_secs(5));
    req.metadata_mut()
        .insert("traceparent", TRACEPARENT.parse().unwrap());
    req.metadata_mut()
        .insert("tracestate", "vendor=a".parse().unwrap());
    let rpc = tokio::spawn({
        let mut c = client.clone();
        async move { c.encode(req).await }
    });
    let cmd = recv_cmd(&mut pull).await;
    assert_eq!(cmd["rid"], "grpc-traced");
    assert_eq!(cmd["trace_headers"], expected_json);
    push.send(ZmqMessage::from(Bytes::from(
        serde_json::to_vec(&json!({
            "sequence": cmd["sequence"],
            "result": {"released": true}
        }))
        .unwrap(),
    )))
    .await
    .unwrap();
    rpc.await.unwrap().unwrap();

    // Plain request without trace metadata omits `trace_headers`
    let mut plain_req = Request::new(encode_request("grpc-plain"));
    plain_req.set_timeout(Duration::from_secs(5));
    let plain_rpc = tokio::spawn({
        let mut c = client.clone();
        async move { c.encode(plain_req).await }
    });
    let plain_cmd = recv_cmd(&mut pull).await;
    assert_eq!(plain_cmd["rid"], "grpc-plain");
    assert!(plain_cmd.get("trace_headers").is_none());
    push.send(ZmqMessage::from(Bytes::from(
        serde_json::to_vec(&json!({
            "sequence": plain_cmd["sequence"],
            "result": {"released": true}
        }))
        .unwrap(),
    )))
    .await
    .unwrap();
    plain_rpc.await.unwrap().unwrap();

    // Oversized tracestate exceeding max_control_bytes trims tracestate first so traceparent survives
    let huge_state = format!("vendor={}", "x".repeat(900));
    let mut huge_req = Request::new(encode_request("grpc-huge-trace"));
    huge_req.set_timeout(Duration::from_secs(5));
    huge_req
        .metadata_mut()
        .insert("traceparent", TRACEPARENT.parse().unwrap());
    huge_req
        .metadata_mut()
        .insert("tracestate", huge_state.parse().unwrap());
    let huge_rpc = tokio::spawn({
        let mut c = client.clone();
        async move { c.encode(huge_req).await }
    });
    let huge_cmd = recv_cmd(&mut pull).await;
    assert_eq!(huge_cmd["rid"], "grpc-huge-trace");
    assert_eq!(
        huge_cmd["trace_headers"],
        json!({ "traceparent": TRACEPARENT }),
        "oversized tracestate must be trimmed first while preserving traceparent"
    );
    push.send(ZmqMessage::from(Bytes::from(
        serde_json::to_vec(&json!({
            "sequence": huge_cmd["sequence"],
            "result": {"released": true}
        }))
        .unwrap(),
    )))
    .await
    .unwrap();
    huge_rpc.await.unwrap().unwrap();
    server.stop(Duration::from_secs(2)).unwrap();

    // 2. Tight queued control budget accounts for retained trace_headers and trims/drops
    //    without rejecting valid requests; when command budget cannot fit traceparent,
    //    trace_headers is dropped completely without failing the RPC.
    let sample_req = encode_request("budget-probe");
    let req_bytes = sample_req.encoded_len();
    let traceparent_bytes = "traceparent".len() + TRACEPARENT.len();

    let mut tight_cfg = test_config();
    tight_cfg.max_control_bytes = 4096;
    tight_cfg.execution_capacity = 1;
    tight_cfg.max_active = 2;
    // Allow an active request plus a queued request + traceparent, but not + tracestate.
    tight_cfg.max_queued_control_bytes = req_bytes + traceparent_bytes + 8;
    let mut tight_h = EncoderHarness::start_with_config(
        tight_cfg,
        true,
        CANCEL_RECEIPT_GRACE,
        Some(counting_compact_processor(Arc::new(AtomicUsize::new(0)))),
    )
    .await;
    tight_h.mark_ready().await;

    // Hold the lone execution slot so the second request waits queued after admission.
    let blocker_req = encode_request("budget-blocker");
    let blocker_task = tokio::spawn({
        let rt = tight_h.runtime.clone();
        async move { rt.encode(blocker_req, Duration::from_secs(5)).await }
    });
    let blocker_cmd = recv_cmd(tight_h.pull.as_mut().unwrap()).await;
    // Blocker has finished preprocessing and released its queued control bytes.
    assert_eq!(
        tight_h.runtime.owners.lock().unwrap().queued_control_bytes,
        0
    );

    let trim_headers = BTreeMap::from([
        ("traceparent".to_string(), TRACEPARENT.to_string()),
        (
            "tracestate".to_string(),
            "vendor=oversized-for-queue".to_string(),
        ),
    ]);
    let trim_req = encode_request("budget-probe");
    let trim_task = tokio::spawn({
        let rt = tight_h.runtime.clone();
        async move {
            rt.encode_with_trace(trim_req, Duration::from_secs(5), Some(trim_headers))
                .await
        }
    });
    let wait_deadline = Instant::now() + Duration::from_secs(2);
    while tight_h.runtime.loads() != (1, 1) {
        assert!(
            Instant::now() < wait_deadline,
            "second request did not enter queued state"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        tight_h.runtime.owners.lock().unwrap().queued_control_bytes,
        req_bytes + traceparent_bytes,
        "admitted queued request must charge retained traceparent bytes while waiting"
    );

    tight_h
        .send_reply(json!({"sequence": blocker_cmd["sequence"], "result": {"released": true}}))
        .await;
    blocker_task.await.unwrap().unwrap();

    let trim_cmd = recv_cmd(tight_h.pull.as_mut().unwrap()).await;
    assert_eq!(
        trim_cmd["trace_headers"],
        json!({ "traceparent": TRACEPARENT }),
        "admission must trim tracestate when queued control headroom fits only traceparent"
    );
    tight_h
        .send_reply(json!({"sequence": trim_cmd["sequence"], "result": {"released": true}}))
        .await;
    trim_task.await.unwrap().unwrap();
    assert_eq!(
        tight_h.runtime.owners.lock().unwrap().queued_control_bytes,
        0,
        "retained trace_headers bytes must be reclaimed after completion"
    );

    // Zero headroom above the request body drops trace_headers at admission rather than rejecting.
    let mut zero_headroom_cfg = test_config();
    zero_headroom_cfg.max_control_bytes = 4096;
    zero_headroom_cfg.max_queued_control_bytes = req_bytes;
    let mut zero_h = EncoderHarness::start_with_config(
        zero_headroom_cfg,
        true,
        CANCEL_RECEIPT_GRACE,
        Some(counting_compact_processor(Arc::new(AtomicUsize::new(0)))),
    )
    .await;
    zero_h.mark_ready().await;

    let drop_headers = BTreeMap::from([("traceparent".to_string(), TRACEPARENT.to_string())]);
    let drop_req = encode_request("budget-probe");
    let drop_task = tokio::spawn({
        let rt = zero_h.runtime.clone();
        async move {
            rt.encode_with_trace(drop_req, Duration::from_secs(5), Some(drop_headers))
                .await
        }
    });
    let drop_cmd = recv_cmd(zero_h.pull.as_mut().unwrap()).await;
    assert!(
        drop_cmd.get("trace_headers").is_none(),
        "zero queue headroom must drop trace_headers at admission without rejecting the request"
    );
    zero_h
        .send_reply(json!({"sequence": drop_cmd["sequence"], "result": {"released": true}}))
        .await;
    drop_task.await.unwrap().unwrap();
    assert_eq!(
        zero_h.runtime.owners.lock().unwrap().queued_control_bytes,
        0
    );

    // Ample queue headroom with a tight command budget keeps trace_headers through admit(),
    // then exercises send_and_await_execute's full-drop fallback when even traceparent cannot fit.
    let mut untraced_cmd = plain_cmd.clone();
    untraced_cmd.as_object_mut().unwrap().remove("sequence");
    let untraced_cmd_len = serde_json::to_vec(&untraced_cmd).unwrap().len();
    let mut tight_cmd_cfg = test_config();
    tight_cmd_cfg.max_control_bytes = untraced_cmd_len + 32 + 24;
    tight_cmd_cfg.max_queued_control_bytes = 8192;
    let mut tight_cmd_h = EncoderHarness::start_with_config(
        tight_cmd_cfg.clone(),
        true,
        CANCEL_RECEIPT_GRACE,
        Some(counting_compact_processor(Arc::new(AtomicUsize::new(0)))),
    )
    .await;
    tight_cmd_h.mark_ready().await;

    let cmd_drop_headers = BTreeMap::from([
        ("traceparent".to_string(), TRACEPARENT.to_string()),
        ("tracestate".to_string(), "vendor=a".to_string()),
    ]);
    assert!(
        trace_headers_retained_bytes(&cmd_drop_headers) <= tight_cmd_cfg.max_control_bytes,
        "trace_headers must fit admission budget so send_and_await_execute performs the full drop"
    );
    let cmd_drop_req = encode_request("cmd-budget");
    let cmd_drop_task = tokio::spawn({
        let rt = tight_cmd_h.runtime.clone();
        async move {
            rt.encode_with_trace(cmd_drop_req, Duration::from_secs(5), Some(cmd_drop_headers))
                .await
        }
    });
    let cmd_drop_cmd = recv_cmd(tight_cmd_h.pull.as_mut().unwrap()).await;
    assert_eq!(cmd_drop_cmd["rid"], "cmd-budget");
    assert!(
        cmd_drop_cmd.get("trace_headers").is_none(),
        "send_and_await_execute must drop trace_headers completely when even traceparent overflows max_control_bytes"
    );
    tight_cmd_h
        .send_reply(json!({"sequence": cmd_drop_cmd["sequence"], "result": {"released": true}}))
        .await;
    cmd_drop_task.await.unwrap().unwrap();
    assert_eq!(
        tight_cmd_h
            .runtime
            .owners
            .lock()
            .unwrap()
            .queued_control_bytes,
        0
    );

    // 3. All-hit, partial-hit, and race-eviction fallback preserve trace_headers.
    let mut cfg = test_config();
    cfg.max_control_bytes = 4096;
    let mut h = EncoderHarness::start_with_config(
        cfg,
        true,
        CANCEL_RECEIPT_GRACE,
        Some(counting_compact_processor(Arc::new(AtomicUsize::new(0)))),
    )
    .await;
    h.mark_ready().await;

    let headers = BTreeMap::from([
        ("traceparent".to_string(), TRACEPARENT.to_string()),
        ("tracestate".to_string(), "vendor=a".to_string()),
    ]);
    let img_a = "data:image/png;base64,AA==";
    let img_b = "data:image/png;base64,BB==";

    // Seed cache entry for img_a
    let mut seed_req = encode_request("seed-trace");
    seed_req.mm_items = vec![img_a.into()];
    let seed = tokio::spawn({
        let rt = h.runtime.clone();
        let headers = headers.clone();
        async move {
            rt.encode_with_trace(seed_req, Duration::from_secs(5), Some(headers))
                .await
        }
    });
    let seed_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    let key_a = seed_cmd["artifact_v2"]["batches"][0]["item_hashes"][0]
        .as_str()
        .unwrap()
        .to_string();
    h.send_reply(json!({
        "sequence": seed_cmd["sequence"],
        "result": {"released": true, "cache_resident": [key_a]}
    }))
    .await;
    seed.await.unwrap().unwrap();

    // All-hit carries trace_headers
    let mut hit_req = encode_request("hit-trace");
    hit_req.mm_items = vec![img_a.into()];
    let hit = tokio::spawn({
        let rt = h.runtime.clone();
        let headers = headers.clone();
        async move {
            rt.encode_with_trace(hit_req, Duration::from_secs(5), Some(headers))
                .await
        }
    });
    let hit_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(hit_cmd["artifact_v2"]["kind"], "cache_hit");
    assert_eq!(hit_cmd["trace_headers"], expected_json);
    h.send_reply(json!({"sequence": hit_cmd["sequence"], "result": {"released": true}}))
        .await;
    hit.await.unwrap().unwrap();

    // Partial-hit carries trace_headers, and race-eviction fallback to cold compact preserves them
    let mut partial_req = encode_request("partial-trace");
    partial_req.mm_items = vec![img_a.into(), img_b.into()];
    let partial = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode_with_trace(partial_req, Duration::from_secs(5), Some(headers))
                .await
        }
    });
    let partial_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(partial_cmd["artifact_v2"]["kind"], "partial_cache_hit");
    assert_eq!(partial_cmd["trace_headers"], expected_json);
    h.send_reply(json!({
        "sequence": partial_cmd["sequence"],
        "result": {"released": true, "cache_miss": true}
    }))
    .await;
    let fallback_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(fallback_cmd["artifact_v2"]["kind"], "compact");
    assert_eq!(fallback_cmd["trace_headers"], expected_json);
    h.send_reply(json!({"sequence": fallback_cmd["sequence"], "result": {"released": true}}))
        .await;
    partial.await.unwrap().unwrap();
}

#[test]
fn compact_artifact_serializes_video_timestamps_and_omits_when_absent() {
    let with_timestamps = NativeBatchMeta {
        pixel_dtype: "bfloat16".into(),
        pixel_shape: vec![24, 3],
        pixel_offset: 0,
        pixel_nbytes: 144,
        grid_thw: vec![[2, 2, 2], [2, 2, 2], [3, 2, 2]],
        placeholder_lengths: vec![2, 2, 3],
        second_per_grid_ts: None,
        second_per_grid_shape: Vec::new(),
        video_timestamps: Some(vec![
            Some(vec![0.25, 1.25]),
            None,
            Some(vec![0.5, 1.5, 2.5]),
        ]),
        item_hashes: vec!["a".repeat(64), "b".repeat(64), "c".repeat(64)],
    };
    let envelope = compact_artifact_v2(None, 0, &[with_timestamps]);
    let batch_json = &envelope["batches"][0];
    assert_eq!(
        batch_json["video_timestamps"],
        json!([[0.25, 1.25], null, [0.5, 1.5, 2.5]])
    );
    assert!(
        batch_json.get("second_per_grid_ts").is_none(),
        "second_per_grid_ts must be omitted when None"
    );

    let roundtrip: NativeBatchMeta = serde_json::from_value(batch_json.clone()).unwrap();
    assert_eq!(
        roundtrip.video_timestamps,
        Some(vec![
            Some(vec![0.25, 1.25]),
            None,
            Some(vec![0.5, 1.5, 2.5]),
        ])
    );
    assert_eq!(roundtrip.second_per_grid_ts, None);

    let without_timestamps = NativeBatchMeta {
        pixel_dtype: "bfloat16".into(),
        pixel_shape: vec![8, 3],
        pixel_offset: 0,
        pixel_nbytes: 48,
        grid_thw: vec![[2, 2, 2]],
        placeholder_lengths: vec![2],
        second_per_grid_ts: Some(vec![1.0]),
        second_per_grid_shape: vec![1],
        video_timestamps: None,
        item_hashes: vec!["c".repeat(64)],
    };
    let legacy_envelope = compact_artifact_v2(None, 0, &[without_timestamps]);
    let legacy_json = &legacy_envelope["batches"][0];
    assert!(
        legacy_json.get("video_timestamps").is_none(),
        "video_timestamps must be omitted when None for backward compatibility"
    );
    assert_eq!(legacy_json["second_per_grid_ts"], json!([1.0]));
    let legacy_roundtrip: NativeBatchMeta = serde_json::from_value(legacy_json.clone()).unwrap();
    assert_eq!(legacy_roundtrip.video_timestamps, None);
    assert_eq!(legacy_roundtrip.second_per_grid_ts, Some(vec![1.0]));
}

#[test]
fn pre_decode_cache_lookup_partial_partitions_hits_and_misses_in_order() {
    let mut cache = PreDecodeCache::new(8);
    let k_a = [1u8; 32];
    let k_b = [2u8; 32];
    let k_c = [3u8; 32];
    cache.insert(
        k_a,
        CachedSourceMeta {
            item_key_hex: "aa".repeat(32),
            grid_thw: [1, 2, 2],
            token_count: 4,
        },
    );
    cache.insert(
        k_c,
        CachedSourceMeta {
            item_key_hex: "cc".repeat(32),
            grid_thw: [1, 4, 4],
            token_count: 16,
        },
    );

    let (hits, misses) = cache.lookup_partial(&[Some(k_a), Some(k_b), Some(k_c), None, Some(k_a)]);
    assert_eq!(
        hits.iter()
            .map(|(idx, meta)| (*idx, meta.token_count, meta.grid_thw))
            .collect::<Vec<_>>(),
        vec![(0, 4, [1, 2, 2]), (2, 16, [1, 4, 4]), (4, 4, [1, 2, 2])],
        "hits must preserve original prompt indices and cached metadata"
    );
    assert_eq!(
        misses,
        vec![1, 3],
        "misses must collect both uncached data keys and non-cacheable None keys in order"
    );

    let (all_hits, no_misses) = cache.lookup_partial(&[Some(k_a), Some(k_c)]);
    assert_eq!(all_hits.len(), 2);
    assert!(no_misses.is_empty());

    let (no_hits, all_misses) = cache.lookup_partial(&[Some(k_b), None]);
    assert!(no_hits.is_empty());
    assert_eq!(all_misses, vec![0, 1]);
}

#[tokio::test]
async fn partial_pre_decode_hit_decodes_only_misses_and_populates_feedback_in_order() {
    let seen_urls = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let seen_proc = seen_urls.clone();
    let processor: EncoderProcessor = Arc::new(move |_modality, items, _| {
        let urls: Vec<String> = items.iter().map(|i| i.url.clone()).collect();
        seen_proc.lock().unwrap().push(urls);
        Box::pin(async move {
            let mut grids = Vec::with_capacity(items.len());
            let mut lengths = Vec::with_capacity(items.len());
            let mut hashes = Vec::with_capacity(items.len());
            let mut tokens = 0u64;
            for item in &items {
                let (grid, count, hex_byte) = if item.url.ends_with("CC==") {
                    ([1, 4, 4], 16u32, "cc")
                } else if item.url.ends_with("BB==") {
                    ([1, 2, 4], 8u32, "bb")
                } else if item.url.ends_with("DD==") || item.url.starts_with("https://") {
                    ([1, 6, 6], 36u32, "dd")
                } else {
                    ([1, 2, 2], 4u32, "aa")
                };
                grids.push(grid);
                lengths.push(count);
                hashes.push(hex_byte.repeat(32));
                tokens += u64::from(count);
            }
            let count = items.len();
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: vec![NativeBatchMeta {
                        pixel_dtype: "bfloat16".into(),
                        pixel_shape: vec![4 * count as u32, 1],
                        pixel_offset: 0,
                        pixel_nbytes: 8 * count,
                        grid_thw: grids,
                        placeholder_lengths: lengths,
                        second_per_grid_ts: None,
                        second_per_grid_shape: Vec::new(),
                        video_timestamps: None,
                        item_hashes: hashes,
                    }],
                    shm_name: None,
                    shm_nbytes: 0,
                    shm_guard: None,
                    inline_pixels: Some(Bytes::from(vec![0u8; 8 * count])),
                },
                embedding_tokens: tokens,
            })
        })
    });

    let mut h = EncoderHarness::start(true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
    h.mark_ready().await;

    let img_a = "data:image/png;base64,AA==";
    let img_b = "data:image/png;base64,BB==";
    let img_c = "data:image/png;base64,CC==";
    let img_d = "data:image/png;base64,DD==";
    let img_remote = "https://example.test/remote.png";
    let key_a = "11".repeat(32);
    let key_b = "22".repeat(32);
    let key_c = "33".repeat(32);
    let key_d = "44".repeat(32);
    let key_remote = "55".repeat(32);

    // 1. Seed `img_a` and `img_c` into `PreDecodeCache`.
    let mut seed_req = encode_request("seed-ac");
    seed_req.mm_items = vec![img_a.into(), img_c.into()];
    let seed = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(seed_req, Duration::from_secs(5)).await }
    });
    let seed_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(seed_cmd["artifact_v2"]["kind"], "compact");
    h.send_reply(json!({
        "sequence": seed_cmd["sequence"],
        "result": {"released": true, "cache_resident": [key_a, key_c]}
    }))
    .await;
    seed.await.unwrap().unwrap();

    // 2. Interleaved multi-turn inline request `[img_a, img_b, img_c, img_d]`:
    //    hits at [0, 2], misses at [1, 3]; only misses run through `self.processor`.
    let mut partial_req = encode_request("partial-turn");
    partial_req.mm_items = vec![img_a.into(), img_b.into(), img_c.into(), img_d.into()];
    let partial = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(partial_req, Duration::from_secs(5)).await }
    });
    let partial_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(partial_cmd["item_count"], 4);
    assert_eq!(
        partial_cmd["embedding_tokens"],
        4 + 8 + 16 + 36,
        "partial_cache_hit must combine cached hit tokens with miss tokens"
    );
    let art = &partial_cmd["artifact_v2"];
    assert_eq!(art["kind"], "partial_cache_hit");
    assert_eq!(art["hit_indices"], json!([0, 2]));
    assert_eq!(art["miss_indices"], json!([1, 3]));
    assert_eq!(art["item_keys"], json!([key_a, key_c]));
    assert_eq!(art["grid_thw"], json!([[1, 2, 2], [1, 4, 4]]));
    assert_eq!(art["token_counts"], json!([4, 16]));
    assert_eq!(art["batches"][0]["grid_thw"], json!([[1, 2, 4], [1, 6, 6]]));
    assert_eq!(art["batches"][0]["placeholder_lengths"], json!([8, 36]));
    assert_eq!(
        seen_urls.lock().unwrap().last().unwrap(),
        &vec![img_b.to_owned(), img_d.to_owned()],
        "processor must decode only miss items in prompt order"
    );
    h.send_reply(json!({
        "sequence": partial_cmd["sequence"],
        "result": {"released": true, "cache_resident": [key_a, key_b, key_c, key_d]}
    }))
    .await;
    partial.await.unwrap().unwrap();

    // 3. Follow-up `[img_a, img_b, img_c, img_d]` is now 100% cache_hit without calling processor again.
    let calls_before_all_hit = seen_urls.lock().unwrap().len();
    let mut warm_req = encode_request("all-hit-after-partial");
    warm_req.mm_items = vec![img_a.into(), img_b.into(), img_c.into(), img_d.into()];
    let warm = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(warm_req, Duration::from_secs(5)).await }
    });
    let warm_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(warm_cmd["artifact_v2"]["kind"], "cache_hit");
    assert_eq!(
        warm_cmd["artifact_v2"]["item_keys"],
        json!([key_a, key_b, key_c, key_d])
    );
    assert_eq!(
        warm_cmd["artifact_v2"]["grid_thw"],
        json!([[1, 2, 2], [1, 2, 4], [1, 4, 4], [1, 6, 6]])
    );
    assert_eq!(
        warm_cmd["artifact_v2"]["token_counts"],
        json!([4, 8, 16, 36])
    );
    assert_eq!(
        seen_urls.lock().unwrap().len(),
        calls_before_all_hit,
        "feedback from partial hit must populate miss inline items into PreDecodeCache"
    );
    h.send_reply(json!({"sequence": warm_cmd["sequence"], "result": {"released": true}}))
        .await;
    warm.await.unwrap().unwrap();

    // 4. Mixing a warm inline image with a remote HTTPS URL skips speculative partial hits so a
    //    cache-eviction race can never repeat the remote download.
    let mut remote_mixed = encode_request("remote-mixed-single-fetch");
    remote_mixed.mm_items = vec![img_a.into(), img_remote.into()];
    let remote_task = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(remote_mixed, Duration::from_secs(5)).await }
    });
    let remote_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(remote_cmd["artifact_v2"]["kind"], "compact");
    assert_eq!(
        seen_urls.lock().unwrap().last().unwrap(),
        &vec![img_a.to_owned(), img_remote.to_owned()]
    );
    h.send_reply(json!({
        "sequence": remote_cmd["sequence"],
        "result": {"released": true, "cache_resident": [key_a, key_remote]}
    }))
    .await;
    remote_task.await.unwrap().unwrap();

    // 5. Video modality never uses partial pre-decode cache.
    let mut video_req = encode_request("video-no-partial");
    video_req.modality = "video".into();
    video_req.mm_items = vec![img_a.into(), img_b.into()];
    let video_task = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(video_req, Duration::from_secs(5)).await }
    });
    let video_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(video_cmd["artifact_v2"]["kind"], "compact");
    assert_eq!(
        seen_urls.lock().unwrap().last().unwrap(),
        &vec![img_a.to_owned(), img_b.to_owned()]
    );
    h.send_reply(json!({"sequence": video_cmd["sequence"], "result": {"released": true}}))
        .await;
    video_task.await.unwrap().unwrap();
}

#[tokio::test]
async fn partial_pre_decode_race_eviction_cleans_miss_shm_budget_and_falls_back_to_full_decode() {
    let dir = tempfile::tempdir().unwrap();
    let shm_dir = dir.path().to_path_buf();
    let calls = Arc::new(AtomicUsize::new(0));
    let created_paths = Arc::new(Mutex::new(Vec::<PathBuf>::new()));

    let calls_proc = calls.clone();
    let paths_proc = created_paths.clone();
    let processor: EncoderProcessor = Arc::new(move |_, items, memory| {
        let call_idx = calls_proc.fetch_add(1, Ordering::SeqCst);
        let paths_proc = paths_proc.clone();
        let shm_name = format!("smg-epd-partial-race-{call_idx}.bin");
        let shm_path = shm_dir.join(&shm_name);
        Box::pin(async move {
            let count = items.len();
            memory.reserve(64 * count)?;
            std::fs::write(&shm_path, vec![1u8; 8 * count]).unwrap();
            paths_proc.lock().unwrap().push(shm_path.clone());
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: vec![NativeBatchMeta {
                        pixel_dtype: "bfloat16".into(),
                        pixel_shape: vec![4 * count as u32, 1],
                        pixel_offset: 0,
                        pixel_nbytes: 8 * count,
                        grid_thw: vec![[1, 2, 2]; count],
                        placeholder_lengths: vec![4; count],
                        second_per_grid_ts: None,
                        second_per_grid_shape: Vec::new(),
                        video_timestamps: None,
                        item_hashes: vec!["aa".repeat(32); count],
                    }],
                    shm_name: Some(shm_name),
                    shm_nbytes: 8 * count,
                    shm_guard: Some(ShmGuard::new(shm_path)),
                    inline_pixels: None,
                },
                embedding_tokens: 4 * count as u64,
            })
        })
    });

    // 160-byte budget fits either 1 miss item (64 B) OR the 2-item fallback (128 B), but NOT both
    // simultaneously (192 B > 160 B), proving partial miss memory is released before fallback.
    let mut cfg = test_config();
    cfg.max_cpu_work_bytes = Some(160);
    let mut h =
        EncoderHarness::start_with_config(cfg, true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
    h.mark_ready().await;

    let img_a = "data:image/png;base64,AA==";
    let img_b = "data:image/png;base64,BB==";
    let key_a = "aa".repeat(32);

    let seed = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(encode_request("seed-a"), Duration::from_secs(5))
                .await
        }
    });
    let seed_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    h.send_reply(json!({
        "sequence": seed_cmd["sequence"],
        "result": {"released": true, "cache_resident": [key_a]}
    }))
    .await;
    seed.await.unwrap().unwrap();
    assert_eq!(h.runtime.cpu_budget.used.load(Ordering::Acquire), 0);

    let mut req = encode_request("partial-race");
    req.mm_items = vec![img_a.into(), img_b.into()];
    let task = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(req, Duration::from_secs(5)).await }
    });

    let partial_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(partial_cmd["artifact_v2"]["kind"], "partial_cache_hit");
    assert_eq!(partial_cmd["artifact_v2"]["hit_indices"], json!([0]));
    assert_eq!(partial_cmd["artifact_v2"]["miss_indices"], json!([1]));
    let partial_shm = created_paths.lock().unwrap()[1].clone();
    assert!(
        partial_shm.exists(),
        "miss SHM file must remain live while partial_cache_hit is in-flight"
    );
    assert_eq!(h.runtime.cpu_budget.used.load(Ordering::Acquire), 64);

    // Simulate Python race eviction of `key_a`.
    h.send_reply(json!({
        "sequence": partial_cmd["sequence"],
        "result": {"released": true, "cache_miss": true, "cache_evicted": [key_a]}
    }))
    .await;

    let fallback_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(fallback_cmd["rid"], "partial-race");
    assert_eq!(fallback_cmd["artifact_v2"]["kind"], "compact");
    assert_eq!(
        fallback_cmd["artifact_v2"]["batches"][0]["grid_thw"],
        json!([[1, 2, 2], [1, 2, 2]]),
        "fallback after race eviction must decode all items in full"
    );
    assert!(
        !partial_shm.exists(),
        "partial miss SHM file must be unlinked before fallback decode runs"
    );
    assert_eq!(
        h.runtime.cpu_budget.used.load(Ordering::Acquire),
        128,
        "only the 2-item fallback reservation may remain active"
    );

    // Reply without re-seeding `cache_resident` so the eviction of `key_a` stays observable.
    h.send_reply(json!({
        "sequence": fallback_cmd["sequence"],
        "result": {"released": true}
    }))
    .await;
    task.await.unwrap().unwrap();
    assert_eq!(h.runtime.loads(), (0, 0));
    assert_eq!(h.runtime.cpu_budget.used.load(Ordering::Acquire), 0);

    // Next `[img_a, img_b]` must go straight to `compact` because `evict_cache_miss` removed `key_a`.
    let mut after_evict_req = encode_request("after-explicit-evict");
    after_evict_req.mm_items = vec![img_a.into(), img_b.into()];
    let after_evict = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(after_evict_req, Duration::from_secs(5)).await }
    });
    let after_evict_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(after_evict_cmd["artifact_v2"]["kind"], "compact");
    assert_eq!(
        after_evict_cmd["artifact_v2"]["batches"][0]["grid_thw"],
        json!([[1, 2, 2], [1, 2, 2]])
    );
    // Re-seed only `key_a` (leaving `img_b` uncached via empty resident entry) for the next checks.
    h.send_reply(json!({
        "sequence": after_evict_cmd["sequence"],
        "result": {"released": true, "cache_resident": [key_a, ""]}
    }))
    .await;
    after_evict.await.unwrap().unwrap();
    assert_eq!(h.runtime.cpu_budget.used.load(Ordering::Acquire), 0);

    // Successful `partial_cache_hit` must release both `miss_memory` and its SHM file on reply.
    let mut ok_req = encode_request("partial-success-release");
    ok_req.mm_items = vec![img_a.into(), img_b.into()];
    let ok_task = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(ok_req, Duration::from_secs(5)).await }
    });
    let ok_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(ok_cmd["artifact_v2"]["kind"], "partial_cache_hit");
    let ok_shm = created_paths.lock().unwrap().last().unwrap().clone();
    assert!(ok_shm.exists());
    assert_eq!(h.runtime.cpu_budget.used.load(Ordering::Acquire), 64);
    h.send_reply(json!({
        "sequence": ok_cmd["sequence"],
        "result": {"released": true, "cache_resident": [key_a, ""]}
    }))
    .await;
    ok_task.await.unwrap().unwrap();
    assert_eq!(
        h.runtime.cpu_budget.used.load(Ordering::Acquire),
        0,
        "successful partial_cache_hit must release miss_memory when released=true"
    );
    assert!(
        !ok_shm.exists(),
        "successful partial_cache_hit must unlink miss SHM file on completion"
    );

    // A `cache_miss` receipt omitting `cache_evicted` must still evict via `fallback_keys`.
    let mut no_evicted_req = encode_request("partial-race-fallback-keys");
    no_evicted_req.mm_items = vec![img_a.into(), img_b.into()];
    let no_evicted_task = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(no_evicted_req, Duration::from_secs(5)).await }
    });
    let no_evicted_partial = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(
        no_evicted_partial["artifact_v2"]["kind"],
        "partial_cache_hit"
    );
    h.send_reply(json!({
        "sequence": no_evicted_partial["sequence"],
        "result": {"released": true, "cache_miss": true}
    }))
    .await;
    let no_evicted_fallback = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(no_evicted_fallback["artifact_v2"]["kind"], "compact");
    h.send_reply(json!({
        "sequence": no_evicted_fallback["sequence"],
        "result": {"released": true}
    }))
    .await;
    no_evicted_task.await.unwrap().unwrap();

    let mut verify_fallback_evict_req = encode_request("after-fallback-keys-evict");
    verify_fallback_evict_req.mm_items = vec![img_a.into(), img_b.into()];
    let verify_fallback_evict = tokio::spawn({
        let rt = h.runtime.clone();
        async move {
            rt.encode(verify_fallback_evict_req, Duration::from_secs(5))
                .await
        }
    });
    let verify_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(
        verify_cmd["artifact_v2"]["kind"], "compact",
        "fallback_keys eviction must prevent another speculative partial hit"
    );
    h.send_reply(json!({
        "sequence": verify_cmd["sequence"],
        "result": {"released": true}
    }))
    .await;
    verify_fallback_evict.await.unwrap().unwrap();

    assert_eq!(h.runtime.loads(), (0, 0));
    assert_eq!(h.runtime.cpu_budget.used.load(Ordering::Acquire), 0);
    for path in created_paths.lock().unwrap().iter() {
        assert!(
            !path.exists(),
            "SHM file {} must be unlinked after release",
            path.display()
        );
    }
}

#[tokio::test]
async fn partial_pre_decode_hit_enforces_effective_image_limit_identically_to_cold_request() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_proc = calls.clone();
    let processor: EncoderProcessor = Arc::new(move |_, items, _| {
        calls_proc.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            let count = items.len();
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: vec![NativeBatchMeta {
                        pixel_dtype: "bfloat16".into(),
                        pixel_shape: vec![4 * count as u32, 1],
                        pixel_offset: 0,
                        pixel_nbytes: 8 * count,
                        grid_thw: vec![[1, 2, 2]; count],
                        placeholder_lengths: vec![4; count],
                        second_per_grid_ts: None,
                        second_per_grid_shape: Vec::new(),
                        video_timestamps: None,
                        item_hashes: vec!["aa".repeat(32); count],
                    }],
                    shm_name: None,
                    shm_nbytes: 0,
                    shm_guard: None,
                    inline_pixels: Some(Bytes::from(vec![0u8; 8 * count])),
                },
                embedding_tokens: 4 * count as u64,
            })
        })
    });

    let mut cfg = test_config();
    cfg.max_images = 1024;
    cfg.max_image_items = Some(1);
    cfg.max_image_items_source = Some("SMG_IMAGE_MAX_COUNT".into());
    let mut h =
        EncoderHarness::start_with_config(cfg, true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
    h.mark_ready().await;

    let img_a = "data:image/png;base64,AA==";
    let img_b = "data:image/png;base64,BB==";
    let key_a = "11".repeat(32);

    let mut cold_req = encode_request("cold-over-limit");
    cold_req.mm_items = vec![img_a.into(), img_b.into()];
    let cold_err = h
        .runtime
        .encode(cold_req, Duration::from_secs(5))
        .await
        .unwrap_err();
    assert_eq!(cold_err.code(), tonic::Code::InvalidArgument);
    assert_eq!(
        cold_err.message(),
        "media_refs carries 2 image items, above this worker's limit of 1 (SMG_IMAGE_MAX_COUNT)"
    );
    let forget_cold = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(forget_cold["operation"], "forget");
    assert_eq!(forget_cold["rid"], "cold-over-limit");
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    let mut warm_req = encode_request("warm-a");
    warm_req.mm_items = vec![img_a.into()];
    let warm = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(warm_req, Duration::from_secs(5)).await }
    });
    let warm_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    h.send_reply(json!({
        "sequence": warm_cmd["sequence"],
        "result": {"released": true, "cache_resident": [key_a]}
    }))
    .await;
    warm.await.unwrap().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let mut partial_req = encode_request("partial-over-limit");
    partial_req.mm_items = vec![img_a.into(), img_b.into()];
    let partial_err = h
        .runtime
        .encode(partial_req, Duration::from_secs(5))
        .await
        .unwrap_err();
    assert_eq!(partial_err.code(), cold_err.code());
    assert_eq!(partial_err.message(), cold_err.message());
    let forget_partial = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(forget_partial["operation"], "forget");
    assert_eq!(forget_partial["rid"], "partial-over-limit");

    let mut all_hit_req = encode_request("all-hit-over-limit");
    all_hit_req.mm_items = vec![img_a.into(), img_a.into()];
    let all_hit_err = h
        .runtime
        .encode(all_hit_req, Duration::from_secs(5))
        .await
        .unwrap_err();
    assert_eq!(all_hit_err.code(), cold_err.code());
    assert_eq!(all_hit_err.message(), cold_err.message());
    let forget_all = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(forget_all["operation"], "forget");
    assert_eq!(forget_all["rid"], "all-hit-over-limit");
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let mut video_req = encode_request("video-allowed");
    video_req.modality = "video".into();
    video_req.mm_items = vec![img_a.into(), img_b.into()];
    let video = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(video_req, Duration::from_secs(5)).await }
    });
    let video_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(video_cmd["modality"], "video");
    assert_eq!(video_cmd["item_count"], 2);
    h.send_reply(json!({"sequence": video_cmd["sequence"], "result": {"released": true}}))
        .await;
    video.await.unwrap().unwrap();
}

#[tokio::test]
async fn partial_pre_decode_hit_budgets_cloned_miss_payload_and_falls_back_when_tight() {
    let observed_budget_on_entry = Arc::new(Mutex::new(Vec::<usize>::new()));
    let budget_ref: Arc<Mutex<Option<Arc<CpuBudget>>>> = Arc::new(Mutex::new(None));

    let entry_obs = observed_budget_on_entry.clone();
    let budget_obs = budget_ref.clone();
    let processor: EncoderProcessor = Arc::new(move |_, items, memory| {
        let entry_obs = entry_obs.clone();
        let budget_obs = budget_obs.clone();
        Box::pin(async move {
            let used_before = budget_obs
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .used
                .load(Ordering::Acquire);
            entry_obs.lock().unwrap().push(used_before);
            memory.reserve(64)?;
            let count = items.len();
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: vec![NativeBatchMeta {
                        pixel_dtype: "bfloat16".into(),
                        pixel_shape: vec![4 * count as u32, 1],
                        pixel_offset: 0,
                        pixel_nbytes: 8 * count,
                        grid_thw: vec![[1, 2, 2]; count],
                        placeholder_lengths: vec![4; count],
                        second_per_grid_ts: None,
                        second_per_grid_shape: Vec::new(),
                        video_timestamps: None,
                        item_hashes: vec!["aa".repeat(32); count],
                    }],
                    shm_name: None,
                    shm_nbytes: 0,
                    shm_guard: None,
                    inline_pixels: Some(Bytes::from(vec![0u8; 8 * count])),
                },
                embedding_tokens: 4 * count as u64,
            })
        })
    });

    // Budget fits the small miss clone (48 + 26 + 64 = 138 <= 256) but NOT a 320-byte inline miss.
    let mut cfg = test_config();
    cfg.max_control_bytes = 8192;
    cfg.max_cpu_work_bytes = Some(256);
    let mut h =
        EncoderHarness::start_with_config(cfg, true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
    *budget_ref.lock().unwrap() = Some(h.runtime.cpu_budget.clone());
    h.mark_ready().await;

    let img_a = "data:image/png;base64,AA==";
    let img_small = "data:image/png;base64,BB==";
    let img_mid = format!("data:image/png;base64,{}", "C".repeat(160));
    let img_large = format!("data:image/png;base64,{}", "D".repeat(320));
    let key_a = "11".repeat(32);

    let mut seed_req = encode_request("seed-budget");
    seed_req.mm_items = vec![img_a.into()];
    let seed = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(seed_req, Duration::from_secs(5)).await }
    });
    let seed_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    h.send_reply(json!({
        "sequence": seed_cmd["sequence"],
        "result": {"released": true, "cache_resident": [key_a]}
    }))
    .await;
    seed.await.unwrap().unwrap();
    assert_eq!(observed_budget_on_entry.lock().unwrap()[0], 0);

    let mut small_req = encode_request("partial-small-clone");
    small_req.mm_items = vec![img_a.into(), img_small.into()];
    let small = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(small_req, Duration::from_secs(5)).await }
    });
    let small_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(small_cmd["artifact_v2"]["kind"], "partial_cache_hit");
    let expected_clone_bytes = size_of::<EncoderMediaItem>() + img_small.len();
    assert_eq!(
        observed_budget_on_entry.lock().unwrap()[1],
        expected_clone_bytes,
        "cloned miss payload must be charged in cpu_budget while processor runs"
    );
    assert_eq!(
        h.runtime.cpu_budget.used.load(Ordering::Acquire),
        64,
        "clone reservation must be released as soon as processor returns"
    );
    h.send_reply(json!({"sequence": small_cmd["sequence"], "result": {"released": true}}))
        .await;
    small.await.unwrap().unwrap();
    assert_eq!(h.runtime.cpu_budget.used.load(Ordering::Acquire), 0);

    let mut mid_req = encode_request("partial-mid-clone-exhausts-processor");
    mid_req.mm_items = vec![img_a.into(), img_mid.clone()];
    let mid = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(mid_req, Duration::from_secs(5)).await }
    });
    let mid_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(mid_cmd["artifact_v2"]["kind"], "compact");
    let expected_mid_clone = size_of::<EncoderMediaItem>() + img_mid.len();
    assert_eq!(
        observed_budget_on_entry.lock().unwrap()[2],
        expected_mid_clone,
        "intermediate miss clone fits initially before clone + processor bytes exhaust cpu_budget"
    );
    assert_eq!(
        observed_budget_on_entry.lock().unwrap()[3],
        0,
        "clone-induced ResourceExhausted must release speculative reservations and retry zero-copy"
    );
    h.send_reply(json!({"sequence": mid_cmd["sequence"], "result": {"released": true}}))
        .await;
    mid.await.unwrap().unwrap();
    assert_eq!(h.runtime.cpu_budget.used.load(Ordering::Acquire), 0);

    let mut large_req = encode_request("partial-tight-fallback");
    large_req.mm_items = vec![img_a.into(), img_large];
    let large = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(large_req, Duration::from_secs(5)).await }
    });
    let large_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(large_cmd["artifact_v2"]["kind"], "compact");
    assert_eq!(
        observed_budget_on_entry.lock().unwrap()[4],
        0,
        "fallback path moves items without duplicating them"
    );
    h.send_reply(json!({"sequence": large_cmd["sequence"], "result": {"released": true}}))
        .await;
    large.await.unwrap().unwrap();
    assert_eq!(h.runtime.cpu_budget.used.load(Ordering::Acquire), 0);
}

#[tokio::test]
async fn finish_processor_aborts_before_invoking_processor_when_cancelled_or_expired() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_proc = calls.clone();
    let processor: EncoderProcessor = Arc::new(move |_, _, _| {
        calls_proc.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Err(Status::internal("processor must not run")) })
    });

    let mut cfg = test_config();
    cfg.max_cpu = 1;
    cfg.max_cpu_work_bytes = Some(256);
    let h =
        EncoderHarness::start_with_config(cfg, true, CANCEL_RECEIPT_GRACE, Some(processor)).await;

    let (cancel_tx, _) = watch::channel(true);
    let cancelled_owner = EncodeOwner {
        deadline: Instant::now() + Duration::from_secs(5),
        cancel: cancel_tx,
        result: watch::channel(None).0,
        running: AtomicBool::new(false),
        queued_control_bytes: AtomicUsize::new(0),
    };
    let clone_guard = h.runtime.cpu_memory();
    clone_guard.reserve(64).unwrap();
    let memory = h.runtime.cpu_memory();
    let cpu = h.runtime.cpu.clone().acquire_owned().await.unwrap();
    let cancel_err = h
        .runtime
        .finish_processor(
            cpu,
            EncoderModality::Image,
            Vec::new(),
            Some(clone_guard),
            &memory,
            false,
            &cancelled_owner,
        )
        .await
        .err()
        .unwrap();
    assert_eq!(cancel_err.code(), tonic::Code::Cancelled);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(h.runtime.cpu.available_permits(), 1);
    assert_eq!(h.runtime.cpu_budget.used.load(Ordering::Acquire), 0);

    let expired_owner = EncodeOwner {
        deadline: Instant::now(),
        cancel: watch::channel(false).0,
        result: watch::channel(None).0,
        running: AtomicBool::new(false),
        queued_control_bytes: AtomicUsize::new(0),
    };
    let clone_guard = h.runtime.cpu_memory();
    clone_guard.reserve(64).unwrap();
    let cpu = h.runtime.cpu.clone().acquire_owned().await.unwrap();
    let expired_err = h
        .runtime
        .finish_processor(
            cpu,
            EncoderModality::Image,
            Vec::new(),
            Some(clone_guard),
            &memory,
            false,
            &expired_owner,
        )
        .await
        .err()
        .unwrap();
    assert_eq!(expired_err.code(), tonic::Code::DeadlineExceeded);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(h.runtime.cpu.available_permits(), 1);
    assert_eq!(h.runtime.cpu_budget.used.load(Ordering::Acquire), 0);
}

#[tokio::test]
async fn partial_pre_decode_hit_is_gated_by_partial_cache_hit_capability() {
    let seen_urls = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let seen_proc = seen_urls.clone();
    let processor: EncoderProcessor = Arc::new(move |_, items, _| {
        seen_proc
            .lock()
            .unwrap()
            .push(items.iter().map(|i| i.url.clone()).collect());
        Box::pin(async move {
            let count = items.len();
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: vec![NativeBatchMeta {
                        pixel_dtype: "bfloat16".into(),
                        pixel_shape: vec![4 * count as u32, 1],
                        pixel_offset: 0,
                        pixel_nbytes: 8 * count,
                        grid_thw: vec![[1, 2, 2]; count],
                        placeholder_lengths: vec![4; count],
                        second_per_grid_ts: None,
                        second_per_grid_shape: Vec::new(),
                        video_timestamps: None,
                        item_hashes: vec!["aa".repeat(32); count],
                    }],
                    shm_name: None,
                    shm_nbytes: 0,
                    shm_guard: None,
                    inline_pixels: Some(Bytes::from(vec![0u8; 8 * count])),
                },
                embedding_tokens: 4 * count as u64,
            })
        })
    });

    let mut cfg = test_config();
    cfg.partial_cache_hit = false;
    let mut h =
        EncoderHarness::start_with_config(cfg, true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
    h.mark_ready().await;

    let img_a = "data:image/png;base64,AA==";
    let img_b = "data:image/png;base64,BB==";
    let key_a = "11".repeat(32);

    let mut seed_req = encode_request("seed-cap");
    seed_req.mm_items = vec![img_a.into()];
    let seed = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(seed_req, Duration::from_secs(5)).await }
    });
    let seed_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    h.send_reply(json!({
        "sequence": seed_cmd["sequence"],
        "result": {"released": true, "cache_resident": [key_a]}
    }))
    .await;
    seed.await.unwrap().unwrap();

    let mut all_hit_req = encode_request("all-hit-cap");
    all_hit_req.mm_items = vec![img_a.into()];
    let all_hit = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(all_hit_req, Duration::from_secs(5)).await }
    });
    let all_hit_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(all_hit_cmd["artifact_v2"]["kind"], "cache_hit");
    h.send_reply(json!({"sequence": all_hit_cmd["sequence"], "result": {"released": true}}))
        .await;
    all_hit.await.unwrap().unwrap();

    let mut mixed_req = encode_request("mixed-cap-off");
    mixed_req.mm_items = vec![img_a.into(), img_b.into()];
    let mixed = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(mixed_req, Duration::from_secs(5)).await }
    });
    let mixed_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(mixed_cmd["artifact_v2"]["kind"], "compact");
    assert_eq!(
        seen_urls.lock().unwrap().last().unwrap(),
        &vec![img_a.to_owned(), img_b.to_owned()]
    );
    h.send_reply(json!({"sequence": mixed_cmd["sequence"], "result": {"released": true}}))
        .await;
    mixed.await.unwrap().unwrap();
}

#[tokio::test]
async fn encoder_server_exposes_standard_grpc_health_service() {
    use tonic::server::NamedService;
    use tonic_health::pb::{
        health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
    };

    assert_eq!(
        super::super::SERVICE_NAME,
        sg::sglang_scheduler_server::SglangSchedulerServer::<EncoderService>::NAME
    );
    assert_eq!(
        super::super::ENCODER_SERVICE_NAME,
        ep::sglang_encoder_server::SglangEncoderServer::<EncoderService>::NAME
    );

    let dir = tempfile::tempdir().unwrap();
    let commands = format!("ipc://{}/commands.sock", dir.path().display());
    let events = format!("ipc://{}/events.sock", dir.path().display());
    let config = EncoderConfig {
        control_listen: "127.0.0.1:0".into(),
        native_commands: commands,
        native_events: events.clone(),
        ..test_config()
    };
    let processor = counting_compact_processor(Arc::new(AtomicUsize::new(0)));
    let server = EncoderServer::start(config, processor).unwrap();
    let address = server.thread.address().to_string();
    let mut client = HealthClient::new(crate::testing::grpc_channel(address.clone()).await);
    let services = [
        "",
        super::super::SERVICE_NAME,
        super::super::ENCODER_SERVICE_NAME,
    ];

    for service in services {
        let status = client
            .check(HealthCheckRequest {
                service: service.into(),
            })
            .await
            .unwrap()
            .into_inner()
            .status;
        assert_eq!(
            status,
            ServingStatus::NotServing as i32,
            "before ready handshake, {service:?} must be NOT_SERVING"
        );
    }

    let err = client
        .check(HealthCheckRequest {
            service: "unknown.Service".into(),
        })
        .await
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::NotFound);

    let probe_channel = smg_grpc_client::connect_channel(&format!("grpc://{address}"))
        .await
        .unwrap();
    let instance_id = probe_channel
        .probe_instance_id()
        .await
        .unwrap()
        .expect("health check must carry smg-instance-id");
    assert_eq!(instance_id.len(), 32);

    let mut push = PushSocket::new();
    push.connect(&events).await.unwrap();
    push.send(ZmqMessage::from(Bytes::from(
        serde_json::to_vec(&json!({"ready": true})).unwrap(),
    )))
    .await
    .unwrap();

    let deadline = Instant::now() + Duration::from_secs(2);
    while !server.runtime.ready() {
        assert!(
            Instant::now() < deadline,
            "encoder runtime did not become ready"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    for service in services {
        let status = client
            .check(HealthCheckRequest {
                service: service.into(),
            })
            .await
            .unwrap()
            .into_inner()
            .status;
        assert_eq!(
            status,
            ServingStatus::Serving as i32,
            "once ready, {service:?} must be SERVING"
        );
    }
    assert_eq!(
        probe_channel.probe_instance_id().await.unwrap().as_deref(),
        Some(instance_id.as_str()),
        "smg-instance-id must stay stable across readiness transitions"
    );
    drop(probe_channel);

    let mut watch = client
        .watch(HealthCheckRequest {
            service: String::new(),
        })
        .await
        .unwrap()
        .into_inner();
    let initial = tokio::time::timeout(Duration::from_secs(2), watch.message())
        .await
        .expect("timed out waiting for initial watch update")
        .unwrap()
        .expect("initial watch message");
    assert_eq!(initial.status, ServingStatus::Serving as i32);

    server.drain();
    let drained = tokio::time::timeout(Duration::from_secs(2), watch.message())
        .await
        .expect("timed out waiting for NOT_SERVING watch update")
        .unwrap()
        .expect("drained watch message");
    assert_eq!(drained.status, ServingStatus::NotServing as i32);
    drop(watch);

    for service in services {
        let status = client
            .check(HealthCheckRequest {
                service: service.into(),
            })
            .await
            .unwrap()
            .into_inner()
            .status;
        assert_eq!(
            status,
            ServingStatus::NotServing as i32,
            "while draining, {service:?} must return NOT_SERVING"
        );
    }

    server.stop(Duration::from_secs(2)).unwrap();
}

#[tokio::test]
async fn frame_execute_command_enforces_exact_wire_limit_and_embeds_sequence() {
    let base_cmd = || {
        json!({
            "operation": "execute",
            "rid": "exact-wire",
            "prefill_host": "127.0.0.1",
            "remaining_ms": 5000,
            "image_count": 1,
        })
    };
    let mut expected_obj = base_cmd();
    expected_obj
        .as_object_mut()
        .unwrap()
        .insert("sequence".into(), json!(7u64));
    let exact_bytes = serde_json::to_vec(&expected_obj).unwrap();

    let mut cfg = test_config();
    cfg.max_control_bytes = exact_bytes.len();
    let h = EncoderHarness::start_with_config(cfg, true, CANCEL_RECEIPT_GRACE, None).await;

    let framed = h
        .runtime
        .frame_execute_command("exact-wire", base_cmd(), 7, None)
        .expect("exact max_control_bytes boundary must succeed without fudge headroom");
    assert_eq!(framed.as_ref(), exact_bytes.as_slice());

    let traced_only = BTreeMap::from([(
        "traceparent".to_string(),
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".to_string(),
    )]);
    let mut with_traceparent = expected_obj.clone();
    with_traceparent
        .as_object_mut()
        .unwrap()
        .insert("trace_headers".into(), json!(&traced_only));
    let with_traceparent_len = serde_json::to_vec(&with_traceparent).unwrap().len();

    let mut trim_cfg = test_config();
    trim_cfg.max_control_bytes = with_traceparent_len;
    let trim_h =
        EncoderHarness::start_with_config(trim_cfg, true, CANCEL_RECEIPT_GRACE, None).await;
    let both_headers = BTreeMap::from([
        (
            "traceparent".to_string(),
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".to_string(),
        ),
        ("tracestate".to_string(), "vendor=overflow".to_string()),
    ]);
    let trimmed = trim_h
        .runtime
        .frame_execute_command("exact-wire", base_cmd(), 7, Some(&both_headers))
        .expect("tracestate must trim to exact traceparent wire budget");
    let trimmed_val: Value = serde_json::from_slice(&trimmed).unwrap();
    assert_eq!(trimmed_val["sequence"], 7);
    assert_eq!(trimmed_val["trace_headers"], json!(&traced_only));

    let dropped = h
        .runtime
        .frame_execute_command("exact-wire", base_cmd(), 7, Some(&both_headers))
        .expect("trace_headers must drop completely when even traceparent exceeds budget");
    assert_eq!(dropped.as_ref(), exact_bytes.as_slice());

    let expect_not_sent = |err: NativeCallError| match err {
        NativeCallError::NotSent(status) => status,
        NativeCallError::Ambiguous(status) => {
            panic!("framing failure must be NotSent so encoder is not quarantined: {status}")
        }
    };

    let mut tight_cfg = test_config();
    tight_cfg.max_control_bytes = exact_bytes.len() - 1;
    let tight_h =
        EncoderHarness::start_with_config(tight_cfg, true, CANCEL_RECEIPT_GRACE, None).await;
    let oversize_err = expect_not_sent(
        tight_h
            .runtime
            .frame_execute_command("exact-wire", base_cmd(), 7, None)
            .unwrap_err(),
    );
    assert_eq!(oversize_err.code(), tonic::Code::InvalidArgument);
    assert!(oversize_err.message().contains("max_control_bytes"));

    let tracestate_only = BTreeMap::from([("tracestate".to_string(), "vendor=a".to_string())]);
    let oversize_trace_err = expect_not_sent(
        tight_h
            .runtime
            .frame_execute_command("exact-wire", base_cmd(), 7, Some(&tracestate_only))
            .unwrap_err(),
    );
    assert_eq!(oversize_trace_err.code(), tonic::Code::InvalidArgument);

    let non_obj_err = expect_not_sent(
        h.runtime
            .frame_execute_command("exact-wire", json!([]), 7, None)
            .unwrap_err(),
    );
    assert_eq!(non_obj_err.code(), tonic::Code::Internal);
}

#[tokio::test]
async fn encoder_server_advertises_tuned_http2_windows_and_frame_size() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config();
    cfg.control_listen = "127.0.0.1:0".into();
    cfg.native_commands = format!("ipc://{}", dir.path().join("cmd.ipc").display());
    cfg.native_events = format!("ipc://{}", dir.path().join("evt.ipc").display());
    cfg.max_control_bytes = 64 * 1024;
    let processor = counting_compact_processor(Arc::new(AtomicUsize::new(0)));
    let server = EncoderServer::start(cfg, processor).unwrap();

    let mut stream = tokio::net::TcpStream::connect(server.thread.address())
        .await
        .unwrap();
    // HTTP/2 client connection preface followed by an empty client SETTINGS frame.
    let mut preface = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n".to_vec();
    preface.extend_from_slice(&[0, 0, 0, 0x04, 0x00, 0, 0, 0, 0]);
    stream.write_all(&preface).await.unwrap();

    let mut initial_stream_window = None;
    let mut max_frame_size = None;
    let mut conn_window_increment = None;
    tokio::time::timeout(Duration::from_secs(2), async {
        while initial_stream_window.is_none()
            || max_frame_size.is_none()
            || conn_window_increment.is_none()
        {
            let mut header = [0u8; 9];
            stream.read_exact(&mut header).await.unwrap();
            let len =
                ((header[0] as usize) << 16) | ((header[1] as usize) << 8) | header[2] as usize;
            let frame_type = header[3];
            let flags = header[4];
            let stream_id =
                u32::from_be_bytes([header[5], header[6], header[7], header[8]]) & 0x7fff_ffff;
            let mut payload = vec![0u8; len];
            stream.read_exact(&mut payload).await.unwrap();
            match (frame_type, flags, stream_id) {
                (0x04, 0x00, 0) => {
                    for chunk in payload.as_chunks::<6>().0 {
                        let id = u16::from_be_bytes([chunk[0], chunk[1]]);
                        let val = u32::from_be_bytes([chunk[2], chunk[3], chunk[4], chunk[5]]);
                        match id {
                            0x0004 => initial_stream_window = Some(val),
                            0x0005 => max_frame_size = Some(val),
                            _ => {}
                        }
                    }
                }
                (0x08, _, 0) if payload.len() == 4 => {
                    conn_window_increment = Some(u32::from_be_bytes([
                        payload[0], payload[1], payload[2], payload[3],
                    ]));
                }
                _ => {}
            }
        }
    })
    .await
    .expect("encoder server must advertise tuned HTTP/2 SETTINGS and connection WINDOW_UPDATE");

    assert_eq!(initial_stream_window, Some(16 * 1024 * 1024));
    assert_eq!(max_frame_size, Some(1024 * 1024));
    assert_eq!(conn_window_increment, Some(64 * 1024 * 1024 - 65_535));

    drop(stream);
    server.stop(Duration::from_secs(2)).unwrap();
}

#[tokio::test]
async fn plain_ready_handshake_keeps_legacy_peer_ready_without_heartbeat() {
    let hb = HeartbeatConfig {
        interval: Duration::from_millis(25),
        timeout: Duration::from_millis(50),
    };
    let mut h =
        EncoderHarness::start_with_heartbeat(test_config(), true, CANCEL_RECEIPT_GRACE, None, hb)
            .await;
    h.mark_ready().await;

    tokio::time::sleep(Duration::from_millis(120)).await;
    assert!(
        h.runtime.ready(),
        "plain ready handshake must stay ready without heartbeat pings"
    );
    let pull = h.pull.as_mut().unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(50), pull.recv())
            .await
            .is_err(),
        "plain ready handshake must not emit ping frames"
    );
}

#[tokio::test]
async fn heartbeat_detects_idle_wedge_and_recovers_without_poisoning_inflight() {
    let dir = tempfile::tempdir().unwrap();
    let bad_cmd = format!("ipc://{}/bad_cmd.sock", dir.path().display());
    let bad_evt = format!("ipc://{}/bad_evt.sock", dir.path().display());
    let bad_err = NativeEncoderLink::bind_with_heartbeat(
        &bad_cmd,
        &bad_evt,
        4,
        HeartbeatConfig {
            interval: Duration::ZERO,
            timeout: Duration::from_millis(50),
        },
    )
    .await
    .err()
    .expect("zero heartbeat interval must fail");
    assert_eq!(bad_err.code(), tonic::Code::InvalidArgument);

    let hb = HeartbeatConfig {
        interval: Duration::from_millis(30),
        timeout: Duration::from_millis(200),
    };
    let mut h =
        EncoderHarness::start_with_heartbeat(test_config(), true, CANCEL_RECEIPT_GRACE, None, hb)
            .await;
    h.send_reply(json!({"ready": true, "heartbeat": true}))
        .await;
    h.wait_for(|| h.runtime.ready()).await;
    assert!(h.runtime.ready());

    // Healthy idle ping/pong keeps the link ready.
    let ping = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(ping["operation"], "ping");
    let ping_seq = ping["sequence"].as_u64().unwrap();
    assert!(ping_seq >= 1);
    h.send_reply(json!({"sequence": ping_seq, "result": {"pong": true}}))
        .await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(h.runtime.ready());

    // While an execute is in flight past interval + timeout, idle liveness does not falsely trip.
    let runtime = h.runtime.clone();
    let inflight = tokio::spawn(async move {
        runtime
            .encode(encode_request("inflight-hb"), Duration::from_secs(5))
            .await
    });
    let exec_cmd = loop {
        let cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
        if cmd["operation"] == "execute" {
            break cmd;
        }
        assert_eq!(cmd["operation"], "ping");
        h.send_reply(json!({
            "sequence": cmd["sequence"].as_u64().unwrap(),
            "result": {"pong": true},
        }))
        .await;
    };
    let exec_seq = exec_cmd["sequence"].as_u64().unwrap();
    tokio::time::sleep(Duration::from_millis(280)).await;
    assert!(
        h.runtime.ready(),
        "in-flight execute must suppress idle liveness NOT_SERVING flip"
    );
    h.send_reply(json!({"sequence": exec_seq, "result": {"released": true}}))
        .await;
    tokio::time::timeout(Duration::from_secs(2), inflight)
        .await
        .expect("in-flight execute must finish")
        .unwrap()
        .expect("in-flight execute must succeed");

    // An execute dispatched AFTER an unanswered idle ping must not cancel that ping's timeout.
    let unanswered_ping = loop {
        let cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
        if cmd["operation"] == "ping" {
            break cmd;
        }
    };
    let post_ping_rt = h.runtime.clone();
    let post_ping_encode = tokio::spawn(async move {
        post_ping_rt
            .encode(encode_request("after-ping-hb"), Duration::from_secs(5))
            .await
    });
    let post_exec = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(post_exec["operation"], "execute");
    let post_exec_seq = post_exec["sequence"].as_u64().unwrap();
    let unanswered_ping_seq = unanswered_ping["sequence"].as_u64().unwrap();
    assert!(post_exec_seq > unanswered_ping_seq);
    h.wait_for(|| h.runtime.native.state.has_dispatched_pending())
        .await;
    assert!(
        h.runtime.ready(),
        "runtime must still be ready when the post-ping execute is dispatched"
    );
    assert!(
        h.runtime.native.state.has_dispatched_pending(),
        "post-ping execute must already be dispatched before the ping deadline expires"
    );
    assert!(
        !h.runtime
            .native
            .state
            .has_dispatched_pending_before_ping(unanswered_ping_seq),
        "execute dispatched after the ping must not be treated as predating it"
    );
    h.wait_for(|| !h.runtime.ready()).await;
    assert!(
        !h.runtime.ready(),
        "encode dispatched after an unanswered ping must not mask idle liveness timeout"
    );
    assert!(
        h.runtime.fatal_error().is_none(),
        "missed pong must not poison fatal_error"
    );
    let rejected = h
        .runtime
        .encode(
            encode_request("rejected-while-wedged"),
            Duration::from_secs(1),
        )
        .await
        .unwrap_err();
    assert_eq!(rejected.code(), tonic::Code::Unavailable);

    // Completing the post-ping execute succeeds and restores liveness immediately.
    h.send_reply(json!({"sequence": post_exec_seq, "result": {"released": true}}))
        .await;
    tokio::time::timeout(Duration::from_secs(2), post_ping_encode)
        .await
        .expect("post-ping execute must finish")
        .unwrap()
        .expect("post-ping execute must succeed despite ping timeout");
    h.wait_for(|| h.runtime.ready()).await;
    assert!(
        h.runtime.ready(),
        "peer reply must immediately restore EncoderRuntime::ready"
    );

    // Malformed, unmatched, and unknown-sequence pong frames are deterministically rejected.
    assert_eq!(
        h.runtime
            .native
            .state
            .receive(ZmqMessage::from(Bytes::from_static(b"{}")))
            .unwrap(),
        ReceiveOutcome::Ignored
    );
    assert_eq!(
        h.runtime
            .native
            .state
            .receive(ZmqMessage::from(Bytes::from_static(
                br#"{"sequence":999,"result":{}}"#
            )))
            .unwrap(),
        ReceiveOutcome::Ignored
    );
    assert_eq!(
        h.runtime
            .native
            .state
            .receive(ZmqMessage::from(Bytes::from_static(
                br#"{"sequence":999,"error":"boom","result":{"pong":true}}"#
            )))
            .unwrap(),
        ReceiveOutcome::Ignored
    );
    assert_eq!(
        h.runtime
            .native
            .state
            .receive(ZmqMessage::from(Bytes::from_static(
                br#"{"sequence":999,"result":{"pong":true}}"#
            )))
            .unwrap(),
        ReceiveOutcome::Pong(999)
    );
    let mut tracked = VecDeque::from([10, 20, 30]);
    assert!(!accept_pong(&mut tracked, 999));
    assert_eq!(tracked, VecDeque::from([10, 20, 30]));
    assert!(accept_pong(&mut tracked, 20));
    assert_eq!(tracked, VecDeque::from([30]));
    assert!(!accept_pong(&mut tracked, 10));
    assert!(!accept_pong(&mut tracked, 20));
    assert!(accept_pong(&mut tracked, 30));
    assert!(tracked.is_empty());

    // Idle wedge again -> recovery via a valid pong matching a sent ping.
    let _missed = loop {
        let cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
        if cmd["operation"] == "ping" {
            break cmd;
        }
    };
    h.wait_for(|| !h.runtime.ready()).await;
    assert!(!h.runtime.ready());
    let recovery_ping = loop {
        let cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
        if cmd["operation"] == "ping" {
            break cmd;
        }
    };
    h.send_reply(json!({
        "sequence": recovery_ping["sequence"].as_u64().unwrap(),
        "result": {"pong": true},
    }))
    .await;
    h.wait_for(|| h.runtime.ready()).await;
    assert!(
        h.runtime.ready(),
        "resumed pong must recover EncoderRuntime::ready"
    );

    // A terminal IPC error with empty pending surfaces through fatal_error() so launchers exit.
    h.push
        .send(ZmqMessage::from(Bytes::from_static(b"not-valid-json")))
        .await
        .unwrap();
    h.wait_for(|| h.runtime.fatal_error().is_some()).await;
    assert!(!h.runtime.ready());
    assert!(
        h.runtime.fatal_error().is_some(),
        "terminal IPC error with empty pending must surface via fatal_error()"
    );
}

#[tokio::test]
async fn writer_dispatch_order_handles_inverted_sequence_allocation() {
    let mut h = EncoderHarness::start(true, CANCEL_RECEIPT_GRACE, None).await;
    h.mark_ready().await;

    // Inverted allocation vs enqueue order: execute obtains a higher sequence than ping yet
    // enters the writer channel first and is dispatched ahead of ping.
    let ping_seq = h.runtime.native.next_sequence();
    let exec_seq = h.runtime.native.next_sequence();
    assert!(exec_seq > ping_seq);
    let exec_header = Bytes::from(
        serde_json::to_vec(&json!({
            "operation": "execute",
            "rid": "inverted-order",
            "sequence": exec_seq,
        }))
        .unwrap(),
    );
    let (pending_exec, _exec_rx) = h
        .runtime
        .native
        .enqueue(exec_seq, exec_header, None)
        .await
        .expect("enqueue execute ahead of lower-seq ping");
    h.runtime
        .native
        .commands
        .send((
            CommandKind::Ping(ping_seq),
            ZmqMessage::from(Bytes::from(format!(
                r#"{{"operation":"ping","sequence":{ping_seq}}}"#
            ))),
        ))
        .await
        .unwrap();
    let got_exec = recv_cmd(h.pull.as_mut().unwrap()).await;
    let got_ping = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(got_exec["sequence"].as_u64(), Some(exec_seq));
    assert_eq!(got_ping["sequence"].as_u64(), Some(ping_seq));
    h.wait_for(|| {
        let ledger = h.runtime.native.state.pending.lock().unwrap();
        ledger
            .entries
            .get(&exec_seq)
            .and_then(|e| e.dispatch_order)
            .is_some()
            && ledger
                .last_ping_dispatch
                .is_some_and(|(seq, _)| seq == ping_seq)
    })
    .await;
    {
        let ledger = h.runtime.native.state.pending.lock().unwrap();
        let exec_order = ledger.entries.get(&exec_seq).and_then(|e| e.dispatch_order);
        let ping_dispatch = ledger.last_ping_dispatch;
        assert!(
            exec_order.is_some(),
            "execute dispatch order must be recorded"
        );
        assert!(
            ping_dispatch.is_some_and(|(seq, _)| seq == ping_seq),
            "ping dispatch order must be recorded"
        );
    }
    assert!(
        h.runtime
            .native
            .state
            .has_dispatched_pending_before_ping(ping_seq),
        "higher-sequence execute dispatched ahead of lower-sequence ping must suppress timeout"
    );
    drop(pending_exec);

    // Reverse inversion: execute obtains a lower sequence than ping2 yet is dispatched behind it.
    let exec2_seq = h.runtime.native.next_sequence();
    let ping2_seq = h.runtime.native.next_sequence();
    assert!(exec2_seq < ping2_seq);
    h.runtime
        .native
        .commands
        .send((
            CommandKind::Ping(ping2_seq),
            ZmqMessage::from(Bytes::from(format!(
                r#"{{"operation":"ping","sequence":{ping2_seq}}}"#
            ))),
        ))
        .await
        .unwrap();
    let exec2_header = Bytes::from(
        serde_json::to_vec(&json!({
            "operation": "execute",
            "rid": "post-ping-order",
            "sequence": exec2_seq,
        }))
        .unwrap(),
    );
    let (_pending_exec2, _exec2_rx) = h
        .runtime
        .native
        .enqueue(exec2_seq, exec2_header, None)
        .await
        .expect("enqueue execute behind ping");
    let got_ping2 = recv_cmd(h.pull.as_mut().unwrap()).await;
    let got_exec2 = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(got_ping2["sequence"].as_u64(), Some(ping2_seq));
    assert_eq!(got_exec2["sequence"].as_u64(), Some(exec2_seq));
    h.wait_for(|| {
        let ledger = h.runtime.native.state.pending.lock().unwrap();
        ledger
            .last_ping_dispatch
            .is_some_and(|(seq, _)| seq == ping2_seq)
            && ledger
                .entries
                .get(&exec2_seq)
                .and_then(|e| e.dispatch_order)
                .is_some()
    })
    .await;
    {
        let ledger = h.runtime.native.state.pending.lock().unwrap();
        assert!(
            ledger
                .last_ping_dispatch
                .is_some_and(|(seq, _)| seq == ping2_seq),
            "second ping dispatch order must be recorded"
        );
        assert!(
            ledger
                .entries
                .get(&exec2_seq)
                .and_then(|e| e.dispatch_order)
                .is_some(),
            "second execute dispatch order must be recorded"
        );
    }
    assert!(
        !h.runtime
            .native
            .state
            .has_dispatched_pending_before_ping(ping2_seq),
        "execute dispatched behind ping must not suppress ping timeout"
    );
}

#[tokio::test]
async fn dropped_ping_followed_by_reconnected_execute_still_times_out() {
    let hb = HeartbeatConfig {
        interval: Duration::from_millis(30),
        // Must outlast the real-clock steps before the pause below: the connect to a new socket file
        // can wait hundreds of milliseconds for the filesystem.
        timeout: Duration::from_secs(60),
    };
    let mut h =
        EncoderHarness::start_with_heartbeat(test_config(), false, CANCEL_RECEIPT_GRACE, None, hb)
            .await;
    h.send_reply(json!({"ready": true, "heartbeat": true}))
        .await;
    h.wait_for(|| h.runtime.ready()).await;
    assert!(h.runtime.ready());

    // Wait for the single writer to dequeue the idle ping (with no PULL peer connected).
    h.wait_for(|| {
        h.runtime
            .native
            .state
            .pending
            .lock()
            .unwrap()
            .last_ping_dispatch
            .is_some()
    })
    .await;
    let dropped_ping_seq = h
        .runtime
        .native
        .state
        .pending
        .lock()
        .unwrap()
        .last_ping_dispatch
        .expect("writer must record ping dispatch order on dequeue")
        .0;

    // A sentinel execute queued behind the ping returns NotSent only after the single FIFO writer
    // has exhausted ReturnToSender retries for the dropped ping.
    let sentinel_seq = h.runtime.native.next_sequence();
    let sentinel_header = Bytes::from(
        serde_json::to_vec(&json!({
            "operation": "execute",
            "rid": "sentinel-unsent",
            "sequence": sentinel_seq,
        }))
        .unwrap(),
    );
    let (_pending_sentinel, sentinel_rx) = h
        .runtime
        .native
        .enqueue(sentinel_seq, sentinel_header, None)
        .await
        .expect("enqueue sentinel");
    let sentinel_err = tokio::time::timeout(Duration::from_secs(2), sentinel_rx)
        .await
        .expect("sentinel must finish")
        .expect("sentinel reply channel")
        .expect_err("sentinel must fail without PULL peer");
    assert!(
        matches!(sentinel_err, NativeCallError::NotSent(_)),
        "expected NotSent for sentinel, got {sentinel_err:?}"
    );
    assert!(
        h.runtime.ready(),
        "ready must remain true before the dropped ping deadline"
    );

    // Reconnect PULL before the dropped ping's deadline and dispatch a new execute.
    let mut pull = PullSocket::new();
    pull.connect(&h.commands_endpoint).await.unwrap();
    let exec_seq = h.runtime.native.next_sequence();
    let exec_header = Bytes::from(
        serde_json::to_vec(&json!({
            "operation": "execute",
            "rid": "after-reconnect",
            "sequence": exec_seq,
        }))
        .unwrap(),
    );
    let (_pending_exec, _exec_rx) = h
        .runtime
        .native
        .enqueue(exec_seq, exec_header, None)
        .await
        .expect("enqueue execute after reconnect");
    let got_exec = recv_cmd(&mut pull).await;
    assert_eq!(got_exec["operation"], "execute");
    assert_eq!(got_exec["sequence"].as_u64(), Some(exec_seq));

    h.wait_for(|| {
        h.runtime
            .native
            .state
            .pending
            .lock()
            .unwrap()
            .entries
            .get(&exec_seq)
            .and_then(|e| e.dispatch_order)
            .is_some()
    })
    .await;
    assert!(
        h.runtime
            .native
            .state
            .pending
            .lock()
            .unwrap()
            .entries
            .get(&exec_seq)
            .and_then(|e| e.dispatch_order)
            .is_some(),
        "post-reconnect execute dispatch order must be recorded"
    );
    assert!(
        h.runtime.ready(),
        "ready must still be true when the post-reconnect execute enters flight"
    );
    assert!(
        !h.runtime
            .native
            .state
            .has_dispatched_pending_before_ping(dropped_ping_seq),
        "execute dispatched after a dropped ping must not count as preceding it"
    );

    tokio::time::pause();
    tokio::time::sleep(hb.timeout).await;
    assert!(
        !h.runtime.ready(),
        "reconnected execute must not mask the dropped heartbeat timeout"
    );
}

#[tokio::test]
async fn overlapping_unsent_encodes_without_pull_peer_do_not_mask_idle_liveness() {
    let mut cfg = test_config();
    cfg.execution_capacity = 2;
    let hb = HeartbeatConfig {
        interval: Duration::from_millis(30),
        timeout: Duration::from_millis(200),
    };
    // No PULL peer is connected, so every execute fails with NotSent (~95ms each).
    let mut h =
        EncoderHarness::start_with_heartbeat(cfg, false, CANCEL_RECEIPT_GRACE, None, hb).await;
    h.send_reply(json!({"ready": true, "heartbeat": true}))
        .await;
    h.wait_for(|| h.runtime.ready()).await;
    assert!(h.runtime.ready());

    // Run two staggered continuous callers so two undispatched waiters overlap while probing runs.
    let spawn_caller = |rt: Arc<EncoderRuntime>, prefix: &'static str, delay: Duration| {
        tokio::spawn(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            let mut statuses = Vec::new();
            let mut idx = 0u64;
            while rt.ready() && idx < 40 {
                let mut req = encode_request(&format!("{prefix}-{idx}"));
                req.mm_items = vec![format!("data:image/png;base64,{prefix}-{idx}")];
                let err = rt
                    .encode(req, Duration::from_secs(2))
                    .await
                    .expect_err("encode without PULL peer must fail");
                statuses.push(err);
                idx += 1;
            }
            statuses
        })
    };
    let c1 = spawn_caller(h.runtime.clone(), "unsent-a", Duration::ZERO);
    let c2 = spawn_caller(h.runtime.clone(), "unsent-b", Duration::from_millis(45));

    let mut overlap_observed = false;
    let mut dropped_while_pending = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while h.runtime.ready() {
        assert!(
            Instant::now() < deadline,
            "overlapping unsent encodes must not mask a disconnected encoder from idle liveness"
        );
        let pending_len = h.runtime.native.state.pending.lock().unwrap().entries.len();
        if pending_len >= 2 {
            assert!(
                !h.runtime.native.state.has_dispatched_pending(),
                "unsent encodes without PULL peer must never be marked dispatched"
            );
            overlap_observed = true;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
        if !h.runtime.ready()
            && !h
                .runtime
                .native
                .state
                .pending
                .lock()
                .unwrap()
                .entries
                .is_empty()
        {
            dropped_while_pending = true;
        }
    }

    let (s1, s2) = tokio::time::timeout(Duration::from_secs(2), async {
        (c1.await.unwrap(), c2.await.unwrap())
    })
    .await
    .expect("callers must exit promptly after liveness drops");
    let mut disconnected_errors = 0usize;
    for status in s1.into_iter().chain(s2) {
        assert_eq!(status.code(), tonic::Code::Unavailable);
        if status
            .message()
            .contains("native encoder IPC peer not connected")
        {
            disconnected_errors += 1;
        } else {
            assert!(
                status.message().contains("encoder is not ready"),
                "unexpected error status: {status}"
            );
        }
    }
    assert!(
        overlap_observed,
        "test must observe two overlapping undispatched waiters in pending"
    );
    assert!(
        dropped_while_pending,
        "liveness must drop while at least one undispatched waiter remains pending"
    );
    assert!(
        disconnected_errors >= 2,
        "expected >=2 disconnected-peer NotSent errors, got {disconnected_errors}"
    );
    assert!(!h.runtime.ready());
    assert!(
        h.runtime.fatal_error().is_none(),
        "disconnected-peer NotSent retries and ping timeout must not poison fatal_error"
    );
}

#[tokio::test]
async fn encoder_server_health_transitions_on_heartbeat_loss_and_recovery() {
    use sg::sglang_scheduler_client::SglangSchedulerClient;
    use tonic_health::pb::{
        health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
    };

    let dir = tempfile::tempdir().unwrap();
    let commands = format!("ipc://{}/commands.sock", dir.path().display());
    let events = format!("ipc://{}/events.sock", dir.path().display());
    let config = EncoderConfig {
        control_listen: "127.0.0.1:0".into(),
        native_commands: commands.clone(),
        native_events: events.clone(),
        ..test_config()
    };
    let hb = HeartbeatConfig {
        interval: Duration::from_millis(350),
        timeout: Duration::from_millis(150),
    };
    let processor = counting_compact_processor(Arc::new(AtomicUsize::new(0)));
    let server = EncoderServer::start_with_heartbeat(config, processor, hb).unwrap();
    let address = server.thread.address().to_string();
    let channel = crate::testing::grpc_channel(address).await;
    let mut health = HealthClient::new(channel.clone());
    let mut scheduler = SglangSchedulerClient::new(channel);
    let services = [
        "",
        super::super::SERVICE_NAME,
        super::super::ENCODER_SERVICE_NAME,
    ];

    let mut pull = PullSocket::new();
    pull.connect(&commands).await.unwrap();
    let mut push = PushSocket::new();
    push.connect(&events).await.unwrap();
    push.send(ZmqMessage::from(Bytes::from(
        serde_json::to_vec(&json!({"ready": true, "heartbeat": true})).unwrap(),
    )))
    .await
    .unwrap();

    let deadline = Instant::now() + Duration::from_secs(2);
    while !server.runtime.ready() {
        assert!(Instant::now() < deadline, "encoder did not become ready");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let mut watch = health
        .watch(HealthCheckRequest {
            service: String::new(),
        })
        .await
        .unwrap()
        .into_inner();
    let initial = tokio::time::timeout(Duration::from_secs(2), watch.message())
        .await
        .expect("initial Health/Watch status")
        .unwrap()
        .expect("initial watch frame");
    assert_eq!(initial.status, ServingStatus::Serving as i32);

    // Ignore first idle ping -> Health/Watch, Health/Check, and SglangScheduler::health_check flip.
    let first_ping = recv_cmd(&mut pull).await;
    assert_eq!(first_ping["operation"], "ping");
    let lost = tokio::time::timeout(Duration::from_secs(2), watch.message())
        .await
        .expect("Health/Watch NOT_SERVING on missed pong")
        .unwrap()
        .expect("watch NOT_SERVING frame");
    assert_eq!(lost.status, ServingStatus::NotServing as i32);

    for service in services {
        let status = health
            .check(HealthCheckRequest {
                service: service.into(),
            })
            .await
            .unwrap()
            .into_inner()
            .status;
        assert_eq!(status, ServingStatus::NotServing as i32);
    }
    assert!(
        !scheduler
            .health_check(sg::HealthCheckRequest::default())
            .await
            .unwrap()
            .into_inner()
            .healthy
    );
    assert!(
        server.last_error().unwrap().is_none(),
        "recoverable heartbeat timeout must not populate server.last_error()"
    );

    // Reply to next ping -> Health/Watch, Health/Check, and SglangScheduler::health_check recover.
    let next_ping = recv_cmd(&mut pull).await;
    assert_eq!(next_ping["operation"], "ping");
    push.send(ZmqMessage::from(Bytes::from(
        serde_json::to_vec(&json!({
            "sequence": next_ping["sequence"].as_u64().unwrap(),
            "result": {"pong": true},
        }))
        .unwrap(),
    )))
    .await
    .unwrap();

    let recovered = tokio::time::timeout(Duration::from_secs(2), watch.message())
        .await
        .expect("Health/Watch SERVING on resumed pong")
        .unwrap()
        .expect("watch SERVING frame");
    assert_eq!(recovered.status, ServingStatus::Serving as i32);
    for service in services {
        let status = health
            .check(HealthCheckRequest {
                service: service.into(),
            })
            .await
            .unwrap()
            .into_inner()
            .status;
        assert_eq!(status, ServingStatus::Serving as i32);
    }
    assert!(
        scheduler
            .health_check(sg::HealthCheckRequest::default())
            .await
            .unwrap()
            .into_inner()
            .healthy
    );

    // Once draining, a subsequent valid pong must never override NOT_SERVING.
    let drain_ping = recv_cmd(&mut pull).await;
    assert_eq!(drain_ping["operation"], "ping");
    server.drain();
    let drained = tokio::time::timeout(Duration::from_secs(2), watch.message())
        .await
        .expect("Health/Watch NOT_SERVING on drain")
        .unwrap()
        .expect("watch drained frame");
    assert_eq!(drained.status, ServingStatus::NotServing as i32);
    push.send(ZmqMessage::from(Bytes::from(
        serde_json::to_vec(&json!({
            "sequence": drain_ping["sequence"].as_u64().unwrap(),
            "result": {"pong": true},
        }))
        .unwrap(),
    )))
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(
        health
            .check(HealthCheckRequest {
                service: String::new(),
            })
            .await
            .unwrap()
            .into_inner()
            .status,
        ServingStatus::NotServing as i32
    );

    drop(watch);
    server.stop(Duration::from_secs(2)).unwrap();
}

#[tokio::test]
async fn tp_greater_than_one_uses_pre_decode_cache_when_item_cache_bytes_is_positive() {
    let seen_urls = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let seen_proc = seen_urls.clone();
    let processor: EncoderProcessor = Arc::new(move |_, items, _| {
        seen_proc
            .lock()
            .unwrap()
            .push(items.iter().map(|i| i.url.clone()).collect());
        Box::pin(async move {
            let count = items.len();
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: vec![NativeBatchMeta {
                        pixel_dtype: "bfloat16".into(),
                        pixel_shape: vec![4 * count as u32, 1],
                        pixel_offset: 0,
                        pixel_nbytes: 8 * count,
                        grid_thw: vec![[1, 2, 2]; count],
                        placeholder_lengths: vec![4; count],
                        second_per_grid_ts: None,
                        second_per_grid_shape: Vec::new(),
                        video_timestamps: None,
                        item_hashes: vec!["aa".repeat(32); count],
                    }],
                    shm_name: None,
                    shm_nbytes: 0,
                    shm_guard: None,
                    inline_pixels: Some(Bytes::from(vec![0u8; 8 * count])),
                },
                embedding_tokens: 4 * count as u64,
            })
        })
    });

    let mut cfg = test_config();
    cfg.capabilities.tp_size = 2;
    cfg.item_cache_bytes = Some(16_777_216);
    cfg.partial_cache_hit = true;
    let mut h =
        EncoderHarness::start_with_config(cfg, true, CANCEL_RECEIPT_GRACE, Some(processor)).await;
    h.mark_ready().await;

    let img_a = "data:image/png;base64,AA==";
    let img_b = "data:image/png;base64,BB==";
    let key_a = "11".repeat(32);

    let mut seed_req = encode_request("tp2-seed");
    seed_req.mm_items = vec![img_a.into()];
    let seed = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(seed_req, Duration::from_secs(5)).await }
    });
    let seed_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(
        seed_cmd["artifact_v2"]["kind"], "compact",
        "cold TP=2 request must decode via compact artifact"
    );
    h.send_reply(json!({
        "sequence": seed_cmd["sequence"],
        "result": {"released": true, "cache_resident": [key_a]}
    }))
    .await;
    seed.await.unwrap().unwrap();

    let mut hit_req = encode_request("tp2-all-hit");
    hit_req.mm_items = vec![img_a.into()];
    let hit = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(hit_req, Duration::from_secs(5)).await }
    });
    let hit_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(
        hit_cmd["artifact_v2"]["kind"], "cache_hit",
        "warm TP=2 request with positive item_cache_bytes must serve cache_hit"
    );
    h.send_reply(json!({"sequence": hit_cmd["sequence"], "result": {"released": true}}))
        .await;
    hit.await.unwrap().unwrap();

    let mut partial_req = encode_request("tp2-partial");
    partial_req.mm_items = vec![img_a.into(), img_b.into()];
    let partial = tokio::spawn({
        let rt = h.runtime.clone();
        async move { rt.encode(partial_req, Duration::from_secs(5)).await }
    });
    let partial_cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
    assert_eq!(
        partial_cmd["artifact_v2"]["kind"], "partial_cache_hit",
        "mixed TP=2 request with positive item_cache_bytes must serve partial_cache_hit"
    );
    assert_eq!(partial_cmd["artifact_v2"]["hit_indices"], json!([0]));
    assert_eq!(partial_cmd["artifact_v2"]["miss_indices"], json!([1]));
    h.send_reply(json!({"sequence": partial_cmd["sequence"], "result": {"released": true}}))
        .await;
    partial.await.unwrap().unwrap();

    let recorded = seen_urls.lock().unwrap().clone();
    assert_eq!(
        recorded,
        vec![vec![img_a.to_string()], vec![img_b.to_string()]],
        "TP=2 pre-decode cache must skip decoding hit images on both all-hit and partial-hit"
    );
}

#[tokio::test]
async fn tp_greater_than_one_keeps_pre_decode_cache_off_when_budget_is_none_or_zero() {
    for budget in [None, Some(0)] {
        let calls = Arc::new(AtomicUsize::new(0));
        let processor = counting_compact_processor(calls.clone());
        let mut cfg = test_config();
        cfg.capabilities.tp_size = 2;
        cfg.item_cache_bytes = budget;
        cfg.partial_cache_hit = true;
        let mut h =
            EncoderHarness::start_with_config(cfg, true, CANCEL_RECEIPT_GRACE, Some(processor))
                .await;
        h.mark_ready().await;

        for (rid, expected_calls) in [("tp2-off-1", 1), ("tp2-off-2", 2)] {
            let task = tokio::spawn({
                let rt = h.runtime.clone();
                async move { rt.encode(encode_request(rid), Duration::from_secs(5)).await }
            });
            let cmd = recv_cmd(h.pull.as_mut().unwrap()).await;
            assert_eq!(
                cmd["artifact_v2"]["kind"], "compact",
                "TP=2 with item_cache_bytes={budget:?} must stay on compact decode"
            );
            assert_eq!(
                calls.load(Ordering::SeqCst),
                expected_calls,
                "TP=2 with item_cache_bytes={budget:?} must not populate pre-decode cache"
            );
            h.send_reply(json!({
                "sequence": cmd["sequence"],
                "result": {"released": true, "cache_resident": ["11".repeat(32)]}
            }))
            .await;
            task.await.unwrap().unwrap();
        }
    }
}

fn compact_artifact_for_items(items: &[EncoderMediaItem]) -> EncoderArtifact {
    let n = items.len();
    EncoderArtifact {
        payload: EncoderPayload::Compact {
            batches: vec![NativeBatchMeta {
                pixel_dtype: "bfloat16".into(),
                pixel_shape: vec![4 * n as u32, 1],
                pixel_offset: 0,
                pixel_nbytes: 8 * n,
                grid_thw: vec![[1, 2, 2]; n],
                placeholder_lengths: vec![4; n],
                second_per_grid_ts: None,
                second_per_grid_shape: Vec::new(),
                video_timestamps: None,
                item_hashes: items
                    .iter()
                    .map(|i| blake3::hash(i.url.as_bytes()).to_hex().to_string())
                    .collect(),
            }],
            shm_name: None,
            shm_nbytes: 0,
            shm_guard: None,
            inline_pixels: Some(Bytes::from(vec![0u8; 8 * n])),
        },
        embedding_tokens: 4 * n as u64,
    }
}

fn gated_compact_processor(
    calls: Arc<AtomicUsize>,
    fail_first: bool,
) -> (EncoderProcessor, oneshot::Receiver<()>, watch::Sender<bool>) {
    let (started_tx, started_rx) = oneshot::channel::<()>();
    let started = Arc::new(Mutex::new(Some(started_tx)));
    let (release_tx, release_rx) = watch::channel(false);
    let processor: EncoderProcessor = Arc::new(move |_, items, _| {
        let call = calls.fetch_add(1, Ordering::SeqCst);
        let (started, mut release) = (started.clone(), release_rx.clone());
        Box::pin(async move {
            if call == 0 {
                if let Some(tx) = started.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                let _ = release.wait_for(|&go| go).await;
                if fail_first {
                    return Err(Status::internal("transient decode error"));
                }
            }
            Ok(compact_artifact_for_items(&items))
        })
    });
    (processor, started_rx, release_tx)
}

#[tokio::test]
async fn singleflight_coalesces_concurrent_identical_image_storm_into_one_decode() {
    for (tp_size, item_cache_bytes) in [(1, None), (2, Some(16_777_216))] {
        let calls = Arc::new(AtomicUsize::new(0));
        let (processor, started_rx, release_tx) = gated_compact_processor(calls.clone(), false);
        let mut cfg = test_config();
        (cfg.max_active, cfg.execution_capacity, cfg.max_cpu) = (16, 4, 4);
        (cfg.capabilities.tp_size, cfg.item_cache_bytes) = (tp_size, item_cache_bytes);
        let mut h = EncoderHarness::start_ready(cfg, processor).await;

        let leader = h.spawn_items("storm-0", &[]);
        tokio::time::timeout(Duration::from_secs(2), started_rx)
            .await
            .expect("leader must enter processor")
            .unwrap();
        let followers: Vec<_> = (1..8)
            .map(|i| h.spawn_items(&format!("storm-{i}"), &[]))
            .collect();
        h.wait_for(|| h.runtime.loads() == (1, 7)).await;
        assert_eq!(h.runtime.loads(), (1, 7), "tp={tp_size}");
        assert_eq!(calls.load(Ordering::SeqCst), 1, "tp={tp_size}");

        release_tx.send_replace(true);
        let leader_cmd = h.recv().await;
        assert_eq!(leader_cmd["artifact_v2"]["kind"], "compact");
        assert!(
            tokio::time::timeout(Duration::from_millis(40), h.pull.as_mut().unwrap().recv())
                .await
                .is_err(),
            "tp={tp_size}: followers must wait until leader populates cache"
        );

        let key = "aa".repeat(32);
        h.reply_released(&leader_cmd, Some(json!([key]))).await;
        leader.await.unwrap().expect("leader encode must succeed");
        for _ in 0..7 {
            let cmd = h.recv().await;
            assert_eq!(cmd["artifact_v2"]["kind"], "cache_hit", "tp={tp_size}");
            assert_eq!(cmd["artifact_v2"]["item_keys"], json!([key]));
            h.reply_released(&cmd, None).await;
        }
        for follower in followers {
            follower.await.unwrap().expect("follower must succeed");
        }
        assert_eq!(
            (
                calls.load(Ordering::SeqCst),
                h.runtime.loads(),
                h.inflight_len()
            ),
            (1, (0, 0), 0)
        );
    }
}

#[tokio::test]
async fn singleflight_follower_falls_back_when_leader_fails_or_cancels() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (processor, fail_rx, fail_tx) = gated_compact_processor(calls.clone(), true);
    let mut cfg = test_config();
    (cfg.execution_capacity, cfg.max_cpu) = (2, 2);
    let mut h = EncoderHarness::start_ready(cfg, processor).await;

    let img_err = "data:image/png;base64,err-case";
    let leader_err = h.spawn_items("leader-err", &[img_err]);
    tokio::time::timeout(Duration::from_secs(2), fail_rx)
        .await
        .expect("failing leader must enter processor")
        .unwrap();
    let follower_err = h.spawn_items("follower-err", &[img_err]);
    h.wait_for(|| h.runtime.loads() == (1, 1)).await;
    fail_tx.send_replace(true);
    assert_eq!(
        leader_err.await.unwrap().unwrap_err().code(),
        tonic::Code::Internal
    );
    let fallback_cmd = loop {
        let cmd = h.recv().await;
        if cmd["operation"] == "execute" {
            break cmd;
        }
    };
    assert_eq!(
        (&fallback_cmd["rid"], &fallback_cmd["artifact_v2"]["kind"]),
        (&json!("follower-err"), &json!("compact"))
    );
    h.reply_released(&fallback_cmd, Some(json!(["bb".repeat(32)])))
        .await;
    follower_err.await.unwrap().expect("follower after error");
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    let img_cancel = "data:image/png;base64,cancel-case";
    let leader_cancel = h.spawn_items("leader-cancel", &[img_cancel]);
    let cancel_exec = h.recv().await;
    let follower_cancel = h.spawn_items("follower-cancel", &[img_cancel]);
    h.wait_for(|| h.runtime.loads() == (1, 1)).await;
    leader_cancel.abort();
    let cancel_msg = h.recv().await;
    assert_eq!(
        (&cancel_msg["operation"], &cancel_msg["rid"]),
        (&json!("cancel"), &json!("leader-cancel"))
    );
    let takeover = h.recv().await;
    assert_eq!(
        (&takeover["rid"], &takeover["artifact_v2"]["kind"]),
        (&json!("follower-cancel"), &json!("compact")),
        "follower must take over while the cancelled leader's receipt is still outstanding"
    );
    h.send_reply(json!({
        "sequence": cancel_exec["sequence"],
        "result": {"released": true, "error": "cancelled"}
    }))
    .await;
    h.reply_released(&takeover, Some(json!(["cc".repeat(32)])))
        .await;
    follower_cancel
        .await
        .unwrap()
        .expect("follower after cancel");

    let mut cfg1 = test_config();
    (cfg1.execution_capacity, cfg1.max_cpu) = (1, 1);
    let mut h1 = EncoderHarness::start_ready(
        cfg1,
        counting_compact_processor(Arc::new(AtomicUsize::new(0))),
    )
    .await;
    let blocker = h1.spawn_items("permit-blocker", &["data:image/png;base64,blocker"]);
    let blocker_cmd = h1.recv().await;
    let img_q = "data:image/png;base64,queued-leader";
    let queued_leader = h1.spawn_items("queued-leader", &[img_q]);
    h1.wait_for(|| h1.inflight_len() == 2).await;
    assert_eq!(h1.inflight_len(), 2);
    let queued_follower = h1.spawn_items("queued-follower", &[img_q]);
    h1.wait_for(|| h1.runtime.loads() == (1, 2)).await;

    queued_leader.abort();
    let forget_q = h1.recv().await;
    assert_eq!(
        (&forget_q["operation"], &forget_q["rid"]),
        (&json!("forget"), &json!("queued-leader"))
    );
    h1.wait_for(|| h1.runtime.loads() == (1, 1) && h1.inflight_len() == 1)
        .await;
    assert_eq!(h1.inflight_len(), 1);

    h1.reply_released(&blocker_cmd, None).await;
    blocker.await.unwrap().unwrap();
    let q_takeover = h1.recv().await;
    assert_eq!(
        (&q_takeover["rid"], &q_takeover["artifact_v2"]["kind"]),
        (&json!("queued-follower"), &json!("compact"))
    );
    h1.reply_released(&q_takeover, Some(json!(["cd".repeat(32)])))
        .await;
    queued_follower
        .await
        .unwrap()
        .expect("follower must take over after permit-queued leader cancels");
    assert_eq!((h1.runtime.loads(), h1.inflight_len()), ((0, 0), 0));
    assert_eq!((h.runtime.loads(), h.inflight_len()), ((0, 0), 0));
}

#[tokio::test]
async fn singleflight_follower_respects_cancel_deadline_and_wait_cap() {
    let calls_default = Arc::new(AtomicUsize::new(0));
    let mut cfg_default = test_config();
    (cfg_default.execution_capacity, cfg_default.max_cpu) = (2, 2);
    let mut h_default = EncoderHarness::start_ready(
        cfg_default,
        counting_compact_processor(calls_default.clone()),
    )
    .await;

    let leader = h_default.spawn_items("cap-leader", &[]);
    let leader_cmd = h_default.recv().await;

    let cancelled = h_default.spawn_items("cap-cancel", &[]);
    h_default
        .wait_for(|| h_default.runtime.loads() == (1, 1))
        .await;
    cancelled.abort();
    let forget_cancel = h_default.recv().await;
    assert_eq!(
        (&forget_cancel["operation"], &forget_cancel["rid"]),
        (&json!("forget"), &json!("cap-cancel"))
    );
    h_default
        .wait_for(|| h_default.runtime.loads() == (1, 0))
        .await;

    let short_deadline_fallback = tokio::spawn({
        let rt = h_default.runtime.clone();
        async move {
            rt.encode(encode_request("cap-half-dl"), Duration::from_millis(240))
                .await
        }
    });
    let half_cmd = h_default.recv().await;
    assert_eq!(
        (&half_cmd["rid"], &half_cmd["artifact_v2"]["kind"]),
        (&json!("cap-half-dl"), &json!("compact")),
        "follower with deadline <= SINGLEFLIGHT_WAIT_CAP must fall back at remaining/2"
    );
    h_default
        .reply_released(&half_cmd, Some(json!(["dd".repeat(32)])))
        .await;
    short_deadline_fallback
        .await
        .unwrap()
        .expect("follower falling back at remaining/2 must finish before its deadline");
    h_default
        .reply_released(&leader_cmd, Some(json!(["dd".repeat(32)])))
        .await;
    leader.await.unwrap().expect("leader must still succeed");
    assert_eq!(
        (
            calls_default.load(Ordering::SeqCst),
            h_default.runtime.loads(),
            h_default.inflight_len(),
        ),
        (2, (0, 0), 0)
    );

    let mut cfg_one = test_config();
    (cfg_one.execution_capacity, cfg_one.max_cpu) = (1, 1);
    let mut h_one = EncoderHarness::start_ready(
        cfg_one,
        counting_compact_processor(Arc::new(AtomicUsize::new(0))),
    )
    .await;
    let leader_one = h_one.spawn_items("dl-leader", &[]);
    let leader_one_cmd = h_one.recv().await;
    let expired = h_one
        .runtime
        .encode(encode_request("cap-expire"), Duration::from_millis(60))
        .await
        .expect_err("follower past deadline without spare capacity must time out");
    assert_eq!(expired.code(), tonic::Code::DeadlineExceeded);
    let forget_expire = h_one.recv().await;
    assert_eq!(
        (&forget_expire["operation"], &forget_expire["rid"]),
        (&json!("forget"), &json!("cap-expire"))
    );
    h_one.reply_released(&leader_one_cmd, None).await;
    leader_one.await.unwrap().unwrap();
    assert_eq!((h_one.runtime.loads(), h_one.inflight_len()), ((0, 0), 0));

    let calls = Arc::new(AtomicUsize::new(0));
    let mut cfg = test_config();
    (cfg.execution_capacity, cfg.max_cpu) = (2, 2);
    let mut h = EncoderHarness::start_with_timeouts(
        cfg,
        true,
        CANCEL_RECEIPT_GRACE,
        Duration::from_millis(120),
        Some(counting_compact_processor(calls.clone())),
        DEFAULT_HEARTBEAT,
    )
    .await;
    h.mark_ready().await;

    let leader_cap = h.spawn_items("cap-leader-2", &[]);
    let leader_cap_cmd = h.recv().await;
    let capped = h.spawn_items("cap-fallback", &[]);
    let fallback_cmd = h.recv().await;
    assert_eq!(
        (&fallback_cmd["rid"], &fallback_cmd["artifact_v2"]["kind"]),
        (&json!("cap-fallback"), &json!("compact"))
    );
    h.reply_released(&leader_cap_cmd, Some(json!(["dd".repeat(32)])))
        .await;
    h.reply_released(&fallback_cmd, Some(json!(["dd".repeat(32)])))
        .await;
    leader_cap
        .await
        .unwrap()
        .expect("leader must still succeed");
    capped.await.unwrap().expect("wait-capped follower");
    assert_eq!(
        (
            calls.load(Ordering::SeqCst),
            h.runtime.loads(),
            h.inflight_len(),
        ),
        (2, (0, 0), 0)
    );
}

#[tokio::test]
async fn singleflight_overlapping_multi_image_sets_complete_without_deadlock() {
    let decoded = Arc::new(AtomicUsize::new(0));
    let decoded_proc = decoded.clone();
    let processor: EncoderProcessor = Arc::new(move |_, items, _| {
        let decoded_proc = decoded_proc.clone();
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(5)).await;
            decoded_proc.fetch_add(items.len(), Ordering::SeqCst);
            Ok(compact_artifact_for_items(&items))
        })
    });
    let mut cfg = test_config();
    (cfg.max_active, cfg.execution_capacity, cfg.max_cpu) = (16, 4, 4);
    cfg.partial_cache_hit = true;
    let mut h = EncoderHarness::start_ready(cfg, processor).await;

    let (a, b, c) = (
        "data:image/png;base64,overlap-A",
        "data:image/png;base64,overlap-B",
        "data:image/png;base64,overlap-C",
    );
    let shapes: [(&str, &[&str]); 7] = [
        ("ab-1", &[a, b]),
        ("ba-1", &[b, a]),
        ("bc-1", &[b, c]),
        ("ca-1", &[c, a]),
        ("abc-1", &[a, b, c]),
        ("cba-1", &[c, b, a]),
        ("aa-dup", &[a, a]),
    ];
    let key_map: HashMap<&str, Value> = shapes
        .iter()
        .map(|&(rid, urls)| {
            (
                rid,
                json!(urls
                    .iter()
                    .map(|u| blake3::hash(u.as_bytes()).to_hex().to_string())
                    .collect::<Vec<_>>()),
            )
        })
        .collect();
    let tasks: Vec<_> = shapes
        .iter()
        .map(|&(rid, urls)| h.spawn_items(rid, urls))
        .collect();

    let mut reused = 0usize;
    for _ in 0..tasks.len() {
        let cmd = h.recv().await;
        if matches!(
            cmd["artifact_v2"]["kind"].as_str(),
            Some("cache_hit" | "partial_cache_hit")
        ) {
            reused += 1;
        }
        let keys = key_map[cmd["rid"].as_str().unwrap()].clone();
        h.reply_released(&cmd, Some(keys)).await;
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        for task in tasks {
            task.await.unwrap().expect("overlapping wave request");
        }
    })
    .await
    .expect("overlapping multi-image wave timed out");
    assert!(reused >= 1, "overlapping wave must reuse cached entries");
    assert!(decoded.load(Ordering::SeqCst) < 16);
    assert_eq!((h.runtime.loads(), h.inflight_len()), ((0, 0), 0));
}

#[tokio::test]
async fn singleflight_with_single_execution_permit_avoids_semaphore_starvation() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (processor, started_rx, release_tx) = gated_compact_processor(calls.clone(), false);
    let mut cfg = test_config();
    (cfg.max_active, cfg.execution_capacity, cfg.max_cpu) = (16, 1, 1);
    let mut h = EncoderHarness::start_ready(cfg, processor).await;

    let (a, b) = (
        "data:image/png;base64,permit-A",
        "data:image/png;base64,permit-B",
    );
    let mut tasks = vec![h.spawn_items("perm-a-0", &[a])];
    tokio::time::timeout(Duration::from_secs(2), started_rx)
        .await
        .expect("leader must acquire sole permit")
        .unwrap();
    for i in 1..8 {
        tasks.push(h.spawn_items(&format!("perm-a-{i}"), &[a]));
    }
    tasks.push(h.spawn_items("perm-b-0", &[b]));
    h.wait_for(|| h.runtime.loads() == (1, 8)).await;
    release_tx.send_replace(true);

    let mut cache_hits = 0usize;
    for _ in 0..tasks.len() {
        let cmd = h.recv().await;
        if cmd["artifact_v2"]["kind"] == "cache_hit" {
            cache_hits += 1;
            h.reply_released(&cmd, None).await;
        } else {
            let key = if cmd["rid"].as_str().unwrap().starts_with("perm-a") {
                "11".repeat(32)
            } else {
                "22".repeat(32)
            };
            h.reply_released(&cmd, Some(json!([key]))).await;
        }
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        for task in tasks {
            task.await.unwrap().expect("permit-constrained request");
        }
    })
    .await
    .expect("permit-constrained singleflight wave timed out");
    assert_eq!(
        (
            cache_hits,
            calls.load(Ordering::SeqCst),
            h.runtime.loads(),
            h.inflight_len(),
        ),
        (7, 2, (0, 0), 0)
    );

    let calls2 = Arc::new(AtomicUsize::new(0));
    let (proc2, started_rx2, release_tx2) = gated_compact_processor(calls2.clone(), false);
    let mut cfg2 = test_config();
    (cfg2.max_active, cfg2.execution_capacity, cfg2.max_cpu) = (16, 2, 2);
    let mut h2 = EncoderHarness::start_ready(cfg2, proc2).await;

    let leader_a = h2.spawn_items("perm2-a-0", &[a]);
    tokio::time::timeout(Duration::from_secs(2), started_rx2)
        .await
        .expect("leader A must enter gated processor")
        .unwrap();
    let followers_a: Vec<_> = (1..8)
        .map(|i| h2.spawn_items(&format!("perm2-a-{i}"), &[a]))
        .collect();
    h2.wait_for(|| h2.runtime.loads() == (1, 7)).await;

    let unrelated_b = h2.spawn_items("perm2-b", &[b]);
    let cmd_b = h2.recv().await;
    assert_eq!(
        (&cmd_b["rid"], &cmd_b["artifact_v2"]["kind"]),
        (&json!("perm2-b"), &json!("compact")),
        "unrelated B must dispatch while A is gated and A's followers wait"
    );
    h2.reply_released(&cmd_b, Some(json!(["22".repeat(32)])))
        .await;
    unrelated_b
        .await
        .unwrap()
        .expect("unrelated B must finish before A unblocks");

    release_tx2.send_replace(true);
    let cmd_a = h2.recv().await;
    assert_eq!(cmd_a["rid"], "perm2-a-0");
    h2.reply_released(&cmd_a, Some(json!(["11".repeat(32)])))
        .await;
    leader_a.await.unwrap().unwrap();
    for _ in 0..7 {
        let cmd = h2.recv().await;
        assert_eq!(cmd["artifact_v2"]["kind"], "cache_hit");
        h2.reply_released(&cmd, None).await;
    }
    for task in followers_a {
        task.await.unwrap().unwrap();
    }
    assert_eq!(
        (
            calls2.load(Ordering::SeqCst),
            h2.runtime.loads(),
            h2.inflight_len()
        ),
        (2, (0, 0), 0)
    );
}

#[tokio::test]
async fn singleflight_serves_partial_cache_hit_after_partial_completion() {
    let seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let seen_proc = seen.clone();
    let processor: EncoderProcessor = Arc::new(move |_, items, _| {
        seen_proc
            .lock()
            .unwrap()
            .push(items.iter().map(|i| i.url.clone()).collect());
        Box::pin(async move { Ok(compact_artifact_for_items(&items)) })
    });
    let mut cfg = test_config();
    (cfg.execution_capacity, cfg.max_cpu, cfg.partial_cache_hit) = (2, 2, true);
    let mut h = EncoderHarness::start_ready(cfg, processor).await;

    let (a, b, c, d) = (
        "data:image/png;base64,partial-sf-A",
        "data:image/png;base64,partial-sf-B",
        "data:image/png;base64,partial-sf-C",
        "data:image/png;base64,partial-sf-D",
    );
    let (ka, kb, kc, kd) = (
        "a1".repeat(32),
        "b2".repeat(32),
        "c3".repeat(32),
        "d4".repeat(32),
    );
    for (l_id, l_items, f_id, f_items, l_res, f_res) in [
        (
            "sf-a",
            &[a][..],
            "sf-ab",
            &[a, b][..],
            json!([ka]),
            json!([ka, kb]),
        ),
        (
            "sf-cd1",
            &[c, d][..],
            "sf-cd2",
            &[c, d][..],
            json!([kc, null]),
            json!([kc, kd]),
        ),
    ] {
        let leader = h.spawn_items(l_id, l_items);
        let l_cmd = h.recv().await;
        let follower = h.spawn_items(f_id, f_items);
        h.wait_for(|| h.runtime.loads() == (1, 1)).await;
        h.reply_released(&l_cmd, Some(l_res)).await;
        leader.await.unwrap().unwrap();
        let f_cmd = h.recv().await;
        assert_eq!(f_cmd["artifact_v2"]["kind"], "partial_cache_hit");
        assert_eq!(
            (
                &f_cmd["artifact_v2"]["hit_indices"],
                &f_cmd["artifact_v2"]["miss_indices"]
            ),
            (&json!([0]), &json!([1]))
        );
        h.reply_released(&f_cmd, Some(f_res)).await;
        follower.await.unwrap().unwrap();
    }
    assert_eq!(
        *seen.lock().unwrap(),
        vec![
            vec![a.to_owned()],
            vec![b.to_owned()],
            vec![c.to_owned(), d.to_owned()],
            vec![d.to_owned()],
        ]
    );
    assert_eq!(h.inflight_len(), 0);
}

#[test]
fn pre_decode_cache_inflight_map_respects_max_entries_bound() {
    let mut cache = PreDecodeCache::new(2);
    let empty = HashSet::new();
    let (k1, k2, k3) = ([1u8; 32], [2u8; 32], [3u8; 32]);
    let (flight_id, keys, _tx) =
        match cache.begin_or_wait(&[Some(k3), Some(k1), Some(k1), Some(k2)], &empty) {
            InflightOutcome::Leader {
                flight_id,
                keys,
                done_tx,
            } => (flight_id, keys, done_tx),
            _ => panic!("expected leader claim for cold keys"),
        };
    assert_eq!(keys, vec![k1, k2]);
    assert!(matches!(
        cache.begin_or_wait(&[Some(k3)], &empty),
        InflightOutcome::Proceed
    ));
    assert_eq!(cache.inflight.len(), 2);
    match cache.begin_or_wait(&[Some(k1), Some(k3)], &empty) {
        InflightOutcome::Wait {
            waiters,
            keys: awaited,
        } => {
            assert_eq!(
                (waiters.len(), waiters[0].flight_id, awaited),
                (1, flight_id, vec![k1])
            );
        }
        _ => panic!("in-flight key must still yield a waiter at capacity"),
    }
    let waited = HashSet::from([k1]);
    assert!(
        matches!(
            cache.begin_or_wait(&[Some(k1)], &waited),
            InflightOutcome::Proceed
        ),
        "already-waited key must proceed without waiting or re-claiming"
    );
    cache.release_inflight(flight_id.wrapping_add(1), &keys);
    assert_eq!(cache.inflight.len(), 2);
    cache.release_inflight(flight_id, &keys);
    assert!(cache.inflight.is_empty());
}

#[tokio::test]
async fn singleflight_non_resident_leader_releases_followers_concurrently() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (processor, started_rx, release_tx) = gated_compact_processor(calls.clone(), false);
    let mut cfg = test_config();
    (cfg.max_active, cfg.execution_capacity, cfg.max_cpu) = (8, 4, 4);
    let mut h = EncoderHarness::start_ready(cfg, processor).await;

    let leader = h.spawn_items("nr-0", &[]);
    tokio::time::timeout(Duration::from_secs(2), started_rx)
        .await
        .expect("leader must enter processor")
        .unwrap();
    let followers: Vec<_> = (1..=3)
        .map(|i| h.spawn_items(&format!("nr-{i}"), &[]))
        .collect();
    h.wait_for(|| h.runtime.loads() == (1, 3)).await;

    release_tx.send_replace(true);
    let leader_cmd = h.recv().await;
    assert_eq!(leader_cmd["rid"], "nr-0");
    h.reply_released(&leader_cmd, None).await;
    leader.await.unwrap().expect("leader must succeed");

    let mut follower_cmds = Vec::with_capacity(3);
    for _ in 0..3 {
        let cmd = h.recv().await;
        assert_eq!(cmd["artifact_v2"]["kind"], "compact");
        follower_cmds.push(cmd);
    }
    for cmd in &follower_cmds {
        h.reply_released(cmd, None).await;
    }
    for task in followers {
        task.await.unwrap().expect("follower must succeed");
    }
    assert_eq!(
        (
            calls.load(Ordering::SeqCst),
            h.runtime.loads(),
            h.inflight_len()
        ),
        (4, (0, 0), 0)
    );
}

#[tokio::test]
async fn singleflight_mixed_inline_and_remote_request_skips_waiting_for_gated_leader() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (processor, started_rx, release_tx) = gated_compact_processor(calls.clone(), false);
    let mut cfg = test_config();
    (cfg.execution_capacity, cfg.max_cpu) = (2, 2);
    let mut h = EncoderHarness::start_ready(cfg, processor).await;

    let img_a = "data:image/png;base64,mixed-A";
    let leader = h.spawn_items("mixed-leader", &[img_a]);
    tokio::time::timeout(Duration::from_secs(2), started_rx)
        .await
        .expect("leader must enter gated processor")
        .unwrap();

    let mixed = h.spawn_items("mixed-req", &[img_a, "https://example.test/remote.png"]);
    let mixed_cmd = h.recv().await;
    assert_eq!(
        (&mixed_cmd["rid"], &mixed_cmd["artifact_v2"]["kind"]),
        (&json!("mixed-req"), &json!("compact")),
        "mixed inline+remote request must dispatch without waiting on gated leader"
    );
    h.reply_released(&mixed_cmd, None).await;
    mixed.await.unwrap().expect("mixed request must succeed");

    release_tx.send_replace(true);
    let leader_cmd = h.recv().await;
    assert_eq!(leader_cmd["rid"], "mixed-leader");
    h.reply_released(&leader_cmd, Some(json!(["ee".repeat(32)])))
        .await;
    leader.await.unwrap().expect("leader must succeed");
    assert_eq!(
        (
            calls.load(Ordering::SeqCst),
            h.runtime.loads(),
            h.inflight_len()
        ),
        (2, (0, 0), 0)
    );
}

#[tokio::test]
async fn singleflight_retires_claim_when_leader_cancels_during_gated_preprocessing() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (started_tx, started_rx) = oneshot::channel::<()>();
    let started = Arc::new(Mutex::new(Some(started_tx)));
    let (release_tx, release_rx) = watch::channel(false);
    let calls_proc = calls.clone();
    let processor: EncoderProcessor = Arc::new(move |_, items, memory| {
        let call = calls_proc.fetch_add(1, Ordering::SeqCst);
        let (started, mut release) = (started.clone(), release_rx.clone());
        Box::pin(async move {
            if call == 0 {
                memory.reserve(64)?;
                if let Some(tx) = started.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                let _ = release.wait_for(|&go| go).await;
            }
            Ok(compact_artifact_for_items(&items))
        })
    });
    let mut cfg = test_config();
    (cfg.execution_capacity, cfg.max_cpu) = (2, 2);
    cfg.max_cpu_work_bytes = Some(256);
    let mut h = EncoderHarness::start_ready(cfg, processor).await;

    let leader = h.spawn_items("cancel-proc-leader", &[]);
    tokio::time::timeout(Duration::from_secs(2), started_rx)
        .await
        .expect("leader must enter gated processor")
        .unwrap();
    let follower = h.spawn_items("cancel-proc-follower", &[]);
    h.wait_for(|| h.runtime.loads() == (1, 1)).await;

    leader.abort();
    let follower_cmd = h.recv().await;
    assert_eq!(
        (&follower_cmd["rid"], &follower_cmd["artifact_v2"]["kind"]),
        (&json!("cancel-proc-follower"), &json!("compact")),
        "follower must wake and dispatch while cancelled leader's processor remains gated"
    );
    assert_eq!(
        h.runtime.cpu_budget.used.load(Ordering::Acquire),
        64,
        "cancelled leader must keep CPU memory reserved until gated processor returns"
    );
    h.reply_released(&follower_cmd, Some(json!(["ff".repeat(32)])))
        .await;
    follower
        .await
        .unwrap()
        .expect("follower must succeed before leader unblocks");

    release_tx.send_replace(true);
    let forget = h.recv().await;
    assert_eq!(
        (&forget["operation"], &forget["rid"]),
        (&json!("forget"), &json!("cancel-proc-leader"))
    );
    h.wait_for(|| h.runtime.loads() == (0, 0)).await;
    assert_eq!(
        (
            calls.load(Ordering::SeqCst),
            h.runtime.cpu_budget.used.load(Ordering::Acquire),
            h.inflight_len(),
        ),
        (2, 0, 0)
    );
}

#[tokio::test]
async fn singleflight_rejects_resumed_follower_when_unconfirmed_release_drains_runtime() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut cfg = test_config();
    (cfg.execution_capacity, cfg.max_cpu) = (2, 2);
    let mut h = EncoderHarness::start_ready(cfg, counting_compact_processor(calls.clone())).await;

    let leader = h.spawn_items("fatal-leader", &[]);
    let leader_cmd = h.recv().await;
    let follower = h.spawn_items("fatal-follower", &[]);
    h.wait_for(|| h.runtime.loads() == (1, 1)).await;

    h.send_reply(json!({
        "sequence": leader_cmd["sequence"],
        "result": {"released": false, "error": "busy"}
    }))
    .await;
    let leader_err = leader.await.unwrap().expect_err("leader must fail");
    assert_eq!(leader_err.code(), tonic::Code::Unavailable);
    let follower_err = follower
        .await
        .unwrap()
        .expect_err("resumed follower must be rejected once runtime drains");
    assert_eq!(follower_err.code(), tonic::Code::Unavailable);

    let forget = h.recv().await;
    assert_eq!(
        (&forget["operation"], &forget["rid"]),
        (&json!("forget"), &json!("fatal-follower"))
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(40), h.pull.as_mut().unwrap().recv())
            .await
            .is_err(),
        "draining runtime must not dispatch another execute for resumed follower"
    );
    assert_eq!(
        (
            calls.load(Ordering::SeqCst),
            h.runtime.loads(),
            h.inflight_len()
        ),
        (1, (1, 0), 0)
    );

    let calls2 = Arc::new(AtomicUsize::new(0));
    let (f_started_tx, f_started_rx) = oneshot::channel::<()>();
    let f_started = Arc::new(Mutex::new(Some(f_started_tx)));
    let (f_release_tx, f_release_rx) = watch::channel(false);
    let calls2_proc = calls2.clone();
    let proc2: EncoderProcessor = Arc::new(move |_, items, _| {
        let call = calls2_proc.fetch_add(1, Ordering::SeqCst);
        let (f_started, mut f_release) = (f_started.clone(), f_release_rx.clone());
        Box::pin(async move {
            if call == 1 {
                if let Some(tx) = f_started.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                let _ = f_release.wait_for(|&go| go).await;
            }
            Ok(compact_artifact_for_items(&items))
        })
    });
    let mut cfg2 = test_config();
    (cfg2.execution_capacity, cfg2.max_cpu) = (2, 2);
    let mut h2 = EncoderHarness::start_ready(cfg2, proc2).await;

    let leader2 = h2.spawn_items("fatal-cancel-leader", &[]);
    let leader2_cmd = h2.recv().await;
    let follower2 = h2.spawn_items("fatal-cancel-follower", &[]);
    h2.wait_for(|| h2.runtime.loads() == (1, 1)).await;

    leader2.abort();
    let cancel_cmd = h2.recv().await;
    assert_eq!(
        (&cancel_cmd["operation"], &cancel_cmd["rid"]),
        (&json!("cancel"), &json!("fatal-cancel-leader"))
    );
    tokio::time::timeout(Duration::from_secs(2), f_started_rx)
        .await
        .expect("follower must wake on cancel and enter gated preprocessing")
        .unwrap();

    h2.send_reply(json!({
        "sequence": leader2_cmd["sequence"],
        "result": {"released": false, "error": "busy"}
    }))
    .await;
    h2.wait_for(|| h2.runtime.fatal_error().is_some()).await;

    f_release_tx.send_replace(true);
    let f2_err = follower2
        .await
        .unwrap()
        .expect_err("follower finishing preprocessing after fatal release must not enqueue");
    assert_eq!(f2_err.code(), tonic::Code::Unavailable);
    let f2_forget = h2.recv().await;
    assert_eq!(
        (&f2_forget["operation"], &f2_forget["rid"]),
        (&json!("forget"), &json!("fatal-cancel-follower"))
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(40), h2.pull.as_mut().unwrap().recv())
            .await
            .is_err(),
        "fatal runtime must not enqueue follower execute after preprocessing"
    );
    assert_eq!(
        (
            calls2.load(Ordering::SeqCst),
            h2.runtime.loads(),
            h2.inflight_len()
        ),
        (2, (1, 0), 0)
    );
}

fn video_request(id: &str, items: &[&str], details: &[&str]) -> EncodeRequest {
    EncodeRequest {
        req_id: id.into(),
        mm_items: items.iter().map(|&u| u.to_owned()).collect(),
        num_parts: 1,
        part_idx: 0,
        prefill_host: "127.0.0.1".into(),
        embedding_port: vec![],
        item_options: details
            .iter()
            .map(|&d| ep::ImageOption {
                detail: d.to_owned(),
            })
            .collect(),
        modality: "video".into(),
    }
}

fn gated_shm_video_processor(
    shm_dir: PathBuf,
    payload: &'static [u8],
    calls: Arc<AtomicUsize>,
    fail_first: bool,
    reserve_bytes: usize,
) -> (EncoderProcessor, oneshot::Receiver<()>, watch::Sender<bool>) {
    let (started_tx, started_rx) = oneshot::channel::<()>();
    let started = Arc::new(Mutex::new(Some(started_tx)));
    let (release_tx, release_rx) = watch::channel(false);
    let processor: EncoderProcessor = Arc::new(move |_, items, memory| {
        let call = calls.fetch_add(1, Ordering::SeqCst);
        let (started, mut release, shm_dir) =
            (started.clone(), release_rx.clone(), shm_dir.clone());
        Box::pin(async move {
            if reserve_bytes > 0 {
                memory.reserve(reserve_bytes)?;
            }
            if call == 0 {
                if let Some(tx) = started.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                let _ = release.wait_for(|&go| go).await;
                if fail_first {
                    return Err(Status::internal("transient video decode error"));
                }
            }
            let name = format!("smg-epd-vid-{call}.bin");
            let path = shm_dir.join(&name);
            std::fs::write(&path, payload).unwrap();
            let n = items.len();
            Ok(EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: vec![NativeBatchMeta {
                        pixel_dtype: "bfloat16".into(),
                        pixel_shape: vec![4 * n as u32, 1],
                        pixel_offset: 0,
                        pixel_nbytes: payload.len(),
                        grid_thw: vec![[2, 2, 2]; n],
                        placeholder_lengths: vec![8; n],
                        second_per_grid_ts: None,
                        second_per_grid_shape: Vec::new(),
                        video_timestamps: Some(vec![Some(vec![0.0, 1.0]); n]),
                        item_hashes: items
                            .iter()
                            .map(|i| blake3::hash(i.url.as_bytes()).to_hex().to_string())
                            .collect(),
                    }],
                    shm_name: Some(name),
                    shm_nbytes: payload.len(),
                    shm_guard: Some(ShmGuard::new(path)),
                    inline_pixels: None,
                },
                embedding_tokens: 8 * n as u64,
            })
        })
    });
    (processor, started_rx, release_tx)
}

async fn start_gated_video(
    cfg: EncoderConfig,
    payload: &'static [u8],
    fail_first: bool,
    reserve_bytes: usize,
) -> (
    tempfile::TempDir,
    Arc<AtomicUsize>,
    EncoderHarness,
    oneshot::Receiver<()>,
    watch::Sender<bool>,
) {
    let shm_dir = tempfile::tempdir().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let (processor, started_rx, release_tx) = gated_shm_video_processor(
        shm_dir.path().to_path_buf(),
        payload,
        calls.clone(),
        fail_first,
        reserve_bytes,
    );
    let harness = EncoderHarness::start_ready(cfg, processor).await;
    (shm_dir, calls, harness, started_rx, release_tx)
}

#[tokio::test]
async fn video_singleflight_coalesces_concurrent_storm_via_hardlinked_shm_with_zero_leaks() {
    use std::os::unix::fs::MetadataExt;

    let payload = b"ephemeral-video-tensor-bytes-v1";
    for tp_size in [1, 2] {
        let wire = payload.len();
        let tp = tp_size as usize;
        let mut cfg = test_config();
        (cfg.max_active, cfg.execution_capacity, cfg.max_cpu) = (16, 8, 4);
        cfg.capabilities.tp_size = tp_size;
        cfg.item_cache_bytes = Some(0);
        cfg.max_cpu_work_bytes = Some((1 + 8 * tp) * wire);
        let (shm_dir, calls, mut h, started_rx, release_tx) =
            start_gated_video(cfg, payload, false, (1 + tp) * wire).await;

        let vid = "data:video/mp4;base64,AAAA";
        let leader = h.spawn_video("vid-0", &[vid], &[]);
        tokio::time::timeout(Duration::from_secs(2), started_rx)
            .await
            .expect("video leader must enter gated processor")
            .unwrap();
        let followers: Vec<_> = (1..8)
            .map(|i| h.spawn_video(&format!("vid-{i}"), &[vid], &[]))
            .collect();
        h.wait_for(|| h.runtime.loads() == (1, 7)).await;
        assert_eq!(
            (h.runtime.loads(), calls.load(Ordering::SeqCst)),
            ((1, 7), 1)
        );

        release_tx.send_replace(true);
        let mut cmds = Vec::with_capacity(8);
        let mut seen_names = HashSet::new();
        let mut shared_ino = None;
        for _ in 0..8 {
            let cmd = h.recv().await;
            assert_eq!(
                (&cmd["modality"], &cmd["artifact_v2"]["kind"]),
                (&json!("video"), &json!("compact"))
            );
            let name = cmd["artifact_v2"]["shm_name"].as_str().unwrap().to_owned();
            let rest = name
                .strip_prefix("smg-epd-")
                .expect("shared video SHM must carry smg-epd- prefix");
            let parsed_pid = rest
                .split('-')
                .next()
                .and_then(|token| token.parse::<u32>().ok());
            assert_eq!(
                parsed_pid,
                Some(std::process::id()),
                "tp={tp_size}: shared video SHM must expose PID for orphan sweeper (got {name})"
            );
            assert!(
                name.contains("-sf-"),
                "tp={tp_size}: shared video SHM must carry -sf- tag (got {name})"
            );
            assert!(
                seen_names.insert(name.clone()),
                "each request needs its own hardlink"
            );
            let path = shm_dir.path().join(&name);
            let ino = std::fs::metadata(&path)
                .expect("hardlinked SHM path must exist")
                .ino();
            if let Some(expected) = shared_ino {
                assert_eq!(ino, expected, "all hardlinks must share one tmpfs inode");
            } else {
                shared_ino = Some(ino);
            }
            assert_eq!(std::fs::read(&path).unwrap(), payload);
            cmds.push((cmd, path));
        }
        assert_eq!(
            h.runtime.cpu_budget.used.load(Ordering::Acquire),
            (1 + 8 * tp) * wire,
            "shared video burst must charge one backing SHM plus per-dispatch private copies"
        );
        assert!(h.runtime.video_inflight.lock().unwrap().entries.is_empty());
        assert!(h
            .runtime
            .pre_decode_cache
            .lock()
            .unwrap()
            .by_source
            .is_empty());

        std::fs::remove_file(&cmds[0].1).unwrap();
        assert_eq!(
            std::fs::read(&cmds[1].1).unwrap(),
            payload,
            "unlinking leader link must leave follower hardlinks intact"
        );
        h.reply_released(&cmds[0].0, None).await;
        h.wait_for(|| h.runtime.cpu_budget.used.load(Ordering::Acquire) == (1 + 7 * tp) * wire)
            .await;
        assert_eq!(
            h.runtime.cpu_budget.used.load(Ordering::Acquire),
            (1 + 7 * tp) * wire,
            "tp={tp_size}: releasing leader must drop its private share immediately"
        );
        for (cmd, _) in &cmds[1..] {
            h.reply_released(cmd, None).await;
        }
        leader.await.unwrap().expect("video leader must succeed");
        for task in followers {
            task.await.unwrap().expect("video follower must succeed");
        }
        assert_eq!(
            (
                calls.load(Ordering::SeqCst),
                h.runtime.loads(),
                h.runtime.cpu_budget.used.load(Ordering::Acquire),
                std::fs::read_dir(shm_dir.path()).unwrap().count(),
            ),
            (1, (0, 0), 0, 0),
            "tp={tp_size}: zero leaked SHM files or CPU bytes after video burst"
        );

        let after = h.spawn_video("vid-after", &[vid], &[]);
        let after_cmd = h.recv().await;
        h.reply_released(&after_cmd, None).await;
        after.await.unwrap().unwrap();
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "sequential video request must decode fresh with zero persistent cache"
        );
        assert_eq!(std::fs::read_dir(shm_dir.path()).unwrap().count(), 0);
    }
}

#[tokio::test]
async fn video_singleflight_distinguishes_options_order_and_skips_remote_urls() {
    let v1 = EncoderMediaItem {
        url: "data:video/mp4;base64,V1".into(),
        detail: None,
    };
    let v1_high = EncoderMediaItem {
        url: "data:video/mp4;base64,V1".into(),
        detail: Some("high".into()),
    };
    let v2 = EncoderMediaItem {
        url: "data:video/mp4;base64,V2".into(),
        detail: None,
    };
    let remote = EncoderMediaItem {
        url: "https://example.test/clip.mp4".into(),
        detail: None,
    };
    assert_ne!(
        compute_video_flight_key(EncoderModality::Video, std::slice::from_ref(&v1)),
        compute_video_flight_key(EncoderModality::Video, std::slice::from_ref(&v1_high)),
        "distinct video options must not coalesce"
    );
    assert_ne!(
        compute_video_flight_key(EncoderModality::Video, &[v1.clone(), v2.clone()]),
        compute_video_flight_key(EncoderModality::Video, &[v2, v1.clone()]),
        "reversed multi-video order must not coalesce"
    );
    assert!(compute_video_flight_key(EncoderModality::Image, std::slice::from_ref(&v1)).is_none());
    assert!(compute_video_flight_key(EncoderModality::Video, &[v1, remote]).is_none());

    let mut cfg = test_config();
    (cfg.execution_capacity, cfg.max_cpu) = (2, 2);
    let (shm_dir, calls, mut h, started_rx, release_tx) =
        start_gated_video(cfg, b"vid", false, 0).await;

    let vid = "data:video/mp4;base64,OPT";
    let leader = h.spawn_video("opt-base", &[vid], &[]);
    tokio::time::timeout(Duration::from_secs(2), started_rx)
        .await
        .expect("leader must enter gated processor")
        .unwrap();

    for (rid, items, details) in [
        ("opt-high", &[vid][..], &["high"][..]),
        ("opt-remote", &["https://example.test/v.mp4"][..], &[][..]),
    ] {
        let task = h.spawn_video(rid, items, details);
        let cmd = h.recv().await;
        assert_eq!(cmd["rid"], rid, "{rid} must bypass gated leader");
        h.reply_released(&cmd, None).await;
        task.await.unwrap().unwrap();
    }

    release_tx.send_replace(true);
    let leader_cmd = h.recv().await;
    assert_eq!(leader_cmd["rid"], "opt-base");
    h.reply_released(&leader_cmd, None).await;
    leader.await.unwrap().unwrap();
    assert_eq!(
        (
            calls.load(Ordering::SeqCst),
            h.runtime.loads(),
            std::fs::read_dir(shm_dir.path()).unwrap().count(),
        ),
        (3, (0, 0), 0)
    );

    // Cooperative chunked hashing must match sync hashing across >256 KiB payloads and stop on cancel.
    let big_item = EncoderMediaItem {
        url: format!("data:video/mp4;base64,{}", "A".repeat(300 * 1024)),
        detail: Some("high".into()),
    };
    let expected =
        compute_video_flight_key(EncoderModality::Video, std::slice::from_ref(&big_item));
    let owner_ok = EncodeOwner {
        deadline: Instant::now() + Duration::from_secs(5),
        cancel: watch::channel(false).0,
        result: watch::channel(None).0,
        running: AtomicBool::new(false),
        queued_control_bytes: AtomicUsize::new(0),
    };
    assert_eq!(
        h.runtime
            .compute_video_flight_key_cooperative(
                EncoderModality::Video,
                std::slice::from_ref(&big_item),
                &owner_ok,
            )
            .await
            .unwrap(),
        expected
    );
    let owner_cancel = EncodeOwner {
        deadline: Instant::now() + Duration::from_secs(5),
        cancel: watch::channel(true).0,
        result: watch::channel(None).0,
        running: AtomicBool::new(false),
        queued_control_bytes: AtomicUsize::new(0),
    };
    assert_eq!(
        h.runtime
            .compute_video_flight_key_cooperative(
                EncoderModality::Video,
                std::slice::from_ref(&big_item),
                &owner_cancel,
            )
            .await
            .unwrap_err()
            .code(),
        tonic::Code::Cancelled
    );
}

#[tokio::test]
async fn video_singleflight_falls_back_on_leader_error_cancel_and_draining() {
    let vid = "data:video/mp4;base64,FAIL";

    let mut cfg = test_config();
    (cfg.execution_capacity, cfg.max_cpu) = (4, 4);
    let (shm_err, calls_err, mut h_err, started_err, release_err) =
        start_gated_video(cfg.clone(), b"err-ok", true, 0).await;
    let l_err = h_err.spawn_video("vl-err", &[vid], &[]);
    tokio::time::timeout(Duration::from_secs(2), started_err)
        .await
        .unwrap()
        .unwrap();
    let f_err_0 = h_err.spawn_video("vf-err-0", &[vid], &[]);
    let f_err_1 = h_err.spawn_video("vf-err-1", &[vid], &[]);
    h_err.wait_for(|| h_err.runtime.loads() == (1, 2)).await;
    assert_eq!(
        (h_err.runtime.loads(), calls_err.load(Ordering::SeqCst)),
        ((1, 2), 1)
    );
    release_err.send_replace(true);
    assert_eq!(
        l_err.await.unwrap().unwrap_err().code(),
        tonic::Code::Internal
    );
    let mut err_rids = HashSet::new();
    while err_rids.len() < 2 {
        let cmd = h_err.recv().await;
        if cmd["operation"] == "execute" {
            err_rids.insert(cmd["rid"].as_str().unwrap().to_owned());
            h_err.reply_released(&cmd, None).await;
        }
    }
    assert_eq!(
        err_rids,
        HashSet::from(["vf-err-0".to_owned(), "vf-err-1".to_owned()])
    );
    f_err_0
        .await
        .unwrap()
        .expect("follower 0 must fall back after video leader error");
    f_err_1
        .await
        .unwrap()
        .expect("follower 1 must fall back after video leader error");
    assert_eq!(
        (
            calls_err.load(Ordering::SeqCst),
            h_err.runtime.video_inflight.lock().unwrap().entries.len(),
            std::fs::read_dir(shm_err.path()).unwrap().count(),
        ),
        (3, 0, 0)
    );

    // Pre-processor leader cancel (queued on execution permit) must re-elect ONE replacement leader
    // so peers coalesce instead of running duplicate decodes.
    let mut cfg_pre = test_config();
    (
        cfg_pre.max_active,
        cfg_pre.execution_capacity,
        cfg_pre.max_cpu,
    ) = (16, 1, 1);
    let (shm_pre, calls_pre, mut h_pre, started_pre, release_pre) =
        start_gated_video(cfg_pre, b"pre-ok", false, 0).await;
    let blocker = h_pre.spawn_video("vl-block", &["data:video/mp4;base64,BLK"], &[]);
    tokio::time::timeout(Duration::from_secs(2), started_pre)
        .await
        .unwrap()
        .unwrap();
    let l_pre = h_pre.spawn_video("vl-pre-cancel", &[vid], &[]);
    h_pre
        .wait_for(|| h_pre.runtime.video_inflight.lock().unwrap().entries.len() == 2)
        .await;
    let f_pre_0 = h_pre.spawn_video("vf-pre-0", &[vid], &[]);
    let f_pre_1 = h_pre.spawn_video("vf-pre-1", &[vid], &[]);
    h_pre.wait_for(|| h_pre.runtime.loads() == (1, 3)).await;
    l_pre.abort();
    h_pre.wait_for(|| h_pre.runtime.loads() == (1, 2)).await;
    release_pre.send_replace(true);
    let mut pre_execs = Vec::with_capacity(3);
    while pre_execs.len() < 3 {
        let cmd = h_pre.recv().await;
        if cmd["operation"] == "execute" {
            h_pre.reply_released(&cmd, None).await;
            pre_execs.push(cmd);
        }
    }
    blocker.await.unwrap().unwrap();
    f_pre_0.await.unwrap().unwrap();
    f_pre_1.await.unwrap().unwrap();
    assert_eq!(
        (
            calls_pre.load(Ordering::SeqCst),
            std::fs::read_dir(shm_pre.path()).unwrap().count(),
        ),
        (2, 0),
        "pre-processor cancel must re-elect one replacement leader (1 blocker + 1 coalesced decode)"
    );

    // Mid-decode leader cancel must release the leader's unused private share before waking
    // followers so a tight budget fitting only 1 backing + 3 followers still succeeds in 1 decode.
    let mid_payload = b"mid-cancel-ok";
    let mid_wire = mid_payload.len();
    cfg.max_cpu_work_bytes = Some((1 + 3) * mid_wire);
    let (shm_cancel, calls_cancel, mut h_cancel, started_cancel, release_cancel) =
        start_gated_video(cfg.clone(), mid_payload, false, 2 * mid_wire).await;
    let l_cancel = h_cancel.spawn_video("vl-cancel", &[vid], &[]);
    tokio::time::timeout(Duration::from_secs(2), started_cancel)
        .await
        .unwrap()
        .unwrap();
    let followers_cancel: Vec<_> = (0..3)
        .map(|i| h_cancel.spawn_video(&format!("vf-cancel-{i}"), &[vid], &[]))
        .collect();
    h_cancel
        .wait_for(|| h_cancel.runtime.loads() == (1, 3))
        .await;
    l_cancel.abort();
    release_cancel.send_replace(true);

    let mut cancel_cmds = Vec::with_capacity(3);
    let mut saw_forget = false;
    while cancel_cmds.len() < 3 || !saw_forget {
        let cmd = h_cancel.recv().await;
        if cmd["operation"] == "forget" && cmd["rid"] == "vl-cancel" {
            saw_forget = true;
        } else if cmd["operation"] == "execute" {
            let name = cmd["artifact_v2"]["shm_name"].as_str().unwrap();
            assert!(
                name.contains("-sf-"),
                "followers served by mid-decode cancelled leader must receive hardlinked SHM (got {name})"
            );
            cancel_cmds.push(cmd);
        }
    }
    assert_eq!(
        (
            calls_cancel.load(Ordering::SeqCst),
            h_cancel.runtime.cpu_budget.used.load(Ordering::Acquire),
        ),
        (1, 4 * mid_wire),
        "mid-decode cancelled leader must serve all 3 followers in 1 decode (1 backing + 3 private)"
    );
    for cmd in &cancel_cmds {
        h_cancel.reply_released(cmd, None).await;
    }
    for task in followers_cancel {
        task.await.unwrap().unwrap();
    }
    h_cancel
        .wait_for(|| h_cancel.runtime.loads() == (0, 0))
        .await;
    assert_eq!(
        (
            calls_cancel.load(Ordering::SeqCst),
            h_cancel.runtime.cpu_budget.used.load(Ordering::Acquire),
            std::fs::read_dir(shm_cancel.path()).unwrap().count(),
        ),
        (1, 0, 0)
    );

    let (shm_drain, calls_drain, h_drain, started_drain, release_drain) =
        start_gated_video(cfg, b"drain", false, 0).await;
    let l_drain = h_drain.spawn_video("vl-drain", &[vid], &[]);
    tokio::time::timeout(Duration::from_secs(2), started_drain)
        .await
        .unwrap()
        .unwrap();
    let f_drain = h_drain.spawn_video("vf-drain", &[vid], &[]);
    h_drain.wait_for(|| h_drain.runtime.loads() == (1, 1)).await;
    assert_eq!(
        (h_drain.runtime.loads(), calls_drain.load(Ordering::SeqCst)),
        ((1, 1), 1)
    );
    h_drain.runtime.draining.store(true, Ordering::Release);
    release_drain.send_replace(true);
    assert_eq!(
        f_drain.await.unwrap().unwrap_err().code(),
        tonic::Code::Unavailable
    );
    assert_eq!(
        l_drain.await.unwrap().unwrap_err().code(),
        tonic::Code::Unavailable
    );
    assert_eq!(
        (
            calls_drain.load(Ordering::SeqCst),
            std::fs::read_dir(shm_drain.path()).unwrap().count(),
        ),
        (1, 0)
    );

    // Follower cancel and deadline expiry while waiting exit promptly without blocking leader.
    let mut cfg_wait = test_config();
    (cfg_wait.execution_capacity, cfg_wait.max_cpu) = (1, 1);
    let (shm_wait, calls_wait, mut h_wait, started_wait, release_wait) =
        start_gated_video(cfg_wait, b"wait-ok", false, 0).await;
    let l_wait = h_wait.spawn_video("vl-wait", &[vid], &[]);
    tokio::time::timeout(Duration::from_secs(2), started_wait)
        .await
        .unwrap()
        .unwrap();
    let f_cancel_wait = h_wait.spawn_video("vf-wait-cancel", &[vid], &[]);
    let rt_expire = h_wait.runtime.clone();
    let f_expire_wait = tokio::spawn(async move {
        rt_expire
            .encode(
                video_request("vf-wait-expire", &[vid], &[]),
                Duration::from_millis(60),
            )
            .await
    });
    h_wait.wait_for(|| h_wait.runtime.loads() == (1, 2)).await;
    f_cancel_wait.abort();
    assert_eq!(
        f_expire_wait.await.unwrap().unwrap_err().code(),
        tonic::Code::DeadlineExceeded
    );
    h_wait.wait_for(|| h_wait.runtime.loads() == (1, 0)).await;
    release_wait.send_replace(true);
    let lw_cmd = loop {
        let cmd = h_wait.recv().await;
        if cmd["operation"] == "execute" {
            break cmd;
        }
    };
    assert_eq!(lw_cmd["rid"], "vl-wait");
    // All followers left before publish, so leader keeps its original SHM name without hard-linking.
    assert_eq!(lw_cmd["artifact_v2"]["shm_name"], "smg-epd-vid-0.bin");
    h_wait.reply_released(&lw_cmd, None).await;
    l_wait.await.unwrap().unwrap();
    assert_eq!(
        (
            calls_wait.load(Ordering::SeqCst),
            std::fs::read_dir(shm_wait.path()).unwrap().count(),
        ),
        (1, 0)
    );
}

#[test]
fn hard_link_shm_rejects_missing_parent_or_source() {
    let missing_parent = ShmGuard::new(PathBuf::new());
    assert!(hard_link_shm(&missing_parent).is_err());

    let dir = tempfile::tempdir().unwrap();
    let missing_src = ShmGuard::new(dir.path().join("smg-epd-missing.bin"));
    assert!(hard_link_shm(&missing_src).is_err());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

#[tokio::test]
async fn video_singleflight_budgets_private_native_copies_for_shm_and_inline_transports() {
    const WIRE: usize = 64;
    let vid = "data:video/mp4;base64,BUDGET";

    // SHM transport (TP=1): 1 shared backing (64) + 1 private native copy per dispatch (64).
    // Tight budget 192 fits leader + 1 follower (64 + 64 + 64); 2nd concurrent follower must shed.
    let mut cfg_shm = test_config();
    (
        cfg_shm.max_active,
        cfg_shm.execution_capacity,
        cfg_shm.max_cpu,
    ) = (8, 3, 3);
    cfg_shm.max_cpu_work_bytes = Some(3 * WIRE);
    let (shm_dir, calls_shm, mut h_shm, started_shm, release_shm) =
        start_gated_video(cfg_shm, &[1u8; WIRE], false, 2 * WIRE).await;
    let t0 = h_shm.spawn_video("b-shm-0", &[vid], &[]);
    tokio::time::timeout(Duration::from_secs(2), started_shm)
        .await
        .unwrap()
        .unwrap();
    let t1 = h_shm.spawn_video("b-shm-1", &[vid], &[]);
    let t2 = h_shm.spawn_video("b-shm-2", &[vid], &[]);
    h_shm.wait_for(|| h_shm.runtime.loads() == (1, 2)).await;
    release_shm.send_replace(true);
    let mut shm_execs = Vec::with_capacity(2);
    let mut shm_forgets = 0usize;
    while shm_execs.len() < 2 || shm_forgets < 1 {
        let cmd = h_shm.recv().await;
        if cmd["operation"] == "execute" {
            shm_execs.push(cmd);
        } else if cmd["operation"] == "forget" {
            shm_forgets += 1;
        }
    }
    assert_eq!(
        h_shm.runtime.cpu_budget.used.load(Ordering::Acquire),
        3 * WIRE
    );
    for cmd in &shm_execs {
        h_shm.reply_released(cmd, None).await;
    }
    let shm_results = [t0.await.unwrap(), t1.await.unwrap(), t2.await.unwrap()];
    assert_eq!(shm_results.iter().filter(|r| r.is_ok()).count(), 2);
    assert_eq!(
        shm_results
            .iter()
            .filter(|r| r
                .as_ref()
                .is_err_and(|e| e.code() == tonic::Code::ResourceExhausted))
            .count(),
        1
    );
    assert_eq!(
        (
            calls_shm.load(Ordering::SeqCst),
            h_shm.runtime.cpu_budget.used.load(Ordering::Acquire),
            std::fs::read_dir(shm_dir.path()).unwrap().count(),
        ),
        (1, 0, 0)
    );

    // Unconfirmed release on one coalesced consumer must quarantine its private reservation plus
    // the shared backing reservation, while the confirmed peer still releases its own private share.
    let (shm_q, _calls_q, mut h_q, started_q, release_q) = {
        let mut cfg_q = test_config();
        (cfg_q.max_active, cfg_q.execution_capacity, cfg_q.max_cpu) = (8, 2, 2);
        cfg_q.max_cpu_work_bytes = Some(4 * WIRE);
        start_gated_video(cfg_q, &[3u8; WIRE], false, 2 * WIRE).await
    };
    let q0 = h_q.spawn_video("q-0", &[vid], &[]);
    tokio::time::timeout(Duration::from_secs(2), started_q)
        .await
        .unwrap()
        .unwrap();
    let q1 = h_q.spawn_video("q-1", &[vid], &[]);
    h_q.wait_for(|| h_q.runtime.loads() == (1, 1)).await;
    release_q.send_replace(true);
    let q_cmd0 = h_q.recv().await;
    let q_cmd1 = h_q.recv().await;
    assert_eq!(
        h_q.runtime.cpu_budget.used.load(Ordering::Acquire),
        3 * WIRE
    );
    h_q.reply_released(&q_cmd0, None).await;
    h_q.wait_for(|| h_q.runtime.cpu_budget.used.load(Ordering::Acquire) == 2 * WIRE)
        .await;
    assert_eq!(
        h_q.runtime.cpu_budget.used.load(Ordering::Acquire),
        2 * WIRE,
        "confirmed peer must release its private share before unconfirmed peer finishes"
    );
    h_q.send_reply(json!({
        "sequence": q_cmd1["sequence"],
        "result": {"released": false, "error": "unconfirmed"},
    }))
    .await;
    let q_res = [q0.await.unwrap(), q1.await.unwrap()];
    assert_eq!(q_res.iter().filter(|r| r.is_ok()).count(), 1);
    assert_eq!(q_res.iter().filter(|r| r.is_err()).count(), 1);
    assert_eq!(
        (
            h_q.runtime.cpu_budget.used.load(Ordering::Acquire),
            std::fs::read_dir(shm_q.path()).unwrap().count(),
        ),
        (2 * WIRE, 0)
    );

    // Inline IPC transport (TP=1): 1 shared Bytes backing (64) + 3 private copies per dispatch
    // (192). Tight budget 448 fits leader + 1 follower (64 + 192 + 192); 2nd follower must shed.
    let calls_inline = Arc::new(AtomicUsize::new(0));
    let (started_in_tx, started_in_rx) = oneshot::channel::<()>();
    let started_in = Arc::new(Mutex::new(Some(started_in_tx)));
    let (release_in_tx, release_in_rx) = watch::channel(false);
    let inline_proc: EncoderProcessor = {
        let calls = calls_inline.clone();
        Arc::new(move |_, items, memory| {
            let call = calls.fetch_add(1, Ordering::SeqCst);
            let (started, mut release) = (started_in.clone(), release_in_rx.clone());
            Box::pin(async move {
                memory.reserve(4 * WIRE)?;
                if call == 0 {
                    if let Some(tx) = started.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    let _ = release.wait_for(|&go| go).await;
                }
                Ok(EncoderArtifact {
                    payload: EncoderPayload::Compact {
                        batches: vec![NativeBatchMeta {
                            pixel_dtype: "bfloat16".into(),
                            pixel_shape: vec![4, 1],
                            pixel_offset: 0,
                            pixel_nbytes: WIRE,
                            grid_thw: vec![[2, 2, 2]; items.len()],
                            placeholder_lengths: vec![8; items.len()],
                            second_per_grid_ts: None,
                            second_per_grid_shape: Vec::new(),
                            video_timestamps: None,
                            item_hashes: vec!["h".into(); items.len()],
                        }],
                        shm_name: None,
                        shm_nbytes: 0,
                        shm_guard: None,
                        inline_pixels: Some(Bytes::from_static(&[7u8; WIRE])),
                    },
                    embedding_tokens: 8,
                })
            })
        })
    };
    let mut cfg_in = test_config();
    (cfg_in.max_active, cfg_in.execution_capacity, cfg_in.max_cpu) = (8, 3, 3);
    cfg_in.max_cpu_work_bytes = Some(WIRE + 2 * (3 * WIRE));
    let mut h_in = EncoderHarness::start_ready(cfg_in, inline_proc).await;
    let i0 = h_in.spawn_video("b-in-0", &[vid], &[]);
    tokio::time::timeout(Duration::from_secs(2), started_in_rx)
        .await
        .unwrap()
        .unwrap();
    let i1 = h_in.spawn_video("b-in-1", &[vid], &[]);
    let i2 = h_in.spawn_video("b-in-2", &[vid], &[]);
    h_in.wait_for(|| h_in.runtime.loads() == (1, 2)).await;
    release_in_tx.send_replace(true);
    let mut in_execs = Vec::with_capacity(2);
    let mut in_forgets = 0usize;
    while in_execs.len() < 2 || in_forgets < 1 {
        let cmd = h_in.recv().await;
        if cmd["operation"] == "execute" {
            in_execs.push(cmd);
        } else if cmd["operation"] == "forget" {
            in_forgets += 1;
        }
    }
    assert_eq!(
        h_in.runtime.cpu_budget.used.load(Ordering::Acquire),
        WIRE + 2 * (3 * WIRE)
    );
    for cmd in &in_execs {
        h_in.reply_released(cmd, None).await;
    }
    let in_results = [i0.await.unwrap(), i1.await.unwrap(), i2.await.unwrap()];
    assert_eq!(in_results.iter().filter(|r| r.is_ok()).count(), 2);
    assert_eq!(
        in_results
            .iter()
            .filter(|r| r
                .as_ref()
                .is_err_and(|e| e.code() == tonic::Code::ResourceExhausted))
            .count(),
        1
    );
    assert_eq!(
        (
            calls_inline.load(Ordering::SeqCst),
            h_in.runtime.cpu_budget.used.load(Ordering::Acquire),
        ),
        (1, 0)
    );

    // Followers that receive Shared refund discarded inline item bytes immediately before taking
    // an execution slot while keeping still-retained control fields (`trace_headers`, ids) billed.
    let mut cfg_ctl = test_config();
    (
        cfg_ctl.max_active,
        cfg_ctl.execution_capacity,
        cfg_ctl.max_cpu,
    ) = (8, 1, 1);
    cfg_ctl.max_control_bytes = 16 * 1024;
    cfg_ctl.max_queued_control_bytes = 64 * 1024;
    let (_shm_ctl, _calls_ctl, mut h_ctl, started_ctl, release_ctl) =
        start_gated_video(cfg_ctl, &[2u8; WIRE], false, 2 * WIRE).await;
    let large_vid = format!("data:video/mp4;base64,{}", "V".repeat(4096));
    let mut trace: BTreeMap<String, String> = BTreeMap::new();
    trace.insert(
        "traceparent".into(),
        "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01".into(),
    );
    let trace_bytes: usize = trace.iter().map(|(k, v)| k.len() + v.len()).sum();
    let rt0 = h_ctl.runtime.clone();
    let req0 = video_request("ctl-0", &[&large_vid], &[]);
    let c0 = tokio::spawn(async move { rt0.encode(req0, Duration::from_secs(5)).await });
    tokio::time::timeout(Duration::from_secs(2), started_ctl)
        .await
        .unwrap()
        .unwrap();
    let rt1 = h_ctl.runtime.clone();
    let req1 = video_request("ctl-1", &[&large_vid], &[]);
    let c1_initial = req1.encoded_len() + trace_bytes;
    let c1 = tokio::spawn(async move {
        rt1.encode_with_trace(req1, Duration::from_secs(5), Some(trace))
            .await
    });
    h_ctl.wait_for(|| h_ctl.runtime.loads() == (1, 1)).await;
    assert!(h_ctl.runtime.owners.lock().unwrap().queued_control_bytes >= c1_initial);
    release_ctl.send_replace(true);
    let cmd_c0 = h_ctl.recv().await;
    // Leader is still in IPC holding the sole execution permit; follower c1 has already refunded
    // its discarded video URL bytes while retaining the charge for `trace_headers` and request ids.
    let expected_retained = c1_initial - large_vid.len();
    h_ctl
        .wait_for(|| h_ctl.runtime.owners.lock().unwrap().queued_control_bytes == expected_retained)
        .await;
    let after_shared = h_ctl.runtime.owners.lock().unwrap().queued_control_bytes;
    assert_eq!(after_shared, expected_retained);
    assert!(after_shared >= trace_bytes);
    h_ctl.reply_released(&cmd_c0, None).await;
    let cmd_c1 = h_ctl.recv().await;
    assert_eq!(h_ctl.runtime.owners.lock().unwrap().queued_control_bytes, 0);
    h_ctl.reply_released(&cmd_c1, None).await;
    c0.await.unwrap().unwrap();
    c1.await.unwrap().unwrap();
}

#[tokio::test]
async fn video_singleflight_avoids_semaphore_starvation_under_one_and_two_permits() {
    let (va, vb) = ("data:video/mp4;base64,VA", "data:video/mp4;base64,VB");

    let mut cfg1 = test_config();
    (cfg1.max_active, cfg1.execution_capacity, cfg1.max_cpu) = (16, 1, 1);
    let (shm1, calls1, mut h1, started1, release1) =
        start_gated_video(cfg1, b"p1", false, 32).await;

    let mut tasks1 = vec![h1.spawn_video("vp1-a-0", &[va], &[])];
    tokio::time::timeout(Duration::from_secs(2), started1)
        .await
        .unwrap()
        .unwrap();
    for i in 1..6 {
        tasks1.push(h1.spawn_video(&format!("vp1-a-{i}"), &[va], &[]));
    }
    tasks1.push(h1.spawn_video("vp1-b-0", &[vb], &[]));
    h1.wait_for(|| h1.runtime.loads() == (1, 6)).await;
    release1.send_replace(true);
    for _ in 0..tasks1.len() {
        let cmd = h1.recv().await;
        h1.reply_released(&cmd, None).await;
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        for task in tasks1 {
            task.await
                .unwrap()
                .expect("1-permit video request must complete");
        }
    })
    .await
    .expect("1-permit video wave timed out");
    assert_eq!(
        (
            calls1.load(Ordering::SeqCst),
            h1.runtime.loads(),
            h1.runtime.cpu_budget.used.load(Ordering::Acquire),
            std::fs::read_dir(shm1.path()).unwrap().count(),
        ),
        (2, (0, 0), 0, 0)
    );

    let mut cfg2 = test_config();
    (cfg2.max_active, cfg2.execution_capacity, cfg2.max_cpu) = (16, 2, 2);
    let (shm2, calls2, mut h2, started2, release2) = start_gated_video(cfg2, b"p2", false, 0).await;

    let leader_a = h2.spawn_video("vp2-a-0", &[va], &[]);
    tokio::time::timeout(Duration::from_secs(2), started2)
        .await
        .unwrap()
        .unwrap();
    let followers_a: Vec<_> = (1..6)
        .map(|i| h2.spawn_video(&format!("vp2-a-{i}"), &[va], &[]))
        .collect();
    h2.wait_for(|| h2.runtime.loads() == (1, 5)).await;
    assert_eq!(h2.runtime.loads(), (1, 5));

    let unrelated_b = h2.spawn_video("vp2-b", &[vb], &[]);
    let cmd_b = h2.recv().await;
    assert_eq!(
        cmd_b["rid"], "vp2-b",
        "unrelated video B must dispatch while video A stays gated and followers wait"
    );
    h2.reply_released(&cmd_b, None).await;
    unrelated_b.await.unwrap().unwrap();

    release2.send_replace(true);
    for _ in 0..6 {
        let cmd = h2.recv().await;
        h2.reply_released(&cmd, None).await;
    }
    leader_a.await.unwrap().unwrap();
    for task in followers_a {
        task.await.unwrap().unwrap();
    }
    assert_eq!(
        (
            calls2.load(Ordering::SeqCst),
            h2.runtime.loads(),
            std::fs::read_dir(shm2.path()).unwrap().count(),
        ),
        (2, (0, 0), 0)
    );
}

#[test]
fn video_inflight_ledger_respects_max_entries_bound() {
    let mut ledger = VideoInflightLedger::new(2);
    let (k1, k2, k3) = ([1u8; 32], [2u8; 32], [3u8; 32]);
    let (id1, _tx1) = match ledger.begin_or_wait(k1) {
        VideoInflightOutcome::Leader {
            flight_id,
            state_tx,
        } => (flight_id, state_tx),
        _ => panic!("expected leader for k1"),
    };
    let (id2, _tx2) = match ledger.begin_or_wait(k2) {
        VideoInflightOutcome::Leader {
            flight_id,
            state_tx,
        } => (flight_id, state_tx),
        _ => panic!("expected leader for k2"),
    };
    assert!(matches!(
        ledger.begin_or_wait(k3),
        VideoInflightOutcome::Fallback
    ));
    assert!(matches!(
        ledger.begin_or_wait(k1),
        VideoInflightOutcome::Wait(_)
    ));
    ledger.release(id1.wrapping_add(1), k1);
    assert_eq!(ledger.entries.len(), 2);
    ledger.release(id1, k1);
    ledger.release(id2, k2);
    assert!(ledger.entries.is_empty());
}
