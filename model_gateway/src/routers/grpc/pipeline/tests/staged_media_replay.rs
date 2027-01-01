use super::*;
use crate::routers::grpc::proto_wrapper::{write_tokenspeed_shm_with, ProtoGenerateRequest};

/// The completion's own request building, then one tensor staged in `/dev/shm`.
struct StagedPixels {
    inner: Box<dyn BuildStage>,
    staged: Arc<Mutex<Vec<PathBuf>>>,
}

#[async_trait::async_trait]
impl BuildStage for StagedPixels {
    async fn build(&self, ctx: &mut RequestContext) -> Result<BuildOutput, Response> {
        let mut build = self.inner.build(ctx).await?;
        for request in build.plan.generate_requests_mut() {
            let ProtoGenerateRequest::TokenSpeed(request) = request else {
                panic!("a TokenSpeed plan");
            };
            let handle = write_tokenspeed_shm_with(16, |buf| {
                buf.fill(7);
                Ok(())
            })
            .expect("stage a tensor");
            self.staged
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Path::new("/dev/shm").join(&handle.name));
            request.mm_inputs = Some(ts::MultimodalInputs {
                items: vec![ts::MultimodalItem {
                    encoder_input: Some(ts::TensorData {
                        payload: Some(ts::tensor_data::Payload::Shm(handle)),
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
            });
        }
        Ok(build)
    }

    fn name(&self) -> &'static str {
        "StagedPixels"
    }

    fn signature(&self) -> String {
        "StagedPixels".to_string()
    }
}

struct Outcome {
    status: http::StatusCode,
    attempts: usize,
    staged: usize,
    left_behind: usize,
}

/// `attempts` counts the calls of the last worker.
async fn complete_with_staged_media(
    mode: Mode,
    workers: Vec<(WorkerType, GatedScheduler)>,
    max_attempts: u32,
) -> Outcome {
    let worker_registry = Arc::new(WorkerRegistry::new());
    let mut started = Arc::default();
    for (worker_type, scheduler) in workers {
        started = Arc::clone(&scheduler.started);
        register_worker(&worker_registry, spawn_stub(scheduler).await, worker_type);
    }
    let mut pipeline = completion_pipeline(&worker_registry, mode);
    let staged = Arc::new(Mutex::new(Vec::new()));
    let stages = Arc::get_mut(&mut pipeline.stages).expect("the only handle on the stages");
    let inner = std::mem::replace(
        &mut stages.request_building,
        Box::new(DecisionsRequestBuildingStage),
    );
    stages.request_building = Box::new(StagedPixels {
        inner,
        staged: Arc::clone(&staged),
    });

    let response = pipeline
        .execute_completion(
            completion_request(false),
            None,
            MODEL.to_string(),
            components(worker_registry).await,
            None,
            None,
            Some(&fast_retry_config(max_attempts)),
        )
        .await;
    let paths = staged
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    Outcome {
        status: response.status(),
        attempts: started.load(Ordering::SeqCst),
        staged: paths.len(),
        left_behind: paths
            .iter()
            .filter(|path| std::fs::remove_file(path).is_ok())
            .count(),
    }
}

/// The refused call's cleanup unlinked the segment, so a replay would name a file that is gone.
#[tokio::test]
async fn a_plan_with_shm_media_is_not_replayed_after_a_refused_call() {
    let refusing = GatedScheduler {
        fail_first: true,
        ..Default::default()
    };
    let outcome =
        complete_with_staged_media(Mode::Regular, vec![(WorkerType::Regular, refusing)], 2).await;
    assert_eq!(outcome.staged, 1);
    assert_eq!(outcome.attempts, 1, "the refused attempt is the only one");
    assert_eq!(
        outcome.status,
        http::StatusCode::SERVICE_UNAVAILABLE,
        "the worker's own refusal is the answer"
    );
    assert_eq!(outcome.left_behind, 0, "nothing stays in /dev/shm");
}

/// The call itself succeeded, so its cleanup never ran: giving up is what unlinks the segment.
#[tokio::test]
async fn giving_up_unlinks_the_media_of_a_call_refused_on_its_stream() {
    for max_attempts in [1, 2] {
        let failing = GatedScheduler {
            fail_engine_report: true,
            ..Default::default()
        };
        let outcome = complete_with_staged_media(
            Mode::Regular,
            vec![(WorkerType::Regular, failing)],
            max_attempts,
        )
        .await;
        assert_eq!(outcome.staged, 1);
        assert_eq!(outcome.attempts, 1, "the failed attempt is the only one");
        assert!(outcome.status.is_server_error(), "{}", outcome.status);
        assert_eq!(outcome.left_behind, 0, "nothing stays in /dev/shm");
    }
}

/// The prefill's call is still held when the decode is refused: its worker has yet to read.
#[tokio::test]
async fn a_failed_decode_leaves_the_media_to_the_prefill() {
    let (answer, refuse) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let held = GatedScheduler {
        call_gate: Some(Arc::clone(&answer)),
        ..Default::default()
    };
    let refusing = GatedScheduler {
        call_gate: Some(Arc::clone(&refuse)),
        fail_always: true,
        ..Default::default()
    };
    let prefill_started = Arc::clone(&held.started);
    let workers = vec![(WorkerType::Prefill, held), (WorkerType::Decode, refusing)];
    let refused_once_started = async {
        while prefill_started.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        refuse.store(true, Ordering::SeqCst);
    };
    let completion = complete_with_staged_media(Mode::PrefillDecode, workers, 2);
    let (outcome, ()) = tokio::time::timeout(CASE_CAP, async {
        tokio::join!(completion, refused_once_started)
    })
    .await
    .expect("the prefill starts and the refused decode ends the request");
    assert_eq!(outcome.attempts, 1, "the media is not sent again");
    assert_eq!(outcome.status, http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(outcome.left_behind, 1, "the held prefill can still read it");
    answer.store(true, Ordering::SeqCst);
}
