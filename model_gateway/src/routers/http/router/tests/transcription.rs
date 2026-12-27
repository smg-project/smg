//! The multipart transcription route over a pool that holds workers of data-parallel ranks.

use std::{collections::BTreeSet, sync::Mutex};

use axum::http::{header::RETRY_AFTER, Uri};
use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_grand_central::document::AppliedSpec;
use smg_worker::test_support::{no_health_check, tracked_http_gate};

use super::super::*;
use crate::{
    app_context::testing::app_context_for_tests,
    config::{types::PolicyConfig, RouterConfig},
    routers::{
        common::placement::tests::{engine_on, Refusing},
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

const MODEL: &str = "m";
const ROUTE: &str = "/v1/audio/transcriptions";
const ROUNDS: usize = 16;
const ANSWER: &str = "{\"text\":\"a transcription\"}";

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Free,
    Over,
    Down,
}

#[derive(Clone, Copy)]
struct Member {
    engine: usize,
    state: State,
    rank: Option<(usize, usize)>,
}

const fn plain(engine: usize) -> Member {
    Member {
        engine,
        state: State::Free,
        rank: None,
    }
}

const fn ranked(engine: usize, rank: usize, of: usize) -> Member {
    Member {
        engine,
        state: State::Free,
        rank: Some((rank, of)),
    }
}

impl Member {
    const fn state(self, state: State) -> Self {
        Self { state, ..self }
    }
}

#[derive(Clone, Copy, Debug)]
enum Placer {
    Classic,
    Engine,
}

const PLACERS: [Placer; 2] = [Placer::Classic, Placer::Engine];

#[derive(Debug, PartialEq, Eq)]
enum Answer {
    Placed(Vec<usize>),
    Refused(u16, String, bool),
}

fn placed(places: &[usize]) -> Answer {
    Answer::Placed(places.to_vec())
}

fn refused(status: u16, code: &str, retry_after: bool) -> Answer {
    Answer::Refused(status, code.to_string(), retry_after)
}

struct Bed {
    router: Router,
    workers: Vec<Arc<dyn Worker>>,
}

impl Bed {
    async fn of(members: &[Member], shed: bool, placer: Placer) -> Self {
        let address = |engine: usize| format!("http://127.0.0.1:{}", 9500 + engine);
        Self::at(address, members, shed, placer).await
    }

    async fn at(
        address: impl Fn(usize) -> String,
        members: &[Member],
        shed: bool,
        placer: Placer,
    ) -> Self {
        let config = RouterConfig {
            policy: PolicyConfig::RoundRobin,
            worker_overload_shed: shed,
            ..RouterConfig::default()
        };
        // The pool states overload by each worker's flag and reports no load: the engine reads
        // the flags under no load limit.
        let document = config
            .unreported()
            .policy_document()
            .expect("the settings mean a document");
        let worker_registry = Arc::new(WorkerRegistry::new());
        worker_registry.set_overload_shed(config.worker_overload_shed);
        let mut workers = Vec::new();
        for member in members {
            let mut builder = BasicWorkerBuilder::new(address(member.engine))
                .model(ModelCard::new(MODEL))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(no_health_check());
            if let Some((rank, of)) = member.rank {
                builder = builder.dp_config(rank, of);
            }
            let worker: Arc<dyn Worker> = Arc::new(builder.build());
            worker.set_status(WorkerStatus::Ready);
            worker_registry
                .register(Arc::clone(&worker))
                .expect("a worker of the pool registers");
            worker.set_status(if member.state == State::Down {
                WorkerStatus::NotReady
            } else {
                WorkerStatus::Ready
            });
            worker_registry.set_worker_overloaded(&worker, member.state == State::Over);
            workers.push(worker);
        }
        let context = app_context_for_tests(config, worker_registry);
        let router = Router::new(&context)
            .await
            .expect("the router builds over a test context");
        if matches!(placer, Placer::Engine) {
            let spec = AppliedSpec::validate(&document).expect("a valid document");
            engine_on(&router.policy_registry, spec);
        }
        Self { router, workers }
    }

    fn select(&self, tried: &[String]) -> Result<HttpSelection<placement::Placed>, Response> {
        let own = super::own_placer(&self.router);
        let inputs = PlacementInputs {
            tried,
            ..Default::default()
        };
        self.router
            .select_transcription_worker(own, None, MODEL, inputs, None)
    }

    fn answer(&self) -> Answer {
        let mut places = BTreeSet::new();
        for _ in 0..ROUNDS * self.workers.len().max(1) {
            match self.select(&[]) {
                Ok(worker) => {
                    let at = self
                        .workers
                        .iter()
                        .position(|w| w.url() == worker.target().url())
                        .expect("a worker of the pool");
                    places.insert(at);
                }
                Err(refusal) => {
                    assert!(places.is_empty(), "a request placed once is placed again");
                    return Answer::Refused(
                        refusal.status().as_u16(),
                        extract_error_code_from_response(&refusal).to_string(),
                        refusal.headers().contains_key(RETRY_AFTER),
                    );
                }
            }
        }
        Answer::Placed(places.into_iter().collect())
    }
}

async fn expect(members: &[Member], shed: bool, expected: &Answer) {
    for placer in PLACERS {
        let answer = Bed::of(members, shed, placer).await.answer();
        assert_eq!(&answer, expected, "{placer:?}, shedding {shed}");
    }
}

#[tokio::test]
async fn issue_9777_selection_multipart_retry_binds_each_attempt_to_its_winner() {
    for placer in PLACERS {
        let bed = Bed::of(&[plain(0), plain(1)], false, placer).await;
        let registry = &bed.router.worker_registry;
        let snapshot = registry.get_routing_snapshot(MODEL);
        let first = bed.select(&[]).unwrap();
        let tried = [first.target().base_url().to_owned()];
        let next = bed.select(&tried).unwrap();
        assert_ne!(
            first.target().base_url(),
            next.target().base_url(),
            "{placer:?}"
        );
        for selected in [&first, &next] {
            assert!(Arc::ptr_eq(
                selection::gate(selected),
                tracked_http_gate(snapshot.routing(), selected.target().worker()),
            ));
        }
        registry.remove_by_url(first.target().url()).unwrap();
        assert!(Arc::clone(selection::gate(&first)).try_reserve().is_none());
        assert!(Arc::clone(selection::gate(&next)).try_reserve().is_some());
    }
}

#[tokio::test]
async fn a_pool_of_rank_workers_alone_takes_a_transcription() {
    let two = [ranked(0, 0, 2), ranked(0, 1, 2)];
    expect(&two, false, &placed(&[0, 1])).await;
    let one = [ranked(0, 0, 1)];
    expect(&one, false, &placed(&[0])).await;
}

#[tokio::test]
async fn a_rank_worker_beside_plain_ones_takes_its_share() {
    let mixed = [plain(0), ranked(1, 0, 2), ranked(1, 1, 2), plain(2)];
    expect(&mixed, false, &placed(&[0, 1, 2, 3])).await;
}

#[tokio::test]
async fn a_plain_worker_that_is_down_leaves_the_request_to_the_rank_workers() {
    let pool = [
        plain(0).state(State::Down),
        ranked(1, 0, 2),
        ranked(1, 1, 2),
    ];
    expect(&pool, false, &placed(&[1, 2])).await;
}

#[tokio::test]
async fn a_plain_worker_over_its_thresholds_yields_to_a_free_rank_worker() {
    let pool = [plain(0).state(State::Over), ranked(1, 0, 1)];
    for shed in [true, false] {
        expect(&pool, shed, &placed(&[1])).await;
    }
}

#[tokio::test]
async fn the_refusals_that_stay_hold_over_rank_workers_alone() {
    let down = [
        ranked(0, 0, 2).state(State::Down),
        ranked(0, 1, 2).state(State::Down),
    ];
    expect(&down, false, &refused(503, "no_available_workers", true)).await;

    let over = [
        ranked(0, 0, 2).state(State::Over),
        ranked(0, 1, 2).state(State::Over),
    ];
    let shed = refused(503, "worker_overload_protection_shed", true);
    expect(&over, true, &shed).await;
    expect(&over, false, &placed(&[0, 1])).await;

    expect(&[], false, &refused(404, "model_not_found", false)).await;

    let half = [ranked(0, 0, 2).state(State::Down), ranked(0, 1, 2)];
    expect(&half, false, &placed(&[1])).await;
}

#[tokio::test]
async fn a_transcription_is_answered_by_the_engines_word() {
    const ONE: &[Member] = &[plain(0)];
    const TWO: &[Member] = &[plain(0), plain(1)];
    let answer = |refusing: Refusing, members: &'static [Member]| async move {
        let bed = Bed::of(members, false, Placer::Classic).await;
        refusing.single_on(&bed.router.policy_registry);
        bed.answer()
    };
    assert_eq!(
        answer(Refusing::Unbound, ONE).await,
        refused(501, "no_policy_plan_for_model", false)
    );
    assert_eq!(
        answer(Refusing::Faulted, ONE).await,
        refused(500, "grand_central_decision_failed", false)
    );
    assert_eq!(
        answer(Refusing::Nobody, ONE).await,
        refused(503, "no_available_workers", true)
    );
    let unserved = refused(404, "model_not_found", false);
    for refusing in [Refusing::Unbound, Refusing::Faulted, Refusing::Nobody] {
        assert_eq!(answer(refusing, &[]).await, unserved, "{refusing:?}");
    }

    let bed = Bed::of(ONE, false, Placer::Classic).await;
    Refusing::Nobody.single_on(&bed.router.policy_registry);
    let refusal = bed.select(&[]).expect_err("no worker passes the filter");
    assert_eq!(
        placement::refusal_reason(&refusal),
        Some("Grand Central shed the request under nobody")
    );
    let body = to_bytes(refusal.into_body(), usize::MAX)
        .await
        .expect("the body is in memory");
    let body: serde_json::Value = serde_json::from_slice(&body).expect("a JSON error envelope");
    assert_eq!(
        body["error"]["message"],
        "Policy returned no eligible worker"
    );

    for (refusing, status, code) in [
        (Refusing::Unbound, 501, "no_policy_plan_for_model"),
        (Refusing::Faulted, 500, "grand_central_decision_failed"),
    ] {
        let bed = Bed::of(TWO, false, Placer::Classic).await;
        refusing.single_on(&bed.router.policy_registry);
        let tried = [bed.workers[0].base_url().to_string()];
        let refusal = bed
            .select(&tried)
            .expect_err("the engine places no worker for a later attempt");
        assert_eq!(
            (
                refusal.status().as_u16(),
                extract_error_code_from_response(&refusal)
            ),
            (status, code),
            "{refusing:?}"
        );
    }
}

type Sent = Arc<Mutex<Vec<(String, Bytes)>>>;

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn spawn_engine() -> (String, Sent) {
    let sent = Sent::default();
    let kept = Arc::clone(&sent);
    let transcribe = move |uri: Uri, body: Bytes| {
        let kept = Arc::clone(&kept);
        async move {
            kept.lock()
                .expect("the engine's requests")
                .push((uri.path().to_string(), body));
            ([(CONTENT_TYPE, "application/json")], ANSWER)
        }
    };
    let app = axum::Router::new().route(ROUTE, axum::routing::post(transcribe));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let addr = listener.local_addr().expect("the port's address");
    tokio::spawn(async move {
        axum::serve(listener, app)
            .await
            .expect("the stand-in engine serves");
    });
    (format!("http://{addr}"), sent)
}

#[tokio::test]
async fn a_transcription_on_a_rank_worker_reaches_its_engine_with_no_rank() {
    const REQUESTS: usize = 4;
    let (address, sent) = spawn_engine().await;
    let ranks = [ranked(0, 0, 2), ranked(0, 1, 2)];
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    for placer in PLACERS {
        let bed = Bed::at(|_| address.clone(), &ranks, false, placer).await;
        let mut routed = BTreeSet::new();
        for _ in 0..REQUESTS {
            let request = TranscriptionRequest {
                model: MODEL.to_string(),
                ..Default::default()
            };
            let audio = AudioFile {
                bytes: Bytes::from_static(b"not real audio"),
                file_name: "test.wav".to_string(),
                content_type: Some("audio/wav".to_string()),
            };
            let response = bed
                .router
                .route_audio_transcriptions(None, &tenant, &request, audio, MODEL)
                .await;
            assert_eq!(response.status(), StatusCode::OK, "{placer:?}");
            let worker = response
                .headers()
                .get("x-smg-routed-worker-id")
                .and_then(|id| id.to_str().ok())
                .expect("the routed worker's id")
                .to_string();
            routed.insert(worker);
            let body = to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("the answer's body");
            assert_eq!(body.as_ref(), ANSWER.as_bytes(), "{placer:?}");
        }
        let workers: BTreeSet<String> = bed.workers.iter().map(|w| w.url().to_string()).collect();
        assert_eq!(routed, workers, "{placer:?}: each rank's worker is routed");
    }
    let sent = sent.lock().expect("the engine's requests");
    assert_eq!(sent.len(), REQUESTS * PLACERS.len());
    for (path, form) in sent.iter() {
        assert_eq!(path, ROUTE);
        let form = String::from_utf8_lossy(form);
        assert!(form.contains("name=\"file\""), "no audio part: {form}");
        assert!(form.contains("name=\"model\""), "no model part: {form}");
        assert!(
            !form.contains("data_parallel_rank"),
            "the form names a rank: {form}"
        );
    }
}

fn kinds_spread(bed: &Bed) -> (usize, usize) {
    let at = |url: &str| {
        bed.workers
            .iter()
            .position(|w| w.url() == url)
            .expect("a worker of the pool")
    };
    let (mut chats, mut forms) = (BTreeSet::new(), BTreeSet::new());
    for _ in 0..4 {
        let placed = super::select_for(&bed.router, MODEL, None);
        chats.insert(at(placed.expect("a free pool places").target().url()));
        let placed = bed.select(&[]);
        forms.insert(at(placed.expect("a free pool places").target().url()));
    }
    (chats.len(), forms.len())
}

#[tokio::test]
async fn a_transcription_takes_its_turn_in_its_models_rotation() {
    let pool = [plain(0), plain(1), plain(2), plain(3)];
    for placer in PLACERS {
        let bed = Bed::of(&pool, false, placer).await;
        assert_eq!(kinds_spread(&bed), (2, 2), "{placer:?}");
    }
}
