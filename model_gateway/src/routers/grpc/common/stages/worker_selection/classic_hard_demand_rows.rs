//! Records the gateway's own single-worker selection answers to its hard demands, as rows the Grand
//! Central crate replays. Run: `CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> cargo test -p
//! smg --lib worker_selection::classic_hard_demand_rows -- --ignored --nocapture`.

use std::{collections::BTreeSet, fs, path::PathBuf, sync::Arc};

use axum::http::header::RETRY_AFTER;
use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use serde_json::{json, Map, Value};
use smg_grand_central::stages::StageRegistry;
use smg_worker::test_support::no_health_check;

use super::*;
use crate::{
    config::{types::PolicyConfig, RouterConfig},
    routers::{
        common::placement::tests::engine_on,
        grpc::{backend_client::BasicWorkerBuilder, utils::WorkerDecoding},
    },
};

const MODEL: &str = "m";
const ROUNDS: usize = 16;
const OWN: &str = multimodal::GATEWAY_PIPELINE_PROCESSOR;
const ENGINE: &str = "engine";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sheet {
    Wire,
    Media,
    Window,
    Decider,
}

impl Sheet {
    const ALL: [Self; 4] = [Self::Wire, Self::Media, Self::Window, Self::Decider];

    const fn name(self) -> &'static str {
        match self {
            Self::Wire => "retry_wire",
            Self::Media => "media_refs",
            Self::Window => "context_window",
            Self::Decider => "constraint_decider",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Free,
    Over,
    Down,
}

impl State {
    const fn name(self) -> &'static str {
        match self {
            Self::Free => "free",
            Self::Over => "over",
            Self::Down => "down",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Transport {
    Grpc,
    Zmq,
}

impl Transport {
    const fn name(self) -> &'static str {
        match self {
            Self::Grpc => "grpc",
            Self::Zmq => "zmq",
        }
    }

    const fn mode(self) -> ConnectionMode {
        match self {
            Self::Grpc => ConnectionMode::Grpc,
            Self::Zmq => ConnectionMode::Zmq,
        }
    }
}

fn runtime_name(runtime: RuntimeType) -> String {
    format!("{runtime:?}").to_lowercase()
}

#[derive(Clone, Copy)]
struct Member {
    runtime: RuntimeType,
    transport: Transport,
    state: State,
    window: Option<u32>,
    processor: Option<&'static str>,
    language_only: bool,
    hints: bool,
    decoding: [Option<&'static str>; 3],
}

const fn on(runtime: RuntimeType) -> Member {
    Member {
        runtime,
        transport: Transport::Grpc,
        state: State::Free,
        window: None,
        processor: None,
        language_only: false,
        hints: false,
        decoding: [None, None, None],
    }
}

impl Member {
    const fn zmq(self) -> Self {
        Self {
            transport: Transport::Zmq,
            ..self
        }
    }

    const fn state(self, state: State) -> Self {
        Self { state, ..self }
    }

    const fn window(self, window: u32) -> Self {
        Self {
            window: Some(window),
            ..self
        }
    }

    const fn processor(self, processor: &'static str) -> Self {
        Self {
            processor: Some(processor),
            ..self
        }
    }

    const fn language_only(self) -> Self {
        Self {
            language_only: true,
            ..self
        }
    }

    const fn hints(self) -> Self {
        Self {
            hints: true,
            ..self
        }
    }

    const fn decoding(
        self,
        policy: Option<&'static str>,
        start: Option<&'static str>,
        vocabulary: Option<&'static str>,
    ) -> Self {
        Self {
            decoding: [policy, start, vocabulary],
            ..self
        }
    }

    fn labels(&self) -> Vec<(&'static str, &'static str)> {
        let mut labels = Vec::new();
        if let Some(processor) = self.processor {
            labels.push(("mm_processor", processor));
        }
        if self.hints {
            labels.push(("mm_item_hints", "true"));
        }
        if self.language_only {
            labels.push(("supports_vision", "false"));
        }
        let names = [
            "constrained_decoding",
            "constrained_decoding_start",
            "structural_tag_vocabulary",
        ];
        for (name, value) in names.into_iter().zip(self.decoding) {
            if let Some(value) = value {
                labels.push((name, value));
            }
        }
        labels
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pin {
    Any,
    Only,
    Never,
}

impl Pin {
    const fn name(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::Only => "only",
            Self::Never => "never",
        }
    }

    const fn of(self) -> PipelinePin {
        match self {
            Self::Any => PipelinePin::Any,
            Self::Only => PipelinePin::Only,
            Self::Never => PipelinePin::Never,
        }
    }
}

#[derive(Clone, Copy)]
struct Request {
    /// The wire of the retained plan on a retry; none on a first attempt.
    wire: Option<(RuntimeType, Transport)>,
    refs: Option<Pin>,
    hints: bool,
    vision: bool,
    window: Option<(usize, bool, Option<u32>)>,
    decided_on: Option<usize>,
}

const ANY: Request = Request {
    wire: None,
    refs: None,
    hints: false,
    vision: false,
    window: None,
    decided_on: None,
};

const fn wired(runtime: RuntimeType, transport: Transport) -> Request {
    Request {
        wire: Some((runtime, transport)),
        ..ANY
    }
}

const fn refs(pin: Pin) -> Request {
    Request {
        refs: Some(pin),
        ..ANY
    }
}

/// A hint rides an image or a video reference and no other part, and either is pixel media.
const fn hinted(pin: Pin) -> Request {
    Request {
        refs: Some(pin),
        hints: true,
        vision: true,
        ..ANY
    }
}

const fn pixels() -> Request {
    Request {
        vision: true,
        ..ANY
    }
}

const fn input(tokens: usize) -> Request {
    Request {
        window: Some((tokens, false, None)),
        ..ANY
    }
}

const fn scored(tokens: usize) -> Request {
    Request {
        window: Some((tokens, true, None)),
        ..ANY
    }
}

const fn budget(tokens: usize, budget: u32) -> Request {
    Request {
        window: Some((tokens, false, Some(budget))),
        ..ANY
    }
}

const fn decided(on: usize) -> Request {
    Request {
        decided_on: Some(on),
        ..ANY
    }
}

impl Request {
    const fn with_pixels(self) -> Self {
        Self {
            vision: true,
            ..self
        }
    }

    const fn on_wire(self, runtime: RuntimeType, transport: Transport) -> Self {
        Self {
            wire: Some((runtime, transport)),
            ..self
        }
    }

    fn json(&self) -> Value {
        let mut out = Map::new();
        if let Some((runtime, transport)) = self.wire {
            out.insert(
                "wire".into(),
                json!({"runtime": runtime_name(runtime), "transport": transport.name()}),
            );
        }
        if let Some(pin) = self.refs {
            out.insert("references".into(), json!(pin.name()));
        }
        if self.hints {
            out.insert("hints".into(), json!(true));
        }
        if self.vision {
            out.insert("pixels".into(), json!(true));
        }
        if let Some((tokens, scoring, budget)) = self.window {
            out.insert("input_tokens".into(), json!(tokens));
            if scoring {
                out.insert("scoring_position".into(), json!(true));
            }
            if let Some(budget) = budget {
                out.insert("output_tokens".into(), json!(budget));
            }
        }
        if let Some(on) = self.decided_on {
            out.insert("decided_on".into(), json!(on));
        }
        Value::Object(out)
    }
}

pub(super) struct Row {
    sheet: Sheet,
    name: &'static str,
    /// Whether an all-overloaded pool is shed (`--worker-overload-shed`).
    shed: bool,
    workers: Vec<Member>,
    requests: Vec<Request>,
}

fn row(sheet: Sheet, name: &'static str, workers: &[Member], requests: &[Request]) -> Row {
    Row {
        sheet,
        name,
        shed: false,
        workers: workers.to_vec(),
        requests: requests.to_vec(),
    }
}

impl Row {
    fn shedding(self) -> Self {
        Self { shed: true, ..self }
    }

    pub(super) const fn name(&self) -> &'static str {
        self.name
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Placer {
    Classic,
    Engine,
}

struct Bed {
    stage: WorkerSelectionStage,
    workers: Vec<Arc<dyn Worker>>,
}

impl Bed {
    fn of(row: &Row, placer: Placer) -> Self {
        let registry = Arc::new(WorkerRegistry::new());
        registry.set_overload_shed(row.shed);
        let mut workers = Vec::new();
        for (at, member) in row.workers.iter().enumerate() {
            let url = match member.transport {
                Transport::Grpc => format!("grpc://127.0.0.1:{}", 9400 + at),
                Transport::Zmq => format!("ipc:///tmp/smg-classic-hard-demand-{at}"),
            };
            let mut card = ModelCard::new(MODEL);
            if let Some(window) = member.window {
                card = card.with_context_length(window);
            }
            let mut builder = BasicWorkerBuilder::new(url)
                .model(card)
                .worker_type(WorkerType::Regular)
                .connection_mode(member.transport.mode())
                .runtime_type(member.runtime)
                .health_config(no_health_check());
            for (key, value) in member.labels() {
                builder = builder.label(key, value);
            }
            let worker: Arc<dyn Worker> = Arc::new(builder.build());
            worker.set_status(WorkerStatus::Ready);
            registry
                .register(Arc::clone(&worker))
                .expect("a worker of the row registers");
            worker.set_status(if member.state == State::Down {
                WorkerStatus::NotReady
            } else {
                WorkerStatus::Ready
            });
            registry.set_worker_overloaded(&worker, member.state == State::Over);
            workers.push(worker);
        }
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        if placer == Placer::Engine {
            // A row states overload by each worker's flag, under no load limit.
            let settings = RouterConfig {
                policy: PolicyConfig::RoundRobin,
                worker_overload_shed: row.shed,
                ..RouterConfig::default().unreported()
            };
            let document = settings
                .policy_document()
                .expect("the settings mean a document");
            let spec = settings
                .hosted_policy(&document, &StageRegistry::builtin())
                .expect("a document the gateway hosts");
            engine_on(&policies, spec);
        }
        let stage = WorkerSelectionStage::new(
            registry,
            Arc::new(policies),
            WorkerSelectionMode::Regular,
            None,
        );
        Self { stage, workers }
    }

    fn worker_json(&self, sheet: Sheet, at: usize, member: &Member) -> Value {
        let worker = &self.workers[at];
        let mut out = Map::new();
        out.insert("runtime".into(), json!(runtime_name(member.runtime)));
        out.insert("transport".into(), json!(member.transport.name()));
        out.insert("state".into(), json!(member.state.name()));
        match sheet {
            Sheet::Wire => {}
            Sheet::Media => {
                if let Some(processor) = member.processor {
                    out.insert("mm_processor".into(), json!(processor));
                }
                if member.hints {
                    out.insert("mm_item_hints".into(), json!("true"));
                }
                if member.language_only {
                    out.insert("supports_vision".into(), json!("false"));
                }
                out.insert(
                    "processes_references".into(),
                    json!(accepts_media_refs(worker.as_ref())),
                );
                out.insert(
                    "gateway_pipeline".into(),
                    json!(pipeline_admits(PipelinePin::Only, worker.as_ref())),
                );
                out.insert(
                    "applies_hints".into(),
                    json!(multimodal::worker_applies_hints(worker.as_ref())),
                );
                out.insert("vision".into(), json!(vision_capable(worker.as_ref())));
            }
            Sheet::Window => {
                if let Some(window) = member.window {
                    out.insert("window".into(), json!(window));
                }
            }
            Sheet::Decider => {
                for (name, value) in member.labels() {
                    out.insert(name.into(), json!(value));
                }
                let decoding = WorkerDecoding::of(Some(&WorkerSelection::Single {
                    worker: Arc::clone(worker).into(),
                }));
                out.insert(
                    "policy".into(),
                    json!(format!("{:?}", decoding.policy).to_lowercase()),
                );
                out.insert("whole_turn".into(), json!(decoding.takes_the_whole_turn()));
                out.insert(
                    "vocabulary".into(),
                    json!(format!("{:?}", decoding.vocabulary).to_lowercase()),
                );
            }
        }
        Value::Object(out)
    }

    async fn answer(&self, request: &Request) -> Value {
        let pin = request.refs.map_or(PipelinePin::Any, Pin::of);
        let wire = request.wire.map(|(runtime, transport)| WireConstraint {
            runtime,
            connection: transport.mode(),
            requires_media_refs: request.refs.is_some(),
            pipeline: pin,
            hints: request.hints,
            detail: false,
        });
        let media = MediaDemands {
            media_refs: request.refs.is_some(),
            vision: request.vision,
            pipeline: pin,
            refs_stripped_decode: false,
            hints: request.hints,
            detail: false,
        };
        let context = request
            .window
            .map_or_else(ContextRequirements::default, |(tokens, scoring, budget)| {
                ContextRequirements::of_demand(tokens, scoring, budget)
            });
        let decided_on = request.decided_on.map(|at| {
            WorkerDecoding::of(Some(&WorkerSelection::Single {
                worker: Arc::clone(&self.workers[at]).into(),
            }))
        });
        let alike =
            |worker: &dyn Worker| decided_on.is_none_or(|decoding| decoding.decides_alike(worker));
        let admits: Option<CandidateFilter<'_>> = decided_on.is_some().then_some(&alike);
        let mut placed = BTreeSet::new();
        for _ in 0..ROUNDS * self.workers.len().max(1) {
            let worker = match self.stage.select_regular(
                MODEL,
                context,
                media,
                admits,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                wire,
                &[],
                placement::Stated::nothing,
                placement::OwnPlacer(self.stage.policy_registry.engine()),
                None,
                None,
            ) {
                Ok(worker) => worker,
                Err(miss) => {
                    assert!(placed.is_empty(), "a request placed once is placed again");
                    let refusal = self.stage.context_selection_failure(
                        MODEL,
                        wire,
                        media,
                        CachePartitionDemand::default(),
                        context,
                        miss,
                        None,
                    );
                    return refused(refusal).await;
                }
            };
            let at = self
                .workers
                .iter()
                .position(|w| w.url() == worker.url())
                .expect("a worker of the row");
            placed.insert(at);
        }
        json!({"placed": placed.into_iter().collect::<Vec<_>>()})
    }
}

async fn refused(refusal: Response) -> Value {
    let status = refusal.status().as_u16();
    let code = error::extract_error_code_from_response(&refusal).to_string();
    let retry_after = refusal.headers().contains_key(RETRY_AFTER);
    let body = axum::body::to_bytes(refusal.into_body(), usize::MAX)
        .await
        .expect("a refusal's body is read");
    let message = serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|body| body["error"]["message"].as_str().map(str::to_string))
        .unwrap_or_default();
    json!({"refused": {"status": status, "code": code, "retry_after": retry_after, "message": message}})
}

pub(super) async fn recorded(row: &Row, placer: Placer) -> Value {
    let bed = Bed::of(row, placer);
    assert_eq!(
        bed.stage.policy_registry.engine().is_some(),
        placer == Placer::Engine,
        "{}: the stage holds an engine exactly where Grand Central places",
        row.name
    );
    let workers: Vec<Value> = row
        .workers
        .iter()
        .enumerate()
        .map(|(at, member)| bed.worker_json(row.sheet, at, member))
        .collect();
    let mut answers = Vec::new();
    for request in &row.requests {
        answers.push(bed.answer(request).await);
    }
    json!({
        "name": row.name,
        "shed": row.shed,
        "workers": workers,
        "requests": row.requests.iter().map(Request::json).collect::<Vec<_>>(),
        "answers": answers,
    })
}

fn rows() -> Vec<Row> {
    use RuntimeType::{Sglang, TokenSpeed, Vllm};
    use Transport::{Grpc, Zmq};
    let mut rows = vec![
        row(
            Sheet::Wire,
            "a-retry-stays-on-its-runtime-and-its-transport",
            &[on(Sglang), on(Vllm), on(Vllm).zmq(), on(TokenSpeed)],
            &[
                ANY,
                wired(Vllm, Grpc),
                wired(Vllm, Zmq),
                wired(Sglang, Grpc),
                wired(TokenSpeed, Grpc),
                wired(Sglang, Zmq),
                wired(TokenSpeed, Zmq),
            ],
        ),
        row(
            Sheet::Wire,
            "the-workers-of-a-wire-share-its-retries",
            &[on(Vllm), on(Sglang), on(Vllm), on(Vllm).zmq()],
            &[wired(Vllm, Grpc), wired(Sglang, Grpc)],
        ),
        row(
            Sheet::Wire,
            "a-wire-whose-worker-is-down-is-not-left",
            &[on(Vllm).state(State::Down), on(Sglang), on(Vllm).zmq()],
            &[wired(Vllm, Grpc)],
        ),
        row(
            Sheet::Wire,
            "a-worker-of-the-wire-over-its-thresholds-yields-to-one-under-them",
            &[on(Vllm).state(State::Over), on(Vllm), on(Sglang)],
            &[wired(Vllm, Grpc)],
        ),
        row(
            Sheet::Wire,
            "a-wire-over-on-every-worker-is-steered",
            &[
                on(Vllm).state(State::Over),
                on(Vllm).state(State::Over),
                on(Sglang),
            ],
            &[wired(Vllm, Grpc)],
        ),
        row(
            Sheet::Wire,
            "a-wire-over-on-every-worker-is-shed-where-shedding-is-on",
            &[
                on(Vllm).state(State::Over),
                on(Vllm).state(State::Over),
                on(Sglang),
            ],
            &[wired(Vllm, Grpc)],
        )
        .shedding(),
        row(
            Sheet::Wire,
            "a-wire-no-worker-of-the-model-is-on",
            &[on(Sglang), on(Vllm).zmq()],
            &[wired(Vllm, Grpc), wired(TokenSpeed, Grpc)],
        ),
        row(Sheet::Wire, "a-model-no-worker-serves", &[], &[ANY]),
        row(
            Sheet::Media,
            "references-go-to-the-workers-that-process-them",
            &[
                on(Vllm),
                on(Vllm).processor(OWN),
                on(Vllm).processor(ENGINE),
                on(Sglang).processor(OWN),
                on(Sglang).processor(ENGINE),
                on(Sglang),
                on(TokenSpeed).processor(OWN),
                on(Vllm).processor(OWN).zmq(),
            ],
            &[
                ANY,
                refs(Pin::Any),
                refs(Pin::Only),
                refs(Pin::Never),
                refs(Pin::Any).on_wire(Vllm, Grpc),
                refs(Pin::Only).on_wire(Sglang, Grpc),
                refs(Pin::Never).on_wire(Sglang, Grpc),
            ],
        ),
        row(
            Sheet::Media,
            "pixel-media-goes-to-a-worker-with-a-vision-encoder",
            &[
                on(Vllm),
                on(Vllm).language_only(),
                on(Vllm).processor(OWN),
                on(Vllm).processor(OWN).language_only(),
            ],
            &[
                pixels(),
                refs(Pin::Any),
                refs(Pin::Any).with_pixels(),
                refs(Pin::Only).with_pixels(),
            ],
        ),
        row(
            Sheet::Media,
            "no-worker-has-a-vision-encoder",
            &[on(Vllm).language_only(), on(Sglang).language_only()],
            &[pixels(), refs(Pin::Any).with_pixels()],
        ),
        row(
            Sheet::Media,
            "no-worker-processes-references",
            &[on(Vllm), on(Sglang), on(TokenSpeed).processor(OWN)],
            &[refs(Pin::Any), refs(Pin::Only), refs(Pin::Never)],
        ),
        row(
            Sheet::Media,
            "the-workers-that-process-references-stand-on-the-other-side-of-the-pin",
            &[on(Vllm).processor(ENGINE), on(Vllm)],
            &[refs(Pin::Only), refs(Pin::Never), refs(Pin::Any)],
        ),
        row(
            Sheet::Media,
            "the-workers-that-process-references-run-the-pipeline-a-plan-pins-away",
            &[on(Vllm).processor(OWN), on(Sglang).processor(OWN)],
            &[refs(Pin::Never), refs(Pin::Only)],
        ),
        row(
            Sheet::Media,
            "the-one-worker-that-processes-references-is-down",
            &[on(Vllm).processor(OWN).state(State::Down), on(Vllm)],
            &[refs(Pin::Any), ANY],
        ),
        row(
            Sheet::Media,
            "the-workers-that-process-references-are-over-their-thresholds",
            &[
                on(Vllm).processor(OWN).state(State::Over),
                on(Vllm).processor(ENGINE).state(State::Over),
                on(Vllm),
            ],
            &[refs(Pin::Any), refs(Pin::Only)],
        ),
        row(
            Sheet::Media,
            "the-workers-that-process-references-are-over-and-shedding-is-on",
            &[
                on(Vllm).processor(OWN).state(State::Over),
                on(Vllm).processor(ENGINE).state(State::Over),
                on(Vllm),
            ],
            &[refs(Pin::Any), refs(Pin::Only)],
        )
        .shedding(),
        row(
            Sheet::Media,
            "references-and-no-worker-of-the-model",
            &[],
            &[refs(Pin::Any), pixels()],
        ),
        // The first row's two requests on the other runtime's wire state the stage's order of
        // refusals, not a retry a gateway keeps; the pin is judged ahead of the hints.
        row(
            Sheet::Media,
            "hinted-references-go-to-the-workers-that-apply-hints",
            &[
                on(Vllm).processor(OWN).hints(),
                on(Vllm).processor(OWN),
                on(Vllm).processor(ENGINE).hints(),
                on(Vllm).processor(ENGINE),
                on(Sglang).processor(OWN).hints(),
            ],
            &[
                refs(Pin::Any).with_pixels(),
                hinted(Pin::Any),
                hinted(Pin::Only),
                hinted(Pin::Never),
                hinted(Pin::Any).on_wire(Vllm, Grpc),
                hinted(Pin::Any).on_wire(Sglang, Grpc),
                hinted(Pin::Never).on_wire(Sglang, Grpc),
            ],
        ),
        row(
            Sheet::Media,
            "no-worker-that-processes-references-applies-hints",
            &[
                on(Vllm).processor(OWN),
                on(Vllm).processor(ENGINE),
                on(Sglang).processor(OWN).hints(),
            ],
            &[
                refs(Pin::Any).with_pixels(),
                hinted(Pin::Any),
                hinted(Pin::Only),
                hinted(Pin::Never),
                hinted(Pin::Any).on_wire(Vllm, Grpc),
            ],
        ),
        row(
            Sheet::Window,
            "each-bound-is-held-against-the-window-alone",
            &[
                on(Vllm).window(100),
                on(Vllm).window(200),
                on(Vllm),
                on(Vllm).window(50).zmq(),
            ],
            &[
                ANY,
                input(100),
                input(101),
                scored(100),
                scored(99),
                budget(0, 100),
                budget(0, 101),
                budget(60, 60),
                budget(100, 100),
                budget(150, 150),
                input(200),
                input(201),
                scored(200),
            ],
        ),
        row(
            Sheet::Window,
            "no-window-holds-the-input",
            &[on(Vllm).window(100), on(Vllm).window(200)],
            &[input(201), scored(200), input(1000)],
        ),
        row(
            Sheet::Window,
            "no-window-holds-the-budget",
            &[on(Vllm).window(100), on(Vllm).window(200)],
            &[budget(0, 201), budget(10, 201), budget(201, 201)],
        ),
        row(
            Sheet::Window,
            "the-widest-window-is-read-on-the-retry-s-wire",
            &[
                on(Sglang).window(400),
                on(Vllm).window(100),
                on(Vllm).window(120),
            ],
            &[
                input(150),
                input(150).on_wire(Vllm, Grpc),
                input(110).on_wire(Vllm, Grpc),
                input(500),
            ],
        ),
        row(
            Sheet::Window,
            "the-worker-whose-window-holds-the-request-is-down",
            &[
                on(Vllm).window(100),
                on(Vllm).window(200).state(State::Down),
            ],
            &[input(150), input(50), input(250)],
        ),
        row(
            Sheet::Window,
            "the-worker-whose-window-holds-the-request-is-over-its-thresholds",
            &[
                on(Vllm).window(100),
                on(Vllm).window(200).state(State::Over),
            ],
            &[input(150), input(50)],
        ),
        row(
            Sheet::Window,
            "the-worker-whose-window-holds-the-request-is-over-and-shedding-is-on",
            &[
                on(Vllm).window(100),
                on(Vllm).window(200).state(State::Over),
            ],
            &[input(150), input(50)],
        )
        .shedding(),
        row(
            Sheet::Window,
            "a-pool-of-unknown-windows-takes-any-request",
            &[on(Vllm), on(Sglang)],
            &[input(1_000_000), budget(1_000_000, 1_000_000)],
        ),
    ];

    let whole = on(TokenSpeed).decoding(Some("always"), Some("first_token"), None);
    let later = on(TokenSpeed).decoding(Some("always"), Some("after_reasoning"), None);
    let unsaid = on(TokenSpeed).decoding(Some("always"), None, None);
    let asked = on(TokenSpeed);
    let older = on(TokenSpeed).decoding(Some("always"), Some("first_token"), Some("older"));
    let older_later =
        on(TokenSpeed).decoding(Some("always"), Some("after_reasoning"), Some("older"));
    rows.push(row(
        Sheet::Decider,
        "a-retry-stays-on-the-workers-that-decide-the-constraint-alike",
        &[
            whole,
            asked,
            later,
            whole,
            older,
            unsaid,
            older_later,
            older,
        ],
        &[
            ANY,
            decided(0),
            decided(1),
            decided(2),
            decided(4),
            decided(5),
            decided(6),
        ],
    ));
    rows.push(row(
        Sheet::Decider,
        "the-one-worker-that-decides-alike-is-down",
        &[whole.state(State::Down), asked, later],
        &[decided(0), decided(1)],
    ));
    rows.push(row(
        Sheet::Decider,
        "the-workers-that-decide-alike-are-over-their-thresholds",
        &[whole.state(State::Over), whole.state(State::Over), asked],
        &[decided(0), decided(2)],
    ));
    rows.push(
        row(
            Sheet::Decider,
            "the-workers-that-decide-alike-are-over-and-shedding-is-on",
            &[whole.state(State::Over), whole.state(State::Over), asked],
            &[decided(0), decided(2)],
        )
        .shedding(),
    );
    rows.push(
        row(
            Sheet::Decider,
            "a-pool-over-on-every-worker-is-shed-whoever-decides-alike",
            &[whole.state(State::Over), asked.state(State::Over)],
            &[decided(0), decided(1), ANY],
        )
        .shedding(),
    );
    rows
}

pub(super) fn hinted_rows() -> Vec<Row> {
    rows()
        .into_iter()
        .filter(|row| row.requests.iter().any(|request| request.hints))
        .collect()
}

pub(super) fn media_pools_asked_hinted() -> Vec<Row> {
    let asked = [hinted(Pin::Any), hinted(Pin::Only), hinted(Pin::Never)];
    let mut pools = Vec::new();
    for row in rows().into_iter().filter(|row| row.sheet == Sheet::Media) {
        let labelled = Row {
            sheet: row.sheet,
            name: row.name,
            shed: row.shed,
            workers: row.workers.iter().map(|worker| worker.hints()).collect(),
            requests: asked.to_vec(),
        };
        pools.push(Row {
            requests: asked.to_vec(),
            ..row
        });
        pools.push(labelled);
    }
    pools
}

#[tokio::test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
async fn record_the_classic_hard_demand_rows() {
    let out = PathBuf::from(
        std::env::var_os("CLASSIC_ROWS_OUT").expect("CLASSIC_ROWS_OUT names the output directory"),
    );
    let commit =
        std::env::var("CLASSIC_ROWS_COMMIT").expect("CLASSIC_ROWS_COMMIT names the commit");
    fs::create_dir_all(&out).expect("the output directory");
    let rows = rows();
    for sheet in Sheet::ALL {
        let mut written = Vec::new();
        for row in rows.iter().filter(|row| row.sheet == sheet) {
            let first = recorded(row, Placer::Classic).await;
            for _ in 1..20 {
                assert_eq!(
                    recorded(row, Placer::Classic).await,
                    first,
                    "{}: two recordings differ",
                    row.name
                );
            }
            println!("ROW {}: {}", row.name, first["answers"]);
            written.push(first);
        }
        let path = out.join(format!("{}.json", sheet.name()));
        let text = serde_json::to_string_pretty(&json!({
            "recorded_from": commit,
            "policy": sheet.name().replace('_', "-"),
            "rows": written,
        }))
        .expect("the sheet serializes");
        fs::write(&path, text + "\n").expect("the sheet is written");
        println!("{} rows -> {}", written.len(), path.display());
    }
}
