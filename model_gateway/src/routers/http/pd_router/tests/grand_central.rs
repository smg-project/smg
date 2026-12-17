//! Grand Central pair routing through the gateway's engine startup and HTTP dispatch.

use std::sync::{atomic::AtomicBool, Mutex, PoisonError};

use smg_grand_central::{
    document::{CanarySpec, DecodePick, PolicySpec, ProfileNames},
    engine::{Candidate, Decision, RequestFacts, Scorer, Target, TieBand, WorkerId},
    stages::{Lifecycle, StageRegistry},
    tracking::{EventSet, Lease, Outcome, ReleaseReason, Side},
};

use super::*;
use crate::{
    app_context::AppContextBuilder,
    config::{RouterConfig, RoutingMode},
    routers::common::{
        place_request::callers::{asking, OWN_TENANT},
        placement::hold::{limited_spec, until},
        snapshot::WorkerMonitor,
    },
};

const STAGE: &str = "of-the-case";

fn pair_router_under(stages: &StageRegistry, decode: DecodePick) -> (PDRouter, WorkerMonitor) {
    pair_router_with(stages, decode, None)
}

/// For a canary, [`pair_document`] takes a profile name and JSON with `percent` or `tenants`.
fn pair_router_with(
    stages: &StageRegistry,
    decode: DecodePick,
    canary: Option<(&str, Value)>,
) -> (PDRouter, WorkerMonitor) {
    pair_router_beside(stages, decode, canary, false)
}

fn pair_router_beside(
    stages: &StageRegistry,
    decode: DecodePick,
    canary: Option<(&str, Value)>,
    beside_a_match: bool,
) -> (PDRouter, WorkerMonitor) {
    let document = pair_document(decode, canary, beside_a_match);
    pair_router_started(&pair_config(document, false), stages)
}

/// [`STAGE`] is the sole scorer for the binding's decode profile unless a canary is supplied.
/// Then only the canary uses it and the binding keeps its stock profile.
/// `decode` controls whether to pick the decode with or after prefill.
/// `beside_a_match` prepends a long-prompt binding that shares the canary, if any.
fn pair_document(
    decode: DecodePick,
    canary: Option<(&str, Value)>,
    beside_a_match: bool,
) -> PolicySpec {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.generation = 1;
    let mut side = document.profiles["decode"].clone();
    side.score = vec![STAGE.into()];
    side.pick = "best".into();
    let ranked = canary.as_ref().map_or("decode", |(name, _)| *name);
    document.profiles.insert(ranked.into(), side);
    if let Some((name, mut canary)) = canary {
        canary["profile"] = json!({"decode": name});
        let canary: CanarySpec = serde_json::from_value(canary).expect("a canary");
        for tenant in &canary.tenants {
            document.tenants.entry(tenant.clone()).or_default();
        }
        document.bindings[0].canary = Some(canary);
    }
    if beside_a_match {
        let mut long = document.bindings[0].clone();
        let sized = json!({"min": 4096});
        long.matcher.prompt_tokens = serde_json::from_value(sized).expect("a size's bounds");
        document.bindings.insert(0, long);
    }
    document.plans.pd_pair.decode = decode;
    document
}

fn pair_config(document: PolicySpec, scheduler: bool) -> RouterConfig {
    RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        },
        grand_central: true,
        policy_spec: Some(document),
        priority_scheduler_enabled: scheduler,
        ..RouterConfig::default()
    }
}

/// The engine reads load from the returned monitor.
fn pair_router_started(config: &RouterConfig, stages: &StageRegistry) -> (PDRouter, WorkerMonitor) {
    let router = create_test_pd_router();
    let monitor = WorkerMonitor::new(
        Arc::clone(&router.worker_registry),
        Arc::clone(&router.policy_registry),
        1,
        false,
        true,
    );
    AppContextBuilder::start_engine_by_hand(
        config,
        Some(stages),
        &router.policy_registry,
        &router.worker_registry,
        &monitor,
    )
    .expect("the start takes the document over the table");
    (router, monitor)
}

fn table_with(scorer: impl Fn() -> Box<dyn Scorer> + Send + Sync + 'static) -> StageRegistry {
    let mut stages = StageRegistry::builtin();
    stages.scorer(STAGE, scorer).expect("a free name");
    stages
}

// ---- the rank on the wire ------------------------------------------------------------------

const RANKS: usize = 4;

#[derive(Debug)]
struct WantsRank(Arc<AtomicUsize>);

impl Lifecycle for WantsRank {}

impl Scorer for WantsRank {
    fn name(&self) -> &'static str {
        STAGE
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let wanted = self.0.load(Ordering::Relaxed);
        for (score, &row) in out.iter_mut().zip(kept) {
            let rank = usize::from(candidates[row as usize].dp_rank);
            *score = if rank == wanted { 1.0 } else { 0.0 };
        }
        TieBand::NORMALIZED
    }
}

/// Startup rejects the rank scheduler with a supplied spec. Consecutive repeats rule out
/// round-robin selection across the ranks at one address.
#[tokio::test]
async fn the_decode_sides_rank_on_the_wire_is_the_picked_rows_own() {
    let (prefill_url, prefill_seen) = spawn_recording_stub("{}").await;
    let (decode_url, decode_seen) = spawn_recording_stub("{}").await;
    let wanted = Arc::new(AtomicUsize::new(0));
    let asked = Arc::clone(&wanted);
    let stages = table_with(move || Box::new(WantsRank(Arc::clone(&asked))));
    let (router, _monitor) = pair_router_under(&stages, DecodePick::WithPrefill);
    router
        .worker_registry
        .register_or_replace(Arc::from(create_test_worker(
            prefill_url,
            WorkerType::Prefill,
            true,
        )));
    for rank in 0..RANKS {
        let row = BasicWorkerBuilder::new(decode_url.clone())
            .worker_type(WorkerType::Decode)
            .dp_config(rank, RANKS)
            .build();
        row.set_status(openai_protocol::worker::WorkerStatus::Ready);
        router.worker_registry.register_or_replace(Arc::new(row));
    }
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    for rank in [2, 2, 0, 3, 3, 1] {
        wanted.store(rank, Ordering::Relaxed);
        let request: GenerateRequest =
            serde_json::from_value(json!({"text": "hi"})).expect("valid generate request");
        let response = router
            .route_generate(None, &tenant, request, UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        let (to_prefill, to_decode) = (taken(&prefill_seen), taken(&decode_seen));
        assert_eq!((to_prefill.len(), to_decode.len()), (1, 1));
        let (prefill_body, decode_body) = (&to_prefill[0].1, &to_decode[0].1);
        assert_eq!(decode_body["routed_dp_rank"], json!(rank));
        assert_eq!(prefill_body.get("routed_dp_rank"), None);
        assert_eq!(decode_body.get("disagg_prefill_dp_rank"), None);
    }
}

/// Rank headers in request order, including absent headers.
type Ranks = Arc<Mutex<Vec<Option<String>>>>;

/// `then` runs after recording the rank and before returning the chat response.
async fn spawn_noting_rank(then: impl Fn() + Clone + Send + Sync + 'static) -> (String, Ranks) {
    let ranks = Ranks::default();
    let log = Arc::clone(&ranks);
    let app = axum::Router::new().fallback(axum::routing::any(move |request: Request| {
        let (log, then) = (Arc::clone(&log), then.clone());
        async move {
            let rank = rank_header(&request);
            log.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(rank);
            then();
            (
                [(CONTENT_TYPE, "application/json")],
                r#"{"object":"chat.completion"}"#,
            )
        }
    }));
    (spawn_stub(app).await, ranks)
}

fn noted(ranks: &Ranks) -> Vec<Option<String>> {
    std::mem::take(&mut *ranks.lock().unwrap_or_else(PoisonError::into_inner))
}

/// For these vLLM rows the router sends prefill first, allowing a later `AfterPrefill` pick.
fn sequential_row(
    url: &str,
    worker_type: WorkerType,
    rank: Option<usize>,
    ranks: usize,
) -> Arc<dyn Worker> {
    let row = BasicWorkerBuilder::new(url)
        .worker_type(worker_type)
        .runtime_type(RuntimeType::Vllm);
    let row = match rank {
        Some(rank) => row.dp_config(rank, ranks),
        None => row,
    };
    let row: Arc<dyn Worker> = Arc::new(row.build());
    row.set_status(openai_protocol::worker::WorkerStatus::Ready);
    row
}

async fn chat_answer(router: &PDRouter) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 50,
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("valid chat request");
    router
        .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
        .await
}

async fn one_chat(router: &PDRouter) {
    let response = chat_answer(router).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    drop(body.expect("the decode's answer"));
}

/// Either decode engine may receive the request. The prefill rank belongs to its own engine.
#[tokio::test]
async fn a_pair_sent_prefill_first_names_the_picked_rows_rank() {
    let (prefill_url, to_prefill) = spawn_noting_rank(|| ()).await;
    let (one_url, to_one) = spawn_noting_rank(|| ()).await;
    let (other_url, to_other) = spawn_noting_rank(|| ()).await;
    let wanted = Arc::new(AtomicUsize::new(0));
    let asked = Arc::clone(&wanted);
    let stages = table_with(move || Box::new(WantsRank(Arc::clone(&asked))));
    let (router, _monitor) = pair_router_under(&stages, DecodePick::WithPrefill);
    for rank in 0..2 {
        for (url, worker_type) in [
            (&prefill_url, WorkerType::Prefill),
            (&one_url, WorkerType::Decode),
            (&other_url, WorkerType::Decode),
        ] {
            let row = sequential_row(url, worker_type, Some(rank), 2);
            router.worker_registry.register_or_replace(row);
        }
    }

    for rank in [1, 1, 0, 1, 0, 0] {
        wanted.store(rank, Ordering::Relaxed);
        one_chat(&router).await;

        let mut to_decodes = noted(&to_one);
        to_decodes.append(&mut noted(&to_other));
        assert_eq!(to_decodes, [Some(rank.to_string())]);
        let prefill_ranks = noted(&to_prefill);
        assert!(
            matches!(prefill_ranks.as_slice(), [Some(sent)] if sent == "0" || sent == "1"),
            "{prefill_ranks:?}"
        );
    }
}

/// Changing the preferred rank as prefill answers distinguishes the two picks.
#[tokio::test]
async fn a_decode_that_moved_is_sent_the_rank_of_the_row_it_moved_to() {
    let wanted = Arc::new(AtomicUsize::new(0));
    let answered = Arc::clone(&wanted);
    let (prefill_url, to_prefill) =
        spawn_noting_rank(move || answered.store(1, Ordering::Relaxed)).await;
    let (decode_url, to_decode) = spawn_noting_rank(|| ()).await;
    let asked = Arc::clone(&wanted);
    let stages = table_with(move || Box::new(WantsRank(Arc::clone(&asked))));
    let (router, _monitor) = pair_router_under(&stages, DecodePick::AfterPrefill);
    let registry = &router.worker_registry;
    registry.register_or_replace(sequential_row(&prefill_url, WorkerType::Prefill, None, 1));
    for rank in 0..2 {
        registry.register_or_replace(sequential_row(
            &decode_url,
            WorkerType::Decode,
            Some(rank),
            2,
        ));
    }

    one_chat(&router).await;

    assert_eq!(noted(&to_decode), [Some("1".to_string())]);
    assert_eq!(noted(&to_prefill), [None]);
}

// ---- which attempt asks its decode again ---------------------------------------------------

/// On the prefill-first path, classic policies never ask for a second decode pick.
/// Even with Grand Central, MoRI-IO fixes the decode because the prefill already knows its peer.
#[tokio::test]
async fn an_attempt_asks_again_the_decode_the_engine_placed_and_no_other() {
    let rows = |router: &PDRouter| {
        for (url, side) in [
            ("http://p:1", WorkerType::Prefill),
            ("http://d:1", WorkerType::Decode),
        ] {
            router
                .worker_registry
                .register_or_replace(sequential_row(url, side, None, 1));
        }
    };
    let inputs = PlacementInputs::default();

    let classic = create_test_pd_router();
    rows(&classic);
    let (_pair, guards) = classic
        .select_pd_pair_with_admission(
            UNKNOWN_MODEL_ID,
            inputs,
            None,
            placement::Stated::nothing,
            || None,
        )
        .await
        .expect("the classic policies pick the pair");
    assert!(!asks_decode_again(&KvConnectorMode::Nixl, &guards.decode));

    let stages = table_with(|| Box::new(WantsRank(Arc::default())));
    let (by_engine, _monitor) = pair_router_under(&stages, DecodePick::AfterPrefill);
    rows(&by_engine);
    let (_pair, guards) = by_engine
        .select_pd_pair_with_admission(
            UNKNOWN_MODEL_ID,
            inputs,
            None,
            placement::Stated::nothing,
            || None,
        )
        .await
        .expect("the engine places the pair");
    assert!(asks_decode_again(&KvConnectorMode::Nixl, &guards.decode));
    assert!(
        !asks_decode_again(&KvConnectorMode::MoriIo, &guards.decode),
        "a MoRI-IO prefill was told of its decode"
    );
}

// ---- a decode decided behind its prefill ---------------------------------------------------

/// Scorer and server events in order. One decision may call its scorer more than once.
/// Read and drop the full response before checking for decode completion.
type Said = Arc<Mutex<Vec<String>>>;

fn say(said: &Said, word: impl Into<String>) {
    let mut said = said.lock().unwrap_or_else(PoisonError::into_inner);
    said.push(word.into());
}

/// Subscribing to lease events makes the engine lease each pick. The scorer prefers `first`
/// until the prefill answers, then `later`.
#[derive(Debug)]
struct Hears {
    said: Said,
    answered: Arc<AtomicBool>,
    first: WorkerId,
    later: WorkerId,
}

impl Lifecycle for Hears {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        say(&self.said, format!("issued {:?}", lease.side));
    }

    fn on_dispatched(&self, _: &Lease, _: &Target, side: Side, _: u32) {
        say(&self.said, format!("dispatched {side:?}"));
    }

    fn on_completed(&self, _: &Lease, outcome: &Outcome) {
        say(&self.said, format!("ended {:?}", outcome.side));
    }

    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        say(&self.said, format!("released {:?}", lease.side));
    }
}

impl Scorer for Hears {
    fn name(&self) -> &'static str {
        STAGE
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        // Collapse consecutive scores, keeping every lease event.
        let asked_last = {
            let said = self.said.lock().unwrap_or_else(PoisonError::into_inner);
            said.last().is_some_and(|word| word == "scored")
        };
        if !asked_last {
            say(&self.said, "scored");
        }
        let front = if self.answered.load(Ordering::Relaxed) {
            self.later
        } else {
            self.first
        };
        for (score, &row) in out.iter_mut().zip(kept) {
            *score = if candidates[row as usize].id == front {
                1.0
            } else {
                0.0
            };
        }
        TieBand::NORMALIZED
    }
}

/// When given `answered`, the prefill sets it as it replies so [`Hears`] can change its ranking.
async fn spawn_saying(
    said: &Said,
    word: &'static str,
    reply: &'static str,
    answered: Option<&Arc<AtomicBool>>,
) -> String {
    let (said, answered) = (Arc::clone(said), answered.cloned());
    spawn_stub(axum::Router::new().fallback(axum::routing::any(move || {
        let (said, answered) = (Arc::clone(&said), answered.clone());
        async move {
            say(&said, word);
            if let Some(answered) = answered {
                answered.store(true, Ordering::Relaxed);
            }
            ([(CONTENT_TYPE, "application/json")], reply)
        }
    })))
    .await
}

async fn said_of_one_chat(
    started: impl FnOnce(StageRegistry) -> (PDRouter, WorkerMonitor),
) -> Vec<String> {
    said_of_one_chat_as("test-tenant", started).await
}

/// [`Hears`] and all three servers share one log so their events can be checked in order.
async fn said_of_one_chat_as(
    tenant: &str,
    started: impl FnOnce(StageRegistry) -> (PDRouter, WorkerMonitor),
) -> Vec<String> {
    let said = Said::default();
    let answered = Arc::new(AtomicBool::new(false));
    let prefill_url = spawn_saying(
        &said,
        "the prefill answers",
        r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#,
        Some(&answered),
    )
    .await;
    let chat_completion = r#"{"object":"chat.completion"}"#;
    let first_url = spawn_saying(
        &said,
        "the decode named first is asked",
        chat_completion,
        None,
    )
    .await;
    let later_url = spawn_saying(
        &said,
        "the decode decided later is asked",
        chat_completion,
        None,
    )
    .await;

    let (first, later) = (
        WorkerId::from_address(&first_url),
        WorkerId::from_address(&later_url),
    );
    let (heard, mark) = (Arc::clone(&said), Arc::clone(&answered));
    let stages = table_with(move || {
        Box::new(Hears {
            said: Arc::clone(&heard),
            answered: Arc::clone(&mark),
            first,
            later,
        })
    });
    let (router, _monitor) = started(stages);
    let [prefill, named_first] = sequential_pair(prefill_url, first_url);
    let decided_later: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(later_url)
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .build(),
    );
    decided_later.set_status(openai_protocol::worker::WorkerStatus::Ready);
    for worker in [prefill, named_first, decided_later] {
        router.worker_registry.register_or_replace(worker);
    }
    let tenant = TenantRequestMeta::new(TenantKey::new(tenant));

    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 50,
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("valid chat request");
    let response = router
        .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    drop(body.expect("the decode's answer"));

    let heard = said.lock().unwrap_or_else(PoisonError::into_inner);
    heard.clone()
}

/// Here the same profile scores both picks. `AfterPrefill` leases only the prefill at first.
/// Prefill completion falls between decode issue and dispatch. Neither side gets a release event.
const DECIDED_TWICE: [&str; 10] = [
    "scored",
    "issued Prefill",
    "dispatched Prefill",
    "the prefill answers",
    "scored",
    "issued Decode",
    "ended Prefill",
    "dispatched Decode",
    "the decode decided later is asked",
    "ended Decode",
];

#[tokio::test]
async fn a_decode_decided_behind_its_prefill_is_heard_behind_the_prefills_answer() {
    let started = |stages: StageRegistry| pair_router_under(&stages, DecodePick::AfterPrefill);
    assert_eq!(said_of_one_chat(started).await, DECIDED_TWICE);
}

const NEXT: &str = "next-d";

/// Startup rejects the pair canary at its path unless the host promises to pass the first
/// decision to the later pick. Without it that pick would use the binding's own profile.
#[test]
fn a_pair_its_canary_takes_is_the_canarys_at_both_decisions() {
    let started = |stages: StageRegistry| {
        let stages = RouterConfig::hosted_stages(Some(stages));
        let every = json!({"percent": 100});
        pair_router_with(&stages, DecodePick::AfterPrefill, Some((NEXT, every)))
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let chat = || runtime.block_on(said_of_one_chat(started));
    let said = metrics::with_local_recorder(&recorder, chat);
    assert_eq!(said, DECIDED_TWICE);

    // Only the first decision counts a decode selection, under the canary profile.
    let rendered = recorder.handle().render();
    let of_decodes = |line: &&str| {
        line.starts_with("smg_worker_selection_total{") && line.contains("worker_type=\"decode\"")
    };
    let decodes: Vec<&str> = rendered.lines().filter(of_decodes).collect();
    let under_next = format!("policy=\"{NEXT}\"");
    assert!(
        matches!(decodes.as_slice(), [line] if line.contains(&under_next) && line.ends_with(" 1")),
        "{rendered}"
    );
}

/// `stage_table` declares tenant support. The route must pass the same tenant at both decisions.
#[tokio::test]
async fn a_pairs_canary_by_tenants_takes_its_tenants_pairs_and_no_others() {
    let started = |stages: StageRegistry| {
        let stages = RouterConfig::default().stage_table(Some(stages));
        let listed = json!({"tenants": [OWN_TENANT]});
        pair_router_with(&stages, DecodePick::AfterPrefill, Some((NEXT, listed)))
    };
    assert_eq!(
        said_of_one_chat_as(OWN_TENANT, started).await,
        DECIDED_TWICE
    );

    let said = said_of_one_chat_as("auth:other", started).await;
    let asked = |word: &&String| word.ends_with("is asked");
    assert!(!said.iter().any(|word| word == "scored"), "{said:?}");
    assert_eq!(said.iter().filter(asked).count(), 1, "{said:?}");
}

#[tokio::test]
async fn a_pairs_canary_beside_a_match_is_the_canarys_at_both_decisions() {
    let started = |stages: StageRegistry| {
        let stages = RouterConfig::hosted_stages(Some(stages));
        let every = json!({"percent": 100});
        pair_router_beside(&stages, DecodePick::AfterPrefill, Some((NEXT, every)), true)
    };
    assert_eq!(said_of_one_chat(started).await, DECIDED_TWICE);
}

#[tokio::test]
async fn a_pairs_canary_beside_two_decode_profiles_is_the_canarys_at_both_decisions() {
    let started = |stages: StageRegistry| {
        let stages = RouterConfig::hosted_stages(Some(stages));
        let every = json!({"percent": 100});
        let canary = Some((NEXT, every));
        let mut document = pair_document(DecodePick::AfterPrefill, canary, true);
        let twin = document.profiles["decode"].clone();
        document.profiles.insert("long-d".into(), twin);
        let Some(ProfileNames::Sides(long)) = &mut document.bindings[0].profile else {
            panic!("a pair binding names its profiles by side");
        };
        long.insert("decode".to_owned(), "long-d".to_owned());
        pair_router_started(&pair_config(document, false), &stages)
    };
    assert_eq!(said_of_one_chat(started).await, DECIDED_TWICE);
}

/// Only the chat binding's canary uses [`STAGE`], so the log distinguishes the two canaries.
#[tokio::test]
async fn a_canarys_pair_is_asked_again_by_the_canary_of_its_own_binding() {
    let started = |stages: StageRegistry| {
        let stages = RouterConfig::hosted_stages(Some(stages));
        let every = json!({"percent": 100});
        let canary = Some((NEXT, every));
        let mut document = pair_document(DecodePick::AfterPrefill, canary, true);
        let twin = document.profiles["decode"].clone();
        document.profiles.insert("long-next".into(), twin);
        let long = document.bindings[0].canary.as_mut();
        let ProfileNames::Sides(long) = &mut long.expect("the long prompts' canary").profile else {
            panic!("a pair's canary names its profiles by side");
        };
        long.insert("decode".to_owned(), "long-next".to_owned());
        pair_router_started(&pair_config(document, false), &stages)
    };
    assert_eq!(said_of_one_chat(started).await, DECIDED_TWICE);
}

// ---- the ask keeps the shape the two sides were built for ----------------------------------

/// The prefill reports no transport, so the pair index allows both decodes. The second pick
/// must exclude MoRI-IO because it would wait for a transfer the prefill never set up.
#[tokio::test]
async fn a_decode_asked_again_does_not_move_to_a_moriio_engine() {
    let said = Said::default();
    let answered = Arc::new(AtomicBool::new(false));
    let prefill_url = spawn_saying(&said, "the prefill answers", "{}", Some(&answered)).await;
    let chat_completion = r#"{"object":"chat.completion"}"#;
    let first_url = spawn_saying(
        &said,
        "the decode named first is asked",
        chat_completion,
        None,
    )
    .await;
    let moriio_url =
        spawn_saying(&said, "the MoRI-IO decode is asked", chat_completion, None).await;

    let (first, later) = (
        WorkerId::from_address(&first_url),
        WorkerId::from_address(&moriio_url),
    );
    let (heard, mark) = (Arc::clone(&said), Arc::clone(&answered));
    let stages = table_with(move || {
        Box::new(Hears {
            said: Arc::clone(&heard),
            answered: Arc::clone(&mark),
            first,
            later,
        })
    });
    let (router, _monitor) = pair_router_under(&stages, DecodePick::AfterPrefill);
    let worker_at = |url: String, worker_type: WorkerType| {
        BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .runtime_type(RuntimeType::Vllm)
    };
    let workers: [Arc<dyn Worker>; 3] = [
        Arc::new(worker_at(prefill_url, WorkerType::Prefill).build()),
        Arc::new(worker_at(first_url, WorkerType::Decode).build()),
        Arc::new(
            worker_at(moriio_url, WorkerType::Decode)
                .kv_connector("MoRIIOConnector")
                .label("moriio_mode", "read")
                .build(),
        ),
    ];
    for worker in workers {
        worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
        router.worker_registry.register_or_replace(worker);
    }
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 50,
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("valid chat request");
    let response = router
        .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    drop(body.expect("the decode's answer"));

    let order = said.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let at = |word: &str| order.iter().position(|line| line == word);
    let answered_at = at("the prefill answers").expect("the prefill went first");
    assert!(
        order[answered_at..].iter().any(|word| word == "scored"),
        "the decode is asked again behind the prefill's answer: {order:?}"
    );
    assert_eq!(at("the MoRI-IO decode is asked"), None, "{order:?}");
    assert!(
        at("the decode named first is asked").is_some_and(|sent| sent > answered_at),
        "{order:?}"
    );
}

// ---- the request's output limit ------------------------------------------------------------

#[derive(Debug)]
struct NotesLimit(Said);

impl Lifecycle for NotesLimit {}

impl Scorer for NotesLimit {
    fn name(&self) -> &'static str {
        STAGE
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        say(&self.0, format!("limit {}", facts.max_output_tokens));
        out.fill(1.0);
        TieBand::NORMALIZED
    }
}

/// Each attempt reads the output limit from the leased body and retains it for the later pick.
/// With prefill admission, selection reads it once per pass under the admission lock.
#[tokio::test]
async fn the_engine_reads_the_output_limit_a_pair_request_states() {
    for admission in [false, true] {
        let said = Said::default();
        let prefill_url = spawn_saying(
            &said,
            "the prefill answers",
            r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#,
            None,
        )
        .await;
        let chat_completion = r#"{"object":"chat.completion"}"#;
        let one_url = spawn_saying(&said, "a decode is asked", chat_completion, None).await;
        let other_url = spawn_saying(&said, "a decode is asked", chat_completion, None).await;
        let heard = Arc::clone(&said);
        let stages = table_with(move || Box::new(NotesLimit(Arc::clone(&heard))));
        let (mut router, _monitor) = pair_router_under(&stages, DecodePick::AfterPrefill);
        if admission {
            router.prefill_admission = Some(Arc::new(PrefillAdmission::new(1, 1, PENDING_ANSWER)));
        }
        let [prefill, one] = sequential_pair(prefill_url, one_url);
        let other = sequential_row(&other_url, WorkerType::Decode, None, 1);
        for worker in [prefill, one, other] {
            router.worker_registry.register_or_replace(worker);
        }

        one_chat(&router).await;

        let order = said.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let answered_at = order.iter().position(|word| word == "the prefill answers");
        let (before, behind) = order.split_at(answered_at.expect("the prefill went first"));
        for side in [before, behind] {
            let limits: Vec<&String> = side
                .iter()
                .filter(|word| word.starts_with("limit"))
                .collect();
            assert!(!limits.is_empty(), "admission {admission}: {order:?}");
            assert!(
                limits.iter().all(|word| *word == "limit 50"),
                "admission {admission}: {order:?}"
            );
        }
    }
}

/// Servers sharing `refuses` return one 500 between them when the flag is set.
/// Each attempt's log runs from the first decision through `a decode is asked`.
async fn spawn_decode_refusing_once(said: &Said, refuses: &Arc<AtomicBool>) -> String {
    let (said, refuses) = (Arc::clone(said), Arc::clone(refuses));
    spawn_stub(axum::Router::new().fallback(axum::routing::any(move || {
        let (said, refuses) = (Arc::clone(&said), Arc::clone(&refuses));
        async move {
            say(&said, "a decode is asked");
            let (status, body) = if refuses.swap(false, Ordering::Relaxed) {
                let refusal = r#"{"error":{"message":"refused"}}"#;
                (StatusCode::INTERNAL_SERVER_ERROR, refusal)
            } else {
                (StatusCode::OK, r#"{"object":"chat.completion"}"#)
            };
            (status, [(CONTENT_TYPE, "application/json")], body)
        }
    })))
    .await
}

/// Three decodes leave two to rank on retry after the first returns 500.
#[tokio::test]
async fn the_engine_reads_the_output_limit_a_retried_attempt_states() {
    let said = Said::default();
    let prefill_url = spawn_saying(
        &said,
        "the prefill answers",
        r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#,
        None,
    )
    .await;
    let refuses = Arc::new(AtomicBool::new(true));
    let heard = Arc::clone(&said);
    let stages = table_with(move || Box::new(NotesLimit(Arc::clone(&heard))));
    let (router, _monitor) = pair_router_under(&stages, DecodePick::AfterPrefill);
    let one_url = spawn_decode_refusing_once(&said, &refuses).await;
    for worker in sequential_pair(prefill_url, one_url) {
        router.worker_registry.register_or_replace(worker);
    }
    for _ in 0..2 {
        let url = spawn_decode_refusing_once(&said, &refuses).await;
        let decode = sequential_row(&url, WorkerType::Decode, None, 1);
        router.worker_registry.register_or_replace(decode);
    }

    one_chat(&router).await;

    let order = said.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let attempts: Vec<&[String]> = order
        .split_inclusive(|word| word == "a decode is asked")
        .collect();
    assert_eq!(attempts.len(), 2, "{order:?}");
    for attempt in attempts {
        let answered_at = attempt
            .iter()
            .position(|word| word == "the prefill answers");
        let (before, behind) = attempt.split_at(answered_at.expect("the prefill went first"));
        for side in [before, behind] {
            let limits: Vec<&String> = side
                .iter()
                .filter(|word| word.starts_with("limit"))
                .collect();
            assert!(!limits.is_empty(), "{order:?}");
            assert!(limits.iter().all(|word| *word == "limit 50"), "{order:?}");
        }
    }
}

// ---- a limit in `enforce` ------------------------------------------------------------------

/// Count arrivals before waiting so the test can observe a prefill holding its slot.
async fn spawn_prefill_behind(
    gate: &Arc<tokio::sync::Semaphore>,
    asked: &Arc<AtomicUsize>,
) -> String {
    let (gate, asked) = (Arc::clone(gate), Arc::clone(asked));
    spawn_stub(axum::Router::new().fallback(axum::routing::any(move || {
        let (gate, asked) = (Arc::clone(&gate), Arc::clone(&asked));
        async move {
            asked.fetch_add(1, Ordering::Relaxed);
            let open = gate.acquire().await;
            drop(open.expect("the gate is never closed"));
            let handoff =
                r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#;
            ([(CONTENT_TYPE, "application/json")], handoff)
        }
    })))
    .await
}

/// The prefill has one active slot and one queue slot.
fn pair_router_limiting() -> (PDRouter, WorkerMonitor, Arc<PrefillAdmission>) {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.generation = 1;
    let limits = json!([{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]);
    let document = limited_spec(document, limits);
    let stages = StageRegistry::builtin();
    let (mut router, monitor) = pair_router_started(&pair_config(document, false), &stages);
    let admission = Arc::new(PrefillAdmission::new(1, 1, PENDING_ANSWER));
    router.prefill_admission = Some(Arc::clone(&admission));
    (router, monitor, admission)
}

/// The second chat spends the last unit on arrival. When its slot opens, `asked_again` keeps
/// its own charge from causing a refusal.
#[tokio::test]
async fn a_chat_that_waits_for_a_prefills_slot_is_not_refused_under_enforce() {
    let (router, _monitor, admission) = pair_router_limiting();
    let gate = Arc::new(tokio::sync::Semaphore::new(0));
    let asked = Arc::new(AtomicUsize::new(0));
    let prefill_url = spawn_prefill_behind(&gate, &asked).await;
    let said = Said::default();
    let chat_completion = r#"{"object":"chat.completion"}"#;
    let decode_url = spawn_saying(&said, "a decode is asked", chat_completion, None).await;
    for worker in sequential_pair(prefill_url, decode_url) {
        router.worker_registry.register_or_replace(worker);
    }

    let (first, second) = (chat_answer(&router), chat_answer(&router));
    tokio::pin!(first, second);
    let kept = || asked.load(Ordering::Relaxed) == 1;
    tokio::select! {
        biased;
        early = &mut first => panic!("answered behind a shut gate: {}", early.status()),
        () = until("the first chat's prefill is asked", kept) => {}
    }
    let queued = || admission.queued_requests() == 1;
    tokio::select! {
        biased;
        early = &mut first => panic!("answered behind a shut gate: {}", early.status()),
        early = &mut second => panic!("answered ahead of the slot: {}", early.status()),
        () = until("the second chat queues for the slot", queued) => {}
    }

    gate.add_permits(1);
    let (first, second) = tokio::join!(first, second);
    assert_eq!(first.status(), StatusCode::OK);
    assert_eq!(
        second.status(),
        StatusCode::OK,
        "its own charge does not refuse the chat that waited"
    );

    let late = chat_answer(&router).await;
    assert_eq!(late.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = error::extract_error_code_from_response(&late);
    assert_eq!(code, placement::POLICY_RATE_LIMIT_CODE);
    assert!(late.headers().contains_key(RETRY_AFTER));
}

// ---- the request's caller ------------------------------------------------------------------

const PROFILES: [&str; 3] = ["own", "high", "rest"];

#[derive(Debug)]
struct SaysProfile(Said, &'static str);

impl Lifecycle for SaysProfile {}

impl Scorer for SaysProfile {
    fn name(&self) -> &'static str {
        self.1
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        say(&self.0, self.1);
        out.fill(1.0);
        TieBand::NORMALIZED
    }
}

/// With the priority scheduler on, each prefill scorer logs its profile name. [`OWN_TENANT`]
/// gets `own` at any priority. Other tenants get `high` above `default` (`interactive` or higher)
/// and `rest` otherwise. The wildcard lets every tenant request up to priority 200.
async fn callers_pair_router(said: &Said, decode_urls: Vec<String>) -> PDRouter {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.generation = 1;
    document.tenants.entry(OWN_TENANT.to_owned()).or_default();
    document
        .tenants
        .entry("*".to_owned())
        .or_default()
        .max_priority = Some(200);
    let prefill = document.profiles.remove("prefill");
    let prefill = prefill.expect("the prefill side's profile");
    let plain = serde_json::to_value(&document.bindings[0]).expect("a binding");
    document.bindings.clear();
    let mut own = StageRegistry::builtin();
    let matchers = [
        json!({"tenant": OWN_TENANT}),
        json!({"priority": {"min": 1}}),
        json!({}),
    ];
    for (word, matcher) in PROFILES.into_iter().zip(matchers) {
        let heard = Arc::clone(said);
        let says = move || -> Box<dyn Scorer> { Box::new(SaysProfile(Arc::clone(&heard), word)) };
        own.scorer(word, says).expect("a free name");
        let mut profile = prefill.clone();
        profile.score = vec![word.into()];
        profile.pick = "best".into();
        document.profiles.insert(word.into(), profile);
        let mut binding = plain.clone();
        binding["profile"]["prefill"] = json!(word);
        for (field, value) in matcher.as_object().expect("a matcher's fields") {
            binding["match"][field] = value.clone();
        }
        let binding = serde_json::from_value(binding).expect("a binding");
        document.bindings.push(binding);
    }
    let config = pair_config(document, true);
    let stages = config.stage_table(Some(own));
    let (router, _monitor) = pair_router_started(&config, &stages);

    let handoff = r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#;
    for _ in 0..2 {
        let url = spawn_saying(said, "the prefill answers", handoff, None).await;
        let prefill = sequential_row(&url, WorkerType::Prefill, None, 1);
        router.worker_registry.register_or_replace(prefill);
    }
    for url in decode_urls {
        let decode = sequential_row(&url, WorkerType::Decode, None, 1);
        router.worker_registry.register_or_replace(decode);
    }
    router
}

async fn chat_as(router: &PDRouter, tenant: &str, headers: Option<&HeaderMap>) {
    let tenant = TenantRequestMeta::new(TenantKey::new(tenant));
    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("valid chat request");
    let response = router
        .route_chat(headers, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    drop(body.expect("the decode's answer"));
}

fn said_since(said: &Said) -> Vec<String> {
    std::mem::take(&mut *said.lock().unwrap_or_else(PoisonError::into_inner))
}

fn profiles_of(words: &[String]) -> Vec<&str> {
    let named = words.iter().map(String::as_str);
    let mut profiles: Vec<&str> = named.filter(|word| PROFILES.contains(word)).collect();
    profiles.dedup();
    profiles
}

/// Rerank still supplies the caller even though it charges no tenant.
#[tokio::test]
async fn a_pair_is_decided_by_the_binding_its_caller_names() {
    let said = Said::default();
    let chat_completion = r#"{"object":"chat.completion"}"#;
    let mut decodes = Vec::new();
    for _ in 0..2 {
        decodes.push(spawn_saying(&said, "a decode is asked", chat_completion, None).await);
    }
    let router = callers_pair_router(&said, decodes).await;
    let interactive = asking("interactive");
    for (tenant, headers, profile) in [
        (OWN_TENANT, None, "own"),
        ("auth:other", None, "rest"),
        ("auth:other", Some(&interactive), "high"),
        (OWN_TENANT, Some(&interactive), "own"),
    ] {
        chat_as(&router, tenant, headers).await;
        assert_eq!(profiles_of(&said_since(&said)), [profile], "{tenant}");
    }

    let rerank: RerankRequest = serde_json::from_value(json!({
        "model": "m",
        "query": "q",
        "documents": ["d"],
    }))
    .expect("a rerank request");
    let own = TenantRequestMeta::new(TenantKey::new(OWN_TENANT));
    let reranked = router.route_rerank(None, &own, rerank, UNKNOWN_MODEL_ID);
    drop(reranked.await);
    assert_eq!(profiles_of(&said_since(&said)), ["own"]);
}

/// Each attempt must read the caller again.
#[tokio::test]
async fn a_pairs_retry_is_decided_by_the_binding_its_caller_names() {
    let said = Said::default();
    let refuses = Arc::new(AtomicBool::new(true));
    let mut decodes = Vec::new();
    for _ in 0..3 {
        decodes.push(spawn_decode_refusing_once(&said, &refuses).await);
    }
    let router = callers_pair_router(&said, decodes).await;

    chat_as(&router, OWN_TENANT, None).await;

    let order = said_since(&said);
    let attempts: Vec<&[String]> = order
        .split_inclusive(|word| word == "a decode is asked")
        .collect();
    assert_eq!(attempts.len(), 2, "{order:?}");
    for attempt in attempts {
        assert_eq!(profiles_of(attempt), ["own"], "{order:?}");
    }
}

// ---- a pair refused ahead of its prefill's send --------------------------------------------

/// Only the decode uses MoRI-IO, so the pair fails before either send. Release the prefill load
/// taken at selection and all issued leases (prefill only with `AfterPrefill`, both by default).
#[tokio::test]
async fn a_pair_refused_ahead_of_its_prefills_send_is_heard_as_a_release() {
    for (decode_pick, told) in [
        (
            DecodePick::AfterPrefill,
            &["issued Prefill", "released Prefill"][..],
        ),
        (
            DecodePick::WithPrefill,
            &[
                "issued Prefill",
                "issued Decode",
                "released Prefill",
                "released Decode",
            ][..],
        ),
    ] {
        let said = Said::default();
        let prefill_url = spawn_saying(&said, "the prefill is asked", "{}", None).await;
        let decode_url = spawn_saying(&said, "the decode is asked", "{}", None).await;
        let only = WorkerId::from_address(&decode_url);
        let heard = Arc::clone(&said);
        let stages = table_with(move || {
            Box::new(Hears {
                said: Arc::clone(&heard),
                answered: Arc::new(AtomicBool::new(false)),
                first: only,
                later: only,
            })
        });
        let (mut router, _monitor) = pair_router_under(&stages, decode_pick);
        // One attempt: a refusal the route would try again is told once.
        router.retry_config.max_retries = 1;
        let worker_at = |url: String, worker_type: WorkerType| {
            BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Vllm)
        };
        let prefill: Arc<dyn Worker> =
            Arc::new(worker_at(prefill_url, WorkerType::Prefill).build());
        let decode: Arc<dyn Worker> = Arc::new(
            worker_at(decode_url, WorkerType::Decode)
                .kv_connector("MoRIIOConnector")
                .label("moriio_mode", "read")
                .build(),
        );
        for worker in [&prefill, &decode] {
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            router
                .worker_registry
                .register_or_replace(Arc::clone(worker));
        }
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 50,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request");
        let response = router
            .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "{decode_pick:?}"
        );
        drop(response);

        let order = said.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let words: Vec<&str> = order
            .iter()
            .map(String::as_str)
            .filter(|word| *word != "scored")
            .collect();
        assert_eq!(words, told, "{decode_pick:?}");
        assert_eq!((prefill.load(), decode.load()), (0, 0), "{decode_pick:?}");
    }
}

// ---- a fan-out that sends no prefill -------------------------------------------------------

/// One handoff serves one answer, so this prefill-first route drops prefill load for `n > 1`.
/// The release event precedes decode dispatch by default and follows it with `AfterPrefill`.
#[tokio::test]
async fn a_fan_out_that_sends_no_prefill_is_heard_as_its_release_and_its_decode() {
    for (decode_pick, told) in [
        (
            DecodePick::AfterPrefill,
            &[
                "issued Prefill",
                "issued Decode",
                "dispatched Decode",
                "released Prefill",
                "the decode is asked",
                "ended Decode",
            ][..],
        ),
        (
            DecodePick::WithPrefill,
            &[
                "issued Prefill",
                "issued Decode",
                "released Prefill",
                "dispatched Decode",
                "the decode is asked",
                "ended Decode",
            ][..],
        ),
    ] {
        let said = Said::default();
        let prefill_url = spawn_saying(&said, "the prefill is asked", "{}", None).await;
        let chat_completion = r#"{"object":"chat.completion"}"#;
        let decode_url = spawn_saying(&said, "the decode is asked", chat_completion, None).await;
        let only = WorkerId::from_address(&decode_url);
        let heard = Arc::clone(&said);
        let stages = table_with(move || {
            Box::new(Hears {
                said: Arc::clone(&heard),
                answered: Arc::new(AtomicBool::new(false)),
                first: only,
                later: only,
            })
        });
        let (router, _monitor) = pair_router_under(&stages, decode_pick);
        let [prefill, decode] = sequential_pair(prefill_url, decode_url);
        for worker in [&prefill, &decode] {
            router
                .worker_registry
                .register_or_replace(Arc::clone(worker));
        }
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 50,
            "n": 2,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request");
        let response = router
            .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK, "{decode_pick:?}");
        let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
        drop(body.expect("the decode's answer"));

        let order = said.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let words: Vec<&str> = order
            .iter()
            .map(String::as_str)
            .filter(|word| *word != "scored")
            .collect();
        assert_eq!(words, told, "{decode_pick:?}");
        assert_eq!((prefill.load(), decode.load()), (0, 0), "{decode_pick:?}");
    }
}
