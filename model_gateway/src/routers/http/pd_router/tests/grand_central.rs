//! The pair route where Grand Central places the pair. Each case's
//! gateway starts the engine by its own start (`grand_central: on`),
//! over a table that holds a scorer of the case's own and under a supplied
//! document that names that scorer on the decode side.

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
    middleware::scheduler::{Class, StaticTenantPolicyResolver},
    routers::common::{
        place_request::callers::{asking, OWN_TENANT},
        placement::hold::{limited_spec, until},
        snapshot::WorkerMonitor,
    },
};

/// The case's stage, as its table and its document name it.
const STAGE: &str = "of-the-case";

/// A pair router of a gateway that runs Grand Central, and the load
/// monitor its engine reads. The gateway's own start builds the engine over
/// `stages`, under the stock pair document with [`STAGE`] alone ranking its
/// decode side. `decode` says when that side is picked: with the prefill,
/// or behind it.
fn pair_router_under(stages: &StageRegistry, decode: DecodePick) -> (PDRouter, WorkerMonitor) {
    pair_router_with(stages, decode, None)
}

/// [`pair_router_under`], and where `canary` names a profile, under a
/// document whose binding names a canary. The canary's decode profile
/// bears that name and is the one [`STAGE`] ranks: the binding's own decode
/// profile stays the stock one, which names the stage nowhere. Beside the
/// name stands what the canary takes its pairs by, the field of a JSON
/// object: a share, or its tenants.
fn pair_router_with(
    stages: &StageRegistry,
    decode: DecodePick,
    canary: Option<(&str, Value)>,
) -> (PDRouter, WorkerMonitor) {
    pair_router_beside(stages, decode, canary, false)
}

/// [`pair_router_with`], and where `beside_a_match` is set, under a
/// document that matches on a fact of the request: a binding of the long
/// prompts stands ahead of that binding and names the same canary.
fn pair_router_beside(
    stages: &StageRegistry,
    decode: DecodePick,
    canary: Option<(&str, Value)>,
    beside_a_match: bool,
) -> (PDRouter, WorkerMonitor) {
    let document = pair_document(decode, canary, beside_a_match);
    pair_router_started(&pair_config(document, false), stages)
}

/// The document of [`pair_router_beside`].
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

/// The configuration of a pair gateway that runs Grand Central under
/// `document`, with the priority scheduler on where `scheduler`.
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

/// A pair router of the gateway `config` describes, and the load monitor
/// its engine reads. The gateway's own start builds the engine over
/// `stages`, under the configuration's document.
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

/// The table of a host: the stock stages and the case's scorer.
fn table_with(scorer: impl Fn() -> Box<dyn Scorer> + Send + Sync + 'static) -> StageRegistry {
    let mut stages = StageRegistry::builtin();
    stages.scorer(STAGE, scorer).expect("a free name");
    stages
}

// ---- the rank on the wire ------------------------------------------------------------------

/// The ranks of the decode engine below.
const RANKS: usize = 4;

/// A scorer that puts first the row whose rank the case wants next.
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

/// A decode engine of four ranks stands in the registry as four worker
/// objects, one a rank, behind one address. The engine picks a row, and the
/// rank the decode side is sent with is that row's own: each request names
/// the rank its scorer put first, in an order no turn over the ranks gives.
/// No rank choice runs behind the pick: beside an engine the gateway's rank
/// scheduler is refused at the start
/// (`the_rank_option_beside_a_supplied_document_is_refused_by_name`). The
/// prefill worker has no rank, and neither side is sent one for it.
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

/// The rank header of each request a server took, in the order it took
/// them.
type Ranks = Arc<Mutex<Vec<Option<String>>>>;

/// A server that writes down the rank header of each request and answers a
/// chat completion. It runs `then` as it answers.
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

/// The rank headers `ranks` holds, taken out.
fn noted(ranks: &Ranks) -> Vec<Option<String>> {
    std::mem::take(&mut *ranks.lock().unwrap_or_else(PoisonError::into_inner))
}

/// A worker object of the runtime whose pair goes out prefill first, one
/// rank of `ranks` where a rank is given, ready.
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

/// One chat request through the pair route, and the route's answer to it.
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

/// One chat request through the pair route, answered whole.
async fn one_chat(router: &PDRouter) {
    let response = chat_answer(router).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    drop(body.expect("the decode's answer"));
}

/// A pair that goes out prefill first names each side's rank on the wire
/// too. Two decode engines of two ranks stand in the registry as four worker
/// objects, and the prefill engine's two ranks as two. The engine picks a
/// row, and the rank header of the decode's request is that row's own: each
/// request names the rank its scorer put first, whichever of the two
/// engines took it. The prefill's request names a rank of its own engine.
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

/// A decode that moves behind its prefill's answer is sent the rank of the
/// row it moved to. One decode engine of two ranks stands in the registry
/// as two worker objects. The scorer puts rank 0 in front until the prefill
/// has answered and rank 1 from then on, under a document that picks the
/// decode behind its prefill: the request goes out with rank 1, the row the
/// later decision named, and not with the rank of the row named first. A
/// prefill registered once is sent no rank.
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

/// The attempt of a pair sent prefill first hands its dispatch the ask for
/// a decode Grand Central placed, and none for a decode the classic
/// policies picked: that pair's attempt builds no ask. Under the MoRI-IO
/// connector no decode is asked again, the engine's neither: that prefill
/// was told of its decode.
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

/// What the scorer and the engines' servers said, in the order they said
/// it.
type Said = Arc<Mutex<Vec<String>>>;

fn say(said: &Said, word: impl Into<String>) {
    let mut said = said.lock().unwrap_or_else(PoisonError::into_inner);
    said.push(word.into());
}

/// A scorer that takes every word of a lease, so the engine leases each
/// pick under it, and writes down each time it is asked and each word it is
/// told. Until the prefill has answered it puts `first` in front, and from
/// then on `later`: the rows of a later instant rank another way.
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
        // How often one decision asks its scorer is the engine's own: asked
        // twice in a row is written once. A word of a lease is always written.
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

/// A server that writes `word` down for each request and answers `reply`.
/// With `answered` it is the prefill's: it raises the mark as it answers.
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

/// What the [`Hears`] scorer and three engines' servers say of one chat, in
/// the order they say it, through the pair router `started` makes over the
/// scorer's table. A prefill and two decodes stand in the registry, of the
/// runtime whose pair goes out prefill first. Until the prefill has answered
/// the scorer puts one decode in front, and from then on the other.
async fn said_of_one_chat(
    started: impl FnOnce(StageRegistry) -> (PDRouter, WorkerMonitor),
) -> Vec<String> {
    said_of_one_chat_as("test-tenant", started).await
}

/// [`said_of_one_chat`] for a chat of the tenant whose key is `tenant`.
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
    // The decode side has ended once its answer is read whole and let go.
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    drop(body.expect("the decode's answer"));

    let heard = said.lock().unwrap_or_else(PoisonError::into_inner);
    heard.clone()
}

/// What one chat says where the profile the scorer ranks decides the pair's
/// decode side both times: at the pair's first decision, and behind the
/// prefill's answer.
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

/// A pair goes out prefill first under a document that picks its decode
/// behind the prefill, and the decode side's scorer hears the request's
/// words in one order with the two engines. The pair's first decision
/// books the prefill alone. When the prefill has answered the route asks
/// the decode again: the scorer is asked once more, the decode it now puts
/// first is issued, and the prefill side's end is told then, where the
/// route learned the prefill answered and not at the response's end. The
/// decode's dispatch follows, the request goes to the decode decided
/// behind the prefill and not to the one named first, and the decode's end
/// is the response's. No side is told twice, and none is released.
#[tokio::test]
async fn a_decode_decided_behind_its_prefill_is_heard_behind_the_prefills_answer() {
    let started = |stages: StageRegistry| pair_router_under(&stages, DecodePick::AfterPrefill);
    assert_eq!(said_of_one_chat(started).await, DECIDED_TWICE);
}

/// The canary's decode profile in the case below.
const NEXT: &str = "next-d";

/// A gateway takes a canary on a pair's binding, and a pair the canary
/// takes is the canary's at both of its decisions. The table is a host's
/// as the gateway's start makes it (`RouterConfig::hosted_stages`): its sum
/// of the placing calls says that a later decode is handed its pair's
/// first decision, and without that word the start refuses the document by
/// the canary's path. The canary takes every pair, and its decode profile
/// alone names the case's scorer.
///
/// The pair's first decision is the canary's: the scorer is asked, and the
/// decode side's one selection is counted under the canary's profile.
/// Behind the prefill's answer the route asks the decode again of the
/// placement that holds that decision: the scorer is asked once more, and
/// the request goes to the decode it puts first then. A later decode
/// handed no first decision is the binding's own profile's, which asks no
/// scorer.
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

    // One selection of the decode side, counted at the pair's first
    // decision under the canary's profile: the later decode counts none.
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

/// A pair's canary by `tenants` takes its tenants' pairs through the pair
/// router, and no other tenant's: the route states its request's caller
/// where the engine decides. The table is this gateway's own
/// (`RouterConfig::stage_table`), which says it states a request's tenant.
/// The canary lists one tenant, and its decode profile alone names the
/// case's scorer.
///
/// A chat of that tenant is the canary's at both decisions. The scorer is
/// asked at the pair's first decision, and once more behind the prefill's
/// answer: the decode's answer keeps what the route stated, and states it
/// again. A chat of another tenant is the binding's own at both: nobody
/// asks the scorer, and one decode is sent the request.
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

/// A gateway's start takes a canary on a pair's binding in a document that
/// matches on a fact of the request. A binding of the long prompts stands
/// ahead of the chat's own, and each names the one canary of every pair.
/// The chat's pair is its binding's canary's at both of its decisions, as
/// under a model's one pair binding: the scorer that its decode profile
/// alone names is asked at the pair's first decision, and again behind the
/// prefill's answer.
#[tokio::test]
async fn a_pairs_canary_beside_a_match_is_the_canarys_at_both_decisions() {
    let started = |stages: StageRegistry| {
        let stages = RouterConfig::hosted_stages(Some(stages));
        let every = json!({"percent": 100});
        pair_router_beside(&stages, DecodePick::AfterPrefill, Some((NEXT, every)), true)
    };
    assert_eq!(said_of_one_chat(started).await, DECIDED_TWICE);
}

/// A gateway's start takes two decode profiles beside a pair's canary, in
/// a document that matches on a fact of the request. A binding of the long
/// prompts stands ahead of the chat's own and names a decode profile of
/// its own, a twin of the stock one. Each binding names the one canary of
/// every pair. The chat's pair is its binding's canary's at both of its
/// decisions: the scorer that the canary's decode profile alone names is
/// asked at the pair's first decision, and again behind the prefill's
/// answer.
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

/// A canary's pair is asked for its decode again by the canary of its own
/// binding, where a fact of the request chooses the canary's decode
/// profile. A binding of the long prompts stands ahead of the chat's own,
/// and each names a canary of every pair. The long prompts' canary names a
/// twin of the stock decode profile, and the chat's own names the profile
/// the case's scorer ranks. The chat's pair is its own binding's canary's
/// at both of its decisions: the scorer is asked at the pair's first
/// decision, and again behind the prefill's answer.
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

/// A pair goes out prefill first under a document that picks its decode
/// behind the prefill, and the decode its scorer puts in front there is a
/// MoRI-IO engine. The two sides were built for the decode named first,
/// which is no such engine: the prefill was told of no transfer, and a
/// MoRI-IO decode would wait for one that never comes. So the route's rule
/// at the ask refuses that engine, and the request goes to the decode named
/// first. The prefill reports no transport, so the pair index pairs it with
/// either decode. The scorer is asked behind the prefill's answer: the
/// decode is asked again, and it is the rule that keeps it where it was.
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

/// A scorer that writes down the output limit of each request it is shown.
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

/// The pair route states the body's output limit to the engine. A chat
/// that asks for at most 50 tokens goes out prefill first under a document
/// that picks its decode behind the prefill. The decode side's scorer is
/// asked at the pair's first decision and again behind the prefill's
/// answer, and the request it is shown states 50 both times: the attempt
/// reads the leased body for the first, and the decode's answer keeps the
/// limit for the second. How often one decision asks its scorer is the
/// engine's own, so each side of the prefill's answer holds one ask or
/// more.
///
/// The same holds under prefill admission, where the selection runs inside
/// the admission's own lock, once a pass: the reading is made there.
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

/// A decode server that writes `a decode is asked` down for each request.
/// While `refuses` is raised it answers a 500 of its own and lowers the
/// mark, so the servers that share one mark refuse one request among them.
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

/// A retried attempt states the limit again. Three decode engines stand
/// behind one prefill, and the decode the first attempt is sent to answers
/// a 500 of its own, so the route sends the pair once more. The second
/// attempt ranks the two decodes left and reads 50, at its first decision
/// and again behind the prefill's second answer: each attempt reads the
/// leased body where it is made, the first and every one behind it.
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
    // An attempt's words run from its first decision to its decode's request.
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

// ---- a rate limit --------------------------------------------------------------------------

/// A prefill server that keeps each request until `gate` holds a permit,
/// and counts in `asked` the requests it took. It answers the handoff.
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

/// A pair gateway whose own start takes a document with a rate limit: the
/// stock pair document under one admission, whose limit passes two
/// requests a minute. Every chat of these cases spends the same budget.
/// Its prefill takes one send at a time, and one pair waits for it. Beside
/// the router and the monitor stands that prefill admission.
fn pair_router_limiting() -> (PDRouter, WorkerMonitor, Arc<PrefillAdmission>) {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.generation = 1;
    let limits = json!([{ "requests_per_minute": 2 }]);
    let document = limited_spec(document, limits);
    let stages = StageRegistry::builtin();
    let (mut router, monitor) = pair_router_started(&pair_config(document, false), &stages);
    let admission = Arc::new(PrefillAdmission::new(1, 1, PENDING_ANSWER));
    router.prefill_admission = Some(Arc::clone(&admission));
    (router, monitor, admission)
}

/// A chat that waits for a prefill's slot under a rate limit is
/// answered, and the chat behind it reads the limit's 429. Two requests a
/// minute pass. The first chat takes the prefill's one send, and its
/// prefill keeps it. The second takes the limit's last unit as it arrives
/// and queues for the slot. The route asks the engine again when the slot
/// opens and says so, so the pair's own charge does not refuse it: both
/// chats are answered. A third chat is over the budget and reads the 429
/// under the limit's code, with a `Retry-After`.
#[tokio::test]
async fn a_chat_that_waits_for_a_prefills_slot_is_not_refused_by_its_own_charge() {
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

/// The prefill profiles of [`callers_pair_router`]'s document, each named
/// as its own scorer is.
const PROFILES: [&str; 3] = ["own", "high", "rest"];

/// A scorer that ranks every worker alike and says its profile's name for
/// each request it is shown.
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

/// A pair router whose engine finds a pair's binding by the pair's caller,
/// over two prefills and the decodes at `decode_urls`. The stock pair
/// document is stated by three bindings that differ in their prefill
/// profile: the pairs of [`OWN_TENANT`] go to `own`, every other pair in
/// the band of `interactive` or over it to `high`, and the rest to `rest`.
/// Each profile's scorer says its name into `said`. The table is this
/// gateway's own with its priority scheduler on, which says it states a
/// request's tenant and its band, and every tenant's highest class is
/// `system`. Each prefill says `the prefill answers`.
async fn callers_pair_router(said: &Said, decode_urls: Vec<String>) -> PDRouter {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.generation = 1;
    document.tenants.entry(OWN_TENANT.to_owned()).or_default();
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
    let classes = StaticTenantPolicyResolver::with_default(Class::System);
    router.policy_registry.callers().set_classes(classes);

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

/// One chat of the tenant whose key is `tenant` through the pair route,
/// under `headers`, answered whole.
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

/// What was said since the last read, taken out.
fn said_since(said: &Said) -> Vec<String> {
    std::mem::take(&mut *said.lock().unwrap_or_else(PoisonError::into_inner))
}

/// The profiles among `words`, a name once where it stands in a row: how
/// often one decision asks its scorer is the engine's own.
fn profiles_of(words: &[String]) -> Vec<&str> {
    let named = words.iter().map(String::as_str);
    let mut profiles: Vec<&str> = named.filter(|word| PROFILES.contains(word)).collect();
    profiles.dedup();
    profiles
}

/// The pair route states its request's caller to the engine, and a pair is
/// decided by the binding its caller names. The tenant's own profile takes
/// the pairs of its tenant and no other's, in any band. The bands' profile
/// takes another tenant's pair in a band over `default`, and the last
/// binding every other pair. A rerank charges no tenant, and states its
/// caller all the same: the tenant's profile takes it.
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

/// A retried attempt states the caller again. The decode the first attempt
/// is sent to answers a 500 of its own, so the route sends the pair once
/// more. Each attempt reads the caller where it is made, so the tenant's
/// own profile decides the first attempt and the one behind it, and no
/// other profile is asked.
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
    // An attempt's words run from its first decision to its decode's request.
    let attempts: Vec<&[String]> = order
        .split_inclusive(|word| word == "a decode is asked")
        .collect();
    assert_eq!(attempts.len(), 2, "{order:?}");
    for attempt in attempts {
        assert_eq!(profiles_of(attempt), ["own"], "{order:?}");
    }
}

// ---- a pair refused ahead of its prefill's send --------------------------------------------

/// A pair the route refuses between its selection and its prefill's send
/// tells the engine a release, and no dispatch. The decode is a MoRI-IO
/// engine and the prefill is none, so the route refuses the pair before
/// either side is contacted, and neither engine is asked. The prefill's
/// worker was counted from the selection on, and is counted no more. Under
/// a document that decides the decode behind its prefill the first decision
/// booked the prefill alone: the engine hears that one issue and its one
/// release. Under the stock document it booked both sides, and hears each
/// released.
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
        // How often a decision asks its scorer is the engine's own.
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

/// A request for more than one answer goes to its decode alone on the pair
/// route that sends a prefill first: one handoff serves one answer, so no
/// prefill goes out. The route lets the prefill's load go as it was
/// acquired, unsent, and sends the decode behind that. The engine hears the
/// prefill's side released with no dispatch, and the decode's dispatch and
/// end as that side's own: the prefill engine is never asked. Under a
/// document that decides the decode behind its prefill the first decision
/// booked the prefill alone, and the decode's issue is told where it goes
/// out, ahead of the prefill's release. Under the stock document both
/// sides were issued, and the prefill's release is told where its load is
/// let go.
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
        // The decode side has ended once its answer is read whole and let go.
        let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
        drop(body.expect("the decode's answer"));

        let order = said.lock().unwrap_or_else(PoisonError::into_inner).clone();
        // How often a decision asks its scorer is the engine's own.
        let words: Vec<&str> = order
            .iter()
            .map(String::as_str)
            .filter(|word| *word != "scored")
            .collect();
        assert_eq!(words, told, "{decode_pick:?}");
        assert_eq!((prefill.load(), decode.load()), (0, 0), "{decode_pick:?}");
    }
}
