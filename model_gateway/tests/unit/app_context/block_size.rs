//! Remote gateway block-size seeding from followed workers' `kv_block_size`,
//! `Welcome.hashing`, and explicit `view.block_size` precedence.

use mock_worker::{
    config::{Config as MockConfig, SchedulerWire},
    engine::LoadsLike,
    grpc::serve_with_listener_until,
    overrides::fresh_for_port,
};
use smg_grand_central::{
    engine::{
        DecisionEngine, HashSeeds, LentList, ListCell, PlaceRequest, RequestFacts, WorkerId,
        WorkerLists,
    },
    store::Signals,
};
use smg_grpc_client::{vllm_proto, VllmEngineClient};
use smg_worker::identity::basic::RuntimeType;
use tokio::net::TcpListener;
use tokio_stream::StreamExt as _;

use super::*;
use crate::server::http_client_builder;

#[expect(
    clippy::disallowed_methods,
    reason = "test mock engine lives until stop sender drops"
)]
async fn streaming_engine(block_size: u32) -> (String, oneshot::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback port");
    let port = listener.local_addr().expect("bound port").port();
    fresh_for_port(port);
    let mut cfg = MockConfig {
        admin_port: None,
        host: "127.0.0.1".to_owned(),
        http_base_port: 0,
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::Vllm,
        loads_like: LoadsLike::Vllm,
        zmq_count: 0,
        model_id: MODEL.to_owned(),
        tokenizer_path: MODEL.to_owned(),
        output_tokens: 1,
        realistic: true,
        ..MockConfig::default()
    };
    cfg.engine.block_size = block_size;
    let (stop, stopped) = oneshot::channel::<()>();
    tokio::spawn(serve_with_listener_until(
        Arc::new(cfg),
        listener,
        async move {
            let _ = stopped.await;
        },
    ));
    (format!("http://127.0.0.1:{port}"), stop)
}

fn tell_streaming(
    store: &MemoryStore,
    holder: &Objects<worker_host::Members>,
    url: &str,
    kv_block_size: Option<u32>,
) -> WorkerId {
    let stated = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
        engine_kind: RuntimeType::Vllm.as_str().to_owned(),
        kv_block_size,
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    let id = holder
        .upsert(store, stated, Registrant::Control)
        .expect("controller takes row")
        .id();
    let revision = holder.read_row(id).expect("row stands").revision;
    holder.connect_row(store, id, revision);
    id
}

async fn seed_blocks(url: &str, prompt: &[u32]) {
    let client = VllmEngineClient::connect(url)
        .await
        .expect("connect mock engine");
    let mut stream = client
        .generate(vllm_proto::GenerateRequest {
            request_id: "seed-blocks".to_owned(),
            input: Some(vllm_proto::generate_request::Input::Tokenized(
                vllm_proto::TokenizedInput {
                    original_text: String::new(),
                    input_ids: prompt.to_vec(),
                },
            )),
            sampling_params: Some(vllm_proto::SamplingParams {
                max_tokens: Some(4),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        })
        .await
        .expect("generate starts");
    while let Some(frame) = stream.next().await {
        frame.expect("stream frame");
    }
}

fn cache_match_spec(view_block_size: Option<u32>) -> PolicySpec {
    let counting = r#"{"rate_limits":
        [{"by":"admission","requests_per_minute":100000,"mode":"count-only"}]}"#;
    let view = match view_block_size {
        Some(bs) => format!(r#","view":{{"block_size":{bs}}}"#),
        None => String::new(),
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1{view},
            "profiles":{{"p":{{"filter":["healthy"],"score":["prefix-affinity"],"pick":"best"}}}},
            "admissions":{{"cold":{counting},"warm":{counting}}},
            "bindings":[
                {{"match":{{"model":"*","uncached_tokens":{{"min":1}}}},
                  "profile":"p","admission":"cold"}},
                {{"match":{{"model":"*"}},"profile":"p","admission":"warm"}}]}}"#
    );
    serde_json::from_str(&text).expect("valid policy spec")
}

async fn admission_count(admin: SocketAddr, admission: &str) -> u64 {
    let client = http_client_builder()
        .no_proxy()
        .build()
        .expect("http client");
    let page = client
        .get(format!("http://{admin}/metrics"))
        .send()
        .await
        .expect("admin metrics")
        .text()
        .await
        .expect("metrics text");
    let family = "smg_policy_admission_rate_limit_requests_total{";
    let label = format!(r#"admission="{admission}""#);
    page.lines()
        .filter(|row| {
            row.starts_with(family) && row.contains(&label) && row.contains(r#"result="passed""#)
        })
        .map(|row| {
            row.rsplit(' ')
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .expect("metric count")
        })
        .sum()
}

/// A followed worker whose row carries `kv_block_size: 256` seeds the remote gateway's
/// per-model block size without opening KV streams on the gateway, and prompts match the
/// controller's 256-token KV index.
#[tokio::test]
async fn a_followed_worker_seeds_the_gateways_block_size_from_its_row() {
    const BLOCK: u32 = 256;

    let spec = cache_match_spec(None);
    let (controller, [address, admin], _file) = controller_limiting(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder, tables) = (
        controller.store(),
        controller.workers(),
        controller.kv_tables(),
    );
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));

        // Connect gateway before any worker exists so Welcome.hashing is empty.
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            grand_central_answer_wait_ms: ANSWER_WAIT_MS,
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("gateway starts"),
        );
        until("session stands", || link(&app).stands()).await;
        until("controller spec applied", || {
            app.policy_registry
                .engine()
                .expect("engine")
                .spec()
                .needs()
                .token_hashes
        })
        .await;
        assert!(link(&app).welcome().hashing.is_empty());
        let monitor = app.kv_event_monitor.as_ref().expect("gateway has monitor");
        assert_eq!(monitor.block_size(MODEL), None);

        // Register a 256-token worker with kv_block_size = 256 after connect.
        let (url, _stop_engine) = streaming_engine(BLOCK).await;
        let row = tell_streaming(&store, &holder, &url, Some(BLOCK));
        until("followed worker arrives", || {
            let workers = app.worker_registry.get_all();
            workers.len() == 1 && workers[0].url() == url && workers[0].is_healthy()
        })
        .await;

        assert_eq!(monitor.block_size(MODEL), None);
        assert!(
            monitor.get_indexer(MODEL).is_none(),
            "remote gateway must not open KV streams"
        );
        assert_eq!(app.worker_registry.model_kv_block_size(MODEL), Some(BLOCK));
        let engine = app.policy_registry.engine().expect("engine");
        assert_eq!(engine.affinity().block_size(MODEL), Some(BLOCK));

        // Seed 2x256-token blocks on the mock engine and verify the remote gateway hits warm.
        let prompt: Vec<u32> = (1..=2 * BLOCK).collect();
        seed_blocks(&url, &prompt).await;
        until("controller indexes 256-token blocks", || {
            tables.indexed_blocks(row, 0) >= 2
        })
        .await;

        let under = app.policy_registry.controller().expect("under controller");
        let workers: Arc<[Arc<dyn Worker>]> = app.worker_registry.get_all().into();
        let cell = ListCell::default();
        let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(LentList::of(&workers, &cell)));
        req.prompt.tokens = Some(&prompt);
        req.request_id = Some("req-seeded-256");
        let asked = engine
            .place_asked(&under.link, &under.objects, &req, Duration::from_secs(5))
            .await;
        let _placed = asked.place(&req).expect("placed by controller");

        assert_eq!(admission_count(admin, "warm").await, 1);
        assert_eq!(admission_count(admin, "cold").await, 0);

        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("controller stops clean");
}

/// An explicit `view.block_size` wins on a remote gateway even when both `Welcome.hashing`
/// and the followed worker row advertise 256.
#[tokio::test]
async fn an_explicit_view_block_size_wins_over_followed_worker_size() {
    const WORKER_BLOCK: u32 = 256;
    const VIEW_BLOCK: u32 = 64;

    let spec = cache_match_spec(Some(VIEW_BLOCK));
    let (controller, [address, admin], _file) = controller_limiting(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder, tables) = (
        controller.store(),
        controller.workers(),
        controller.kv_tables(),
    );
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, _stop_engine) = streaming_engine(WORKER_BLOCK).await;
        let row = tell_streaming(&store, &holder, &url, Some(WORKER_BLOCK));
        let prompt: Vec<u32> = (1..=2 * WORKER_BLOCK).collect();
        seed_blocks(&url, &prompt).await;
        until("controller learns and indexes 256-token blocks", || {
            tables.block_size(MODEL) == Some(WORKER_BLOCK) && tables.indexed_blocks(row, 0) >= 2
        })
        .await;

        let (app, _router) = gateway_under_the_limit(address, &url).await;
        assert!(link(&app)
            .welcome()
            .hashing
            .iter()
            .any(|h| h.model == MODEL && h.block_size == WORKER_BLOCK));
        let monitor = app.kv_event_monitor.as_ref().expect("gateway has monitor");
        assert_eq!(monitor.block_size(MODEL), None);
        assert_eq!(
            app.worker_registry.model_kv_block_size(MODEL),
            Some(WORKER_BLOCK)
        );

        let engine = app.policy_registry.engine().expect("engine");
        assert_eq!(engine.spec().block_size(), VIEW_BLOCK);
        let helper =
            DecisionEngine::prompt_hashes(engine, MODEL, Some(&prompt), None, HashSeeds::PLAIN);
        let mut helper_facts = RequestFacts::default();
        helper.write_to(&mut helper_facts);
        assert_eq!(helper_facts.block_size, VIEW_BLOCK);
        assert_eq!(
            helper_facts.block_hashes.len(),
            (2 * WORKER_BLOCK / VIEW_BLOCK) as usize
        );
        let under = app.policy_registry.controller().expect("under controller");
        let workers: Arc<[Arc<dyn Worker>]> = app.worker_registry.get_all().into();
        let cell = ListCell::default();
        let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(LentList::of(&workers, &cell)));
        req.prompt.tokens = Some(&prompt);
        req.request_id = Some("req-explicit-view-64");
        let asked = engine
            .place_asked(&under.link, &under.objects, &req, Duration::from_secs(5))
            .await;
        let _placed = asked.place(&req).expect("placed by controller");

        // Explicit view.block_size (64) hashes at 64 tokens, missing the 256-token index.
        assert_eq!(admission_count(admin, "cold").await, 1);
        assert_eq!(admission_count(admin, "warm").await, 0);

        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("controller stops clean");
}

/// Removing a 256-token followed worker and replacing it with a 64-token worker
/// updates the remote gateway's block size without reconnecting.
#[tokio::test]
async fn a_followed_worker_replacement_updates_the_gateways_block_size() {
    const FIRST_BLOCK: u32 = 256;
    const NEXT_BLOCK: u32 = 64;

    let spec = cache_match_spec(None);
    let (controller, [address, admin], _file) = controller_limiting(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder, tables) = (
        controller.store(),
        controller.workers(),
        controller.kv_tables(),
    );
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));

        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            grand_central_answer_wait_ms: ANSWER_WAIT_MS,
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("gateway starts"),
        );
        until("session stands", || link(&app).stands()).await;
        until("controller spec applied", || {
            app.policy_registry
                .engine()
                .expect("engine")
                .spec()
                .needs()
                .token_hashes
        })
        .await;
        assert!(link(&app).welcome().hashing.is_empty());

        let (url1, stop_engine1) = streaming_engine(FIRST_BLOCK).await;
        let row1 = tell_streaming(&store, &holder, &url1, Some(FIRST_BLOCK));
        until("first worker arrives", || {
            let workers = app.worker_registry.get_all();
            workers.len() == 1 && workers[0].url() == url1 && workers[0].is_healthy()
        })
        .await;
        let engine = app.policy_registry.engine().expect("engine");
        let monitor = app.kv_event_monitor.as_ref().expect("gateway has monitor");
        assert_eq!(monitor.block_size(MODEL), None);
        assert_eq!(engine.affinity().block_size(MODEL), Some(FIRST_BLOCK));

        // Remove the 256-token worker and verify the gateway drops the stale size.
        let rev1 = holder.read_row(row1).expect("row1 stands").revision;
        assert!(holder.remove(&store, row1, rev1).is_some());
        drop(stop_engine1);
        until("first worker removed", || {
            app.worker_registry.get_all().is_empty()
        })
        .await;
        assert_eq!(engine.affinity().block_size(MODEL), None);

        // Register a 64-token replacement and verify prompts hash at 64 and hit warm.
        let (url2, _stop_engine2) = streaming_engine(NEXT_BLOCK).await;
        let row2 = tell_streaming(&store, &holder, &url2, Some(NEXT_BLOCK));
        until("replacement worker arrives", || {
            let workers = app.worker_registry.get_all();
            workers.len() == 1 && workers[0].url() == url2 && workers[0].is_healthy()
        })
        .await;
        assert_eq!(monitor.block_size(MODEL), None);
        assert_eq!(engine.affinity().block_size(MODEL), Some(NEXT_BLOCK));

        let prompt: Vec<u32> = (1..=2 * NEXT_BLOCK).collect();
        seed_blocks(&url2, &prompt).await;
        until("controller indexes 64-token blocks", || {
            tables.indexed_blocks(row2, 0) >= 2
        })
        .await;

        let under = app.policy_registry.controller().expect("under controller");
        let workers: Arc<[Arc<dyn Worker>]> = app.worker_registry.get_all().into();
        let cell = ListCell::default();
        let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(LentList::of(&workers, &cell)));
        req.prompt.tokens = Some(&prompt);
        req.request_id = Some("req-replaced-64");
        let asked = engine
            .place_asked(&under.link, &under.objects, &req, Duration::from_secs(5))
            .await;
        let _placed = asked.place(&req).expect("placed by controller");

        assert_eq!(admission_count(admin, "warm").await, 1);
        assert_eq!(admission_count(admin, "cold").await, 0);

        // A rolling redeploy adding a wider worker raises the size, then reverts when removed.
        let (url3, stop_engine3) = streaming_engine(FIRST_BLOCK).await;
        let row3 = tell_streaming(&store, &holder, &url3, Some(FIRST_BLOCK));
        until("wider worker arrives", || {
            app.worker_registry.get_all().len() == 2
        })
        .await;
        assert_eq!(engine.affinity().block_size(MODEL), Some(FIRST_BLOCK));

        let rev3 = holder.read_row(row3).expect("row3 stands").revision;
        assert!(holder.remove(&store, row3, rev3).is_some());
        drop(stop_engine3);
        until("wider worker removed", || {
            app.worker_registry.get_all().len() == 1
        })
        .await;
        assert_eq!(engine.affinity().block_size(MODEL), Some(NEXT_BLOCK));

        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("controller stops clean");
}
