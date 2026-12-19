//! Remote gateway block-size resolution from `Welcome.hashing`, the sizes its controller
//! pushes behind it, and explicit `view.block_size` precedence.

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

/// A remote gateway with `view.block_size` unset takes the controller's learned
/// 256-token size from `Welcome.hashing` and matches the controller's KV index.
#[tokio::test]
async fn a_remote_gateway_hashes_with_welcome_hashing() {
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
        let (url, _stop_engine) = streaming_engine(BLOCK).await;
        let row = tell_streaming(&store, &holder, &url);
        let prompt: Vec<u32> = (1..=2 * BLOCK).collect();
        seed_blocks(&url, &prompt).await;
        until("controller learns and indexes 256-token blocks", || {
            tables.block_size(MODEL) == Some(BLOCK) && tables.indexed_blocks(row, 0) >= 2
        })
        .await;

        let (app, _router) = gateway_under_the_limit(address, &url).await;
        assert!(link(&app)
            .welcome()
            .hashing
            .iter()
            .any(|h| h.model == MODEL && h.block_size == BLOCK));
        let monitor = app.kv_event_monitor.as_ref().expect("gateway has monitor");
        assert_eq!(monitor.block_size(MODEL), None);
        assert!(
            monitor.get_indexer(MODEL).is_none(),
            "remote gateway must not open KV streams"
        );

        let engine = app.policy_registry.engine().expect("engine");
        assert_eq!(engine.affinity().block_size(MODEL), Some(BLOCK));
        let helper =
            DecisionEngine::prompt_hashes(engine, MODEL, Some(&prompt), None, HashSeeds::PLAIN);
        let mut helper_facts = RequestFacts::default();
        helper.write_to(&mut helper_facts);
        assert_eq!(helper_facts.block_size, BLOCK);
        assert_eq!(helper_facts.block_hashes.len(), 2);

        let under = app.policy_registry.controller().expect("under controller");
        let workers: Arc<[Arc<dyn Worker>]> = app.worker_registry.get_all().into();
        let cell = ListCell::default();
        let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(LentList::of(&workers, &cell)));
        req.prompt.tokens = Some(&prompt);
        req.request_id = Some("req-welcome-256");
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

/// An explicit `view.block_size` wins on a remote gateway even when
/// `Welcome.hashing` advertises 256.
#[tokio::test]
async fn an_explicit_view_block_size_wins_over_welcome_hashing() {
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
        let row = tell_streaming(&store, &holder, &url);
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

/// A remote gateway follows a model's block size on the session whose `Welcome` told it: it
/// drops the size once its controller forgets it, and hashes by the size the controller learns
/// next. A gateway that kept the welcome's 256 would hash the second prompt as no block.
#[tokio::test]
async fn a_remote_gateway_follows_a_block_size_its_controller_forgets_and_learns_anew() {
    const FIRST: u32 = 256;
    const NEXT: u32 = 64;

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
        let (first_url, _stop_first) = streaming_engine(FIRST).await;
        let first = tell_streaming(&store, &holder, &first_url);
        let first_prompt: Vec<u32> = (1..=2 * FIRST).collect();
        seed_blocks(&first_url, &first_prompt).await;
        until("controller learns 256-token blocks", || {
            tables.block_size(MODEL) == Some(FIRST)
        })
        .await;

        let (app, _router) = gateway_under_the_limit(address, &first_url).await;
        let told = |size: u32| {
            let welcome = link(&app).welcome();
            welcome.hashing.len() == 1 && welcome.hashing[0].block_size == size
        };
        assert!(told(FIRST), "the welcome tells the learned 256");
        let engine = app.policy_registry.engine().expect("engine");
        assert_eq!(engine.affinity().block_size(MODEL), Some(FIRST));

        // The model's one worker leaves the controller, and its size of record with it.
        let revision = holder.read_row(first).expect("the row stands").revision;
        holder
            .remove(&store, first, revision)
            .expect("the controller takes the row out");
        until("controller forgets the model's block size", || {
            tables.block_size(MODEL).is_none()
        })
        .await;
        until(
            "the gateway to drop the block size its controller forgot",
            || engine.affinity().block_size(MODEL).is_none(),
        )
        .await;

        let (next_url, _stop_next) = streaming_engine(NEXT).await;
        let next = tell_streaming(&store, &holder, &next_url);
        let prompt: Vec<u32> = (1..=2 * NEXT).collect();
        seed_blocks(&next_url, &prompt).await;
        until("controller learns and indexes 64-token blocks", || {
            tables.block_size(MODEL) == Some(NEXT) && tables.indexed_blocks(next, 0) >= 2
        })
        .await;
        until(
            "the gateway to hash by the block size its controller learned",
            || engine.affinity().block_size(MODEL) == Some(NEXT),
        )
        .await;
        assert!(told(FIRST), "no later welcome told the sizes");

        until("the gateway to follow the worker that came", || {
            let workers = app.worker_registry.get_all();
            workers.len() == 1 && workers[0].url() == next_url && workers[0].is_healthy()
        })
        .await;
        let under = app.policy_registry.controller().expect("under controller");
        let workers: Arc<[Arc<dyn Worker>]> = app.worker_registry.get_all().into();
        let cell = ListCell::default();
        let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(LentList::of(&workers, &cell)));
        req.prompt.tokens = Some(&prompt);
        req.request_id = Some("req-pushed-64");
        let asked = engine
            .place_asked(&under.link, &under.objects, &req, Duration::from_secs(5))
            .await;
        let _placed = asked.place(&req).expect("placed by controller");

        // Hashed at 64 tokens, both blocks of the prompt match the second engine's.
        assert_eq!(admission_count(admin, "warm").await, 1);
        assert_eq!(admission_count(admin, "cold").await, 0);

        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("controller stops clean");
}
