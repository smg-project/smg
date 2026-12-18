//! The controller charges the stated request size against an enforced tenant budget.
//! For requests it places, the gateway reports prompt and output counts at request end.
//! The controller refunds any overcharge or debits the shortfall. The second request
//! tests the resulting balance. See `kinds` for limits on individual token kinds.
//!
//! The regular gRPC route states the number of input ids. For these HTTP chats the
//! tenant rate limiter estimates 1.3 tokens per word, rounded up, and the gateway
//! reads usage from the complete response.

use axum::http::header::RETRY_AFTER;
use openai_protocol::chat::ChatCompletionRequest;
use smg_worker::identity::basic::RuntimeType;

use super::*;
use crate::routers::{
    common::placement::controller_answers_within,
    error::extract_error_code_from_response,
    grpc::{mode::Mode, router::GrpcRouter},
    http::tenant_rate_limit::TenantCharge,
};

mod kinds;

/// Tokens per minute for each budget.
const BUDGET: u32 = 60;
/// Maximum refill during `WITHIN`, a third of a minute.
const REFILL: u32 = BUDGET / 3;

/// Token counts reported by the worker.
#[derive(Clone, Copy)]
struct Counts {
    prompt: u32,
    output: u32,
}

impl Counts {
    fn both(self) -> u32 {
        self.prompt + self.output
    }
}

/// Only a refund lets the next request fit, even allowing the maximum refill.
fn stated_too_much(stated: u32, counts: Counts) {
    assert!(stated <= BUDGET, "the first request has room: {stated}");
    assert!(
        2 * stated > BUDGET + REFILL,
        "the charge alone leaves the next request no room: {stated}"
    );
    assert!(
        counts.both() + stated <= BUDGET,
        "the counts leave the next request room: {stated}"
    );
}

/// The initial charge alone would let both requests fit. After settlement the shortfall
/// must outlast `WITHIN` but clear within the minute a refusal's `Retry-After` may specify.
fn output_takes_the_budget(stated: u32, counts: Counts) {
    assert!(
        2 * stated <= BUDGET,
        "the charge alone leaves the next request room: {stated}"
    );
    let over = (counts.both() + stated).saturating_sub(BUDGET);
    assert!(
        over > REFILL,
        "the counts leave the next request no room: {over}"
    );
    assert!(
        over <= BUDGET,
        "the refill pays the debt in a minute: {over}"
    );
}

struct Limiting {
    address: SocketAddr,
    admin: SocketAddr,
    control: SocketAddr,
    store: Arc<MemoryStore>,
    holder: Arc<Objects<worker_host::Members>>,
}

fn beside_a_limiting_controller<Gateway, Read>(
    gateway: Gateway,
) -> impl std::future::Future<Output = Read::Output>
where
    Gateway: FnOnce(Limiting) -> Read,
    Read: std::future::Future,
{
    let spec = limited_by("tenant", "tokens_per_minute", BUDGET);
    beside_a_controller_limiting(spec, gateway)
}

/// Run `gateway` only after the controller becomes leader.
async fn beside_a_controller_limiting<Gateway, Read>(
    spec: PolicySpec,
    gateway: Gateway,
) -> Read::Output
where
    Gateway: FnOnce(Limiting) -> Read,
    Read: std::future::Future,
{
    let (mut controller, [address, admin], _file) = controller_limiting(&spec).await;
    controller
        .identity_as_told("control")
        .expect("a listener of the configuration");
    let control = controller.addresses().of(Scope::Control);
    let control = control.expect("the control scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let read = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let limiting = Limiting {
            address,
            admin,
            control,
            store,
            holder,
        };
        let read = gateway(limiting).await;
        stop.send(()).expect("the controller still serves");
        read
    };
    let (served, read) = tokio::join!(served, read);
    served.expect("the controller stops clean");
    read
}

/// After the pushed spec takes effect, wait for `limits_tokens`. Routes rely on this flag
/// to state the request size and report the answer's counts at request end.
async fn gateway_reading_the_limit(limiting: &Limiting, url: &str) -> (Arc<AppContext>, Router) {
    let (app, router) = gateway_under_the_limit(limiting.address, url).await;
    until("the routes' word of the limit of tokens", || {
        app.policy_registry.callers().limits_tokens()
    })
    .await;
    (app, router)
}

fn usage_of(counts: Counts) -> serde_json::Value {
    serde_json::json!({
        "prompt_tokens": counts.prompt,
        "completion_tokens": counts.output,
        "total_tokens": counts.both(),
    })
}

async fn chat_worker(counts: Counts) -> String {
    chat_worker_stating(usage_of(counts)).await
}

/// Each chat gets a complete, non-streaming answer with the supplied usage.
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn chat_worker_stating(usage: serde_json::Value) -> String {
    let answer = serde_json::json!({
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "ok" },
            "finish_reason": "stop",
        }],
        "usage": usage,
    });
    let answer = answer.to_string();
    let answers = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let answer = answer.clone();
            async move { ([(CONTENT_TYPE, "application/json")], answer) }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move {
        axum::serve(listener, answers)
            .await
            .expect("the stub serves");
    });
    format!("http://{address}")
}

fn chat_of(words: usize) -> ChatCompletionRequest {
    let content = vec!["word"; words].join(" ");
    let written = serde_json::json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": content }],
    });
    serde_json::from_value(written).expect("a chat request")
}

/// Regardless of the input, the unscripted engine reports one prompt token and `output`
/// output tokens. Keep `engine_counts` in sync.
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn engine_writing(output: u32) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let port = listener.local_addr().expect("the port's address").port();
    let config = mock_worker::config::Config {
        admin_port: None,
        host: "127.0.0.1".to_owned(),
        http_base_port: 0,
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        zmq_count: 0,
        model_id: MODEL.to_owned(),
        tokenizer_path: MODEL.to_owned(),
        gen_delay: Duration::ZERO,
        output_tokens: output,
        realistic: false,
        ..mock_worker::config::Config::default()
    };
    mock_worker::overrides::fresh_for_port(port);
    tokio::spawn(mock_worker::grpc::serve_with_listener(
        Arc::new(config),
        listener,
    ));
    format!("grpc://127.0.0.1:{port}")
}

fn engine_counts(output: u32) -> Counts {
    Counts { prompt: 1, output }
}

/// The registered runtime selects the gateway's gRPC client and must match the mock engine.
fn tell_engine(limiting: &Limiting, url: &str) {
    let stated = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
        engine_kind: RuntimeType::TokenSpeed.as_str().to_owned(),
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    let (store, holder) = (&limiting.store, &limiting.holder);
    let told = holder.upsert(store, stated, Registrant::Control);
    let id = told.expect("the controller's store takes the row").id();
    let revision = holder.read_row(id).expect("the row stands").revision;
    holder.connect_row(store, id, revision);
}

/// The gRPC route rejects ids outside the model's vocabulary.
fn generation_of(ids: u32) -> GenerateRequest {
    let ids: Vec<u32> = (0..ids).map(|_| 1).collect();
    let written = serde_json::json!({ "model": MODEL, "input_ids": ids });
    serde_json::from_value(written).expect("a generate request")
}

enum Sent<'a> {
    Chat(&'a Router, &'a ChatCompletionRequest),
    Generation(&'a GrpcRouter, &'a GenerateRequest),
}

/// Status, error code and optional `Retry-After`, plus any message from the error body.
type Answered = (Refusal, Option<String>);

impl Sent<'_> {
    async fn by(&self, tenant: &RouteRequestMeta) -> Answered {
        let answer = match *self {
            Self::Chat(router, chat) => {
                let chat = Arc::new(chat.clone());
                router.route_chat(None, tenant, chat, MODEL).await
            }
            Self::Generation(router, generation) => {
                let generation = generation.clone();
                router.route_generate(None, tenant, generation, MODEL).await
            }
        };
        let code = extract_error_code_from_response(&answer).to_owned();
        let hint = answer.headers().get(RETRY_AFTER);
        let hint = hint.map(|sent| sent.to_str().expect("a number").to_owned());
        let status = answer.status();
        let read = axum::body::to_bytes(answer.into_body(), usize::MAX).await;
        let body = read.expect("the answer is read to its end");
        let body = serde_json::from_slice::<serde_json::Value>(&body);
        let said = body.ok().and_then(|body| {
            let message = body["error"]["message"].as_str();
            message.map(str::to_owned)
        });
        ((status, code, hint), said)
    }
}

struct Deciders<'a> {
    app: &'a AppContext,
    series: &'a metrics_exporter_prometheus::PrometheusHandle,
}

impl Deciders<'_> {
    /// A controller placement increments the selection series for `controller`. Attribute a
    /// refusal to the controller if the gateway's own refusal count stays unchanged. After
    /// the route's wait expires, the gateway decides against its own budget.
    async fn decided(&self, sent: &Sent<'_>, tenant: &RouteRequestMeta) -> (Answered, bool) {
        let placed = counted_for_the_controller(self.series);
        let refused_here = counted_here(self.app, "refused");
        let before = placed_without_controller(self.app, &[]);
        let answer = sent.by(tenant).await;
        let ((status, ..), _) = &answer;
        let by_controller = if *status == StatusCode::OK {
            counted_for_the_controller(self.series) > placed
        } else {
            counted_here(self.app, "refused") == refused_here
        };
        let local_sends = placed_without_controller(self.app, &[]) - before;
        if by_controller || *status != StatusCode::OK {
            assert_eq!(local_sends, 0, "no local placement");
        } else {
            assert_eq!(local_sends, 1, "the gateway sent the request once");
        }
        (answer, by_controller)
    }
}

const ROUNDS: u32 = 32;

fn tenant_of(name: &str) -> RouteRequestMeta {
    RouteRequestMeta::new(TenantKey::new(format!("auth:{name}")))
}

/// Start with a full budget. Wait until the controller holds no leases before sending
/// the second request so it has processed the first request's end and usage.
/// Return `None` if the gateway decided either request locally.
async fn a_round(
    sent: &Sent<'_>,
    deciders: &Deciders<'_>,
    control: SocketAddr,
    (first, second): (&RouteRequestMeta, &RouteRequestMeta),
) -> Option<Answered> {
    let (answer, by_controller) = deciders.decided(sent, first).await;
    if !by_controller {
        return None;
    }
    let ((status, code, _), _) = answer;
    assert_eq!(status, StatusCode::OK, "a whole budget has room: {code}");
    let none = |rows: &[LeaseRow]| rows.is_empty().then_some(());
    leases_the_controller_holds(control, "the first request's end", none).await;
    let (answer, by_controller) = deciders.decided(sent, second).await;
    by_controller.then_some(answer)
}

/// A local decision tells us nothing about the controller's limit. Retry `a_round` with
/// a fresh tenant so both requests share a budget that starts full.
async fn second_of_a_round(
    sent: &Sent<'_>,
    deciders: &Deciders<'_>,
    control: SocketAddr,
) -> Answered {
    let mut late = 0;
    let rounds = async {
        for round in 1..=ROUNDS {
            let tenant = tenant_of(&format!("round-{round}"));
            let both = (&tenant, &tenant);
            if let Some(second) = a_round(sent, deciders, control, both).await {
                return Some(second);
            }
            late += 1;
        }
        None
    };
    let second = tokio::time::timeout(WITHIN, rounds).await;
    match second {
        Ok(Some(second)) => second,
        Ok(None) => panic!(
            "every round came late: the gateway's own engine decided a request of each \
             of the {ROUNDS} rounds behind the route's wait, and its controller decided none whole"
        ),
        Err(_) => panic!(
            "no round its controller decided inside the wait: {late} came late, \
             decided by the gateway's own engine behind the route's wait"
        ),
    }
}

async fn second_chat(limiting: Limiting, counts: Counts, chat: &ChatCompletionRequest) -> Answered {
    let url = chat_worker(counts).await;
    Box::pin(second_chat_at(limiting, &url, chat)).await
}

async fn second_chat_at(limiting: Limiting, url: &str, chat: &ChatCompletionRequest) -> Answered {
    tell(&limiting.store, &limiting.holder, url, Role::Single, MODEL);
    let (app, router) = Box::pin(gateway_reading_the_limit(&limiting, url)).await;
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _recording = metrics::set_default_local_recorder(&recorder);
    let series = recorder.handle();
    let deciders = Deciders {
        app: &app,
        series: &series,
    };
    let sent = Sent::Chat(&router, chat);
    let round = second_of_a_round(&sent, &deciders, limiting.control);
    controller_answers_within(WITHIN, Box::pin(round)).await
}

async fn second_generation(
    limiting: Limiting,
    output: u32,
    generation: &GenerateRequest,
) -> Answered {
    let url = engine_writing(output).await;
    second_generation_at(limiting, &url, generation).await
}

async fn second_generation_at(
    limiting: Limiting,
    url: &str,
    generation: &GenerateRequest,
) -> Answered {
    let second = generations_at(limiting, url, generation, Askers::OneTenant);
    let second = Box::pin(second).await;
    second.expect("rounds of one tenant each end in an answer")
}

#[derive(Clone, Copy)]
enum Askers {
    /// Retry as in `second_of_a_round`.
    OneTenant,
    /// One round per controller for a shared admission budget.
    TwoTenants,
}

/// As for HTTP chats, allow `WITHIN` per controller answer because a busy machine can
/// outlast the route's own wait. Only `TwoTenants` can return `None` on a local decision.
async fn generations_at(
    limiting: Limiting,
    url: &str,
    generation: &GenerateRequest,
    askers: Askers,
) -> Option<Answered> {
    tell_engine(&limiting, url);
    let (app, _http) = gateway_reading_the_limit(&limiting, url).await;
    let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> =
        Arc::new(llm_tokenizer::mock::MockTokenizer::new());
    let loaded = app
        .tokenizer_registry
        .load(MODEL, MODEL, "mock", || async move { Ok(tokenizer) });
    loaded.await.expect("the model's tokenizer");
    let router = GrpcRouter::new(&app, Mode::Regular).expect("the gRPC router");
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _recording = metrics::set_default_local_recorder(&recorder);
    let series = recorder.handle();
    let deciders = Deciders {
        app: &app,
        series: &series,
    };
    let sent = Sent::Generation(&router, generation);
    let asked = async {
        match askers {
            Askers::OneTenant => Some(second_of_a_round(&sent, &deciders, limiting.control).await),
            Askers::TwoTenants => {
                let (first, second) = (tenant_of("first"), tenant_of("second"));
                let round = a_round(&sent, &deciders, limiting.control, (&first, &second));
                let round = tokio::time::timeout(WITHIN, round).await;
                round.expect("the round of two tenants ends inside the wait")
            }
        }
    };
    controller_answers_within(WITHIN, Box::pin(asked)).await
}

fn passes(second: Answered) {
    let ((status, code, _), _) = second;
    assert_eq!(
        status,
        StatusCode::OK,
        "the controller gives back what it charged beyond the answer's counts: {code}"
    );
}

fn is_refused(second: Answered) {
    let (second, _) = second;
    assert_eq!(
        second.0,
        StatusCode::TOO_MANY_REQUESTS,
        "the controller takes what the answer's output used beyond the charge"
    );
    limits_refusal(second);
}

#[tokio::test]
async fn a_grpc_generation_that_stated_too_much_leaves_its_tenant_room() {
    const IDS: u32 = 45;
    const OUTPUT: u32 = 2;
    stated_too_much(IDS, engine_counts(OUTPUT));
    let generation = &generation_of(IDS);

    let second = beside_a_limiting_controller(|limiting| async move {
        second_generation(limiting, OUTPUT, generation).await
    });

    passes(Box::pin(second).await);
}

#[tokio::test]
async fn a_grpc_generations_output_takes_its_tenants_budget() {
    const IDS: u32 = 3;
    const OUTPUT: u32 = 87;
    output_takes_the_budget(IDS, engine_counts(OUTPUT));
    let generation = &generation_of(IDS);

    let second = beside_a_limiting_controller(|limiting| async move {
        second_generation(limiting, OUTPUT, generation).await
    });

    is_refused(Box::pin(second).await);
}

#[tokio::test]
async fn an_http_chat_that_stated_too_much_leaves_its_tenant_room() {
    let counts = Counts {
        prompt: 2,
        output: 1,
    };
    let chat = &chat_of(34);
    stated_too_much(chat.estimated_input_tokens(None), counts);

    let second = beside_a_limiting_controller(|limiting| async move {
        Box::pin(second_chat(limiting, counts, chat)).await
    });

    passes(Box::pin(second).await);
}

#[tokio::test]
async fn an_http_chat_answers_output_takes_its_tenants_budget() {
    let counts = Counts {
        prompt: 3,
        output: 87,
    };
    let chat = &chat_of(2);
    output_takes_the_budget(chat.estimated_input_tokens(None), counts);

    let second = beside_a_limiting_controller(|limiting| async move {
        Box::pin(second_chat(limiting, counts, chat)).await
    });

    is_refused(Box::pin(second).await);
}
