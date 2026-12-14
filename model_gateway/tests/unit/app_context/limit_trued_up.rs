//! A controller's limit of tokens is trued up at the end of a request that
//! the controller's answer placed. The limit charged the size the request
//! stated. The gateway states the answer's own counts on the request's end,
//! its prompt's tokens and its output's, and the controller settles the
//! limit by them: it gives back what it charged beyond the counts, and it
//! takes what the answer used beyond the charge. Two routes show each way:
//! a generation of the regular gRPC router, and a chat of the regular HTTP
//! router whose whole answer states its usage.
//!
//! Each case serves a controller whose spec gives every tenant
//! [`BUDGET`] tokens a minute, in `enforce`, and reads the second request
//! of a round: two requests of one tenant, the second behind the first
//! one's end at the controller ([`second_of_a_round`]).
//!
//! A budget for one kind of token is trued up the same way, by the cached
//! part of the answer's prompt too: its cases stand in a file of their own
//! ([`kinds`]).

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

/// The tokens a minute that the cases' spec gives each tenant.
const BUDGET: u32 = 60;
/// What a limit of [`BUDGET`] fills again in the longest wait of a case
/// ([`WITHIN`], a third of a minute).
const REFILL: u32 = BUDGET / 3;

/// What a worker's answer counts: its prompt's tokens and its output's.
#[derive(Clone, Copy)]
struct Counts {
    prompt: u32,
    output: u32,
}

impl Counts {
    /// Both counts together: what a limit of tokens holds of the request
    /// once its end is settled.
    fn both(self) -> u32 {
        self.prompt + self.output
    }
}

/// The sizes of a round whose first request stated too much: the request
/// states `stated` tokens, and its answer counts `counts`. A limit that
/// keeps the charge has no room for the tenant's next request, even behind
/// the refill of a case's longest wait. One that settles by the counts has.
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

/// The sizes of a round whose first answer's output takes the budget: the
/// request states `stated` tokens, and its answer counts `counts`. A limit
/// that keeps the charge alone has room for the tenant's next request. One
/// that settles by the counts has none, even behind the refill of a case's
/// longest wait, and has it again inside the minute a refusal's hint may
/// name.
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

/// A controller that leads under the cases' spec, as a gateway and a case
/// reach it: its gateway listener, its admin listener, its control listener,
/// and the store and the holder a case tells it a worker through.
struct Limiting {
    address: SocketAddr,
    admin: SocketAddr,
    control: SocketAddr,
    store: Arc<MemoryStore>,
    holder: Arc<Objects<worker_host::Members>>,
}

/// Serves a controller whose spec gives each tenant [`BUDGET`] tokens a
/// minute, in `enforce`, runs `gateway` beside it once it leads, and stops
/// it: what `gateway` answered.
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

/// Serves a controller under `spec`, the stock single spec under one limit,
/// runs `gateway` beside it once it leads, and stops it: what `gateway`
/// answered.
async fn beside_a_controller_limiting<Gateway, Read>(
    spec: PolicySpec,
    gateway: Gateway,
) -> Read::Output
where
    Gateway: FnOnce(Limiting) -> Read,
    Read: std::future::Future,
{
    let (mut controller, [address, admin], _file) = controller_limiting(&spec).await;
    // A case reads the controller's leases as its operator does, by name.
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

/// A gateway under the controller `limiting` that follows the one worker at
/// `url`, once its own engine runs the pushed spec and its routes read that
/// spec's limit of tokens: a route states a body's size, and reads an
/// answer's counts for its request's end, by that word alone.
async fn gateway_reading_the_limit(limiting: &Limiting, url: &str) -> (Arc<AppContext>, Router) {
    let (app, router) = gateway_under_the_limit(limiting.address, url).await;
    until("the routes' word of the limit of tokens", || {
        app.policy_registry.callers().limits_tokens()
    })
    .await;
    (app, router)
}

/// The usage of a whole chat answer that counts `counts`.
fn usage_of(counts: Counts) -> serde_json::Value {
    serde_json::json!({
        "prompt_tokens": counts.prompt,
        "completion_tokens": counts.output,
        "total_tokens": counts.both(),
    })
}

/// A loopback worker that answers every chat with one whole answer, whose
/// `usage` states `counts`.
async fn chat_worker(counts: Counts) -> String {
    chat_worker_stating(usage_of(counts)).await
}

/// A loopback worker that answers every chat with one whole answer under
/// `usage`.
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

/// A chat of [`MODEL`] whose one message holds `words` words, read whole.
fn chat_of(words: usize) -> ChatCompletionRequest {
    let content = vec!["word"; words].join(" ");
    let written = serde_json::json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": content }],
    });
    serde_json::from_value(written).expect("a chat request")
}

/// The mock engine of the gRPC routers' cases on a loopback port, as
/// `test_engine::mock_engine` serves it, with the count of its output
/// stated: every answer of it counts one token of prompt and `output`
/// tokens of output, whatever its request holds. Its address is the one a
/// gateway dials a gRPC worker at.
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
    // A port an earlier case's engine served on keeps that engine's
    // overrides; this engine starts from fresh ones.
    mock_worker::overrides::fresh_for_port(port);
    tokio::spawn(mock_worker::grpc::serve_with_listener(
        Arc::new(config),
        listener,
    ));
    format!("grpc://127.0.0.1:{port}")
}

/// What the mock engine counts of an answer of `output` tokens
/// ([`engine_writing`]).
fn engine_counts(output: u32) -> Counts {
    Counts { prompt: 1, output }
}

/// Tells the controller the engine at `url` as a single worker of
/// [`MODEL`] over the gRPC wire, of the mock engine's runtime, and makes
/// its row ready there as a registration makes one. Nobody probes it. The
/// gateway that follows the row dials the engine by that runtime's client.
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

/// A generation of [`MODEL`] whose prompt is `ids` token ids, read whole:
/// each is the first token of the cases' tokenizer, since the route refuses
/// an id that is no token of its model. A gRPC route states a body's size
/// as the count of its token ids.
fn generation_of(ids: u32) -> GenerateRequest {
    let ids: Vec<u32> = (0..ids).map(|_| 1).collect();
    let written = serde_json::json!({ "model": MODEL, "input_ids": ids });
    serde_json::from_value(written).expect("a generate request")
}

/// The route a case sends its requests through, with the request it sends.
enum Sent<'a> {
    /// A chat through the regular HTTP router.
    Chat(&'a Router, &'a ChatCompletionRequest),
    /// A generation through the regular gRPC router.
    Generation(&'a GrpcRouter, &'a GenerateRequest),
}

/// What a request was answered: its status, the code of a refusal and its
/// `Retry-After` ([`Refusal`]), with the message that an error's body says.
type Answered = (Refusal, Option<String>);

impl Sent<'_> {
    /// One request of `tenant`, its answer read to its end: the answer's
    /// status, the code of a refusal and its `Retry-After`, with the message
    /// that an error's body says beside them.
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

/// What the selection series and the gateway's own engine count, read
/// around a request to tell who decided it.
struct Deciders<'a> {
    app: &'a AppContext,
    series: &'a metrics_exporter_prometheus::PrometheusHandle,
}

impl Deciders<'_> {
    /// One request of `tenant` through `sent`: its answer, and whether its
    /// controller decided it. A request the controller's answer placed is
    /// counted under the policy value `controller`
    /// ([`counted_for_the_controller`]). A refusal that moved no count of
    /// the gateway's own engine is the controller's ([`counted_here`]). A
    /// request whose answer came behind the route's wait is decided by the
    /// gateway's own engine, against a budget of its own.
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

/// The most rounds a case asks ([`second_of_a_round`]).
const ROUNDS: u32 = 32;

/// The tenant a round names by `name`.
fn tenant_of(name: &str) -> RouteRequestMeta {
    RouteRequestMeta::new(TenantKey::new(format!("auth:{name}")))
}

/// One round through `sent` that its controller decided whole: a request of
/// `first`, then one of `second` sent behind the first one's end at the
/// controller, and the answer to that second request. The first is
/// answered: the budget it is charged to is whole. The controller's
/// operator then reads no lease on its control listener `control`: the
/// controller heard the first request's end, with the counts the gateway
/// stated on it. `None` where the gateway's own engine decided one of the
/// two, behind the route's wait.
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

/// The answer to the second request of a round: two requests of one tenant
/// through `sent` that its controller decided both, the second sent behind
/// the first one's end at the controller ([`a_round`]). A tenant's budget
/// is whole at its first request.
///
/// A request whose answer came behind the route's wait is decided by the
/// gateway's own engine. That is no fault, and it says nothing of the
/// controller's limit: the round is asked again of another tenant, whose
/// budget is whole. The rounds are bounded, [`ROUNDS`] of them inside
/// [`WITHIN`], and a case whose every round came late fails and says so: no
/// case passes on a round its controller did not decide.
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

/// The second answer of a round of `chat`s ([`second_of_a_round`]) through
/// the regular HTTP router of a gateway under `limiting`, whose one worker
/// answers every chat with `counts` as its usage.
async fn second_chat(limiting: Limiting, counts: Counts, chat: &ChatCompletionRequest) -> Answered {
    let url = chat_worker(counts).await;
    Box::pin(second_chat_at(limiting, &url, chat)).await
}

/// The second answer of a round of `chat`s ([`second_of_a_round`]) through
/// the regular HTTP router of a gateway under `limiting`, whose one worker
/// is the chat worker at `url`. Each ask waits [`WITHIN`] for the controller's
/// answer, as in [`generations_at`].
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

/// The second answer of a round of `generation`s ([`second_of_a_round`])
/// through the regular gRPC router of a gateway under `limiting`, whose one
/// worker is the mock engine that writes `output` tokens
/// ([`engine_writing`]). The gateway decodes an answer by the mock
/// tokenizer.
async fn second_generation(
    limiting: Limiting,
    output: u32,
    generation: &GenerateRequest,
) -> Answered {
    let url = engine_writing(output).await;
    second_generation_at(limiting, &url, generation).await
}

/// The second answer of a round of `generation`s ([`second_of_a_round`])
/// through the regular gRPC router of a gateway under `limiting`, whose one
/// worker is the mock engine at `url`. The gateway decodes an answer by the
/// mock tokenizer.
async fn second_generation_at(
    limiting: Limiting,
    url: &str,
    generation: &GenerateRequest,
) -> Answered {
    let second = generations_at(limiting, url, generation, Askers::OneTenant);
    let second = Box::pin(second).await;
    second.expect("rounds of one tenant each end in an answer")
}

/// Who asks the two requests of a round, by what the cases' limit counts by.
#[derive(Clone, Copy)]
enum Askers {
    /// One tenant asks both, and each round is another tenant's
    /// ([`second_of_a_round`]): a limit by tenant keeps each a budget.
    OneTenant,
    /// Two tenants ask one each, in one round alone ([`a_round`]): a limit
    /// by admission keeps one budget for every request, so no later round
    /// of its controller finds that budget whole.
    TwoTenants,
}

/// The second answer of a round of `generation`s that `askers` ask through
/// the regular gRPC router of a gateway under `limiting`, whose one worker
/// is the mock engine at `url`. The gateway decodes an answer by the mock
/// tokenizer. `None` where the one round of two tenants came late: the
/// gateway's own engine decided a request of it.
///
/// Each ask waits [`WITHIN`] for the controller's answer
/// ([`controller_answers_within`]): the round reads what the controller
/// decides, and a loaded machine can outlast the route's own wait.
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

/// The second request of a round was answered: its controller gave back
/// what the first request's charge held beyond its answer's counts.
fn passes(second: Answered) {
    let ((status, code, _), _) = second;
    assert_eq!(
        status,
        StatusCode::OK,
        "the controller gives back what it charged beyond the answer's counts: {code}"
    );
}

/// The second request of a round was answered the limit's 429, under the
/// limit's own code and with its hint ([`limits_refusal`]): its controller
/// took what the first answer's output used beyond the request's charge.
fn is_refused(second: Answered) {
    let (second, _) = second;
    assert_eq!(
        second.0,
        StatusCode::TOO_MANY_REQUESTS,
        "the controller takes what the answer's output used beyond the charge"
    );
    limits_refusal(second);
}

/// A gRPC generation that stated more than its answer counts leaves its
/// tenant room. The generation's prompt is 45 token ids, the size its ask
/// states, and its controller charges that size to the tenant's budget of
/// 60 tokens a minute. The engine's answer counts three tokens, and the
/// gateway states them on the generation's end. The controller settles the
/// limit there: the tenant's next generation, of the same size, is
/// answered. Under a limit that kept its charge it would be answered 429.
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

/// The output of a gRPC generation takes its tenant's budget. The
/// generation's prompt is three token ids, and its controller charges that
/// size to the tenant's budget of 60 tokens a minute. The engine's answer
/// counts 88 tokens, 87 of them output, and the gateway states them on the
/// generation's end. The controller settles the limit there, and the
/// budget is in debt: the tenant's next generation is answered the limit's
/// 429, with its hint. Under a limit that kept its charge alone it would
/// be answered.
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

/// An HTTP chat that stated more than its answer's usage leaves its tenant
/// room. The route states the chat's size by the estimate the tenant rate
/// limiter makes of its body, 1.3 tokens a word, and its controller charges
/// that size to the tenant's budget of 60 tokens a minute. The worker's
/// whole answer states a usage of three tokens, and the gateway states them
/// on the chat's end. The controller settles the limit there: the tenant's
/// next chat, of the same size, is answered. Under a limit that kept its
/// charge it would be answered 429.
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

/// The output of an HTTP chat's answer takes its tenant's budget. The route
/// states the chat's size by the tenant rate limiter's estimate of its
/// body, three tokens for its two words, and its controller charges that
/// size to the tenant's budget of 60 tokens a minute. The worker's whole
/// answer states a usage of 90 tokens, 87 of them output, and the gateway
/// states them on the chat's end. The controller settles the limit there,
/// and the budget is in debt: the tenant's next chat is answered the
/// limit's 429, with its hint. Under a limit that kept its charge alone it
/// would be answered.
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
