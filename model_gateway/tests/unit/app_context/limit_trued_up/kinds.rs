use super::*;

#[derive(Clone, Copy)]
struct Kind {
    field: &'static str,
    amount: &'static str,
}

const UNCACHED: Kind = Kind {
    field: "uncached_tokens_per_minute",
    amount: "uncached_tokens",
};
const CACHED: Kind = Kind {
    field: "cached_tokens_per_minute",
    amount: "cached_tokens",
};
const OUTPUT: Kind = Kind {
    field: "output_tokens_per_minute",
    amount: "output_tokens",
};

impl Kind {
    fn budgeted(self) -> PolicySpec {
        limited_by("tenant", self.field, BUDGET)
    }

    fn has_no_room(self, second: Answered) {
        let (refusal, said) = second;
        assert_eq!(
            refusal.0,
            StatusCode::TOO_MANY_REQUESTS,
            "the controller's budget of {} has no room",
            self.amount
        );
        limits_refusal(refusal);
        let named = format!(
            "A rate limit of the policy spec in force refused this request: no room in its {}",
            self.amount
        );
        assert_eq!(said.as_deref(), Some(named.as_str()));
    }
}

fn budgeting(by: &str, kinds: &[Kind], mode: &str) -> PolicySpec {
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let mut limit = serde_json::json!({ "by": by, "mode": mode });
    for kind in kinds {
        limit[kind.field] = BUDGET.into();
    }
    placement::hold::limited_spec(document, serde_json::json!([limit]))
}

fn cached_part_leaves_room(stated: u32, prompt: u32, cached: u32) {
    assert!(stated <= BUDGET, "the first request has room: {stated}");
    assert!(
        stated.min(prompt) + stated > BUDGET + REFILL,
        "a prompt kept whole leaves the next request no room: {stated}"
    );
    assert!(
        prompt - cached + stated <= BUDGET,
        "the part its worker computed leaves the next request room: {stated}"
    );
}

fn whole_prompt_keeps_the_budget(stated: u32, prompt: u32) {
    assert!(stated <= BUDGET, "the first request has room: {stated}");
    let over = (prompt + stated).saturating_sub(BUDGET);
    assert!(
        over > REFILL,
        "the prompt leaves the next request no room: {over}"
    );
    assert!(
        over <= BUDGET,
        "the refill makes the room in a minute: {over}"
    );
}

/// The debt must exceed `REFILL` but clear within the minute a refusal's `Retry-After` may specify.
fn takes_the_budget(used: u32) {
    let debt = used.saturating_sub(BUDGET);
    assert!(debt > REFILL, "the count leaves the budget in debt: {debt}");
    assert!(
        debt <= BUDGET,
        "the refill pays the debt in a minute: {debt}"
    );
}

fn usage_caching(counts: Counts, cached: u32) -> serde_json::Value {
    let mut usage = usage_of(counts);
    usage["prompt_tokens_details"] = serde_json::json!({ "cached_tokens": cached });
    usage
}

fn script_name(url: &str) -> String {
    let port = url.rsplit(':').next().expect("the engine's port");
    format!("grpc:{port}")
}

/// Server startup clears the script for a possibly reused port, so wait for a reply before
/// enqueueing one answer per possible request, including retries.
async fn engine_caching(cached: u32, output: u32) -> String {
    let url = engine_writing(output).await;
    let dialed = url.replacen("grpc://", "http://", 1);
    let client = smg_grpc_client::TokenSpeedSchedulerClient::connect(&dialed).await;
    let info = client.expect("the engine is dialed").get_model_info().await;
    info.expect("the engine answers");
    let written: Vec<u32> = (0..output).map(|at| 100 + at).collect();
    let answer = serde_json::json!({ "output_ids": written, "cached_tokens": cached });
    let answers = (0..2 * ROUNDS).map(|_| mock_worker::script::Answer::parse(&answer));
    let answers = answers.collect::<Result<Vec<_>, _>>();
    let answers = answers.expect("a scripted answer");
    let queued = mock_worker::script::enqueue(&script_name(&url), answers);
    queued.expect("the engine's name is known behind its start");
    url
}

/// A script miss would report just one prompt token and no cached tokens.
fn answered_by_its_script(url: &str) {
    let state = mock_worker::script::status(&script_name(url));
    let state = state.expect("the engine's script");
    assert_ne!(state["hits"], 0, "{state}");
    assert_eq!(state["misses"], 0, "{state}");
}

#[derive(Clone, Copy)]
enum Engine {
    Caching(u32),
    CachingAndWriting(u32, u32),
    Writing(u32),
}

impl Engine {
    async fn started(self) -> String {
        match self {
            Self::Caching(cached) => engine_caching(cached, 2).await,
            Self::CachingAndWriting(cached, output) => engine_caching(cached, output).await,
            Self::Writing(output) => engine_writing(output).await,
        }
    }

    fn answered_at(self, url: &str) {
        if !matches!(self, Self::Writing(_)) {
            answered_by_its_script(url);
        }
    }
}

async fn second_generation_under(
    kind: Kind,
    engine: Engine,
    generation: &GenerateRequest,
) -> Answered {
    Box::pin(second_generation_beside(
        kind.budgeted(),
        engine,
        generation,
    ))
    .await
}

async fn second_generation_beside(
    spec: PolicySpec,
    engine: Engine,
    generation: &GenerateRequest,
) -> Answered {
    let second = beside_a_controller_limiting(spec, |limiting| async move {
        let url = engine.started().await;
        let second = second_generation_at(limiting, &url, generation).await;
        engine.answered_at(&url);
        second
    });
    Box::pin(second).await
}

const CONTROLLERS: u32 = 8;

async fn second_generation_by_admission(
    kind: Kind,
    mode: &str,
    engine: Engine,
    generation: &GenerateRequest,
) -> (Answered, [u64; 2]) {
    for _ in 0..CONTROLLERS {
        let spec = budgeting("admission", &[kind], mode);
        let round = beside_a_controller_limiting(spec, |limiting| async move {
            let admin = limiting.admin;
            let url = engine.started().await;
            let round = generations_at(limiting, &url, generation, Askers::TwoTenants);
            let second = Box::pin(round).await?;
            engine.answered_at(&url);
            Some((second, counted_naming(admin, kind).await))
        });
        if let Some(answer) = Box::pin(round).await {
            return answer;
        }
    }
    panic!(
        "every round came late: the gateway's own engine decided a request of the one round \
         of each of the {CONTROLLERS} controllers behind the route's wait"
    )
}

async fn would_refuse_naming(admin: SocketAddr, kind: Kind) -> u64 {
    let client = crate::server::http_client_builder().no_proxy().build();
    let page = client
        .expect("a client")
        .get(format!("http://{admin}/metrics"));
    let page = page.send().await.expect("the admin listener answers");
    let page = page.text().await.expect("the page's text");
    let amount = format!(r#"amount="{}""#, kind.amount);
    let rows = page.lines().filter(|row| {
        row.starts_with("smg_policy_admission_rate_limit_requests_total{")
            && row.contains(r#"result="would-refuse""#)
            && row.contains(&amount)
    });
    let count = |row: &str| -> u64 {
        let (_, count) = row.rsplit_once(' ').expect("a row's count");
        count.parse().expect("a count")
    };
    rows.map(count).sum()
}

async fn counted_naming(admin: SocketAddr, kind: Kind) -> [u64; 2] {
    let would = would_refuse_naming(admin, kind).await;
    [would, limit_counted(admin, "refused").await]
}

async fn second_generation_counted(
    kind: Kind,
    engine: Engine,
    generation: &GenerateRequest,
) -> (Answered, [u64; 2]) {
    let spec = budgeting("tenant", &[kind], "count-only");
    let read = beside_a_controller_limiting(spec, |limiting| async move {
        let admin = limiting.admin;
        let url = engine.started().await;
        let second = second_generation_at(limiting, &url, generation).await;
        engine.answered_at(&url);
        (second, counted_naming(admin, kind).await)
    });
    Box::pin(read).await
}

fn chat_stream_of(words: usize) -> ChatCompletionRequest {
    let content = vec!["word"; words].join(" ");
    let written = serde_json::json!({
        "model": MODEL,
        "stream": true,
        "messages": [{ "role": "user", "content": content }],
    });
    serde_json::from_value(written).expect("a chat request")
}

/// Under a token limit the route requests a usage frame. This stub sends one on every stream.
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn chat_stream_worker(usage: serde_json::Value) -> String {
    let chunk = serde_json::json!({ "choices": [{ "index": 0, "delta": { "content": "a" } }] });
    let frame = serde_json::json!({ "choices": [], "usage": usage });
    let stream = format!("data: {chunk}\n\ndata: {frame}\n\ndata: [DONE]\n\n");
    let answers = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let stream = stream.clone();
            async move { ([(CONTENT_TYPE, "text/event-stream")], stream) }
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

async fn second_chat_under(
    kind: Kind,
    worker: impl std::future::Future<Output = String>,
    chat: &ChatCompletionRequest,
) -> Answered {
    let second = beside_a_controller_limiting(kind.budgeted(), |limiting| async move {
        let url = worker.await;
        Box::pin(second_chat_at(limiting, &url, chat)).await
    });
    Box::pin(second).await
}

#[tokio::test]
async fn a_grpc_generations_cached_prompt_leaves_its_tenants_uncached_budget_room() {
    const IDS: u32 = 45;
    const FROM_CACHE: u32 = 40;
    cached_part_leaves_room(IDS, IDS, FROM_CACHE);
    let generation = &generation_of(IDS);

    let second = second_generation_under(UNCACHED, Engine::Caching(FROM_CACHE), generation);

    passes(Box::pin(second).await);
}

#[tokio::test]
async fn a_grpc_generations_whole_prompt_keeps_its_tenants_uncached_budget() {
    const IDS: u32 = 45;
    whole_prompt_keeps_the_budget(IDS, IDS);
    let generation = &generation_of(IDS);

    let second = second_generation_under(UNCACHED, Engine::Caching(0), generation);

    UNCACHED.has_no_room(Box::pin(second).await);
}

#[tokio::test]
async fn a_grpc_generations_cached_prompt_takes_its_tenants_cached_budget() {
    const IDS: u32 = 90;
    const FROM_CACHE: u32 = 85;
    takes_the_budget(FROM_CACHE);
    let generation = &generation_of(IDS);

    let second = second_generation_under(CACHED, Engine::Caching(FROM_CACHE), generation);

    CACHED.has_no_room(Box::pin(second).await);
}

#[tokio::test]
async fn a_grpc_generations_output_takes_its_tenants_output_budget() {
    const IDS: u32 = 3;
    const WRITTEN: u32 = 85;
    takes_the_budget(WRITTEN);
    let generation = &generation_of(IDS);

    let second = second_generation_under(OUTPUT, Engine::Writing(WRITTEN), generation);

    OUTPUT.has_no_room(Box::pin(second).await);
}

#[tokio::test]
async fn a_grpc_generations_cached_prompt_leaves_an_admissions_uncached_budget_room() {
    const IDS: u32 = 45;
    const FROM_CACHE: u32 = 40;
    cached_part_leaves_room(IDS, IDS, FROM_CACHE);
    let generation = &generation_of(IDS);

    let engine = Engine::Caching(FROM_CACHE);
    let read = second_generation_by_admission(UNCACHED, "enforce", engine, generation);
    let (second, _) = Box::pin(read).await;

    passes(second);
}

#[tokio::test]
async fn a_grpc_generations_whole_prompt_keeps_an_admissions_uncached_budget() {
    const IDS: u32 = 45;
    whole_prompt_keeps_the_budget(IDS, IDS);
    let generation = &generation_of(IDS);

    let engine = Engine::Caching(0);
    let read = second_generation_by_admission(UNCACHED, "enforce", engine, generation);
    let (second, _) = Box::pin(read).await;

    UNCACHED.has_no_room(second);
}

fn is_answered(second: Answered) {
    let ((status, code, _), _) = second;
    assert_eq!(
        status,
        StatusCode::OK,
        "a limit under count-only refuses nothing: {code}"
    );
}

#[tokio::test]
async fn a_grpc_generation_over_its_tenants_uncached_budget_is_counted_under_count_only() {
    const IDS: u32 = 45;
    whole_prompt_keeps_the_budget(IDS, IDS);
    let generation = &generation_of(IDS);

    let read = second_generation_counted(UNCACHED, Engine::Caching(0), generation);
    let (second, [would, refused]) = Box::pin(read).await;

    is_answered(second);
    assert!(
        would >= 1,
        "the request over the budget is counted: {would}"
    );
    assert_eq!(refused, 0, "none is refused");
}

#[tokio::test]
async fn a_grpc_generation_behind_a_cached_prompt_is_counted_inside_its_tenants_budget() {
    const IDS: u32 = 45;
    const FROM_CACHE: u32 = 40;
    cached_part_leaves_room(IDS, IDS, FROM_CACHE);
    let generation = &generation_of(IDS);

    let engine = Engine::Caching(FROM_CACHE);
    let read = second_generation_counted(UNCACHED, engine, generation);
    let (second, [would, refused]) = Box::pin(read).await;

    is_answered(second);
    assert_eq!(would, 0, "every request is counted inside the budget");
    assert_eq!(refused, 0, "none is refused");
}

#[tokio::test]
async fn a_grpc_generation_over_an_admissions_uncached_budget_is_counted_under_count_only() {
    const IDS: u32 = 45;
    whole_prompt_keeps_the_budget(IDS, IDS);
    let generation = &generation_of(IDS);

    let engine = Engine::Caching(0);
    let read = second_generation_by_admission(UNCACHED, "count-only", engine, generation);
    let (second, [would, refused]) = Box::pin(read).await;

    is_answered(second);
    assert_eq!(would, 1, "the second tenant's request alone is counted");
    assert_eq!(refused, 0, "none is refused");
}

#[tokio::test]
async fn a_limit_of_two_kinds_refuses_a_grpc_generation_by_its_output() {
    const IDS: u32 = 45;
    const FROM_CACHE: u32 = 40;
    const WRITTEN: u32 = 85;
    cached_part_leaves_room(IDS, IDS, FROM_CACHE);
    takes_the_budget(WRITTEN);
    let generation = &generation_of(IDS);

    let spec = budgeting("tenant", &[UNCACHED, OUTPUT], "enforce");
    let engine = Engine::CachingAndWriting(FROM_CACHE, WRITTEN);
    let second = second_generation_beside(spec, engine, generation);

    OUTPUT.has_no_room(Box::pin(second).await);
}

#[tokio::test]
async fn a_limit_of_two_kinds_refuses_a_grpc_generation_by_its_uncached_prompt() {
    const IDS: u32 = 45;
    whole_prompt_keeps_the_budget(IDS, IDS);
    let generation = &generation_of(IDS);

    let spec = budgeting("tenant", &[UNCACHED, OUTPUT], "enforce");
    let second = second_generation_beside(spec, Engine::Caching(0), generation);

    UNCACHED.has_no_room(Box::pin(second).await);
}

#[tokio::test]
async fn an_http_chats_cached_prompt_leaves_its_tenants_uncached_budget_room() {
    let chat = &chat_of(34);
    let prompt = chat.estimated_input_tokens(None);
    let cached = prompt - 5;
    cached_part_leaves_room(prompt, prompt, cached);
    let usage = usage_caching(Counts { prompt, output: 1 }, cached);

    let second = second_chat_under(UNCACHED, chat_worker_stating(usage), chat);

    passes(Box::pin(second).await);
}

#[tokio::test]
async fn an_http_chat_streams_cached_prompt_leaves_its_tenants_uncached_budget_room() {
    let chat = &chat_stream_of(34);
    let prompt = chat.estimated_input_tokens(None);
    let cached = prompt - 5;
    cached_part_leaves_room(prompt, prompt, cached);
    let usage = usage_caching(Counts { prompt, output: 1 }, cached);

    let second = second_chat_under(UNCACHED, chat_stream_worker(usage), chat);

    passes(Box::pin(second).await);
}

#[tokio::test]
async fn an_http_chats_whole_prompt_keeps_its_tenants_uncached_budget() {
    let chat = &chat_of(34);
    let prompt = chat.estimated_input_tokens(None);
    whole_prompt_keeps_the_budget(prompt, prompt);
    let usage = usage_of(Counts { prompt, output: 1 });

    let second = second_chat_under(UNCACHED, chat_worker_stating(usage), chat);

    UNCACHED.has_no_room(Box::pin(second).await);
}

#[tokio::test]
async fn an_http_chats_cached_prompt_takes_its_tenants_cached_budget() {
    const FROM_CACHE: u32 = 85;
    takes_the_budget(FROM_CACHE);
    let counts = Counts {
        prompt: 90,
        output: 1,
    };
    let usage = usage_caching(counts, FROM_CACHE);
    let chat = &chat_of(2);

    let second = second_chat_under(CACHED, chat_worker_stating(usage), chat);

    CACHED.has_no_room(Box::pin(second).await);
}

#[tokio::test]
async fn an_http_chat_answers_output_takes_its_tenants_output_budget() {
    const WRITTEN: u32 = 85;
    takes_the_budget(WRITTEN);
    let counts = Counts {
        prompt: 3,
        output: WRITTEN,
    };
    let chat = &chat_of(2);

    let second = second_chat_under(OUTPUT, chat_worker_stating(usage_of(counts)), chat);

    OUTPUT.has_no_room(Box::pin(second).await);
}
