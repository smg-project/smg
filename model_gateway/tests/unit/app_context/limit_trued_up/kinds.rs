//! A controller's budget for one kind of token is trued up at the end of a
//! single request that the controller's answer placed. The limit charged
//! the size the request stated to its budget of uncached input, whole, and
//! nothing to a budget of cached input or of output. The gateway states the
//! answer's own counts on the request's end: its prompt's tokens, the part
//! of them that its worker took from a cache, and its output's. The
//! controller corrects each kind's budget by them, and its refusal names
//! the kind with no room. The two routes of the limit of every kind
//! together show each kind: a generation of the regular gRPC router, whose
//! engine states the cached part on its answer, and a chat of the regular
//! HTTP router, whose worker writes that part in its whole answer's usage.
//! A chat read as a stream states it too, off the stream's frame of usage.
//!
//! Each case serves a controller whose spec gives every tenant [`BUDGET`]
//! tokens of one kind a minute, in `enforce`, and reads the second request
//! of a round ([`second_of_a_round`]).
//!
//! The generation shows three more forms of such a limit. One by admission
//! keeps a single budget, so a second tenant's request is the one read
//! ([`second_generation_by_admission`]). One under `count-only`, by tenant
//! or by admission, refuses nothing and counts what it would refuse on its
//! controller's page ([`counted_naming`]). One that states two kinds keeps
//! each, and its refusal names the kind with no room.

use super::*;

/// One kind of token that a limit keeps a budget for.
#[derive(Clone, Copy)]
struct Kind {
    /// The field of a limit that states the kind's budget.
    field: &'static str,
    /// The word a refusal names the kind's amount by.
    amount: &'static str,
}

/// The part of a prompt that its worker computes.
const UNCACHED: Kind = Kind {
    field: "uncached_tokens_per_minute",
    amount: "uncached_tokens",
};
/// The part of a prompt that its worker takes from its cache.
const CACHED: Kind = Kind {
    field: "cached_tokens_per_minute",
    amount: "cached_tokens",
};
/// The tokens of an answer.
const OUTPUT: Kind = Kind {
    field: "output_tokens_per_minute",
    amount: "output_tokens",
};

impl Kind {
    /// The stock single spec under one limit that gives each tenant
    /// [`BUDGET`] tokens of this kind a minute, in `enforce`.
    fn budgeted(self) -> PolicySpec {
        limited_by("tenant", self.field, BUDGET)
    }

    /// The second request of a round was answered the limit's 429, under
    /// the limit's own code and with its hint ([`limits_refusal`]), and its
    /// message names this kind's amount as the one with no room: the
    /// controller's shed named that amount, and the gateway writes it.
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

/// The stock single spec under one limit in `mode`
/// ([`placement::hold::limited_spec`]): the limit states [`BUDGET`] tokens
/// a minute for each kind of `kinds`, and counts by `by`. By `tenant` it
/// keeps those budgets for each tenant, and by `admission` once for every
/// request.
fn budgeting(by: &str, kinds: &[Kind], mode: &str) -> PolicySpec {
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let mut limit = serde_json::json!({ "by": by, "mode": mode });
    for kind in kinds {
        limit[kind.field] = BUDGET.into();
    }
    placement::hold::limited_spec(document, serde_json::json!([limit]))
}

/// The sizes of a round whose first prompt came from a cache for the most
/// part: the request states `stated` tokens, and its answer counts a prompt
/// of `prompt` tokens, `cached` of them from a cache. A budget of uncached
/// input that keeps the charge, or the whole prompt, has no room for the
/// tenant's next request, even behind the refill of a case's longest wait.
/// One that the cached part corrects has.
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

/// The sizes of a round whose first prompt came from no cache: the request
/// states `stated` tokens, and its answer counts a prompt of `prompt`
/// tokens. A budget of uncached input keeps that prompt whole, and has no
/// room for the tenant's next request, even behind the refill of a case's
/// longest wait. It has room again inside the minute a refusal's hint may
/// name.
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

/// The size of a round whose first answer takes a kind's budget into debt:
/// the answer counts `used` tokens of the kind. The ask charged that budget
/// nothing, so a limit that hears no such count has room for the tenant's
/// next request. One that settles by the count is in debt, even behind the
/// refill of a case's longest wait, and out of it again inside the minute a
/// refusal's hint may name.
fn takes_the_budget(used: u32) {
    let debt = used.saturating_sub(BUDGET);
    assert!(debt > REFILL, "the count leaves the budget in debt: {debt}");
    assert!(
        debt <= BUDGET,
        "the refill pays the debt in a minute: {debt}"
    );
}

/// The usage of a whole chat answer that counts `counts`, `cached` tokens
/// of its prompt as taken from a cache.
fn usage_caching(counts: Counts, cached: u32) -> serde_json::Value {
    let mut usage = usage_of(counts);
    usage["prompt_tokens_details"] = serde_json::json!({ "cached_tokens": cached });
    usage
}

/// The name the mock engine at `url` takes its script under.
fn script_name(url: &str) -> String {
    let port = url.rsplit(':').next().expect("the engine's port");
    format!("grpc:{port}")
}

/// The mock engine of the gRPC cases ([`engine_writing`]) under a script.
/// Each answer of it counts its request's own token ids as its prompt and
/// `cached` of them as served from a cache, and writes `output` tokens.
/// Each request that reaches it takes one scripted answer: the script holds
/// one for every request that the rounds of a case can send.
///
/// The engine takes a script under its name once its server task has
/// started, and that start empties what the name held: an earlier engine of
/// the process may have served on the same port. So the script is written
/// behind a call that this engine answered, which stands behind its start.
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

/// The engine at `url` answered a request by its script, and none by
/// itself: a request that found no scripted answer would count one token of
/// prompt and no cached part.
fn answered_by_its_script(url: &str) {
    let state = mock_worker::script::status(&script_name(url));
    let state = state.expect("the engine's script");
    assert_ne!(state["hits"], 0, "{state}");
    assert_eq!(state["misses"], 0, "{state}");
}

/// What the mock engine of a gRPC case answers.
#[derive(Clone, Copy)]
enum Engine {
    /// Each answer counts its request's own token ids as its prompt, and
    /// this many of them as served from a cache, and writes two tokens
    /// ([`engine_caching`]).
    Caching(u32),
    /// [`Engine::Caching`] by its first count, with this many tokens of
    /// output by its second.
    CachingAndWriting(u32, u32),
    /// Each answer counts one token of prompt and this many of output
    /// ([`engine_writing`]).
    Writing(u32),
}

impl Engine {
    /// Starts the mock engine that answers so: the address a gateway dials
    /// it at.
    async fn started(self) -> String {
        match self {
            Self::Caching(cached) => engine_caching(cached, 2).await,
            Self::CachingAndWriting(cached, output) => engine_caching(cached, output).await,
            Self::Writing(output) => engine_writing(output).await,
        }
    }

    /// The engine at `url` answered as this says: one under a script
    /// answered by it ([`answered_by_its_script`]).
    fn answered_at(self, url: &str) {
        if !matches!(self, Self::Writing(_)) {
            answered_by_its_script(url);
        }
    }
}

/// The second answer of a round of `generation`s ([`second_of_a_round`])
/// through the regular gRPC router of a gateway under a controller whose
/// spec budgets `kind` ([`Kind::budgeted`]). The gateway's one worker is the
/// mock engine that answers as `engine` says.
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

/// The second answer of a round of `generation`s ([`second_of_a_round`])
/// through the regular gRPC router of a gateway under a controller that
/// runs `spec`. The gateway's one worker is the mock engine that answers as
/// `engine` says.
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

/// The most controllers a case of a limit by admission serves
/// ([`second_generation_by_admission`]).
const CONTROLLERS: u32 = 8;

/// The answer to a second tenant's `generation`, sent behind the end of a
/// first tenant's ([`a_round`]), through the regular gRPC router of a
/// gateway under a controller whose spec budgets `kind` by admission, in
/// `mode` ([`budgeting`]), with what that controller's limit counted
/// ([`counted_naming`]). The gateway's one worker is the mock engine that
/// answers as `engine` says.
///
/// Such a limit keeps one budget for every request. A round that came late
/// says nothing of it and leaves it no longer whole, so the case serves
/// another controller and asks its one round again, [`CONTROLLERS`] of
/// them at the most. A case whose every round came late fails and says so.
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
            let round = Box::pin(round).await;
            engine.answered_at(&url);
            (round, counted_naming(admin, kind).await)
        });
        if let (Some(second), counted) = Box::pin(round).await {
            return (second, counted);
        }
    }
    panic!(
        "every round came late: the gateway's own engine decided a request of the one round \
         of each of the {CONTROLLERS} controllers behind the route's wait"
    )
}

/// The requests that the one limit of a controller's admission `batch`
/// counted as ones it would refuse for want of `kind`'s amount, as the
/// controller's admin page tells the series its engine keeps: `admin` is
/// that listener ([`limit_counted`] reads the same page, every amount
/// together).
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

/// What the one limit of a controller's admission `batch` counted, as the
/// page of its admin listener `admin` tells it: the requests it would
/// refuse for want of `kind`'s amount ([`would_refuse_naming`]), and those
/// it refused.
async fn counted_naming(admin: SocketAddr, kind: Kind) -> [u64; 2] {
    let would = would_refuse_naming(admin, kind).await;
    [would, limit_counted(admin, "refused").await]
}

/// The second answer of a round of `generation`s ([`second_of_a_round`])
/// through the regular gRPC router of a gateway under a controller whose
/// spec budgets `kind` by tenant under `count-only` ([`budgeting`]), with
/// what that controller's limit counted ([`counted_naming`]). The gateway's
/// one worker is the mock engine that answers as `engine` says.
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

/// A chat of [`MODEL`] whose one message holds `words` words, read as a
/// stream.
fn chat_stream_of(words: usize) -> ChatCompletionRequest {
    let content = vec!["word"; words].join(" ");
    let written = serde_json::json!({
        "model": MODEL,
        "stream": true,
        "messages": [{ "role": "user", "content": content }],
    });
    serde_json::from_value(written).expect("a chat request")
}

/// A loopback worker that answers every chat with an event stream: one
/// chunk, a frame under `usage` and the end. Under a limit of tokens the
/// route asks a stream's worker for that frame, and this worker writes it
/// to every request.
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

/// The second answer of a round of `chat`s ([`second_of_a_round`]) through
/// the regular HTTP router of a gateway under a controller whose spec
/// budgets `kind` ([`Kind::budgeted`]). The gateway's one worker is the one
/// that `worker` starts, by the address it answers.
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

/// A gRPC generation whose prompt came from its engine's cache leaves its
/// tenant's budget of uncached input room. The generation's prompt is 45
/// token ids, the size its ask states, and its controller charges that size
/// whole to the tenant's budget of 60 uncached tokens a minute. The engine's
/// answer counts the 45 tokens and says that 40 of them came from its
/// cache, and the gateway states both on the generation's end. The
/// controller corrects the budget there, to the five tokens the engine
/// computed: the tenant's next generation, of the same size, is answered.
/// Under a budget that kept the prompt whole it would be answered 429.
#[tokio::test]
async fn a_grpc_generations_cached_prompt_leaves_its_tenants_uncached_budget_room() {
    const IDS: u32 = 45;
    const FROM_CACHE: u32 = 40;
    cached_part_leaves_room(IDS, IDS, FROM_CACHE);
    let generation = &generation_of(IDS);

    let second = second_generation_under(UNCACHED, Engine::Caching(FROM_CACHE), generation);

    passes(Box::pin(second).await);
}

/// A gRPC generation whose prompt came from no cache keeps its tenant's
/// budget of uncached input. The generation's prompt is 45 token ids, and
/// its controller charges that size whole to the tenant's budget of 60
/// uncached tokens a minute. The engine's answer counts the 45 tokens and
/// no cached part, and the gateway states them on the generation's end.
/// The controller keeps the prompt on the budget whole: the tenant's next
/// generation, of the same size, is answered the limit's 429, which names
/// the uncached tokens as the amount with no room.
#[tokio::test]
async fn a_grpc_generations_whole_prompt_keeps_its_tenants_uncached_budget() {
    const IDS: u32 = 45;
    whole_prompt_keeps_the_budget(IDS, IDS);
    let generation = &generation_of(IDS);

    let second = second_generation_under(UNCACHED, Engine::Caching(0), generation);

    UNCACHED.has_no_room(Box::pin(second).await);
}

/// The cached part of a gRPC generation's prompt takes its tenant's budget
/// of cached input. The generation's prompt is 90 token ids, and its
/// controller charges the tenant's budget of 60 cached tokens a minute
/// nothing for the ask. The engine's answer says that 85 of the prompt's
/// tokens came from its cache, and the gateway states that part on the
/// generation's end. The controller settles the budget there, and it is in
/// debt: the tenant's next generation is answered the limit's 429, which
/// names the cached tokens as the amount with no room. Under a budget that
/// heard no cached part it would be answered.
#[tokio::test]
async fn a_grpc_generations_cached_prompt_takes_its_tenants_cached_budget() {
    const IDS: u32 = 90;
    const FROM_CACHE: u32 = 85;
    takes_the_budget(FROM_CACHE);
    let generation = &generation_of(IDS);

    let second = second_generation_under(CACHED, Engine::Caching(FROM_CACHE), generation);

    CACHED.has_no_room(Box::pin(second).await);
}

/// The output of a gRPC generation takes its tenant's budget of output. The
/// generation's prompt is three token ids, and its controller charges the
/// tenant's budget of 60 output tokens a minute nothing for the ask. The
/// engine's answer counts 85 tokens of output, and the gateway states them
/// on the generation's end. The controller settles the budget there, and it
/// is in debt: the tenant's next generation is answered the limit's 429,
/// which names the output tokens as the amount with no room.
#[tokio::test]
async fn a_grpc_generations_output_takes_its_tenants_output_budget() {
    const IDS: u32 = 3;
    const WRITTEN: u32 = 85;
    takes_the_budget(WRITTEN);
    let generation = &generation_of(IDS);

    let second = second_generation_under(OUTPUT, Engine::Writing(WRITTEN), generation);

    OUTPUT.has_no_room(Box::pin(second).await);
}

/// A gRPC generation whose prompt came from its engine's cache leaves a
/// budget by admission room for another tenant. The limit keeps one budget
/// of 60 uncached tokens a minute for every request. A first tenant's
/// generation of 45 token ids is charged to it whole, and the engine's
/// answer says that 40 of them came from its cache. The controller corrects
/// the budget to the five tokens the engine computed: a second tenant's
/// generation, of the same size, is answered. Under a budget that kept the
/// prompt whole it would be answered 429.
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

/// A gRPC generation whose prompt came from no cache keeps a budget by
/// admission against another tenant. The limit keeps one budget of 60
/// uncached tokens a minute for every request. A first tenant's generation
/// of 45 token ids is charged to it whole, and the engine's answer counts
/// no cached part. A second tenant's generation, of the same size, is
/// answered the limit's 429, which names the uncached tokens as the amount
/// with no room. Under a limit by tenant that tenant's own budget would be
/// whole, and its generation would be answered.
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

/// The second request of a round was answered: a limit under `count-only`
/// refuses nothing.
fn is_answered(second: Answered) {
    let ((status, code, _), _) = second;
    assert_eq!(
        status,
        StatusCode::OK,
        "a limit under count-only refuses nothing: {code}"
    );
}

/// Under `count-only` a gRPC generation over its tenant's budget of
/// uncached input is answered and counted. The tenant's first generation of
/// 45 token ids came from no cache, and stays whole on the budget of 60
/// uncached tokens a minute. The tenant's next generation, of the same
/// size, has no room there: it is answered all the same. The controller's
/// page counts it as one the limit would refuse for want of uncached
/// tokens, and counts no refusal.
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

/// Under `count-only` the cached part of a gRPC generation's prompt
/// corrects its tenant's budget of uncached input, as under `enforce`. The
/// tenant's first generation of 45 token ids is charged whole, and the
/// engine's answer says that 40 of them came from its cache. The controller
/// corrects the budget to the five tokens computed, so the tenant's next
/// generation has room: the controller's page counts no request as one the
/// limit would refuse. Under a budget that kept the prompt whole it would
/// count that generation.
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

/// Under `count-only` a limit by admission counts another tenant's gRPC
/// generation over its one budget, and answers it. The limit keeps one
/// budget of 60 uncached tokens a minute for every request. A first
/// tenant's generation of 45 token ids came from no cache, and stays whole
/// on it. A second tenant's generation, of the same size, has no room
/// there: it is answered all the same. The controller's page counts it as
/// one the limit would refuse for want of uncached tokens, and counts no
/// refusal. Under a limit by tenant that tenant's own budget would be
/// whole, and the page would count nothing.
///
/// The count is exact. The case reads the page of the one controller whose
/// round it keeps, and that controller decided the round's two requests
/// alone: the first had room, and the second is the one counted.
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

/// A limit that states two kinds keeps a budget for each, and its refusal
/// names the output where the output has no room. The limit gives each
/// tenant 60 uncached tokens and 60 output tokens a minute. A generation of
/// 45 token ids, 40 of them from its engine's cache, leaves the budget of
/// uncached input room for the next one. Its answer writes 85 tokens, and
/// the budget of output is in debt: the tenant's next generation is
/// answered the limit's 429, which names the output tokens.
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

/// The same limit of two kinds names the uncached tokens where they have no
/// room. A generation of 45 token ids that came from no cache stays whole
/// on the budget of 60 uncached tokens a minute, and its answer writes two
/// tokens, which leave the budget of output room. The tenant's next
/// generation, of the same size, is answered the limit's 429, which names
/// the uncached tokens.
#[tokio::test]
async fn a_limit_of_two_kinds_refuses_a_grpc_generation_by_its_uncached_prompt() {
    const IDS: u32 = 45;
    whole_prompt_keeps_the_budget(IDS, IDS);
    let generation = &generation_of(IDS);

    let spec = budgeting("tenant", &[UNCACHED, OUTPUT], "enforce");
    let second = second_generation_beside(spec, Engine::Caching(0), generation);

    UNCACHED.has_no_room(Box::pin(second).await);
}

/// An HTTP chat whose prompt came from its worker's cache leaves its
/// tenant's budget of uncached input room. The route states the chat's size
/// by the estimate the tenant rate limiter makes of its body, and its
/// controller charges that size whole to the tenant's budget of 60 uncached
/// tokens a minute. The worker's whole answer states a usage of that many
/// prompt tokens, all but five of them cached, and the gateway states both
/// on the chat's end. The controller corrects the budget there, to the five
/// tokens the worker computed: the tenant's next chat, of the same size, is
/// answered. Under a budget that kept the prompt whole it would be answered
/// 429.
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

/// A streamed HTTP chat whose prompt came from its worker's cache leaves
/// its tenant's budget of uncached input room, as one read whole does. The
/// worker writes the counts in the stream's frame of usage: as many prompt
/// tokens as the route stated, all but five of them cached. The gateway
/// states both on the chat's end, where its stream ends, and the controller
/// corrects the budget to the five tokens the worker computed: the tenant's
/// next chat, of the same size, is answered. A stream whose frame went
/// unread would keep the charge, and the next chat would be answered 429.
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

/// An HTTP chat whose prompt came from no cache keeps its tenant's budget
/// of uncached input. The route states the chat's size by the tenant rate
/// limiter's estimate of its body, and its controller charges that size
/// whole to the tenant's budget of 60 uncached tokens a minute. The
/// worker's whole answer states a usage of that many prompt tokens and no
/// cached part, and the gateway states them on the chat's end. The
/// controller keeps the prompt on the budget whole: the tenant's next chat,
/// of the same size, is answered the limit's 429, which names the uncached
/// tokens as the amount with no room.
#[tokio::test]
async fn an_http_chats_whole_prompt_keeps_its_tenants_uncached_budget() {
    let chat = &chat_of(34);
    let prompt = chat.estimated_input_tokens(None);
    whole_prompt_keeps_the_budget(prompt, prompt);
    let usage = usage_of(Counts { prompt, output: 1 });

    let second = second_chat_under(UNCACHED, chat_worker_stating(usage), chat);

    UNCACHED.has_no_room(Box::pin(second).await);
}

/// The cached part of an HTTP chat's prompt takes its tenant's budget of
/// cached input. Its controller charges the tenant's budget of 60 cached
/// tokens a minute nothing for the ask. The worker's whole answer states a
/// usage of 90 prompt tokens, 85 of them cached, and the gateway states
/// that part on the chat's end. The controller settles the budget there,
/// and it is in debt: the tenant's next chat is answered the limit's 429,
/// which names the cached tokens as the amount with no room. Under a budget
/// that heard no cached part it would be answered.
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

/// The output of an HTTP chat's answer takes its tenant's budget of output.
/// Its controller charges the tenant's budget of 60 output tokens a minute
/// nothing for the ask. The worker's whole answer states a usage of 85
/// tokens of output, and the gateway states them on the chat's end. The
/// controller settles the budget there, and it is in debt: the tenant's
/// next chat is answered the limit's 429, which names the output tokens as
/// the amount with no room.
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
