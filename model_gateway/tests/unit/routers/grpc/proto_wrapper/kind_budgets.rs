//! A budget for one kind of token in a gateway alone, in the forms that the
//! cases of a limit by admission in `enforce` leave open: a limit by
//! tenant, and a limit under `count-only`. A single route's own placement
//! step places each request, and its answer's stream tells its end, as in
//! the cases of the file above.

use smg_grand_central::engine::fingerprint;

use super::*;
use crate::routers::common::{placement::hold::engine_under, snapshot::test_support::grpc_worker};

/// The registry of a gateway's one regular gRPC worker, and its policies.
type Gateway = (Arc<WorkerRegistry>, PolicyRegistry);

/// The tenant whose requests the cases read.
const TENANT: &str = "auth:acme";

/// A gateway whose engine runs the stock single document under `limit`,
/// the one limit of its one admission. The spec is checked over the
/// gateway's own table, which takes a limit by tenant ([`engine_under`]).
fn gateway_under(limit: serde_json::Value) -> Gateway {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = grpc_worker("grpc://w:30000", MODEL, RuntimeType::Vllm, &[]);
    registry.register(worker).expect("worker registers");
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let spec = limited_spec(document, serde_json::json!([limit]));
    policies.set_engine(engine_under(&registry, &spec));
    (registry, policies)
}

/// What a single route's placement step makes of one request of `gateway`
/// of the tenant `tenant`, whose body states `tokens`: its placement, or
/// the amount that the limit's own 429 names as the one with no room
/// ([`placed_or_limited`], [`amount_with_no_room`]).
async fn asked_as(gateway: &Gateway, tenant: &str, tokens: u32) -> Result<Placed, String> {
    let (registry, policies) = gateway;
    let caller = fingerprint(tenant.as_bytes());
    let stated = move || Stated::nothing().sized(tokens).of_caller(caller, 0);
    let inputs = PlacementInputs::default();
    match placed_or_limited(registry, policies, inputs, stated) {
        Ok(placed) => Ok(placed),
        Err(answer) => Err(amount_with_no_room(*answer).await),
    }
}

/// The requests that the one limit of `gateway` counted as ones it would
/// refuse for want of `amount`, as the engine's page of series tells them.
fn would_refuse_naming(gateway: &Gateway, amount: &str) -> u64 {
    let mut page = String::new();
    let engine = gateway.1.engine().expect("the gateway's engine");
    engine.render_series(&mut page);
    let amount = format!(r#"amount="{amount}""#);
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

/// A gateway alone keeps a budget of uncached input for each tenant. The
/// limit takes eight uncached tokens a minute by tenant, in `enforce`. One
/// tenant's request that states eight is charged them whole, and its
/// request of four is then answered the limit's 429, which names the
/// uncached tokens. Another tenant's budget is its own: its request of
/// eight passes.
///
/// The first tenant's answer states a prompt of eight, six of them from
/// the engine's cache. The stream's clean end states that part, and the
/// limit gives the six back to that tenant alone. Its request of four
/// passes, a request of two passes behind it, and a request of one is
/// refused. The other tenant's eight stay spent: its request of one is
/// refused.
#[tokio::test]
async fn a_cached_part_gives_its_own_tenants_budget_of_uncached_input_back() {
    const OTHER: &str = "auth:other";
    let limit = serde_json::json!(
        { "by": "tenant", "uncached_tokens_per_minute": 8, "mode": "enforce" }
    );
    let gateway = gateway_under(limit);
    let first = asked_as(&gateway, TENANT, 8).await;
    let first = first.expect("the tenant's budget has room for eight");
    let refused = asked_as(&gateway, TENANT, 4).await.err();
    assert_eq!(refused.as_deref(), Some("uncached_tokens"));
    let theirs = asked_as(&gateway, OTHER, 8).await;
    assert!(theirs.is_ok(), "another tenant's budget is its own");

    answered_from_cache(first, (8, 1), 6).await;
    let passes = asked_as(&gateway, TENANT, 4).await;
    assert!(passes.is_ok(), "two of the tenant's eight are spent");
    let passes = asked_as(&gateway, TENANT, 2).await;
    assert!(passes.is_ok(), "six of the tenant's eight are spent");
    let refused = asked_as(&gateway, TENANT, 1).await;
    assert!(refused.is_err(), "eight of the tenant's eight are spent");
    let refused = asked_as(&gateway, OTHER, 1).await;
    assert!(refused.is_err(), "the other tenant is given nothing back");
}

/// A gateway alone refuses nothing under a budget of uncached input that
/// its limit by `by` counts under `count-only`, and counts the request that
/// the budget has no room for. The limit takes eight uncached tokens a
/// minute, and a request that states eight is charged them whole.
///
/// Behind an answer that states six of its eight from the engine's cache,
/// a request of four has room: the engine's page counts none under
/// `would-refuse`. Behind an answer that states no cached part the request
/// of four is placed too, and the page counts it once, under the amount
/// `uncached_tokens`.
async fn a_budget_under_count_only_counts_and_refuses_nothing(by: &str) {
    for (cached, counted) in [(6, 0), (0, 1)] {
        let limit = serde_json::json!(
            { "by": by, "uncached_tokens_per_minute": 8, "mode": "count-only" }
        );
        let gateway = gateway_under(limit);
        let first = asked_as(&gateway, TENANT, 8).await;
        let first = first.expect("the budget has room for eight");
        answered_from_cache(first, (8, 1), cached).await;
        let second = asked_as(&gateway, TENANT, 4).await;
        assert!(second.is_ok(), "no request is refused: {cached} cached");
        let would = would_refuse_naming(&gateway, "uncached_tokens");
        assert_eq!(would, counted, "behind an answer of {cached} cached");
    }
}

/// A limit by admission under `count-only`
/// ([`a_budget_under_count_only_counts_and_refuses_nothing`]).
#[tokio::test]
async fn an_admissions_budget_of_uncached_input_is_counted_under_count_only() {
    a_budget_under_count_only_counts_and_refuses_nothing("admission").await;
}

/// A limit by tenant under `count-only`
/// ([`a_budget_under_count_only_counts_and_refuses_nothing`]).
#[tokio::test]
async fn a_tenants_budget_of_uncached_input_is_counted_under_count_only() {
    a_budget_under_count_only_counts_and_refuses_nothing("tenant").await;
}
