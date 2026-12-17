//! These standalone gateway tests use the single route's placement step for tenant limits and
//! `count-only` budgets. The response stream reports usage at its end.

use smg_grand_central::engine::fingerprint;

use super::*;
use crate::routers::common::{placement::hold::engine_under, snapshot::test_support::grpc_worker};

type Gateway = (Arc<WorkerRegistry>, PolicyRegistry);

const TENANT: &str = "auth:acme";

/// `engine_under` validates against the gateway's own table, which accepts tenant limits.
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

/// On refusal, return the amount named in the limit's 429.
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

/// A clean end refunds cached tokens only to the tenant charged for the full prompt.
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

/// `count-only` still accounts for cache hits. Only a request over the remaining budget
/// increments `would-refuse` for `uncached_tokens`, and both requests are placed.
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

#[tokio::test]
async fn an_admissions_budget_of_uncached_input_is_counted_under_count_only() {
    a_budget_under_count_only_counts_and_refuses_nothing("admission").await;
}

#[tokio::test]
async fn a_tenants_budget_of_uncached_input_is_counted_under_count_only() {
    a_budget_under_count_only_counts_and_refuses_nothing("tenant").await;
}
