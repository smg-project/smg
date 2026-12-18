//! With a profile that reads holders, the standalone gateway charges only the estimated
//! held share for a cached input limit or only the remainder for an uncached input limit.
//! Keep the gRPC requests in flight so the record of sent prompts names the holder.

use super::{
    super::hold::{amount_with_no_room, limited_spec, placed_or_limited},
    *,
};

/// The admission enforces `budget` tokens per minute of the kind named by `unit` for prompts
/// of at least `LONG_FROM` tokens. Shorter prompts have no limit.
fn limited_beside_holders(unit: &str, budget: u32) -> RouterConfig {
    let mut config = supplied("cache_aware", "cache_aware");
    let limits = json!([{ "by": "admission", unit: budget, "mode": "enforce" }]);
    config.policy_spec = config.policy_spec.map(|spec| limited_spec(spec, limits));
    config
}

/// The gRPC route's 429 names the budget with too few tokens for this request.
async fn asked(
    gateway: &(WorkerRegistry, PolicyRegistry),
    tokens: &[u32],
) -> Result<Placed, String> {
    let (registry, policies) = gateway;
    let inputs = PlacementInputs {
        tokens: Some(tokens),
        ..Default::default()
    };
    let size = u32::try_from(tokens.len()).expect("a prompt's size");
    let stated = || Stated::nothing().sized(size);
    match placed_or_limited(registry, policies, inputs, stated) {
        Ok(placed) => Ok(placed),
        Err(answer) => Err(amount_with_no_room(*answer).await),
    }
}

const PROMPT: u32 = 300;

/// The 256-token boundary in `supplied` gives the holder 16 of the 18 full 16-token blocks.
/// Applying that share to the stated size gives 300 × 16 / 18, rounded down to 266 cached tokens.
const HELD_PART: u32 = 266;

/// Charging 300 then 34 leaves exactly `LONG_FROM`. One extra token would block the smallest
/// unheld prompt under the limit. Charging both in full would reject the repeat itself.
#[tokio::test]
async fn a_held_prompt_takes_an_uncached_budget_by_the_part_nobody_holds() {
    let rest = PROMPT - HELD_PART;
    let budget = PROMPT + rest + LONG_FROM;
    let config = limited_beside_holders("uncached_tokens_per_minute", budget);
    let taken = "the gateway's check takes a kind's budget beside a reader";
    let gateway = gateway_of(&config, taken);
    let held: Vec<u32> = (0..PROMPT).collect();
    let fits: Vec<u32> = (2000..2000 + LONG_FROM).collect();
    let other: Vec<u32> = (1000..1000 + PROMPT).collect();

    let first = asked(&gateway, &held).await;
    let first = first.expect("a whole budget has room for the prompt");
    let home = first.worker().url().to_owned();
    let _first = first.into_guard(None);
    let again = asked(&gateway, &held).await;
    let again = again.expect("the part its worker holds is charged as cached");
    assert_eq!(again.worker().url(), home, "its holder takes it");
    let _again = again.into_guard(None);
    let exact = asked(&gateway, &fits).await;
    let exact = exact.expect("the held prompt was charged its 34 tokens alone");
    let _exact = exact.into_guard(None);
    let whole = asked(&gateway, &other).await;
    assert_eq!(whole.err().as_deref(), Some("uncached_tokens"));
}

/// Two cached shares fit exactly. The fourth request would pass if repeats cost nothing.
/// An unheld prompt costs no cached tokens even when that budget is exhausted.
#[tokio::test]
async fn a_held_prompt_takes_a_cached_budget_by_the_part_its_worker_holds() {
    let config = limited_beside_holders("cached_tokens_per_minute", 2 * HELD_PART);
    let taken = "the gateway's check takes a kind's budget beside a reader";
    let gateway = gateway_of(&config, taken);
    let held: Vec<u32> = (0..PROMPT).collect();
    let other: Vec<u32> = (1000..1000 + PROMPT).collect();

    let first = asked(&gateway, &held).await;
    let first = first.expect("a prompt nobody holds charges nothing");
    let _first = first.into_guard(None);
    let again = asked(&gateway, &held).await;
    let again = again.expect("the budget has room for the held part");
    let _again = again.into_guard(None);
    let third = asked(&gateway, &held).await;
    let third = third.expect("the budget has room for the held part twice");
    let _third = third.into_guard(None);
    let fourth = asked(&gateway, &held).await;
    assert_eq!(fourth.err().as_deref(), Some("cached_tokens"));
    let whole = asked(&gateway, &other).await;
    assert!(whole.is_ok(), "a prompt nobody holds charges nothing");
}
