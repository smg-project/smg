//! A rate limit's charge by the estimate of a prompt's cached part, in a
//! gateway whose profile reads who holds a prompt. A limit that keeps a
//! budget for a kind of input charges a request by the part of its prompt
//! that a worker holds: that part to a budget of cached input, and the
//! rest to a budget of uncached input. Each case places its prompts by the
//! gRPC route's placement step and keeps them in flight, so the engine's
//! record of the prompts it sent names their holder.

use super::{
    super::hold::{amount_with_no_room, limited_spec, placed_or_limited},
    *,
};

/// [`supplied`] by the preset's own profile for every prompt, whose prompts
/// of [`LONG_FROM`] tokens or more stand under one limit by admission, in
/// `enforce`: `budget` tokens a minute of the kind that the field `unit`
/// names. A shorter prompt stands under no limit.
fn limited_beside_holders(unit: &str, budget: u32) -> RouterConfig {
    let mut config = supplied("cache_aware", "cache_aware");
    let limits = json!([{ "by": "admission", unit: budget, "mode": "enforce" }]);
    config.policy_spec = config.policy_spec.map(|spec| limited_spec(spec, limits));
    config
}

/// What the gRPC route's placement step makes of one request of `gateway`
/// whose prompt is `tokens`, and whose body states that many: its
/// placement, or the amount that the limit's 429 names as the one with no
/// room ([`placed_or_limited`]).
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

/// The tokens of the prompt that each case asks again.
const PROMPT: u32 = 300;

/// The part of that prompt that a limit charges as cached once a worker
/// holds it. The engine counts a prompt in blocks of sixteen tokens:
/// eighteen of this one. Its record of the prompts it sent keeps a prompt
/// at the bounds of [`supplied`]'s view, and names the worker as the holder
/// of the sixteen blocks up to the bound of 256 tokens. The limit charges
/// that share of the prompt's stated size: sixteen eighteenths of 300,
/// which is 266. The two cases hold the number from both sides.
const HELD_PART: u32 = 266;

/// A gateway alone charges a budget of uncached input the part of a prompt
/// that no worker holds. The limit takes 534 uncached tokens a minute. A
/// prompt of [`PROMPT`] tokens that nobody holds is charged whole, and
/// stays in flight on its worker. The same prompt is asked again: its
/// profile names that worker as its holder, the engine estimates the part
/// it holds ([`HELD_PART`]), and the limit charges the rest alone, 34
/// tokens. So [`LONG_FROM`] tokens are left, the fewest of a prompt under
/// the limit, and a prompt of that size that nobody holds takes them
/// whole: had the limit charged the held prompt one token more, that
/// prompt would have no room. A prompt of the first one's size
/// that nobody holds is then answered the limit's 429, which names the
/// uncached tokens. Under a limit that charged every prompt whole, the
/// second request would be answered so.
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

/// A gateway alone charges a budget of cached input the part of a prompt
/// that a worker holds. The limit takes twice [`HELD_PART`] cached tokens a
/// minute. A prompt of [`PROMPT`] tokens that nobody holds charges it
/// nothing, and stays in flight on its worker. Asked again, the prompt is
/// held by that worker, and the limit charges the held part. The budget
/// has room for that part twice and no token more: the third request of
/// the prompt passes, and the fourth is answered the limit's 429, which
/// names the cached tokens. A prompt that nobody holds still passes, and
/// charges the budget nothing. Under a limit that charged no ask to its
/// cached budget, the fourth request would pass.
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
