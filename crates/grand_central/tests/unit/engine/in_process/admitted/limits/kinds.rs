//! The cases of a limit that states a kind of token, at the engine over
//! worker lists: a placing call's request is charged its whole body as
//! uncached, its refusal names the kind with no room, a lease's good end
//! corrects each kind's budget by the three counts it states, and the page
//! shows the tokens by kind. The arithmetic's cases stand with the
//! counters' (tests/unit/engine/framework/limits/kinds.rs).

use super::*;
use crate::{
    engine::{decision::LimitAmount, Refusal},
    tracking::lease::{Outcome, Side, TransportClass},
};

/// A good end that states `tokens_in` tokens of its prompt, `tokens_cached`
/// of them from a cache, and `tokens_out` of its answer.
fn good(tokens_in: u32, tokens_cached: u32, tokens_out: u32) -> Outcome {
    Outcome {
        tokens_in,
        tokens_out,
        tokens_cached,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

/// One request of no tenant over `members`, of a body that its host sizes
/// at `body_tokens` tokens.
fn sized(members: &PublishedList, body_tokens: u32) -> PlaceRequest<'_> {
    PlaceRequest {
        body_tokens,
        ..asked(None, 0, WorkerLists::Single(members.lent()))
    }
}

/// The amount that the limit's refusal of `request` names: the call
/// places nobody, its typed refusal is a limit's, and the request reads
/// the amount in the cell it lends here
/// ([`PlaceRequest::refusal_amount_kept`]).
#[track_caller]
fn lacking(engine: &'static InProcess, request: &PlaceRequest<'_>) -> Option<LimitAmount> {
    let kept = Cell::new(None);
    let request = PlaceRequest {
        refusal_amount_kept: Some(&kept),
        ..*request
    };
    let unplaced = engine.place(&request).map(drop).expect_err("no placement");
    let refusal = unplaced.refusal();
    assert!(
        matches!(refusal, Some(Refusal::Limit { .. })),
        "{refusal:?}"
    );
    request.refusal_amount()
}

/// A body is charged to the uncached budget whole, and a body that the
/// budget has no room for is refused under that amount. The first
/// request's good end states that most of its prompt came from a cache:
/// the uncached budget gets that part back, and the same body is placed.
/// A long answer then takes the output's budget into debt, and the next
/// request is refused under that amount. The page tells the two ends'
/// tokens by kind, and each refusal under its kind.
#[test]
fn a_limit_by_kind_charges_corrects_and_names_its_kinds() {
    // A minute's budgets: a hundred uncached tokens, a thousand cached,
    // thirty of output.
    let limits = json!([{
        "by": "admission",
        "uncached_tokens_per_minute": 100,
        "cached_tokens_per_minute": 1000,
        "output_tokens_per_minute": 30,
        "mode": "enforce"
    }]);
    let document = limiting(stock("round_robin"), 1, limits);
    assert!(applied(&document).limits_tokens());
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut first = engine.place(&sized(&members, 60)).expect("room");
    // Forty uncached tokens are left: a second body of sixty has none.
    let over = sized(&members, 60);
    assert_eq!(lacking(engine, &over), Some(LimitAmount::UncachedTokens));
    // Fifty-five of the first prompt's sixty tokens were cached.
    first.sent(Side::Single);
    first.ended(Side::Single, good(60, 55, 5));
    drop(first);
    let placed = engine.place(&sized(&members, 60));
    let mut second = placed.expect("the cached part came back");
    // An answer of a hundred tokens: over seventy of debt, on thirty a
    // minute.
    second.sent(Side::Single);
    second.ended(Side::Single, good(60, 0, 100));
    drop(second);
    let after = sized(&members, 1);
    assert_eq!(lacking(engine, &after), Some(LimitAmount::OutputTokens));

    let mut page = String::new();
    engine.render_series(&mut page);
    let requests = "smg_policy_admission_rate_limit_requests_total";
    let tokens = "smg_policy_admission_rate_limit_tokens_total";
    let refused = |amount: &str, count: u64| {
        format!(
            r#"{requests}{{admission="batch",rate_limit="0",result="refused",amount="{amount}"}} {count}"#
        )
    };
    let told = |kind: &str, count: u64| {
        format!(r#"{tokens}{{admission="batch",rate_limit="0",kind="{kind}"}} {count}"#)
    };
    for row in [
        format!(r#"{requests}{{admission="batch",rate_limit="0",result="passed"}} 2"#),
        refused("output_tokens", 1),
        refused("uncached_tokens", 1),
        refused("cached_tokens", 0),
        told("uncached", 65),
        told("cached", 55),
        told("output", 105),
    ] {
        let times = page.lines().filter(|line| **line == row).count();
        assert_eq!(times, 1, "{row}: {page}");
    }
    // The limit states no amount of requests, and none of all its tokens.
    assert!(!page.contains(r#"amount="requests""#), "{page}");
    assert!(!page.contains(r#"amount="tokens""#), "{page}");
    // The limit's three, the family of the two sheds it answered, then
    // the count of hosts and the spec's two.
    let shed = r#"smg_policy_sheds_total{reason="flow-limit",name="admission-limit"} 2"#;
    assert_eq!(
        page.lines().filter(|line| *line == shed).count(),
        1,
        "{page}"
    );
    assert_eq!(page.matches("# TYPE ").count(), 7, "{page}");
}

/// An input budget refuses a body that both of its parts' budgets pass,
/// names its amount with the wait for its refill, and an end moves it by
/// the prompt's true count less the charge, never by the answer.
#[test]
fn an_input_budget_refuses_what_its_parts_pass_and_its_end_moves_it_by_the_prompt() {
    let limits = json!([{
        "by": "admission",
        "uncached_tokens_per_minute": 1000,
        "cached_tokens_per_minute": 1000,
        "input_tokens_per_minute": 100,
        "mode": "enforce"
    }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut first = engine.place(&sized(&members, 60)).expect("room");
    // Forty input tokens are left: sixty lack twenty, a fifth of a minute.
    let over = sized(&members, 60);
    assert_eq!(lacking(engine, &over), Some(LimitAmount::InputTokens));
    let refusal = engine
        .place(&over)
        .map(drop)
        .expect_err("no room")
        .refusal();
    let retry_after = std::num::NonZeroU16::new(12);
    assert_eq!(refusal, Some(Refusal::Limit { retry_after }));
    // The prompt was forty tokens, thirty of them cached, and the answer
    // five hundred: the input gets twenty back, and takes no answer.
    first.sent(Side::Single);
    first.ended(Side::Single, good(40, 30, 500));
    drop(first);
    drop(
        engine
            .place(&sized(&members, 60))
            .expect("room at exactly the amount"),
    );
    assert_eq!(
        lacking(engine, &sized(&members, 1)),
        Some(LimitAmount::InputTokens)
    );

    let mut page = String::new();
    engine.render_series(&mut page);
    let row = r#"smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="refused",amount="input_tokens"} 3"#;
    assert_eq!(
        page.lines().filter(|line| *line == row).count(),
        1,
        "{page}"
    );
    assert!(!page.contains(r#"amount="tokens""#), "{page}");
}

/// A limit that states no kind shows no row of the tokens by kind, though
/// its ends state a cached part: it counts none.
#[test]
fn a_limit_with_no_kind_tells_no_tokens_by_kind() {
    let limits = json!([{ "by": "admission", "tokens_per_minute": 1000, "mode": "enforce" }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut placed = engine.place(&sized(&members, 60)).expect("room");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(60, 55, 5));
    drop(placed);
    let mut page = String::new();
    engine.render_series(&mut page);
    assert!(
        !page.contains("smg_policy_admission_rate_limit_tokens_total"),
        "{page}"
    );
    // The limit's two, then the count of hosts and the spec's two.
    assert_eq!(page.matches("# TYPE ").count(), 5, "{page}");
}
