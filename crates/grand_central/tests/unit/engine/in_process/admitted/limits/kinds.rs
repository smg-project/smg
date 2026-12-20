//! Here the initial charge treats the whole body as uncached. On success the lease's
//! prompt, cached and output counts correct the budgets. Refusals identify the kind with
//! insufficient room, and metrics report usage by kind. The counters' own cases:
//! `framework/limits/kinds.rs` (in `tests/unit/engine`).

use super::*;
use crate::{
    engine::{decision::LimitAmount, Refusal},
    tracking::lease::{Outcome, Side, TransportClass},
};

/// `tokens_cached` is part of `tokens_in`.
fn good(tokens_in: u32, tokens_cached: u32, tokens_out: u32) -> Outcome {
    Outcome {
        tokens_in,
        tokens_out,
        tokens_cached,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

fn sized(members: &PublishedList, body_tokens: u32) -> PlaceRequest<'_> {
    PlaceRequest {
        body_tokens,
        ..asked(None, 0, WorkerLists::Single(members.lent()))
    }
}

/// `Refusal::Limit` carries no amount. Read it from [`PlaceRequest::refusal_amount_kept`].
#[track_caller]
fn lacking(engine: &'static InProcess, request: &PlaceRequest<'_>) -> Option<LimitAmount> {
    let kept = Cell::new(None);
    let request = PlaceRequest {
        refusal_amount_kept: Some(&kept),
        made: Default::default(),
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

#[test]
fn a_limit_by_kind_charges_corrects_and_names_its_kinds() {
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
    let over = sized(&members, 60);
    assert_eq!(lacking(engine, &over), Some(LimitAmount::UncachedTokens));
    first.sent(Side::Single);
    first.ended(Side::Single, good(60, 55, 5));
    drop(first);
    let placed = engine.place(&sized(&members, 60));
    let mut second = placed.expect("the cached part came back");
    // Output debt blocks even a one-token body.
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
    assert!(!page.contains(r#"amount="requests""#), "{page}");
    assert!(!page.contains(r#"amount="tokens""#), "{page}");
    // Three limit families, one for sheds, two for hosts, one for the session table and two for the spec.
    let shed = r#"smg_policy_sheds_total{reason="flow-limit",name="admission-limit"} 2"#;
    assert_eq!(
        page.lines().filter(|line| *line == shed).count(),
        1,
        "{page}"
    );
    assert_eq!(page.matches("# TYPE ").count(), 9, "{page}");
}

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
    let admission = engine.standing_spec().engine().admitted().expect("batch");
    admission.limits_of(0)[0].freeze_refill();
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
    // The input budget recovers 20 tokens. It includes cached input and excludes the answer.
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

/// Reporting a cached count alone does not enable per-kind accounting.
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
    // The limit's two, then the hosts' two, the session table counter and the spec's two.
    assert_eq!(page.matches("# TYPE ").count(), 7, "{page}");
}
