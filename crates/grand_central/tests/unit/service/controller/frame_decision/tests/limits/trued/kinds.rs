//! The cases of a limit that states a kind of token under a served
//! controller. A single request's frame is charged its whole body as
//! uncached where its controller decides it, and its refusal names the
//! kind with no room. The lease's good end corrects each kind's budget by
//! the three counts that its `Completed` frame states, and the
//! controller's page shows the tokens by kind. The catalog a controller
//! serves still refuses a kind's budget in a pair's admission: no case
//! runs one through a pair's end yet (a pair's cases stand in `pair.rs`).
//! The cases of a host that decides in its own process stand with the
//! engine's (tests/unit/engine/in_process/admitted/limits/kinds.rs).

use super::*;

/// One limit by admission in `enforce` that states the three kinds: a
/// hundred uncached tokens a minute, a thousand cached, thirty of output.
fn by_kind() -> Value {
    json!([{
        "by": "admission",
        "uncached_tokens_per_minute": 100,
        "cached_tokens_per_minute": 1000,
        "output_tokens_per_minute": 30,
        "mode": "enforce"
    }])
}

/// A good end of `lease` that states `tokens_in` tokens of its prompt,
/// `tokens_cached` of them from a cache, and `tokens_out` of its answer.
fn good_of(lease: &Lease, tokens_in: u32, tokens_cached: u32, tokens_out: u32) -> proto::Completed {
    proto::Completed {
        tokens_cached,
        ..good(lease, tokens_in, tokens_out)
    }
}

/// A frame's body is charged to the uncached budget whole where its
/// controller decides it, and a body that the budget has no room for is
/// refused under that amount. The first lease's good end states that most
/// of its prompt came from a cache: the uncached budget gets that part
/// back, and the same body is decided. A long answer then takes the
/// output's budget into debt, and the next frame is refused under that
/// amount. An end that states no cached part leaves its input uncached,
/// whole. The controller's page tells the two ends' tokens by kind, and
/// each refusal under its kind.
#[test]
fn a_limit_by_kind_charges_corrects_and_names_its_kinds_at_a_controller() {
    let bed = bed(&by_kind());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let first = leased(&bed, asking(1, 60), GATEWAY);
    // Forty uncached tokens are left: a second body of sixty has none.
    let over = filed(&bed, asking(2, 60), GATEWAY).0;
    assert_eq!(lacking(&over), Some(LimitAmount::UncachedTokens));
    // Fifty-five of the first prompt's sixty tokens were cached.
    say_sent(store, &hand, &first);
    say_ended(store, &hand, &good_of(&first, 60, 55, 5));
    let second = leased(&bed, asking(3, 60), GATEWAY);
    // An answer of a hundred tokens: over seventy of debt, on thirty a
    // minute. This end states no cached part.
    say_sent(store, &hand, &second);
    say_ended(store, &hand, &good_of(&second, 60, 0, 100));
    let after = filed(&bed, asking(4, 1), GATEWAY).0;
    assert_eq!(lacking(&after), Some(LimitAmount::OutputTokens));
    assert_eq!(kept(store), 0, "each end took the word of its charge");

    let page = series_of(store);
    let requests = "smg_policy_admission_rate_limit_requests_total";
    let tokens = "smg_policy_admission_rate_limit_tokens_total";
    let turned_away = |amount: &str, count: u64| {
        format!(
            r#"{requests}{{admission="batch",rate_limit="0",result="refused",amount="{amount}"}} {count}"#
        )
    };
    let told = |kind: &str, count: u64| {
        format!(r#"{tokens}{{admission="batch",rate_limit="0",kind="{kind}"}} {count}"#)
    };
    for row in [
        format!(r#"{requests}{{admission="batch",rate_limit="0",result="passed"}} 2"#),
        turned_away("output_tokens", 1),
        turned_away("uncached_tokens", 1),
        turned_away("cached_tokens", 0),
        told("uncached", 65),
        told("cached", 55),
        told("output", 105),
    ] {
        let times = page.lines().filter(|line| **line == row).count();
        assert_eq!(times, 1, "{row}: {page}");
    }
    assert!(
        page.contains(&format!("# TYPE {tokens} counter\n")),
        "{page}"
    );
}

/// The catalog a controller serves takes a kind's budget in an admission
/// of single requests. It refuses one in an admission that a binding of
/// the plan `pd-pair` names, at the first kind's word and as not in this
/// build: no case runs a kind's budget through the end of a pair that a
/// controller decides.
#[test]
fn a_controllers_catalog_takes_a_singles_budget_by_kind_and_refuses_a_pairs() {
    assert!(judged(&limiting(false, 1, 1.0, &by_kind())).is_ok());
    let told = SpecError::NotInBuild {
        path: "admissions.batch.rate_limits[0].output_tokens_per_minute".to_owned(),
        what: "a rate limit's budget of one kind of token, in an admission that a binding of \
               the plan `pd-pair` names, under a host whose requests are made of frames",
    };
    assert_eq!(refused(&limiting(true, 1, 1.0, &by_kind())), told);
}
