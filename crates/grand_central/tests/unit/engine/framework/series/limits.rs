//! Check scrape names and labels against the rate limit design. `rate_limit` is the zero-based
//! index within the admission. Only `refused` and `would-refuse` carry `amount`, in refusal
//! order. Include zeroes for stated amounts and omit amounts neither stated nor counted.

use super::Text;
use crate::engine::framework::limits::Counts;

type Limit<'a> = ((&'a str, usize), Counts);

/// `passed` counts charged requests. Refusals count against the first amount with no room.
/// `uncounted` requests passed without a tenant or beyond the bound.
fn counted(
    states: [bool; 2],
    passed: u64,
    (refused, would_refuse): ([u64; 2], [u64; 2]),
    uncounted: [u64; 2],
    counters: usize,
) -> Counts {
    let sum = |by_amount: [u64; 2]| by_amount.iter().sum();
    let wide = |[requests, tokens]: [u64; 2]| [requests, tokens, 0, 0, 0, 0];
    let [no_tenant, past_bound] = uncounted;
    let [of_requests, of_tokens] = states;
    Counts {
        results: [
            passed,
            sum(refused),
            sum(would_refuse),
            no_tenant,
            past_bound,
        ],
        refused: wide(refused),
        would_refuse: wide(would_refuse),
        states: [of_requests, of_tokens, false, false, false, false],
        counters,
        told: None,
    }
}

fn page(limits: &[Limit<'_>]) -> String {
    let mut text = Text::default();
    for (names, counts) in limits {
        text.limit(*names, counts);
    }
    let mut out = String::new();
    text.write(&mut out);
    out
}

#[test]
fn a_page_holds_a_limits_two_families_with_a_row_for_each_result() {
    let told = page(&[
        (
            ("batch", 0),
            counted([true, true], 5, ([0, 0], [1, 1]), [0, 0], 1),
        ),
        (
            ("batch", 1),
            counted([true, false], 4, ([0, 0], [1, 0]), [3, 2], 65_536),
        ),
    ]);
    let expected = r#"# HELP smg_policy_admission_rate_limit_requests_total Requests at their first decision, by a rate limit's answer.
# TYPE smg_policy_admission_rate_limit_requests_total counter
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="passed"} 5
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="refused",amount="requests"} 0
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="refused",amount="tokens"} 0
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="would-refuse",amount="requests"} 1
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="would-refuse",amount="tokens"} 1
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="no-tenant"} 0
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="past-bound"} 0
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="1",result="passed"} 4
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="1",result="refused",amount="requests"} 0
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="1",result="would-refuse",amount="requests"} 1
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="1",result="no-tenant"} 3
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="1",result="past-bound"} 2
# HELP smg_policy_admission_rate_limit_counters The counters a rate limit holds now.
# TYPE smg_policy_admission_rate_limit_counters gauge
smg_policy_admission_rate_limit_counters{admission="batch",rate_limit="0"} 1
smg_policy_admission_rate_limit_counters{admission="batch",rate_limit="1"} 65536
"#;
    assert_eq!(told, expected);
}

/// Only limits by kind report token totals from charged requests at their ends.
#[test]
fn a_limit_by_kind_has_a_row_for_each_amount_and_a_row_of_tokens_for_each_kind() {
    let by_kind = Counts {
        results: [7, 10, 0, 0, 0],
        refused: [1, 0, 2, 3, 0, 4],
        would_refuse: [0; 6],
        states: [true, false, true, true, false, true],
        counters: 1,
        told: Some([300, 5_000, 20]),
    };
    let plain = counted([true, false], 4, ([0, 0], [0, 0]), [0, 0], 1);
    let told = page(&[(("chat", 0), by_kind), (("chat", 1), plain)]);
    let expected = r#"# HELP smg_policy_admission_rate_limit_requests_total Requests at their first decision, by a rate limit's answer.
# TYPE smg_policy_admission_rate_limit_requests_total counter
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="passed"} 7
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="refused",amount="requests"} 1
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="refused",amount="output_tokens"} 2
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="refused",amount="uncached_tokens"} 3
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="refused",amount="input_tokens"} 4
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="would-refuse",amount="requests"} 0
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="would-refuse",amount="output_tokens"} 0
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="would-refuse",amount="uncached_tokens"} 0
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="would-refuse",amount="input_tokens"} 0
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="no-tenant"} 0
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="past-bound"} 0
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="1",result="passed"} 4
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="1",result="refused",amount="requests"} 0
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="1",result="would-refuse",amount="requests"} 0
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="1",result="no-tenant"} 0
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="1",result="past-bound"} 0
# HELP smg_policy_admission_rate_limit_counters The counters a rate limit holds now.
# TYPE smg_policy_admission_rate_limit_counters gauge
smg_policy_admission_rate_limit_counters{admission="chat",rate_limit="0"} 1
smg_policy_admission_rate_limit_counters{admission="chat",rate_limit="1"} 1
# HELP smg_policy_admission_rate_limit_tokens_total Tokens of a rate limit's charged requests at their ends, by kind.
# TYPE smg_policy_admission_rate_limit_tokens_total counter
smg_policy_admission_rate_limit_tokens_total{admission="chat",rate_limit="0",kind="uncached"} 300
smg_policy_admission_rate_limit_tokens_total{admission="chat",rate_limit="0",kind="cached"} 5000
smg_policy_admission_rate_limit_tokens_total{admission="chat",rate_limit="0",kind="output"} 20
"#;
    assert_eq!(told, expected);
}

#[test]
fn no_limit_told_writes_neither_family() {
    assert_eq!(page(&[]), "");
}
