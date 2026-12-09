//! The cases of a limit's three families as text: the rows a scrape's page
//! holds of what each limit counted, of the counters it holds, and of the
//! output tokens its ends reported. The page is held to the rate
//! limit design's table of series, name for name and label for label. The
//! cases of the counts themselves stand with the engine's own
//! (tests/unit/engine/in_process/admitted).

use super::Text;
use crate::engine::framework::limits::Counts;

/// One limit as the engine tells it: the limit at `.0.1` of the admission
/// `.0.0`, and what it counted.
type Limit<'a> = ((&'a str, usize), Counts);

/// The counts of a limit of requests or tokens, with its refusals by amount.
fn counted(
    states: [bool; 2],
    passed: u64,
    refused: [u64; 2],
    past_bound: u64,
    counters: usize,
) -> Counts {
    let [requests, tokens] = refused;
    let [of_requests, of_tokens] = states;
    Counts {
        results: [passed, requests + tokens, past_bound],
        refused: [requests, tokens, 0],
        states: [of_requests, of_tokens, false],
        counters,
        told: None,
    }
}

/// The page of `limits`, told in that order: what the writer appends.
fn page(limits: &[Limit<'_>]) -> String {
    let mut text = Text::default();
    for (names, counts) in limits {
        text.limit(*names, counts);
    }
    let mut out = String::new();
    text.write(&mut out);
    out
}

/// One admission of two limits: the whole text. Each of the two families
/// stands once, under its help and its type. A limit has a row for each
/// result a limit counts, a count of zero too, and one row of the
/// counters it holds. `rate_limit` is its place in the admission's list, from
/// zero.
///
/// A refusal names the first amount with no room under the label `amount`.
/// There is one row for each amount the limit states, and
/// none for one it neither states nor counted. The first limit states
/// both amounts and the second its requests alone. Every other result's
/// row bears no such label.
#[test]
fn a_page_holds_a_limits_two_families_with_a_row_for_each_result() {
    let told = page(&[
        (("batch", 0), counted([true, true], 5, [0, 1], 0, 1)),
        (
            ("batch", 1),
            counted([true, false], 65_536, [1, 0], 2, 65_536),
        ),
    ]);
    let expected = r#"# HELP smg_policy_admission_rate_limit_requests_total Requests at their first decision, by a rate limit's answer.
# TYPE smg_policy_admission_rate_limit_requests_total counter
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="passed"} 5
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="refused",amount="requests"} 0
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="refused",amount="tokens"} 1
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="past-bound"} 0
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="1",result="passed"} 65536
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="1",result="refused",amount="requests"} 1
smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="1",result="past-bound"} 2
# HELP smg_policy_admission_rate_limit_counters The counters a rate limit holds now.
# TYPE smg_policy_admission_rate_limit_counters gauge
smg_policy_admission_rate_limit_counters{admission="batch",rate_limit="0"} 1
smg_policy_admission_rate_limit_counters{admission="batch",rate_limit="1"} 65536
"#;
    assert_eq!(told, expected);
}

/// A limit with an output budget has a row for its output refusals and
/// one for the tokens its ends told. The limit beside it states no output.
#[test]
fn a_limit_with_an_output_budget_has_a_row_for_its_output_tokens() {
    let output = Counts {
        results: [7, 3, 0],
        refused: [1, 0, 2],
        states: [true, false, true],
        counters: 1,
        told: Some(20),
    };
    let plain = counted([true, false], 4, [0, 0], 0, 1);
    let told = page(&[(("chat", 0), output), (("chat", 1), plain)]);
    let expected = r#"# HELP smg_policy_admission_rate_limit_requests_total Requests at their first decision, by a rate limit's answer.
# TYPE smg_policy_admission_rate_limit_requests_total counter
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="passed"} 7
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="refused",amount="requests"} 1
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="refused",amount="output_tokens"} 2
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="0",result="past-bound"} 0
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="1",result="passed"} 4
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="1",result="refused",amount="requests"} 0
smg_policy_admission_rate_limit_requests_total{admission="chat",rate_limit="1",result="past-bound"} 0
# HELP smg_policy_admission_rate_limit_counters The counters a rate limit holds now.
# TYPE smg_policy_admission_rate_limit_counters gauge
smg_policy_admission_rate_limit_counters{admission="chat",rate_limit="0"} 1
smg_policy_admission_rate_limit_counters{admission="chat",rate_limit="1"} 1
# HELP smg_policy_admission_rate_limit_tokens_total Tokens of a rate limit's charged requests at their ends, by kind.
# TYPE smg_policy_admission_rate_limit_tokens_total counter
smg_policy_admission_rate_limit_tokens_total{admission="chat",rate_limit="0",kind="output"} 20
"#;
    assert_eq!(told, expected);
}

/// An engine that tells no limit writes none of the families.
#[test]
fn no_limit_told_writes_neither_family() {
    assert_eq!(page(&[]), "");
}
