//! The cases of a limit's two families as text: the rows a scrape's page
//! holds of what each limit counted and of the counters it holds. The
//! page is held to the rate limit design's table of series, name for name
//! and label for label. The cases of the counts themselves stand with the
//! engine's own (tests/unit/engine/in_process/admitted).

use super::Text;
use crate::engine::framework::limits::Counts;

/// One limit as the engine tells it: the limit at `.0.1` of the admission
/// `.0.0`, and what it counted.
type Limit<'a> = ((&'a str, usize), Counts);

/// What a limit counted that states the amounts of `states`, requests and
/// tokens: `passed` requests that it charged, those it refused and those
/// it would refuse by the first amount with no room, `uncounted` that
/// passed it for want of a tenant and past its bound, and the `counters`
/// it holds.
fn counted(
    states: [bool; 2],
    passed: u64,
    (refused, would_refuse): ([u64; 2], [u64; 2]),
    uncounted: [u64; 2],
    counters: usize,
) -> Counts {
    let sum = |by_amount: [u64; 2]| by_amount.iter().sum();
    let [no_tenant, past_bound] = uncounted;
    Counts {
        results: [
            passed,
            sum(refused),
            sum(would_refuse),
            no_tenant,
            past_bound,
        ],
        refused,
        would_refuse,
        states,
        counters,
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
/// counters it holds. `limit` is its place in the admission's list, from
/// zero.
///
/// A refusal's two results are told by the first amount that had no room,
/// under the label `amount`: a row for each amount the limit states, and
/// none for one it neither states nor counted. The first limit states
/// both amounts and the second its requests alone. Every other result's
/// row bears no such label.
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
    let expected = r#"# HELP smg_policy_admission_limit_requests_total Requests at their first decision, by a limit's answer.
# TYPE smg_policy_admission_limit_requests_total counter
smg_policy_admission_limit_requests_total{admission="batch",limit="0",result="passed"} 5
smg_policy_admission_limit_requests_total{admission="batch",limit="0",result="refused",amount="requests"} 0
smg_policy_admission_limit_requests_total{admission="batch",limit="0",result="refused",amount="tokens"} 0
smg_policy_admission_limit_requests_total{admission="batch",limit="0",result="would-refuse",amount="requests"} 1
smg_policy_admission_limit_requests_total{admission="batch",limit="0",result="would-refuse",amount="tokens"} 1
smg_policy_admission_limit_requests_total{admission="batch",limit="0",result="no-tenant"} 0
smg_policy_admission_limit_requests_total{admission="batch",limit="0",result="past-bound"} 0
smg_policy_admission_limit_requests_total{admission="batch",limit="1",result="passed"} 4
smg_policy_admission_limit_requests_total{admission="batch",limit="1",result="refused",amount="requests"} 0
smg_policy_admission_limit_requests_total{admission="batch",limit="1",result="would-refuse",amount="requests"} 1
smg_policy_admission_limit_requests_total{admission="batch",limit="1",result="no-tenant"} 3
smg_policy_admission_limit_requests_total{admission="batch",limit="1",result="past-bound"} 2
# HELP smg_policy_admission_limit_counters The counters a limit holds now.
# TYPE smg_policy_admission_limit_counters gauge
smg_policy_admission_limit_counters{admission="batch",limit="0"} 1
smg_policy_admission_limit_counters{admission="batch",limit="1"} 65536
"#;
    assert_eq!(told, expected);
}

/// An engine that tells no limit writes neither family.
#[test]
fn no_limit_told_writes_neither_family() {
    assert_eq!(page(&[]), "");
}
