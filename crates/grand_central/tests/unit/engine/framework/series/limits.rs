//! The cases of a limit's two families as text: the rows a scrape's page
//! holds of what each limit counted and of the counters it holds. The
//! page is held to the rate limit design's table of series, name for name
//! and label for label. The cases of the counts themselves stand with the
//! engine's own (tests/unit/engine/in_process/admitted).

use super::Text;

/// One limit as the engine tells it: the limit at `.0.1` of the admission
/// `.0.0`, its counts by the five results in the series' order, and the
/// counters it holds.
type Limit<'a> = ((&'a str, usize), [u64; 5], usize);

/// The page of `limits`, told in that order: what the writer appends.
fn page(limits: &[Limit<'_>]) -> String {
    let mut text = Text::default();
    for (names, counts, counters) in limits {
        text.limit(*names, *counts, *counters);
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
#[test]
fn a_page_holds_a_limits_two_families_with_a_row_for_each_result() {
    let told = page(&[
        (("batch", 0), [5, 0, 2, 0, 0], 1),
        (("batch", 1), [4, 0, 1, 3, 2], 65_536),
    ]);
    let expected = r#"# HELP smg_policy_admission_limit_requests_total Requests at their first decision, by a limit's answer.
# TYPE smg_policy_admission_limit_requests_total counter
smg_policy_admission_limit_requests_total{admission="batch",limit="0",result="passed"} 5
smg_policy_admission_limit_requests_total{admission="batch",limit="0",result="refused"} 0
smg_policy_admission_limit_requests_total{admission="batch",limit="0",result="would-refuse"} 2
smg_policy_admission_limit_requests_total{admission="batch",limit="0",result="no-tenant"} 0
smg_policy_admission_limit_requests_total{admission="batch",limit="0",result="past-bound"} 0
smg_policy_admission_limit_requests_total{admission="batch",limit="1",result="passed"} 4
smg_policy_admission_limit_requests_total{admission="batch",limit="1",result="refused"} 0
smg_policy_admission_limit_requests_total{admission="batch",limit="1",result="would-refuse"} 1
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
