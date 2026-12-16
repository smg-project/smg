//! What a cell's run saw, held against the cell's expected answers.
//!
//! Each expectation that does not hold gives one finding: a sentence that
//! names the send or the worker, what was expected and what was seen. A cell
//! passes when its run gives no finding.

mod answers;
mod received;

use std::collections::BTreeMap;

use self::{answers::answers, received::received};
use crate::{
    cell::{Entry, Expectation},
    metrics::{self, Metric, Sample},
    script::{Answer, Seen},
};

/// The findings of a run: empty where every expectation holds. `fill` fills
/// the placeholders of a label's value.
pub fn check(expected: &[Entry], seen: &Seen, fill: &dyn Fn(&str) -> String) -> Vec<String> {
    let mut findings = Vec::new();
    // A request that got no answer fails the cell whatever the entries of
    // its send expect. It is named once, here: the entries read the answers
    // that came.
    for (of, got) in &seen.answers {
        findings.extend(broken(of, got, "did not come", |answer| !answer.came()));
    }
    for entry in expected {
        if let Some(word) = entry.unsupported() {
            findings.push(format!("{word} is not supported yet"));
            continue;
        }
        match &entry.expectation {
            Expectation::Answers(want) => match seen.answers.get(&want.of) {
                Some(got) => {
                    let of_status = |answer: &&Answer| want.only.is_none_or(|s| s == answer.status);
                    let got: Vec<Answer> = got.iter().filter(of_status).cloned().collect();
                    match want.only {
                        // Each rule would hold of no answer.
                        Some(only) if got.is_empty() => findings.push(format!(
                            "`{}`: no answer carries status {only}, which the entry reads alone",
                            want.of
                        )),
                        _ => answers(want, &got, &mut findings),
                    }
                }
                None => findings.push(format!("`{}`: the send did not run", want.of)),
            },
            Expectation::Received(counts) => received(&counts.counts, seen, &mut findings),
            Expectation::Metric(want) => check_metric(want, seen, fill, &mut findings),
            Expectation::Peak(_) => findings.push("`peak` is not supported yet".to_string()),
        }
    }
    findings
}

/// Checks one `metric` entry against the page it names, or every gateway's page
/// alone under `of: each`.
fn check_metric(
    want: &Metric,
    seen: &Seen,
    fill: &dyn Fn(&str) -> String,
    findings: &mut Vec<String>,
) {
    match &want.of {
        None => findings.extend(metrics::series(want, seen.page(None).unwrap_or(&[]), fill)),
        Some(None) => findings.push(metrics::null_of()),
        Some(Some(of)) if of == metrics::EACH_GATEWAY => {
            if seen.gateways.is_empty() {
                findings.extend(metrics::series(want, &seen.metrics, fill));
            } else {
                for name in &seen.gateways {
                    check_page(want, name, seen.page(Some(name)), fill, findings);
                }
            }
        }
        Some(Some(name)) => check_page(want, name, seen.page(Some(name)), fill, findings),
    }
}

fn check_page(
    want: &Metric,
    name: &str,
    page: Option<&[Sample]>,
    fill: &dyn Fn(&str) -> String,
    findings: &mut Vec<String>,
) {
    match page {
        Some(page) => {
            if let Some(finding) = metrics::series(want, page, fill) {
                findings.push(format!("`{name}`: {finding}"));
            }
        }
        None => findings.push(format!("`{name}`: no metrics page was read")),
    }
}

/// One finding for a rule that some answers of a send break: how many break
/// it, and the first of them.
fn broken(
    of: &str,
    got: &[Answer],
    rule: &str,
    breaks: impl Fn(&Answer) -> bool,
) -> Option<String> {
    let mut breaking = got.iter().enumerate().filter(|(_, answer)| breaks(answer));
    let (index, first) = breaking.next()?;
    Some(format!(
        "`{of}`: {} of {} answers {rule}; the first is answer {}: {}",
        breaking.count() + 1,
        got.len(),
        index + 1,
        first.in_short()
    ))
}

/// How often each value stands in `values`.
fn tally<T: Ord>(values: impl Iterator<Item = T>) -> BTreeMap<T, u64> {
    let mut counts = BTreeMap::new();
    for value in values {
        *counts.entry(value).or_default() += 1;
    }
    counts
}

#[cfg(test)]
#[path = "../tests/unit/expect/tests.rs"]
pub(crate) mod tests;
