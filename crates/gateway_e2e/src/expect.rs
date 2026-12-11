//! What a cell's run saw, held against the cell's expected answers.
//!
//! Each expectation that does not hold gives one finding: a sentence that
//! names the send or the worker, what was expected and what was seen. A cell
//! passes when its run gives no finding.

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    cell::{Answers, Bound, Expectation, HeaderRule, Metric, Statuses},
    metrics,
    script::{Answer, Seen},
};

/// How far a metric's value may stand from the value a cell names and
/// still be that value.
const SAME: f64 = 1e-9;

/// The findings of a run: empty where every expectation holds. `fill` fills
/// the placeholders of a label's value.
pub fn check(expected: &[Expectation], seen: &Seen, fill: &dyn Fn(&str) -> String) -> Vec<String> {
    let mut findings = Vec::new();
    // A request that got no answer fails the cell whatever the entries of
    // its send expect. It is named once, here: the entries read the answers
    // that came.
    for (of, got) in &seen.answers {
        findings.extend(broken(of, got, "did not come", |answer| !answer.came()));
    }
    for expectation in expected {
        match expectation {
            Expectation::Answers(want) => match seen.answers.get(&want.of) {
                Some(got) => answers(want, got, &mut findings),
                None => findings.push(format!("`{}`: the send did not run", want.of)),
            },
            Expectation::Received(counts) => received(counts, seen, &mut findings),
            Expectation::Metric(want) => findings.extend(metric(want, seen, fill)),
        }
    }
    findings
}

/// One send's answers against what the cell expects of them.
fn answers(want: &Answers, got: &[Answer], findings: &mut Vec<String>) {
    let of = want.of.as_str();
    // The rules below read the answers that came: a request that got none
    // is a finding of its own.
    match &want.status {
        Statuses::Every(status) => findings.extend(broken(
            of,
            got,
            &format!("do not carry status {status}"),
            |answer| answer.came() && answer.status != *status,
        )),
        Statuses::Counted(counts) => statuses(of, counts, got, findings),
    }
    if let Some(code) = &want.code {
        findings.extend(broken(
            of,
            got,
            &format!("do not carry the code `{code}`"),
            |answer| answer.came() && answer.code().as_deref() != Some(code),
        ));
    }
    for (name, rule) in &want.headers {
        let name = name.to_ascii_lowercase();
        findings.extend(broken(
            of,
            got,
            &format!("break the rule of the header `{name}`: {}", in_words(rule)),
            |answer| answer.came() && !header_holds(rule, answer.headers.get(&name)),
        ));
    }
    let served = tally(got.iter().map(|answer| answer.worker.as_deref()));
    let by_worker = || {
        let parts: Vec<String> = served
            .iter()
            .map(|(worker, count)| format!("{} {count}", worker.unwrap_or("no worker named")))
            .collect();
        parts.join(", ")
    };
    for (worker, bound) in &want.worker {
        let count = served.get(&Some(worker.as_str())).copied().unwrap_or(0);
        if !bound.holds(count) {
            findings.push(format!(
                "`{of}`: `{worker}` served {count} of the {} answers, where the cell expects {bound} (by worker: {})",
                got.len(),
                by_worker()
            ));
        }
    }
    // Answers that name no worker are served by no one worker.
    if want.one_worker && (served.len() != 1 || served.contains_key(&None)) {
        findings.push(format!(
            "`{of}`: one worker was to serve every answer (by worker: {})",
            by_worker()
        ));
    }
    if let Some(answer) = want.in_turn.then(|| out_of_turn(got)).flatten() {
        findings.push(format!(
            "`{of}`: the workers did not serve in turn from answer {answer}"
        ));
    }
    if let Some(bound) = &want.took_ms {
        findings.extend(broken(
            of,
            got,
            &format!("did not take {bound} ms"),
            |answer| answer.came() && !bound.holds(answer.took_ms),
        ));
    }
}

/// The first answer, counted from 1, that breaks the turns, in request
/// order. With n the number of distinct workers the answers name: the first
/// n answers each name a different worker; every later answer names the
/// worker of the answer n before it; an answer that names no worker breaks
/// the turns at its own place.
fn out_of_turn(got: &[Answer]) -> Option<usize> {
    let workers: Vec<Option<&str>> = got.iter().map(|answer| answer.worker.as_deref()).collect();
    let round = tally(workers.iter().flatten()).len();
    let mut served = BTreeSet::new();
    for (at, worker) in workers.iter().enumerate() {
        let breaks = match worker {
            None => true,
            Some(_) if at < round => !served.insert(*worker),
            Some(_) => *worker != workers[at - round],
        };
        if breaks {
            return Some(at + 1);
        }
    }
    None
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

/// A send's answers against a count for each status.
fn statuses(of: &str, counts: &BTreeMap<u16, Bound>, got: &[Answer], findings: &mut Vec<String>) {
    let carried = tally(got.iter().map(|answer| answer.status));
    for (status, bound) in counts {
        let count = carried.get(status).copied().unwrap_or(0);
        if !bound.holds(count) {
            findings.push(format!(
                "`{of}`: {count} of {} answers carry status {status}, where the cell expects {bound}",
                got.len()
            ));
        }
    }
    // Status 0 is a request with no answer, which is named on its own.
    for status in carried
        .keys()
        .filter(|status| **status != 0 && !counts.contains_key(status))
    {
        findings.extend(broken(
            of,
            got,
            &format!("carry status {status}, which the cell expects of none"),
            |answer| answer.status == *status,
        ));
    }
}

/// How often each value stands in `values`.
fn tally<T: Ord>(values: impl Iterator<Item = T>) -> BTreeMap<T, u64> {
    let mut counts = BTreeMap::new();
    for value in values {
        *counts.entry(value).or_default() += 1;
    }
    counts
}

/// Whether a header of an answer meets its rule.
fn header_holds(rule: &HeaderRule, value: Option<&String>) -> bool {
    let loose = match rule {
        HeaderRule::Is(want) => return value == Some(want),
        HeaderRule::Loose(loose) => loose,
    };
    let numbered = loose.min.is_some() || loose.max.is_some();
    match value {
        // Of no header only the rule that asks for none holds: a rule that
        // bounds a number asks for a header that carries one.
        None => loose.present == Some(false),
        Some(_) if loose.present == Some(false) => false,
        Some(_) if !numbered => true,
        Some(value) => value.trim().parse::<f64>().is_ok_and(|number| {
            loose.min.is_none_or(|min| number >= min) && loose.max.is_none_or(|max| number <= max)
        }),
    }
}

/// A header's rule in words, for a finding.
fn in_words(rule: &HeaderRule) -> String {
    let loose = match rule {
        HeaderRule::Is(value) => return format!("it is `{value}`"),
        HeaderRule::Loose(loose) => loose,
    };
    let mut parts = Vec::new();
    match loose.present {
        Some(true) => parts.push("it is present".to_string()),
        Some(false) => parts.push("it is absent".to_string()),
        None => {}
    }
    if let Some(min) = loose.min {
        parts.push(format!("it is at least {min}"));
    }
    if let Some(max) = loose.max {
        parts.push(format!("it is at most {max}"));
    }
    parts.join(", ")
}

/// Each worker's own count of the gateway's requests against the cell's.
fn received(counts: &BTreeMap<String, Bound>, seen: &Seen, findings: &mut Vec<String>) {
    for (worker, bound) in counts {
        match seen.received.get(worker) {
            Some(count) if bound.holds(*count) => {}
            Some(count) => findings.push(format!(
                "`{worker}` says it received {count} requests of the gateway, where the cell expects {bound}"
            )),
            None => findings.push(format!("`{worker}` gave no count of its requests")),
        }
    }
}

/// One series of the metrics page against the cell's value.
fn metric(want: &Metric, seen: &Seen, fill: &dyn Fn(&str) -> String) -> Option<String> {
    let labels: BTreeMap<String, String> = want
        .labels
        .iter()
        .map(|(name, value)| (name.clone(), fill(value)))
        .collect();
    let series = {
        let labels: Vec<String> = labels
            .iter()
            .map(|(name, value)| format!("{name}=\"{value}\""))
            .collect();
        format!("{}{{{}}}", want.name, labels.join(","))
    };
    let Some(value) = metrics::sum(&seen.metrics, &want.name, &labels) else {
        return Some(format!("the metrics page has no sample of {series}"));
    };
    if value.is_nan() {
        // No comparison below would name it: NaN is on neither side of a
        // number.
        return Some(format!("{series} reads NaN, which is no value"));
    }
    let mut expected = Vec::new();
    if let Some(is) = want.is.filter(|is| (value - is).abs() > SAME) {
        expected.push(format!("{is}"));
    }
    if let Some(min) = want.min.filter(|min| value < *min) {
        expected.push(format!("at least {min}"));
    }
    if let Some(max) = want.max.filter(|max| value > *max) {
        expected.push(format!("at most {max}"));
    }
    if expected.is_empty() {
        return None;
    }
    Some(format!(
        "{series} reads {value}, where the cell expects {}",
        expected.join(" and ")
    ))
}

#[cfg(test)]
#[path = "../tests/unit/expect/tests.rs"]
mod tests;
