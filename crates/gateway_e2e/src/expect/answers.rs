//! An `answers` entry: what the answers to one send must be.

use std::collections::{BTreeMap, BTreeSet};

use super::{broken, tally};
use crate::{
    cell::{Answers, Bound, HeaderRule, Statuses},
    script::Answer,
};

/// One send's answers against what the cell expects of them.
pub(super) fn answers(want: &Answers, got: &[Answer], findings: &mut Vec<String>) {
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
    match want.in_turn.flatten() {
        Some(true) => {
            if let Some(answer) = out_of_turn(got) {
                findings.push(format!(
                    "`{of}`: the workers did not serve in turn from answer {answer}"
                ));
            }
        }
        Some(false) => {
            if let Some(missing) = got.iter().position(|answer| answer.worker.is_none()) {
                findings.push(format!(
                    "`{of}`: answer {} names no worker, so the turn order cannot be read",
                    missing + 1
                ));
            } else if out_of_turn(got).is_none() {
                findings.push(format!(
                    "`{of}`: the workers served in turn, where the cell expects the turns broken"
                ));
            }
        }
        None => {}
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

#[cfg(test)]
#[path = "../../tests/unit/expect/answers/tests.rs"]
mod tests;
