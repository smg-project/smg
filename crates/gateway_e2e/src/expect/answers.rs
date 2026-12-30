use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use super::{broken, tally};
use crate::{
    cell::{media_item_count, Answers, Bound, Cell, EndOrder, HeaderRule, Role, Statuses, Step},
    receipts::Receipts,
    script::{Answer, Seen},
};

pub(super) fn answers(
    want: &Answers,
    got: &[Answer],
    path: &str,
    cell: &Cell,
    seen: &Seen,
    findings: &mut Vec<String>,
) {
    let workers = &cell.workers;
    let of = want.of.as_str();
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
    if let Some(param) = &want.param {
        findings.extend(broken(
            of,
            got,
            &format!("do not carry the param `{param}`"),
            |answer| answer.came() && answer.param().as_deref() != Some(param),
        ));
    }
    if let Some(message) = &want.message {
        findings.extend(broken(
            of,
            got,
            &format!("do not carry the message `{message}`"),
            |answer| answer.came() && answer.message().as_deref() != Some(message),
        ));
    }
    for (name, rule) in &want.headers {
        let name = name.to_ascii_lowercase();
        let since = match rule {
            HeaderRule::Loose(loose) => match &loose.less_seconds_since {
                None => None,
                Some(None) => {
                    findings.push(format!(
                        "`{of}`: `less_seconds_since` of the header `{name}` is null"
                    ));
                    continue;
                }
                Some(Some(mark)) => match seen.marks.get(mark) {
                    Some(&at) => Some(at),
                    None => {
                        findings.push(format!("`{of}`: the mark `{mark}` did not run"));
                        continue;
                    }
                },
            },
            HeaderRule::Is(_) => None,
        };
        findings.extend(broken(
            of,
            got,
            &format!("break the rule of the header `{name}`: {}", in_words(rule)),
            |answer| {
                answer.came()
                    && !header_holds(rule, answer.headers.get(&name), answer.ended_at, since)
            },
        ));
    }
    let prefill: BTreeSet<&str> = workers
        .iter()
        .filter(|worker| worker.role() == Role::Prefill)
        .map(|worker| worker.name.as_str())
        .collect();
    let served = tally(got.iter().map(|answer| answer.worker.as_deref()));
    let by_worker = || {
        let parts: Vec<String> = served
            .iter()
            .map(|(worker, count)| format!("{} {count}", worker.unwrap_or("no worker named")))
            .collect();
        parts.join(", ")
    };
    let encoded = tally(got.iter().flat_map(|a| {
        a.encodes
            .iter()
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
    }));
    for (worker, bound) in &want.worker {
        if prefill.contains(worker.as_str()) {
            continue;
        }
        if workers
            .iter()
            .any(|w| w.name == *worker && w.role() == Role::Encode)
        {
            let count = encoded.get(worker.as_str()).copied().unwrap_or(0);
            if !bound.holds(count) {
                findings.push(format!(
                    "`{of}`: `{worker}` encoded {count} of the {} answers, where the cell expects {bound} (by worker: {encoded:?})",
                    got.len(),
                ));
            }
            continue;
        }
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
    let named: Vec<Option<&str>> = got.iter().map(|answer| answer.worker.as_deref()).collect();
    match want.in_turn.flatten() {
        Some(true) => {
            if let Some(answer) = out_of_turn(&named) {
                findings.push(format!(
                    "`{of}`: the workers did not serve in turn from answer {answer}"
                ));
            }
            findings.extend(encode_out_of_turn(of, got, cell));
        }
        Some(false) => {
            if let Some(missing) = got.iter().position(|answer| answer.worker.is_none()) {
                findings.push(format!(
                    "`{of}`: answer {} names no worker, so the turn order cannot be read",
                    missing + 1
                ));
            } else if out_of_turn(&named).is_none() {
                findings.push(format!(
                    "`{of}`: the workers served in turn, where the cell expects the turns broken"
                ));
            }
        }
        None => {}
    }
    prefill_side(of, want, got, &prefill, &seen.receipts, findings);
    if let Some(bound) = &want.took_ms {
        findings.extend(broken(
            of,
            got,
            &format!("did not take {bound} ms"),
            |answer| answer.came() && !bound.holds(answer.took_ms),
        ));
    }
    if let Some(bound) = &want.attempts {
        let receipts = &seen.receipts;
        let mut ambiguous = got.iter().enumerate().filter_map(|(index, answer)| {
            answer
                .came()
                .then(|| {
                    receipts
                        .ambiguity(&answer.id)
                        .map(|why| (index, answer, why))
                })
                .flatten()
        });
        if let Some((index, first, why)) = ambiguous.next() {
            findings.push(format!(
                "`{of}`: {} of {} answers have an ambiguous request id, so `attempts` cannot tell \
                 their receipts apart; the first is answer {} (id `{}`: {why})",
                ambiguous.count() + 1,
                got.len(),
                index + 1,
                first.id
            ));
        } else if let Some((index, answer, receipt)) = got
            .iter()
            .enumerate()
            .filter(|(_, answer)| answer.came())
            .find_map(|(index, answer)| {
                let receipt = receipts.unowned_for(&answer.id).next()?;
                Some((index, answer, receipt))
            })
        {
            findings.push(format!(
                "`{of}`: answer {} (id `{}`) has no receipts while a receipt of `{}` matches no \
                 request (x-request-id {:?}, id {:?}), so `attempts` cannot tell its receipts \
                 apart",
                index + 1,
                answer.id,
                receipt.worker,
                receipt.x_request_id,
                receipt.request_id
            ));
        } else {
            let mut breaking = got.iter().enumerate().filter(|(_, answer)| {
                answer.came() && !bound.holds(receipts.attempts(&answer.id) as u64)
            });
            if let Some((index, first)) = breaking.next() {
                let workers = receipts.workers_of(&first.id);
                findings.push(format!(
                    "`{of}`: {} of {} answers did not reach a worker {bound} time(s); the first \
                     is answer {} (id `{}`, received {} time(s) by {:?})",
                    breaking.count() + 1,
                    got.len(),
                    index + 1,
                    first.id,
                    workers.len(),
                    workers
                ));
            }
        }
    }
    if let Some(stream) = &want.stream {
        match stream {
            Some(rule) => super::stream::check(of, *rule, got, path, findings),
            None => findings.push(format!("`{of}`: `answers.stream` is null")),
        }
    }
    if let Some(order) = &want.ended_before {
        end_order(of, got, seen, order.as_ref(), true, findings);
    }
    if let Some(order) = &want.ended_after {
        end_order(of, got, seen, order.as_ref(), false, findings);
    }
}

fn end_order(
    of: &str,
    got: &[Answer],
    seen: &Seen,
    order: Option<&EndOrder>,
    before: bool,
    findings: &mut Vec<String>,
) {
    let word = if before {
        "ended_before"
    } else {
        "ended_after"
    };
    let Some(target) = order else {
        findings.push(format!("`{of}`: `answers.{word}` is null"));
        return;
    };
    let ends = match end_times(target, seen) {
        Ok(ends) => ends,
        Err(why) => {
            findings.push(format!("`{of}`: {why}"));
            return;
        }
    };
    let label = match target {
        EndOrder::Send(other) => format!("`{other}`"),
        EndOrder::OfStatus { of: other, status } => format!("status {status} of `{other}`"),
    };
    if before {
        let first = ends.iter().flatten().copied().min();
        findings.extend(broken(
            of,
            got,
            &format!("did not end before {label}"),
            |answer| answer.came() && first.is_some_and(|first| answer.ended_at >= first),
        ));
    } else {
        let last = if ends.iter().any(Option::is_none) {
            None
        } else {
            ends.iter().flatten().copied().max()
        };
        findings.extend(broken(
            of,
            got,
            &format!("did not end after {label}"),
            |answer| answer.came() && last.is_none_or(|last| answer.ended_at <= last),
        ));
    }
}

/// `None` inside the list means an open request stood open until the script ended.
fn end_times(target: &EndOrder, seen: &Seen) -> Result<Vec<Option<Duration>>, String> {
    match target {
        EndOrder::Send(other) => {
            if let Some(answers) = seen.answers.get(other) {
                let ends: Vec<Option<Duration>> = answers
                    .iter()
                    .filter(|answer| answer.came())
                    .map(|answer| Some(answer.ended_at))
                    .collect();
                if ends.is_empty() {
                    return Err(format!("no answer of `{other}` came"));
                }
                Ok(ends)
            } else if let Some(ends) = seen.open_ended.get(other) {
                if ends.is_empty() {
                    return Err(format!("the send `{other}` did not run"));
                }
                Ok(ends.clone())
            } else {
                Err(format!("the send `{other}` did not run"))
            }
        }
        EndOrder::OfStatus { of: other, status } => {
            let Some(answers) = seen.answers.get(other) else {
                return Err(format!("the send `{other}` did not run"));
            };
            let ends: Vec<Option<Duration>> = answers
                .iter()
                .filter(|answer| answer.came() && answer.status == *status)
                .map(|answer| Some(answer.ended_at))
                .collect();
            if ends.is_empty() {
                return Err(format!("no answer of `{other}` carries status {status}"));
            }
            Ok(ends)
        }
    }
}

/// A pair's prefill side: answers naming a prefill worker are read by header;
/// others by receipts. Fails where an answer's ID is ambiguous or lacks a
/// receipt while an unowned prefill receipt exists.
fn prefill_side(
    of: &str,
    want: &Answers,
    got: &[Answer],
    prefill: &BTreeSet<&str>,
    receipts: &Receipts,
    findings: &mut Vec<String>,
) {
    let counted: Vec<_> = want
        .worker
        .iter()
        .filter(|(worker, _)| prefill.contains(worker.as_str()))
        .collect();
    let one_worker = want.one_worker && !prefill.is_empty();
    let in_turn = want.in_turn == Some(Some(true)) && !prefill.is_empty();
    let word = if !counted.is_empty() {
        "worker"
    } else if one_worker {
        "one_worker"
    } else if in_turn {
        "in_turn"
    } else {
        return;
    };
    let named = |answer: &Answer| prefill.get(answer.worker.as_deref()?).copied();
    for (index, answer) in got.iter().enumerate() {
        if named(answer).is_some() {
            continue;
        }
        if let Some(why) = receipts.ambiguity(&answer.id) {
            findings.push(format!(
                "`{of}`: answer {} has an ambiguous request id, so `{word}` cannot tell its \
                 prefill receipts apart (id `{}`: {why})",
                index + 1,
                answer.id
            ));
            return;
        }
        if let Some(lost) = receipts
            .unowned_for(&answer.id)
            .find(|receipt| prefill.contains(receipt.worker.as_str()))
        {
            findings.push(format!(
                "`{of}`: answer {} (id `{}`) has no receipts while a receipt of `{}` matches no \
                 request (x-request-id {:?}, id {:?}), so `{word}` cannot tell its prefill \
                 receipts apart",
                index + 1,
                answer.id,
                lost.worker,
                lost.x_request_id,
                lost.request_id
            ));
            return;
        }
    }
    let by_answer: Vec<Vec<&str>> = got
        .iter()
        .map(|answer| match named(answer) {
            Some(name) => vec![name],
            None => receipts
                .workers_of(&answer.id)
                .into_iter()
                .filter(|worker| prefill.contains(worker))
                .collect(),
        })
        .collect();
    let share = |name: &str| by_answer.iter().filter(|by| by.contains(&name)).count();
    let by_prefill = || {
        let none = by_answer.iter().filter(|by| by.is_empty()).count();
        let each = prefill.iter().map(|name| format!("{name} {}", share(name)));
        each.chain([format!("none {none}")])
            .collect::<Vec<_>>()
            .join(", ")
    };
    for (worker, bound) in counted {
        let count = share(worker) as u64;
        if !bound.holds(count) {
            findings.push(format!(
                "`{of}`: `{worker}` received the request of {count} of the {} answers, where \
                 the cell expects {bound} (by prefill worker: {})",
                got.len(),
                by_prefill()
            ));
        }
    }
    let by_receipt = got.iter().any(|answer| named(answer).is_none());
    if !by_receipt {
        return;
    }
    if one_worker {
        let one = by_answer.first().and_then(|by| by.first()).copied();
        let holds = one.is_some_and(|first| {
            by_answer
                .iter()
                .all(|by| !by.is_empty() && by.iter().all(|&worker| worker == first))
        });
        if !holds {
            findings.push(format!(
                "`{of}`: one prefill worker was to receive every request (by prefill worker: {})",
                by_prefill()
            ));
        }
    }
    if !in_turn {
        return;
    }
    let served: Vec<Option<&str>> = by_answer
        .iter()
        .map(|by| match by[..] {
            [one] => Some(one),
            _ => None,
        })
        .collect();
    let Some(at) = out_of_turn(&served) else {
        return;
    };
    let first = &got[at - 1];
    findings.push(format!(
        "`{of}`: the prefill workers did not serve in turn from answer {at} (request `{}`, \
         prefill receipts of {:?})",
        first.id,
        by_answer[at - 1]
    ));
}

fn encode_out_of_turn(of: &str, got: &[Answer], cell: &Cell) -> Option<String> {
    if !cell.workers.iter().any(|w| w.role() == Role::Encode) {
        return None;
    }
    let has_media = cell.script.iter().any(|s| {
        matches!(
            s,
            Step::Send(s) if s.name == of && media_item_count(s.path.as_deref(), s.body.as_ref()) > 0
        )
    });
    if !has_media {
        return broken(of, got, "ran an encode for a text request", |a| {
            a.came() && !a.encodes.is_empty()
        });
    }
    let served: Vec<_> = got
        .iter()
        .map(|a| (a.encodes.len() == 1).then(|| a.encodes[0].as_str()))
        .collect();
    let at = out_of_turn(&served)?;
    Some(format!(
        "`{of}`: the encode workers did not serve in turn from answer {at} (encodes of {:?})",
        got[at - 1].encodes
    ))
}

fn out_of_turn(workers: &[Option<&str>]) -> Option<usize> {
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

fn whole_seconds_since(ended_at: Duration, mark: Duration) -> u64 {
    let elapsed = ended_at.saturating_sub(mark);
    elapsed.as_secs() + u64::from(elapsed.subsec_nanos() > 0)
}

fn header_holds(
    rule: &HeaderRule,
    value: Option<&String>,
    ended_at: Duration,
    since: Option<Duration>,
) -> bool {
    let loose = match rule {
        HeaderRule::Is(want) => return value == Some(want),
        HeaderRule::Loose(loose) => loose,
    };
    let min = loose.min.map(|min| match since {
        Some(mark) => min - whole_seconds_since(ended_at, mark) as f64,
        None => min,
    });
    let numbered = min.is_some() || loose.max.is_some();
    match value {
        // Of no header only the rule that asks for none holds: a rule that
        // bounds a number asks for a header that carries one.
        None => loose.present == Some(false),
        Some(_) if loose.present == Some(false) => false,
        Some(_) if !numbered => true,
        Some(value) => value.trim().parse::<f64>().is_ok_and(|number| {
            min.is_none_or(|min| number >= min) && loose.max.is_none_or(|max| number <= max)
        }),
    }
}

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
        match loose.less_seconds_since.as_ref().and_then(Option::as_deref) {
            Some(mark) => parts.push(format!(
                "it is at least {min} less the seconds since `{mark}`"
            )),
            None => parts.push(format!("it is at least {min}")),
        }
    }
    if let Some(max) = loose.max {
        parts.push(format!("it is at most {max}"));
    }
    parts.join(", ")
}

#[cfg(test)]
#[path = "../../tests/unit/expect/answers/tests.rs"]
mod tests;
