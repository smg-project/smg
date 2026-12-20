//! A refusal names the amount that had no room, not a limit: the engine finds the block by that
//! amount, so one amount names one answer.

use std::collections::BTreeMap;

use super::{check_header_outside, At};
use crate::document::spec::{Admission, AdmissionMode, AdmissionRateLimit, RefusalSpec, SpecError};

const STATUS: &str = "a status from 400 to 599";

const KEPT_HEADER: &str =
    "a header that a refusal may add: the answer's host writes the retry hint, the headers of \
     the answer's body and those of its connection itself";

const HEADER_TEXT: &str = "printable ASCII text with no space at its start or its end";

const HEADERS_COUNT: &str = "a map of at most 64 headers";

const HEADERS_BYTES: &str = "names and texts of at most 8192 bytes together";

const ONE_ANSWER_AN_AMOUNT: &str =
    "the answer of every limit in `enforce` of its admission that states the same amount: a \
     refusal is answered by the amount that it names";

/// A text may not begin or end with a space: such a field value is malformed over HTTP/2, and its
/// peer may refuse the whole answer.
pub(super) fn check_refusal(refusal: &RefusalSpec, at: &At) -> Result<(), SpecError> {
    let at = at.sub("refusal");
    if let Some(status) = refusal.status {
        if !(RefusalSpec::LEAST_STATUS..=RefusalSpec::MOST_STATUS).contains(&status) {
            return Err(at.bad("status", status, STATUS));
        }
    }
    let headers = &refusal.headers;
    if headers.len() > RefusalSpec::MOST_HEADERS {
        let written = format!("{} headers", headers.len());
        return Err(at.bad("headers", written, HEADERS_COUNT));
    }
    let mut bytes = 0;
    for (name, text) in headers {
        check_header_outside(name, at.field("headers"), &[], &[])?;
        if RefusalSpec::KEPT_HEADERS.contains(&name.as_str()) {
            return Err(at.bad("headers", name, KEPT_HEADER));
        }
        let printable = text.bytes().all(|byte| (b' '..=b'~').contains(&byte));
        if !printable || text.starts_with(' ') || text.ends_with(' ') {
            let path = format!("{}.headers.{name}", at.0);
            let value = format!("{text:?}");
            return Err(SpecError::BadField {
                path,
                value,
                reason: HEADER_TEXT,
            });
        }
        bytes += name.len() + text.len();
    }
    if bytes > RefusalSpec::MOST_BYTES {
        return Err(at.bad("headers", format!("{bytes} bytes"), HEADERS_BYTES));
    }
    Ok(())
}

/// A status left out is the place's own, so 429 written and none written answer alike; a
/// `count-only` limit is held to no other's answer.
pub(super) fn check_one_block_an_amount(
    limits: &[AdmissionRateLimit],
    at: &At,
) -> Result<(), SpecError> {
    fn answer(limit: &AdmissionRateLimit) -> (u16, &BTreeMap<String, String>) {
        let status = limit.refusal.status_or(RefusalSpec::RATE_LIMIT_STATUS);
        (status, &limit.refusal.headers)
    }
    let enforced = || {
        let listed = limits.iter().enumerate();
        listed.filter(|(_, limit)| limit.mode == AdmissionMode::Enforce)
    };
    for (index, limit) in enforced() {
        for (earlier, before) in enforced().take_while(|(earlier, _)| *earlier < index) {
            if answer(before) == answer(limit) {
                continue;
            }
            let shared = stated(limit).find(|amount| stated(before).any(|other| other == *amount));
            if let Some(amount) = shared {
                let at = At::new(format!("{}.rate_limits[{index}]", at.0));
                let written = format!(
                    "another answer than that of rate_limits[{earlier}], and both state {amount}"
                );
                return Err(at.bad("refusal", written, ONE_ANSWER_AN_AMOUNT));
            }
        }
    }
    Ok(())
}

/// The names of the amounts `limit` states, each one it can refuse with.
fn stated(limit: &AdmissionRateLimit) -> impl Iterator<Item = &'static str> {
    let amounts = limit.amounts().into_iter();
    amounts.filter_map(|(name, amount)| amount.map(|_| name))
}

pub(super) fn written_at(admission: &Admission, at: &At) -> Option<String> {
    let unwritten = RefusalSpec::default();
    let limits = &admission.rate_limits;
    if let Some(index) = limits.iter().position(|limit| limit.refusal != unwritten) {
        return Some(format!("{}.rate_limits[{index}].refusal", at.0));
    }
    let scheduler = admission.scheduler.as_ref()?;
    (scheduler.refusal != unwritten).then(|| at.sub("scheduler").field("refusal"))
}
