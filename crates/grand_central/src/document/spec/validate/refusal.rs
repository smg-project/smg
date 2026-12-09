//! The checks of a `refusal` block ([`RefusalSpec`]): its status, its
//! headers, and that the limits of one admission which can refuse with the
//! same amount answer alike.
//!
//! A refusal names the amount that had no room, and no limit: the engine
//! finds the block by that amount. So the amount names one answer.

use std::collections::BTreeMap;

use super::{check_header_outside, At};
use crate::document::spec::{Admission, AdmissionMode, AdmissionRateLimit, RefusalSpec, SpecError};

const STATUS: &str = "a status from 400 to 599";

/// What a block that names a header of the answer's own is told
/// ([`RefusalSpec::KEPT_HEADERS`]).
const KEPT_HEADER: &str =
    "a header that a refusal may add: the answer's host writes the retry hint, the headers of \
     the answer's body and those of its connection itself";

const HEADER_TEXT: &str = "printable ASCII text with no space at its start or its end";

const HEADERS_COUNT: &str = "a map of at most 64 headers";

const HEADERS_BYTES: &str = "names and texts of at most 8192 bytes together";

/// What the later of two limits in `enforce` that state one amount and
/// answer apart is told.
const ONE_ANSWER_AN_AMOUNT: &str =
    "the answer of every limit in `enforce` of its admission that states the same amount: a \
     refusal is answered by the amount that it names";

/// The `refusal` block of the place under `at`: a status from 400 to 599,
/// and headers that the answer's host does not write itself, each a
/// lowercase name with a printable text, within the block's bounds. A
/// text begins and ends with no space: a field's value that does is
/// malformed where the answer leaves over HTTP/2, and its peer may refuse
/// the whole answer. A text of no byte and a space inside a text stand.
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

/// The limits of one admission, under `at`, answer alike by amount: a
/// limit in `enforce` that states an amount which an earlier limit in
/// `enforce` states answers as that limit does, by the same status and
/// the same headers. A status left out is the place's own, so a block
/// that writes 429 and one that writes none answer alike. A limit in
/// `count-only` refuses nobody: it is held to no other limit's answer,
/// and no other limit to its.
pub(super) fn check_one_block_an_amount(
    limits: &[AdmissionRateLimit],
    at: &At,
) -> Result<(), SpecError> {
    /// What `limit` answers a refusal with: its status, the place's own
    /// where it writes none, and its headers.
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

/// The amounts `limit` can refuse with, by their names: each one it
/// states.
fn stated(limit: &AdmissionRateLimit) -> impl Iterator<Item = &'static str> {
    let amounts = limit.amounts().into_iter();
    amounts.filter_map(|(name, amount)| amount.map(|_| name))
}

/// Whether the admissions `one` and `other` answer one refusal apart: a
/// rate limit's that names an amount which a limit in `enforce` of either
/// states, or the scheduler's. `None` is a binding that names no
/// admission. A refusal is read by its own word, as a host reads it: the
/// answer of the first limit in `enforce` that states the amount, and the
/// scheduler's. A place that writes no block, and one that the admission
/// does not have, answers by the place's own status and no header.
///
/// A host that asks a controller reads the block of the binding that a
/// request's whole prompt finds in its own copy of the document, and the
/// controller refused by the binding that its estimate of the request's
/// uncached tokens found. So two bindings that the estimate tells apart
/// are held to this under a controller.
pub(super) fn answer_apart(one: Option<&Admission>, other: Option<&Admission>) -> bool {
    type Answer<'a> = (u16, &'a BTreeMap<String, String>);
    static NO_HEADER: BTreeMap<String, String> = BTreeMap::new();
    fn enforced(admission: Option<&Admission>) -> impl Iterator<Item = &AdmissionRateLimit> {
        let limits = admission.map_or(&[][..], |admission| &admission.rate_limits[..]);
        limits
            .iter()
            .filter(|limit| limit.mode == AdmissionMode::Enforce)
    }
    fn of_amount<'a>(admission: Option<&'a Admission>, amount: &str) -> Answer<'a> {
        let own = RefusalSpec::RATE_LIMIT_STATUS;
        let first = enforced(admission).find(|limit| stated(limit).any(|name| name == amount));
        first.map_or((own, &NO_HEADER), |limit| {
            (limit.refusal.status_or(own), &limit.refusal.headers)
        })
    }
    fn of_scheduler(admission: Option<&Admission>) -> Answer<'_> {
        let own = RefusalSpec::SCHEDULER_STATUS;
        let scheduler = admission.and_then(|admission| admission.scheduler.as_ref());
        scheduler.map_or((own, &NO_HEADER), |scheduler| {
            (scheduler.refusal.status_or(own), &scheduler.refusal.headers)
        })
    }
    let mut amounts = enforced(one).chain(enforced(other)).flat_map(stated);
    amounts.any(|amount| of_amount(one, amount) != of_amount(other, amount))
        || of_scheduler(one) != of_scheduler(other)
}

/// The path of the first `refusal` block that `admission`, under `at`,
/// writes: a rate limit's, in the list's order, ahead of the scheduler's.
/// `None` where no place of it writes one. A host that does not answer by
/// the block is refused the document there: its stage registry says
/// `answering_refusal_blocks` where it does.
pub(super) fn written_at(admission: &Admission, at: &At) -> Option<String> {
    let unwritten = RefusalSpec::default();
    let limits = &admission.rate_limits;
    if let Some(index) = limits.iter().position(|limit| limit.refusal != unwritten) {
        return Some(format!("{}.rate_limits[{index}].refusal", at.0));
    }
    let scheduler = admission.scheduler.as_ref()?;
    (scheduler.refusal != unwritten).then(|| at.sub("scheduler").field("refusal"))
}
