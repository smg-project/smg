//! The checks of a `refusal` block ([`RefusalSpec`]): its status, its
//! headers, and that the limits of one admission which can refuse with the
//! same amount answer alike.
//!
//! A refusal names the amount that had no room, and no limit: the engine
//! finds the block by that amount. So the amount names one answer.

use std::{collections::BTreeMap, iter};

use super::{check_header_outside, At};
use crate::document::spec::{
    Admission, AdmissionRateLimit, RefusalSpec, SpecError, TenantRateLimit,
};

const STATUS: &str = "a status from 400 to 599";

/// What a block that names a header of the answer's own is told
/// ([`RefusalSpec::KEPT_HEADERS`]).
const KEPT_HEADER: &str =
    "a header that a refusal may add: the answer's host writes the retry hint, the headers of \
     the answer's body and those of its connection itself";

const HEADER_TEXT: &str = "printable ASCII text with no space at its start or its end";

const HEADERS_COUNT: &str = "a map of at most 64 headers";

const HEADERS_BYTES: &str = "names and texts of at most 8192 bytes together";

/// What the later of two limits that state one amount and answer apart is
/// told.
const ONE_ANSWER_AN_AMOUNT: &str =
    "the answer of every limit of its admission that states the same amount: a refusal is \
     answered by the amount that it names";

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
/// limit that states an amount which an earlier limit states answers as
/// that limit does, by the same status and the same headers. A status
/// left out is the place's own, so a block that writes 429 and one that
/// writes none answer alike.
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
    // Each limit's amounts, read once: a limit's entries are walked here,
    // and no pair of limits walks them again.
    let amounts: Vec<_> = limits.iter().map(stated).collect();
    let listed = || limits.iter().zip(&amounts).enumerate();
    for (index, (limit, own)) in listed() {
        for (earlier, (before, other)) in listed().take(index) {
            if answer(before) == answer(limit) {
                continue;
            }
            let mut both = own.iter().zip(other);
            let shared = both.find_map(|(name, also)| name.filter(|_| also.is_some()));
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

/// The amounts `limit` can refuse with, each by its name at its place in
/// the order a refusal names them: one that the limit states, or that a
/// tenant's entry under it states.
fn stated(limit: &AdmissionRateLimit) -> [Option<&'static str>; 3] {
    let entries = limit.tenants.values().map(TenantRateLimit::amounts);
    let mut stated = [None; 3];
    for amounts in iter::once(limit.amounts()).chain(entries) {
        for (place, (name, amount)) in stated.iter_mut().zip(amounts) {
            if amount.is_some() {
                *place = Some(name);
            }
        }
    }
    stated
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
