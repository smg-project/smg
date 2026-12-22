//! A refusal names the amount that had no room, not a limit: the engine finds the block by that
//! amount, so one amount names one answer.

use std::collections::BTreeMap;

use super::{check_header_outside, At};
#[cfg(feature = "controller")]
use crate::document::spec::PolicySpec;
use crate::document::spec::{
    Admission, AdmissionMode, AdmissionRateLimit, FilterSpec, ProfileSpec, RefusalSpec, SpecError,
};

pub(super) const BLOCK_WITH_NO_ANSWER: &str =
    "a `refusal` block, under a host that does not answer by it";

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

const ONE_OVERLOAD_ANSWER: &str =
    "consistent with the profile's other explicit `has-capacity` refusal blocks";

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
        if !RefusalSpec::is_header_value(text) {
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

fn capacity_refusals(profile: &ProfileSpec) -> impl Iterator<Item = (usize, &RefusalSpec)> {
    let unwritten = RefusalSpec::default();
    let listed = profile.filter.iter().enumerate();
    listed.filter_map(move |(i, f)| {
        let FilterSpec::Params(stage) = f else {
            return None;
        };
        stage
            .overload_refusal()
            .filter(|r| **r != unwritten)
            .map(|r| (i, r))
    })
}

pub(super) fn check_capacity_refusals(profile: &ProfileSpec, at: &At) -> Result<(), SpecError> {
    fn answer(r: &RefusalSpec) -> (u16, &BTreeMap<String, String>) {
        (r.status_or(RefusalSpec::OVERLOAD_STATUS), &r.headers)
    }
    let mut blocks = capacity_refusals(profile);
    let Some((first_at, first)) = blocks.next() else {
        return Ok(());
    };
    for (index, refusal) in blocks {
        if answer(first) != answer(refusal) {
            let stage = At::new(format!("{}.filter[{index}].has-capacity", at.0));
            let written = format!("another answer than that of filter[{first_at}]");
            return Err(stage.bad("refusal", written, ONE_OVERLOAD_ANSWER));
        }
    }
    Ok(())
}

pub(super) fn capacity_written_at(profile: &ProfileSpec, name: &str) -> Option<String> {
    let (i, _) = capacity_refusals(profile).next()?;
    Some(format!("profiles.{name}.filter[{i}].has-capacity.refusal"))
}

#[cfg(feature = "controller")]
impl PolicySpec {
    pub(crate) fn check_gateway_refusal_headers(&self) -> Result<(), SpecError> {
        const WHY: &str = "a header a refusal may set (the gateway reserves this name)";
        fn hit(r: &RefusalSpec) -> Option<&String> {
            const NAMED: &[&str] = &["x-request-id", "request-id", "traceparent", "tracestate"];
            r.headers.keys().find(|k| {
                NAMED.contains(&k.as_str())
                    || k.get(..6).is_some_and(|h| h.eq_ignore_ascii_case("x-smg-"))
                    || k.starts_with("access-control-")
            })
        }
        let bad = |s, v: &String| Err(At::new(s).bad("headers", v, WHY));
        for (n, a) in &self.admissions {
            if self.names_admission(n) {
                for (i, l) in a.rate_limits.iter().enumerate() {
                    if let Some(v) = hit(&l.refusal) {
                        return bad(format!("admissions.{n}.rate_limits[{i}].refusal"), v);
                    }
                }
                if let Some(v) = a.scheduler.as_ref().and_then(|s| hit(&s.refusal)) {
                    return bad(format!("admissions.{n}.scheduler.refusal"), v);
                }
            }
        }
        let reached = self.reached_profiles();
        for (n, p) in self.profiles.iter().filter(|(n, _)| reached(n)) {
            for (i, r) in capacity_refusals(p) {
                if let Some(v) = hit(r) {
                    return bad(format!("profiles.{n}.filter[{i}].has-capacity.refusal"), v);
                }
            }
        }
        Ok(())
    }
}
