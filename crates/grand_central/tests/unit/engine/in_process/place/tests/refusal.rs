//! The cases of the engine's typed word of a refusal
//! ([`Unplaced::refusal`]): the name a request was shed under decides it,
//! and never the reason.

use std::num::NonZeroU16;

use crate::engine::{Refusal, ShedReason, Unplaced, ADMISSION, ADMISSION_LIMIT};

/// A shed for `reason` under `name`, with the retry hint `secs`.
fn shed(reason: ShedReason, name: &'static str, secs: u16) -> Unplaced {
    Unplaced::Shed {
        reason,
        emptied_by: name,
        retry_after_secs: secs,
        side: None,
    }
}

/// A shed under the limit's name is a limit's refusal, with its hint in
/// seconds.
#[test]
fn a_shed_under_the_limits_name_is_a_limits_refusal_with_its_hint() {
    let limit = shed(ShedReason::FlowLimit, ADMISSION_LIMIT, 7);
    let hint = NonZeroU16::new(7);
    assert_eq!(limit.refusal(), Some(Refusal::Limit { retry_after: hint }));
}

/// A hint of zero under the limit's name says that no retry helps.
#[test]
fn a_hint_of_zero_under_the_limits_name_says_no_retry_helps() {
    let limit = shed(ShedReason::FlowLimit, ADMISSION_LIMIT, 0);
    assert_eq!(limit.refusal(), Some(Refusal::Limit { retry_after: None }));
}

/// The name decides and the reason does not. The same reason under another
/// name is no limit's refusal: a hold's cap sheds so. The limit's name
/// under another reason is one.
#[test]
fn the_name_decides_and_the_reason_does_not() {
    assert_eq!(shed(ShedReason::FlowLimit, ADMISSION, 7).refusal(), None);
    let named = shed(ShedReason::Saturated, ADMISSION_LIMIT, 3);
    let hint = NonZeroU16::new(3);
    assert_eq!(named.refusal(), Some(Refusal::Limit { retry_after: hint }));
}

/// An answer that is no shed has no typed word.
#[test]
fn an_answer_that_is_no_shed_has_no_typed_word() {
    for other in [
        Unplaced::Queued,
        Unplaced::NoWorkers,
        Unplaced::PrefillsFull,
    ] {
        assert_eq!(other.refusal(), None);
    }
}
