//! The cases of the engine's typed word of a refusal
//! ([`Unplaced::refusal`]): the name a request was shed under decides it,
//! and never the reason.

use std::num::NonZeroU16;

use crate::engine::{
    Refusal, ShedReason, Unplaced, ADMISSION, ADMISSION_CLOSED, ADMISSION_LIMIT, BINDING,
};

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

/// The name decides and the reason does not. The same reason under a name
/// with no typed word is no refusal of this type: a binding's shed is one
/// such. The limit's name under another reason is a limit's refusal.
#[test]
fn the_name_decides_and_the_reason_does_not() {
    assert_eq!(shed(ShedReason::FlowLimit, BINDING, 7).refusal(), None);
    let named = shed(ShedReason::Saturated, ADMISSION_LIMIT, 3);
    let hint = NonZeroU16::new(3);
    assert_eq!(named.refusal(), Some(Refusal::Limit { retry_after: hint }));
}

/// A shed under the hold's name is a full hold, with its hint in seconds:
/// the admission held its `queue_size` tickets.
#[test]
fn a_shed_under_the_holds_name_is_a_full_hold_with_its_hint() {
    let full = shed(ShedReason::FlowLimit, ADMISSION, 12);
    let hint = NonZeroU16::new(12);
    assert_eq!(full.refusal(), Some(Refusal::Full { retry_after: hint }));
}

/// A shed under the close's name is a closed step, with its hint in
/// seconds: the host shuts down.
#[test]
fn a_shed_under_the_closes_name_is_a_closed_step_with_its_hint() {
    let shut = shed(ShedReason::PolicyDeclined, ADMISSION_CLOSED, 4);
    let hint = NonZeroU16::new(4);
    assert_eq!(shut.refusal(), Some(Refusal::Closed { retry_after: hint }));
}

/// An answer that is no shed has no typed word. A request that an
/// admission holds is no refusal: its ticket says so.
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
