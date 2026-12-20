use std::num::NonZeroU16;

use crate::engine::{
    Refusal, ShedReason, Unplaced, ADMISSION, ADMISSION_CLOSED, ADMISSION_LIMIT, BINDING,
};

fn shed(reason: ShedReason, name: &'static str, secs: u16) -> Unplaced {
    Unplaced::Shed {
        reason,
        emptied_by: name,
        retry_after_secs: secs,
        side: None,
    }
}

#[test]
fn a_shed_under_the_limits_name_is_a_limits_refusal_with_its_hint() {
    let limit = shed(ShedReason::FlowLimit, ADMISSION_LIMIT, 7);
    let hint = NonZeroU16::new(7);
    assert_eq!(limit.refusal(), Some(Refusal::Limit { retry_after: hint }));
}

#[test]
fn a_hint_of_zero_under_the_limits_name_says_no_retry_helps() {
    let limit = shed(ShedReason::FlowLimit, ADMISSION_LIMIT, 0);
    assert_eq!(limit.refusal(), Some(Refusal::Limit { retry_after: None }));
}

#[test]
fn the_name_decides_and_the_reason_does_not() {
    assert_eq!(shed(ShedReason::FlowLimit, BINDING, 7).refusal(), None);
    let named = shed(ShedReason::Saturated, ADMISSION_LIMIT, 3);
    let hint = NonZeroU16::new(3);
    assert_eq!(named.refusal(), Some(Refusal::Limit { retry_after: hint }));
}

#[test]
fn a_shed_under_the_holds_name_is_a_full_hold_with_its_hint() {
    let full = shed(ShedReason::FlowLimit, ADMISSION, 12);
    let hint = NonZeroU16::new(12);
    assert_eq!(full.refusal(), Some(Refusal::Full { retry_after: hint }));
}

#[test]
fn a_shed_under_the_closes_name_is_a_closed_step_with_its_hint() {
    let shut = shed(ShedReason::PolicyDeclined, ADMISSION_CLOSED, 4);
    let hint = NonZeroU16::new(4);
    assert_eq!(shut.refusal(), Some(Refusal::Closed { retry_after: hint }));
}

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
