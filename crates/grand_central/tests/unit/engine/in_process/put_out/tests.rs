//! A host's side of a request that an arrival may put out: the refusal
//! its wait ends with, and the word a placing call keeps for its thread.
//! The cases of a whole engine stand with the hold's
//! (`hold/put_out.rs`).

use std::num::NonZeroU16;

use super::*;
use crate::engine::in_process::unplaced::Refusal;

#[test]
fn the_shed_of_a_request_put_out_reads_as_its_own_kind() {
    let shed = Unplaced::Shed {
        reason: ShedReason::Saturated,
        emptied_by: ADMISSION_PREEMPTED,
        retry_after_secs: 1,
        side: None,
    };
    let retry_after = NonZeroU16::new(1);
    assert_eq!(shed.refusal(), Some(Refusal::Preempted { retry_after }));
}

/// A host keeps the wait beside its request, and may wait on one task and
/// say the first byte on another: the value crosses threads, and borrows
/// nothing of the request.
#[test]
fn the_wait_crosses_threads_and_borrows_nothing() {
    fn crosses<T: Send + Sync + 'static>() {}
    crosses::<Preemptible>();
}

#[test]
fn the_word_of_a_consent_ends_with_its_call() {
    assert!(!CONSENTS.get());
    let consent = Consent::given();
    assert!(CONSENTS.get());
    assert!(consent.left(Some(7)).is_none(), "the step left no request");
    assert!(!CONSENTS.get());
}

/// A call made from inside another keeps the outer call's word: where the
/// inner one ends, the thread consents still.
#[test]
fn a_consent_within_another_keeps_the_outer_calls_word() {
    let outer = Consent::given();
    let inner = Consent::given();
    assert!(inner.left(None).is_none());
    assert!(CONSENTS.get(), "the outer call still runs");
    drop(outer);
    assert!(!CONSENTS.get());
}

#[test]
fn a_call_that_unwinds_clears_its_word() {
    let unwound = std::panic::catch_unwind(|| {
        let _consent = Consent::given();
        panic!("the placing call unwinds");
    });
    assert!(unwound.is_err());
    assert!(!CONSENTS.get());
}

/// A cancelled end is put out where it states no time to a first token, and
/// not where it states one: a byte of its answer went.
#[cfg(feature = "controller")]
#[test]
fn a_cancelled_end_is_put_out_only_with_no_time_to_a_first_token() {
    use crate::tracking::{lease::Said, Outcome, TransportClass};

    let mut outcome = Outcome::reported(499, TransportClass::Cancelled);
    assert!(sent_no_byte(&Said::Completed(outcome)));
    outcome.ttft_micros = 1500;
    assert!(!sent_no_byte(&Said::Completed(outcome)));
}
