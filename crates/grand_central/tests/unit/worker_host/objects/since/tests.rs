use std::time::{Duration, Instant};

use smg_worker::worker::WorkerStatus as ObjectStatus;

use super::Since;

/// An instant behind the words' base: the first word of a process sets the
/// base, so a case asks a word ahead of the instant it measures from.
fn now() -> Instant {
    let _first = Since::new(ObjectStatus::Pending, Instant::now());
    Instant::now()
}

/// A word answers for the status it names, and for no other: a reader
/// that finds the object in another status is told no time.
#[test]
fn a_word_answers_for_the_status_it_names_alone() {
    let at = now();
    let since = Since::new(ObjectStatus::Ready, at);
    assert_eq!(since.of(ObjectStatus::Ready), Some(at));
    let others = [
        ObjectStatus::Pending,
        ObjectStatus::NotReady,
        ObjectStatus::Failed,
        ObjectStatus::Draining,
    ];
    for other in others {
        assert_eq!(since.of(other), None, "{other:?}");
    }
}

/// A status that stands keeps its instant, however often the holder finds
/// the object in it. A status the object moved to stands from the instant
/// the holder found it there. A cut's lay dates a status that stands anew.
#[test]
fn a_status_that_stands_keeps_its_instant_and_a_move_dates_anew() {
    let first = now();
    let since = Since::new(ObjectStatus::Ready, first);
    let later = first + Duration::from_secs(5);
    since.follow(ObjectStatus::Ready, later);
    assert_eq!(since.of(ObjectStatus::Ready), Some(first));

    since.follow(ObjectStatus::Draining, later);
    assert_eq!(since.of(ObjectStatus::Ready), None);
    assert_eq!(since.of(ObjectStatus::Draining), Some(later));

    let cut = later + Duration::from_secs(5);
    since.anew(ObjectStatus::Draining, cut);
    assert_eq!(since.of(ObjectStatus::Draining), Some(cut));
}

/// An instant past the word's bits is held as their last value, and the
/// word answers no time: never an earlier instant than its write.
#[test]
fn a_word_dated_past_its_bits_answers_no_time() {
    let far = now() + Duration::from_secs(74 * 365 * 24 * 3_600);
    let since = Since::new(ObjectStatus::Ready, far);
    assert_eq!(since.of(ObjectStatus::Ready), None);
    assert_eq!(since.of(ObjectStatus::Pending), None);
}
