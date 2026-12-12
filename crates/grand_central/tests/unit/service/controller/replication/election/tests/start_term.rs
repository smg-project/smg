//! The term a controller process starts at: the clock's seconds, never a
//! term a start in an earlier second took, and above a floor a gateway says.

use std::time::{SystemTime, UNIX_EPOCH};

use super::*;

/// A wall clock that reads `at` seconds past the terms' date, and moves
/// with the test's paused clock.
fn wall_at(at: Duration) -> impl Fn() -> SystemTime {
    let opened = tokio::time::Instant::now();
    move || UNIX_EPOCH + TERMS_FROM + at + opened.elapsed()
}

#[tokio::test(start_paused = true)]
async fn a_start_in_the_second_an_earlier_start_read_takes_a_higher_term() {
    let wall = wall_at(Duration::from_millis(12_300));
    let first = start_term(&wall).await.expect("a term");
    let second = start_term(&wall).await.expect("a term");
    assert_eq!((first, second), (12, 13));
    assert!(wall() >= UNIX_EPOCH + TERMS_FROM + Duration::from_secs(14));
}

#[tokio::test(start_paused = true)]
async fn a_start_waits_no_longer_than_into_the_next_second() {
    let opened = tokio::time::Instant::now();
    let term = start_term(wall_at(Duration::from_millis(7_250)))
        .await
        .expect("a term");
    assert_eq!((term, opened.elapsed()), (7, Duration::from_millis(750)));
}

#[tokio::test(start_paused = true)]
async fn a_clock_past_the_last_term_or_before_the_date_refuses_the_start() {
    let last = Duration::from_secs(TERM_CEILING - 1);
    assert_eq!(
        start_term(wall_at(last)).await.expect("the last term"),
        TERM_CEILING - 1
    );
    let past = start_term(wall_at(last + Duration::from_secs(1))).await;
    assert!(
        matches!(past, Err(LeaseError::ClockPastLastTerm(term)) if term == TERM_CEILING),
        "{past:?}"
    );
    let before = start_term(|| UNIX_EPOCH + TERMS_FROM - Duration::from_secs(1)).await;
    assert!(
        matches!(before, Err(LeaseError::ClockBeforeTerms)),
        "{before:?}"
    );
}

#[test]
fn a_run_takes_its_start_term_and_one_above_a_higher_floor() -> Result<(), ElectError> {
    let now = Instant::now();
    for (floor, after_floor) in [(None, 40), (Some(39), 40), (Some(40), 40), (Some(90), 91)] {
        let mut elector = Elector::alone("c@host:1", ElectionSettings::default())?;
        elector.starts_at(40)?;
        assert!(matches!(
            elector.tick(now)?,
            TickOutcome::Acquired { term: 40 }
        ));
        if floor.is_some() {
            elector.step_down(floor, now)?;
        }
        let term = match elector.tick(now)? {
            TickOutcome::Acquired { term } | TickOutcome::Renewed { term } => term,
            other => panic!("{floor:?}: {other:?}"),
        };
        assert_eq!(term, after_floor, "floor {floor:?}");
    }
    let mut elector = Elector::alone("c@host:1", ElectionSettings::default())?;
    assert!(elector.starts_at(TERM_CEILING).is_err());
    Ok(())
}
