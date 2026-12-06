//! A band's own words in a host's own process, from the document to the
//! ticket: the entry of an admission's `bands` that names a request's band
//! states the wait its ticket is told and the cap that sheds the next.

use super::*;

/// A request of a band that an entry names finds the load limit full: its
/// ticket states the entry's longest wait, and at the entry's cap the
/// next request of the band is shed under the admission's name, with a
/// hint of the admission's range. A band that no entry names takes a
/// ticket still, for the admission's longest wait, until the admission's
/// cap bounds the tickets of every band together.
#[test]
fn a_band_reads_its_entrys_longest_wait_and_cap() {
    // Two workers of one send each: the load limit's ceiling is two.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity": 1 }]);
    let mut document = holding(stock("round_robin"), 1, load_limits, 3);
    let entry = json!({
        "priority": { "min": -100, "max": -100 },
        "queue_size": 1,
        "queue_timeout_ms": 250,
    });
    let batch = document.admissions.get_mut("batch");
    batch.expect("the admission").bands = vec![serde_json::from_value(entry).expect("an entry")];
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place(-100).expect("room")).collect();
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the load limit is full: {other:?}"),
    };

    let own = waits(place(-100));
    assert_eq!(own.max_wait_micros, 250_000, "the entry's longest wait");
    let full = place(-100).map(|_| ());
    assert!(
        matches!(
            full,
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                emptied_by: ADMISSION,
                retry_after_secs: 1..=2,
                ..
            })
        ),
        "the entry holds one ticket: {full:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Full), 1);

    let other = waits(place(-50));
    assert_eq!(other.max_wait_micros, 1_000_000, "the admission's wait");
    waits(place(-50));
    let over = place(-50).map(|_| ());
    let shed = matches!(
        over,
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        })
    );
    assert!(shed, "the admission holds three tickets: {over:?}");
    drop(fitted);
}
