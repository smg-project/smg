use std::sync::atomic::Ordering;

use super::*;

fn handle() -> InflightHandle {
    InflightHandle::new(Class::Default, RequestId("test".to_string()))
}

#[test]
fn test_try_mark_preempted_succeeds_then_fails() {
    let handle = handle();
    assert!(
        handle.try_mark_preempted(),
        "first preempt CAS should succeed"
    );
    assert!(
        !handle.try_mark_preempted(),
        "second preempt CAS should fail (slot already taken)"
    );
}

#[test]
fn test_try_mark_preempted_stores_sentinel() {
    let handle = handle();
    handle.try_mark_preempted();
    assert_eq!(
        handle.first_byte_at_raw(Ordering::Acquire),
        u64::MAX,
        "preempt sentinel is u64::MAX"
    );
}

#[test]
fn test_try_mark_first_byte_succeeds_then_fails() {
    let handle = handle();
    assert!(
        handle.try_mark_first_byte(42),
        "first TTFT CAS should succeed"
    );
    assert!(
        !handle.try_mark_first_byte(99),
        "second TTFT CAS should fail (slot already taken)"
    );
}

#[test]
fn test_ttft_loses_race_against_preempt() {
    let handle = handle();
    assert!(handle.try_mark_preempted());
    assert!(
        !handle.try_mark_first_byte(5),
        "TTFT must lose if preempt already won"
    );
}

#[test]
fn test_preempt_loses_race_against_ttft() {
    let handle = handle();
    assert!(handle.try_mark_first_byte(5));
    assert!(
        !handle.try_mark_preempted(),
        "preempt must lose if TTFT already won"
    );
}

#[test]
fn test_try_mark_first_byte_clamps_to_avoid_sentinel_collision() {
    // u64::MAX is the preempt sentinel; a TTFT measurement that happens
    // to equal that value would falsely appear as "preempted" to any
    // reader. Clamp to u64::MAX - 1.
    let handle = handle();
    assert!(handle.try_mark_first_byte(u64::MAX));
    assert_eq!(handle.first_byte_at_raw(Ordering::Acquire), u64::MAX - 1);
}

#[test]
fn test_initial_state_is_zero() {
    let handle = handle();
    assert_eq!(handle.first_byte_at_raw(Ordering::Acquire), 0);
}

#[test]
fn test_ttft_at_zero_ms_does_not_collide_with_unset_sentinel() {
    // Regression: now_ms == 0 (TTFT in the same millisecond as
    // admission) must not write 0 into first_byte_at. If it did, a
    // subsequent try_mark_preempted would see the "unset" sentinel
    // and succeed, breaking mutual exclusion.
    let handle = handle();
    assert!(handle.try_mark_first_byte(0), "first call must succeed");
    assert!(
        handle.first_byte_at_raw(Ordering::Acquire) != 0,
        "stored value must not collide with the unset sentinel"
    );
    assert!(
        !handle.try_mark_preempted(),
        "preempt must lose because TTFT already won"
    );
}

#[test]
fn test_admission_order_holds_one_place_per_request_in_flight_at_its_busiest() {
    let mut order = AdmissionOrder::new();
    let mut live: Vec<(usize, Arc<InflightHandle>)> = Vec::new();
    for round in 0..1_000_usize {
        // At eight in flight, release two out of admission order; a round
        // then admits one, so released places are taken again.
        if live.len() == 8 {
            for at in [round % 8, round % 7] {
                let (place, released) = live.remove(at);
                order.remove(place, &released);
            }
        }
        let admitted = Arc::new(handle());
        live.push((order.push(Arc::clone(&admitted)), admitted));
        let newest_first: Vec<_> = order.newest_first().map(Arc::as_ptr).collect();
        let expected: Vec<_> = live
            .iter()
            .rev()
            .map(|(_, held)| Arc::as_ptr(held))
            .collect();
        assert_eq!(newest_first, expected, "round {round}");
    }
    assert_eq!(order.places.len(), 8, "a released place is taken again");
}

#[test]
fn test_admission_order_leaves_a_place_that_holds_another_handle() {
    let mut order = AdmissionOrder::new();
    let first = Arc::new(handle());
    let place = order.push(Arc::clone(&first));
    order.remove(place, &first);
    let second = Arc::new(handle());
    assert_eq!(order.push(Arc::clone(&second)), place);
    order.remove(place, &first);
    assert!(order.newest_first().any(|held| Arc::ptr_eq(held, &second)));
}

#[test]
fn test_admission_order_newest_kept_takes_out_the_handles_it_refuses() {
    let mut order = AdmissionOrder::new();
    let [oldest, kept, passed_second, passed_first] = [(); 4].map(|()| {
        let admitted = Arc::new(handle());
        (order.push(Arc::clone(&admitted)), admitted)
    });
    for (_, streaming) in [&passed_second, &passed_first] {
        assert!(streaming.try_mark_first_byte(1));
    }
    let mut inspected = 0;
    let newest = order
        .newest_kept(|held| {
            inspected += 1;
            held.is_preemptible()
        })
        .map(Arc::as_ptr);
    assert_eq!(newest, Some(Arc::as_ptr(&kept.1)));
    assert_eq!(inspected, 3, "the two refused handles and the kept one");

    // The two refused handles keep their places until their release: a
    // later admission takes a new place, and their releases leave the
    // order as it is.
    let later = Arc::new(handle());
    assert_eq!(order.push(Arc::clone(&later)), 4);
    for (place, released) in [&passed_second, &passed_first] {
        order.remove(*place, released);
    }
    let newest_first: Vec<_> = order.newest_first().map(Arc::as_ptr).collect();
    let expected = [&later, &kept.1, &oldest.1].map(Arc::as_ptr);
    assert_eq!(newest_first, expected);

    // The places they left are taken again.
    let next = Arc::new(handle());
    assert_eq!(order.push(Arc::clone(&next)), passed_first.0);
    assert_eq!(order.places.len(), 5, "no new place is made");
}

#[test]
fn test_admission_order_releases_behind_a_cut_leave_no_stale_link() {
    let mut order = AdmissionOrder::new();
    let [kept, run_oldest, run_middle, run_newest] = [(); 4].map(|()| {
        let admitted = Arc::new(handle());
        (order.push(Arc::clone(&admitted)), admitted)
    });
    for (_, streaming) in [&run_oldest, &run_middle, &run_newest] {
        assert!(streaming.try_mark_first_byte(1));
    }
    assert!(order.newest_kept(InflightHandle::is_preemptible).is_some());
    // Nothing is admitted behind the cut, so these two releases meet the
    // links the cut wrote: a link it left would turn the next admission
    // into a place that points at itself.
    order.remove(run_oldest.0, &run_oldest.1);
    order.remove(kept.0, &kept.1);
    for _ in 0..2 {
        order.push(Arc::new(handle()));
    }
    assert_eq!(order.newest_first().take(8).count(), 2);
}

#[test]
fn test_admission_order_releases_a_passed_run_in_any_order() {
    for releases in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let mut order = AdmissionOrder::new();
        let [kept, run_oldest, run_middle, run_newest] = [(); 4].map(|()| {
            let admitted = Arc::new(handle());
            (order.push(Arc::clone(&admitted)), admitted)
        });
        let run = [&run_oldest, &run_middle, &run_newest];
        for (_, streaming) in run {
            assert!(streaming.try_mark_first_byte(1));
        }
        assert!(order.newest_kept(InflightHandle::is_preemptible).is_some());
        // An admission behind the cut: the order then has a newest place
        // the releases of the run must leave alone.
        let later = Arc::new(handle());
        let later_place = order.push(Arc::clone(&later));
        for at in releases {
            let (place, released) = run[at];
            order.remove(*place, released);
            let newest_first: Vec<_> = order.newest_first().map(Arc::as_ptr).collect();
            let expected = [&later, &kept.1].map(Arc::as_ptr);
            assert_eq!(newest_first, expected, "releases {releases:?} at {at}");
        }
        // The three places the run left are taken again; no new one is made.
        let places = order.places.len();
        for _ in 0..3 {
            order.push(Arc::new(handle()));
        }
        assert_eq!(order.places.len(), places, "releases {releases:?}");
        order.remove(later_place, &later);
        order.remove(kept.0, &kept.1);
        assert_eq!(order.newest_first().count(), 3, "releases {releases:?}");
    }
}
