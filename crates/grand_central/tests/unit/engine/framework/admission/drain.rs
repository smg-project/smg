use super::*;

fn enforced_room(limit: f64, workers: usize) -> (Room, Arc<DispatchCredit>, Instant) {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], limit, Some(&tally))
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let room = room_holding(hold, |_| vec![rule], workers);
    let start = Instant::now();
    let reports: Vec<_> = (0..workers).map(|at| (at, 0)).collect();
    room.staffed(&room.loads(&reports, start), start);
    (room, tally, start)
}

#[test]
fn rejudged_on_draining_worker_does_not_open_pool_room_or_clear_not_ready() {
    let (room, tally, start) = enforced_room(1.0, 2);
    assert!(room.load_limits.open());
    assert_eq!(room.first().2, 2);

    assert!(room.pick(1, 0, Part::default()));
    assert!(room.pick(2, 1, Part::default()));
    assert!(!room.load_limits.open(), "both workers saturated");

    let t1 = start + Duration::from_millis(10);
    room.send(&tally, 1, 0, t1);
    assert!(room.admitted.sent_booked(
        Key::Seed(2),
        FIRST,
        (room.ids[1], 0),
        (Part::default(), None)
    ));

    room.workers[1].set_status(WorkerStatus::Draining);
    room.end(&tally, 1, 0, t1);
    room.admitted.ended_on((room.ids[1], 0));

    assert!(
        !room.load_limits.open(),
        "draining worker completing work must not reopen PoolRoom::free"
    );
    assert_eq!(
        room.first().2,
        1,
        "draining worker must be marked NOT_READY and excluded from counted workers"
    );

    let t2 = t1 + Duration::from_millis(10);
    room.send(&tally, 0, 0, t2);
    assert!(room.admitted.sent_booked(
        Key::Seed(1),
        FIRST,
        (room.ids[0], 0),
        (Part::default(), None)
    ));
    room.end(&tally, 0, 0, t2);
    room.admitted.ended_on((room.ids[0], 0));
    assert!(
        room.load_limits.open(),
        "surviving ready worker completing work reopens PoolRoom::free"
    );
}

#[test]
fn rejudged_on_idle_draining_worker_closes_pool_room() {
    let (room, _, _) = enforced_room(1.0, 2);
    assert!(room.pick(1, 0, Part::default()));
    assert!(
        room.load_limits.open(),
        "idle worker 1 still holds free room"
    );

    room.workers[1].set_status(WorkerStatus::Draining);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[1], 0))
        .expect("worker 1 is a member");
    assert!(!member.rejudged());

    assert!(
        !room.load_limits.open(),
        "rejudging a non-routable idle worker must mark NOT_READY and close PoolRoom::free"
    );
    assert_eq!(room.first().2, 1);
}

#[test]
fn rejudged_on_not_ready_and_failed_workers_does_not_open_pool_room() {
    for status in [WorkerStatus::NotReady, WorkerStatus::Failed] {
        let (room, tally, start) = enforced_room(1.0, 2);
        assert!(room.pick(1, 0, Part::default()));
        assert!(room.pick(2, 1, Part::default()));
        assert!(!room.load_limits.open());

        let t1 = start + Duration::from_millis(10);
        room.send(&tally, 1, 0, t1);
        assert!(room.admitted.sent_booked(
            Key::Seed(2),
            FIRST,
            (room.ids[1], 0),
            (Part::default(), None)
        ));

        room.workers[1].set_status(status);
        room.end(&tally, 1, 0, t1);
        room.admitted.ended_on((room.ids[1], 0));

        assert!(
            !room.load_limits.open(),
            "{status:?} worker must not reopen PoolRoom::free"
        );
        assert_eq!(room.first().2, 1, "{status:?} worker must not stay counted");
    }
}

#[test]
fn restated_url_closes_draining_worker_and_reopens_ready_worker() {
    let (room, _, start) = enforced_room(1.0, 2);
    assert!(room.pick(1, 0, Part::default()));
    assert!(room.load_limits.open());
    assert_eq!(room.first().2, 2);

    room.workers[1].set_status(WorkerStatus::Draining);
    let t1 = start + Duration::from_millis(5);
    assert!(!room
        .admitted
        .restated_url(room.workers[1].url(), &room.clock, t1));
    assert!(
        !room.load_limits.open(),
        "restated_url must close PoolRoom::free immediately on drain"
    );
    assert_eq!(room.first().2, 1);

    room.load_limits.waits(true);
    room.workers[1].set_status(WorkerStatus::Ready);
    let t2 = t1 + Duration::from_millis(5);
    assert!(
        room.admitted
            .restated_url(room.workers[1].url(), &room.clock, t2),
        "returning worker to Ready while waiters exist must report reopen"
    );
    room.load_limits.waits(false);
    assert!(room.load_limits.open());
    assert_eq!(room.first().2, 2);
}

#[test]
fn rejudged_invalidates_cached_ready_word_when_worker_drains() {
    let (room, tally, start) = enforced_room(1.0, 2);
    // Warm up one rejudge while Ready so `ready_word` caches the published word.
    assert!(room.pick(1, 1, Part::default()));
    let t1 = start + Duration::from_millis(5);
    room.send(&tally, 1, 0, t1);
    assert!(room.admitted.sent_booked(
        Key::Seed(1),
        FIRST,
        (room.ids[1], 0),
        (Part::default(), None)
    ));
    room.end(&tally, 1, 0, t1);
    room.admitted.ended_on((room.ids[1], 0));
    assert!(room.load_limits.open());

    assert!(room.pick(2, 0, Part::default()));
    assert!(room.pick(3, 1, Part::default()));
    assert!(!room.load_limits.open());
    let t2 = t1 + Duration::from_millis(5);
    room.send(&tally, 1, 0, t2);
    assert!(room.admitted.sent_booked(
        Key::Seed(3),
        FIRST,
        (room.ids[1], 0),
        (Part::default(), None)
    ));

    room.workers[1].set_status(WorkerStatus::Draining);
    room.end(&tally, 1, 0, t2);
    room.admitted.ended_on((room.ids[1], 0));
    assert!(
        !room.load_limits.open(),
        "draining after a warm ready_word cache must still mark NOT_READY"
    );
    assert_eq!(room.first().2, 1);
}
