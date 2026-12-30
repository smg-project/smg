use super::{
    notices::{until, ByHandRun, Watched, SETTLE},
    shared_lease::{bed_under, follow, standby},
    *,
};

fn run_with_role(file: SpecFile, led: watch::Receiver<Option<u64>>) -> ByHandRun {
    let taken = file.door.taken();
    ByHandRun::running(file, true, |by_hand| WithRole::of(by_hand, led, taken))
}

#[tokio::test(start_paused = true)]
async fn a_replica_that_follows_rests_and_the_same_role_sent_again_wakes_no_look() {
    let (bed, file, _elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD]);
    let (told, led) = watch::channel(None);
    let run = run_with_role(file, led);
    sleep(POLL * 3 / 2).await;
    assert_eq!(run.seen(), [POLL], "the first look");

    for _ in 0..20 {
        told.send_replace(None);
        sleep(POLL).await;
    }
    assert_eq!(run.seen(), [POLL], "no look at rest");
    run.end().await;
}

#[tokio::test(start_paused = true)]
async fn a_take_wakes_no_look_until_the_role_channel_shows_its_term() {
    let (bed, file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD]);
    let (told, led) = watch::channel(None);
    let run = run_with_role(file, led);
    sleep(POLL * 3 / 2).await;

    replace(&bed.path, RANDOM.as_bytes());
    run.notice();
    sleep(SETTLE + 4 * POLL).await;
    // A step that reads the file looks at it ahead of the read and behind
    // it, so the read's instant is there twice.
    assert_eq!(
        run.seen(),
        [POLL, 2 * POLL, 3 * POLL, 3 * POLL, 4 * POLL],
        "it sees the file moved, reads it, and finds it at rest"
    );
    assert_eq!(bed.generation(), 1, "a follower applies nothing");

    sleep(5 * POLL).await;
    assert_eq!(run.seen().len(), 5, "at rest while it follows");

    elector.tick(Instant::now()).expect("a take");
    sleep(5 * POLL).await;
    assert_eq!(run.seen().len(), 5, "the take alone wakes no look");
    assert_eq!(bed.generation(), 1);

    told.send_replace(Some(1));
    sleep(5 * POLL / 2).await;
    assert_eq!(bed.generation(), 2, "applied as a leader's file is");
    assert_eq!(bed.answered().2, RANDOM.as_bytes());
    let looks = run.seen().len();
    assert!(looks > 5, "the term woke the looks");

    sleep(20 * POLL).await;
    assert_eq!(run.seen().len(), looks, "and then the rest");
    run.end().await;
}

#[tokio::test(start_paused = true)]
async fn a_role_that_turns_to_lead_hands_over_the_starts_document_with_no_look() {
    let mut elector = election();
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    let (told, led) = watch::channel(None);
    let run = run_with_role(file, led);
    sleep(21 * POLL / 2).await;
    assert_eq!(run.seen(), [POLL], "at rest");

    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 0);
    told.send_replace(Some(1));
    sleep(POLL / 10).await;
    assert_eq!(bed.generation(), 1, "the start's document");
    assert_eq!(run.seen(), [POLL], "no look");
    run.end().await;
}

#[tokio::test(start_paused = true)]
async fn a_take_counted_behind_the_roles_look_wakes_the_look_that_reads_the_file() {
    let mut elector = election();
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    follow(&bed, &[RANDOM]);
    let (told, led) = watch::channel(None);
    let run = run_with_role(file, led);
    sleep(21 * POLL / 2).await;

    elector.tick(Instant::now()).expect("a take");
    told.send_replace(Some(1));
    sleep(5 * POLL / 2).await;
    assert_eq!(bed.generation(), 1, "no take is counted: the file is left");
    let looks = run.seen().len();

    bed.generations.at_take();
    sleep(5 * POLL / 2).await;
    assert_eq!(bed.generation(), 2, "the file's own document");
    assert_eq!(bed.answered().2, LEAST_LOAD.as_bytes());
    assert!(run.seen().len() > looks, "the take woke a look");
    run.end().await;
}

#[tokio::test(start_paused = true)]
async fn a_term_sent_again_behind_a_none_wakes_the_look_that_reads_a_shown_file() {
    let deadline = Duration::from_secs(30);
    let mut elector = election_under(deadline);
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    let door = Arc::clone(&bed.generations);
    elector.at_take(move || door.at_take());
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 1, "the start's document, at the take");
    let (told, led) = watch::channel(Some(1));
    let run = run_with_role(file, led);
    sleep(21 * POLL / 2).await;

    let late = Instant::now()
        .checked_sub(2 * deadline)
        .expect("a host that is up for a minute");
    assert!(
        matches!(elector.tick(late), Ok(TickOutcome::Renewed { .. })),
        "a renewal"
    );
    assert!(!bed.generations.source_writes(), "past its deadline");
    replace(&bed.path, RANDOM.as_bytes());
    run.notice();
    sleep(SETTLE + 4 * POLL).await;
    assert_eq!(bed.generation(), 1, "shown under a closed fence");

    assert!(
        matches!(
            elector.tick(Instant::now()),
            Ok(TickOutcome::Renewed { .. })
        ),
        "a renewal"
    );
    assert!(bed.generations.source_writes(), "it leads again");
    told.send_replace(None);
    told.send_replace(Some(1));
    sleep(5 * POLL / 2).await;
    assert_eq!(bed.generation(), 2, "read behind the renewal");
    assert_eq!(bed.answered().2, RANDOM.as_bytes());
    run.end().await;
}

#[tokio::test(start_paused = true)]
async fn a_wake_short_of_a_poll_does_not_keep_the_directorys_watch() {
    let mut elector = election();
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    let (told, led) = watch::channel(None);
    let run = run_with_role(file, led);
    sleep(21 * POLL / 2).await;
    assert_eq!(run.seen(), [POLL], "at rest");

    run.mark_at_keep();
    elector.tick(Instant::now()).expect("a take");
    told.send_replace(Some(1));
    sleep(POLL / 10).await;
    assert_eq!(bed.generation(), 1, "the start's document");
    assert!(run.marked_at_keep(), "no keep of the watch");
    run.end().await;
}

#[tokio::test(start_paused = true)]
async fn a_step_that_looks_hands_over_the_starts_document_ahead_of_keeping_the_watch() {
    let mut elector = election();
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    let (_told, led) = watch::channel(None);
    let taken = file.door.taken();
    let run = ByHandRun::running(file, false, |by_hand| WithRole::of(by_hand, led, taken));
    sleep(POLL * 3 / 2).await;
    assert_eq!(bed.generation(), 0, "the document waits for a lead");

    let stood_at_keep = Arc::new(parking_lot::Mutex::new(Vec::new()));
    run.at_keep({
        let (door, stood) = (Arc::clone(&bed.generations), Arc::clone(&stood_at_keep));
        move || stood.lock().push(door.generation())
    });
    elector.tick(Instant::now()).expect("a take");
    sleep(POLL).await;
    assert_eq!(
        *stood_at_keep.lock(),
        [1],
        "the document stood at the keep of the watch"
    );
    run.end().await;
}

#[tokio::test(start_paused = true)]
async fn a_take_whose_lead_is_ahead_reads_nothing_ahead_of_the_starts_document() {
    let deadline = Duration::from_secs(1);
    let mut elector = candidate_under(deadline);
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    let door = Arc::clone(&bed.generations);
    elector.at_take(move || door.at_take());
    let (told, led) = watch::channel(None);
    let run = run_with_role(file, led);
    sleep(21 * POLL / 2).await;
    assert_eq!(run.seen(), [POLL], "at rest");

    run.mark_at_keep();
    elector.tick(Instant::now()).expect("a take");
    assert!(!bed.generations.source_writes(), "the lead is not open");
    sleep(5 * POLL).await;
    assert_eq!(bed.generation(), 0, "the document waits");
    assert_eq!(run.seen(), [POLL], "no look behind the take");
    assert!(run.marked_at_keep(), "no keep of the watch");

    // The lead opens by the election's own clock, which no case holds: the
    // renewal behind the wait opens the fence.
    thread::sleep(deadline + Duration::from_millis(100));
    assert!(
        matches!(
            elector.tick(Instant::now()),
            Ok(TickOutcome::Renewed { .. })
        ),
        "a renewal"
    );
    assert!(bed.generations.source_writes(), "the lead is open");
    told.send_replace(Some(1));
    sleep(POLL / 10).await;
    assert_eq!(bed.generation(), 1, "the start's document");
    assert_eq!(run.seen(), [POLL], "no look ahead of it");
    assert!(run.marked_at_keep(), "no keep of the watch");
    run.end().await;
}

#[tokio::test(start_paused = true)]
async fn a_closed_role_channel_leaves_the_watch_at_rest() {
    let (bed, file, _elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD]);
    let (told, led) = watch::channel(None);
    let run = run_with_role(file, led);
    sleep(POLL * 3 / 2).await;
    drop(told);
    sleep(20 * POLL).await;
    assert_eq!(run.seen(), [POLL], "no look at rest");

    // The read is a poll behind the look that sees the file moved, with a look on each side.
    replace(&bed.path, RANDOM.as_bytes());
    run.notice();
    sleep(SETTLE + 3 * POLL / 2).await;
    assert_eq!(run.seen().len(), 4, "the notice wakes the looks");
    run.end().await;
}

#[tokio::test]
async fn a_replica_under_a_shared_lease_rests_until_a_notice_of_its_file() {
    let (bed, file, _elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD]);
    let (_told, led) = watch::channel(None);
    let watched =
        Watched::over(|stopped, counted| file.run_with_role_looking(stopped, counted, led));
    watched.rests().await;

    let before = watched.looks();
    replace(&bed.path, RANDOM.as_bytes());
    until("the look that the notice wakes", || {
        watched.looks() > before
    })
    .await;
    assert_eq!(bed.generation(), 1, "a follower applies nothing");
    watched.end().await;
}
