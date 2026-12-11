//! A controller's watch under a shared lease. It rests under its
//! directory's notices. A term on the role channel wakes it, and so does a
//! take counted while the channel shows a term. On a held clock the notices
//! are the case's own; the last case runs the directory's own watch on the
//! real clock.

use super::{
    notices::{until, ByHandRun, Watched, SETTLE},
    shared_lease::{bed_under, follow, standby},
    *,
};

/// A watch of `file` with a case's own notices beside the role channel and
/// the door's takes.
fn run_with_role(file: SpecFile, led: watch::Receiver<Option<u64>>) -> ByHandRun {
    let taken = file.door.taken();
    ByHandRun::running(file, true, |by_hand| WithRole::of(by_hand, led, taken))
}

/// A replica that follows rests: no look comes each poll. A controller
/// sends `None` again at every step while it follows, and that wakes no
/// look either.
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

/// A file that changed while the replica followed was only shown to the
/// door. The replica's take wakes no look while the role channel shows no
/// term: a take's lead can open later than the take. The term on the
/// channel wakes the watch: it looks again and the file is applied.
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

/// The start's document of a replica that followed nothing waits for its
/// first lead. When the role channel says the lead is open, a watch at rest
/// hands the document over at once and takes no look.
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

    // A take with no step of its own: the start's document waits under an
    // open fence.
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 0);
    told.send_replace(Some(1));
    sleep(POLL / 10).await;
    assert_eq!(bed.generation(), 1, "the start's document");
    assert_eq!(run.seen(), [POLL], "no look");
    run.end().await;
}

/// A take is counted a moment behind the stamp of its fence, so the role
/// channel can name the term, and a look can read the count, before the
/// take is counted. The count then wakes the look that reads the file as a
/// start does. The replica followed another document, so its own file's is
/// the next generation.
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

    // A take with no step of its own: the fence shows the term, and the
    // take is not counted yet.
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

/// A lead can close and open again under one term between two looks: a
/// renewal that came late, then one in time. The controller sends `None`
/// and then the same term, and the channel keeps only the last of the
/// two. The term still wakes a look, which reads the file that was only
/// shown while the fence stood closed.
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

    // A renewal whose write returns two deadlines late stamps a window
    // that has ended: the replica shows no term. The file moves, and the
    // looks are a follower's.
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

    // The next renewal opens the fence under the same term.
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

/// A wake short of a poll hands over the start's document and does
/// nothing else. It does not keep the directory's watch, which reads the
/// file system: a mount that stalls must not hold back a document the
/// replica has in memory.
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

/// A step that looks hands the start's document over ahead of keeping the
/// directory's watch, which reads the file system. Here no watch stands,
/// so the loop does not rest and no word of the role channel wakes it: the
/// first step behind the take, a poll behind the last look, hands the
/// document over.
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

/// A take with no holder to wait for leads one renew deadline behind its
/// write, and the start's document waits in memory for that lead. The take
/// wakes no step: nothing reads the file system ahead of the document, so a
/// mount that stalls cannot hold it back. The term on the role channel
/// hands the document over, with no look and no keep of the watch.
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

/// A controller that ends drops its end of the role channel. The watch
/// does not look each poll for that, and a notice of its file still wakes
/// it.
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

    // The look that sees the file moved comes as the notice settles. The
    // read is a poll behind it, with a look on each side.
    replace(&bed.path, RANDOM.as_bytes());
    run.notice();
    sleep(SETTLE + 3 * POLL / 2).await;
    assert_eq!(run.seen().len(), 4, "the notice wakes the looks");
    run.end().await;
}

/// The watch as a controller runs it, over the directory's own watch on the
/// real clock: a replica under a shared lease rests, and a rename over its
/// file wakes it. It follows, so it applies nothing.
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
