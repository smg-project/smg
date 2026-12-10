//! A controller's watch under a shared lease. It rests under its
//! directory's notices, and the role channel wakes it when the replica
//! starts to lead. On a held clock the notices are the case's own; the last
//! case runs the directory's own watch on the real clock.

use super::{
    notices::{until, ByHandRun, Watched, SETTLE},
    shared_lease::{bed_under, follow, standby},
    *,
};

/// A watch of `file` with a case's own notices beside the role channel.
fn run_with_role(file: SpecFile, led: watch::Receiver<Option<u64>>) -> ByHandRun {
    ByHandRun::running(file, true, |by_hand| WithRole::of(by_hand, led))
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
/// door. When the role channel says the replica leads, the watch looks
/// again and the file is applied. The take alone wakes nothing: the watch
/// waits for the channel.
#[tokio::test(start_paused = true)]
async fn a_role_that_turns_to_lead_wakes_the_look_that_applies_a_shown_file() {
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

    elector.tick(Instant::now()).expect("a take");
    sleep(5 * POLL).await;
    assert_eq!(run.seen().len(), 5, "at rest until the channel says so");
    assert_eq!(bed.generation(), 1);

    told.send_replace(Some(1));
    sleep(5 * POLL / 2).await;
    assert_eq!(bed.generation(), 2, "applied as a leader's file is");
    assert_eq!(bed.answered().2, RANDOM.as_bytes());
    assert_eq!(
        run.seen().len(),
        8,
        "the look that settles it, and the read"
    );

    sleep(20 * POLL).await;
    assert_eq!(run.seen().len(), 8, "and then the rest");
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
