//! A file beside an audit: the looks of the replica that leads, the take
//! of one that followed, and the moves of the file that end the audit.

use super::{
    shared_lease::{shown, standby},
    *,
};

/// `bed` follows a leader that applied `file` and then took an audit of
/// `audited`: the audit's generation, as a stream that begins now brings
/// it.
fn follow_audit(bed: &Bed, file: &[u8], audited: &str) {
    let leader = super::bed(b"");
    let applied = leader.generations.apply(file.to_vec(), Format::Yaml);
    applied.expect("a document that runs");
    let ran = leader.generations.audit_now(audited);
    ran.expect("the audit runs");
    let told = leader.generations.standing_sent().expect("it stands");
    let following = bed.generations.following(&told);
    following
        .and_then(|following| following.land(None))
        .expect("above no generation");
}

/// Whether the bed's status says that the running document is an audit's.
fn audited(bed: &Bed) -> bool {
    bed.generations.status().expect("a source").audit
}

/// A replica that leads over `document` and took an audit of
/// [`RANDOM`]: generation 2, entered beside the file.
fn leader_under_an_audit(document: &[u8]) -> (Bed, SpecFile, Elector) {
    let (bed, file, mut elector) = standby(document);
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 1, "the start's document, at the take");
    let ran = bed.generations.audit_now(RANDOM);
    assert_eq!(ran.map(|ran| ran.0), Ok(2));
    assert!(audited(&bed));
    (bed, file, elector)
}

/// The look of the replica that leads ends no audit. Its file's document
/// stood before the audit entered, so the file is the same state at every
/// look.
#[test]
fn a_leaders_look_at_its_unmoved_file_ends_no_audit() {
    let (bed, mut file, _elector) = leader_under_an_audit(LEAST_LOAD.as_bytes());
    for _ in 0..3 {
        assert_eq!(file.poll(), Look::Same, "the file never moved");
    }
    assert_eq!((bed.generation(), bed.rejected()), (2, 0));
    assert!(audited(&bed));
}

/// Nor does its look behind a take: the file's document stood on the
/// replica before the audit, so no take reads the file again.
#[test]
fn a_leaders_look_behind_a_take_ends_no_audit() {
    let (bed, mut file, mut elector) = leader_under_an_audit(LEAST_LOAD.as_bytes());
    // Deposed, and back by a take: the file never moved.
    assert!(elector.release().expect("a release"), "it held the lease");
    assert_eq!(file.poll(), Look::Same, "nothing new to show");
    elector.tick(Instant::now()).expect("a take again");
    assert_eq!(bed.generations.takes(), 2);
    assert_eq!(
        file.poll(),
        Look::Same,
        "its document stood before the audit"
    );
    assert_eq!((bed.generation(), bed.rejected()), (2, 0));
    assert!(audited(&bed));
}

/// A take-over ends no audit. A replica that starts while an audit stands
/// follows the audit's generation, and says the audit. Its file holds the
/// audit's base, so its take reads no file, and the audit stands on with
/// nothing refused. So too where the file states a number below the
/// audit's: no stale number is told of a file nobody moved.
#[test]
fn a_replica_that_started_under_an_audit_keeps_it_at_its_take() {
    for document in [LEAST_LOAD.as_bytes().to_vec(), with_line(LEAST_LOAD, 1)] {
        let (bed, mut file, mut elector) = standby(&document);
        follow_audit(&bed, &document, RANDOM);
        assert_eq!(bed.generation(), 2);
        assert!(audited(&bed), "a standby says the audit it follows");
        elector.tick(Instant::now()).expect("a take");
        assert_eq!(file.poll(), Look::Same, "the file holds the audit's base");
        assert_eq!((bed.generation(), bed.rejected()), (2, 0));
        assert!(audited(&bed), "the audit stands through the take-over");
    }
}

/// The same bytes written again end an audit at the look of the replica
/// that leads, and at no other. A replica that follows holds that file as
/// stood by the audit's base: its showing changes no status line and no
/// count, and its take keeps the audit. Once it leads, its file's next
/// move is read as a leader's is: the same bytes are the next generation,
/// and the audit ends.
#[test]
fn the_same_bytes_written_again_end_an_audit_at_its_leaders_look_alone() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow_audit(&bed, LEAST_LOAD.as_bytes(), RANDOM);
    let said = bed.generations.status();
    shown(&bed, &mut file, LEAST_LOAD.as_bytes());
    assert_eq!(bed.generations.status(), said, "no status line changed");
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(file.poll(), Look::Same, "shown beside the audit: its base");
    assert!(audited(&bed));

    replace(&bed.path, LEAST_LOAD.as_bytes());
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(3)));
    assert!(!audited(&bed), "the file's document, and no audit");
    assert_eq!(bed.answered().2, LEAST_LOAD.as_bytes());
}

/// Two moves of the file end an audit through a take-over: a changed
/// spec, and the audit's base under a number above the audit's. Shown to
/// a replica that follows, neither stood there: it is the newer word.
/// The replica's take reads the file and applies it, and the audit ends.
#[test]
fn a_changed_file_and_a_number_above_the_audits_end_it_through_a_take_over() {
    let moves = [(bound_to(1).into_bytes(), 3), (with_line(LEAST_LOAD, 9), 9)];
    for (moved, number) in moves {
        let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
        follow_audit(&bed, LEAST_LOAD.as_bytes(), RANDOM);
        shown(&bed, &mut file, &moved);
        assert!(audited(&bed), "a showing ends nothing");
        elector.tick(Instant::now()).expect("a take");
        assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(number)));
        assert!(!audited(&bed), "the audit ended");
        assert_eq!(bed.answered().2, moved);
    }
}

/// An audit takes the next number, which no line of the file knows. A
/// file that then claims that number is refused as changed under its
/// line, with the audit kept: at its leader's look, told once, and by a
/// replica that follows at its take alone. An operator writes no
/// `generation` line, or a number above the audit's.
#[test]
fn a_file_that_claims_the_audits_number_is_refused_as_changed_under_its_line() {
    let claims = with_line(LEAST_LOAD, 2);
    let changed = |refused: Result<ApplyOutcome, SpecRejected>| {
        assert!(
            matches!(
                refused,
                Err(SpecRejected::ChangedUnderItsLine { generation: 2, .. })
            ),
            "{refused:?}"
        );
    };

    let (bed, mut file, _elector) = leader_under_an_audit(LEAST_LOAD.as_bytes());
    replace(&bed.path, &claims);
    changed(settle(&mut file));
    assert_eq!((bed.generation(), bed.rejected()), (2, 1));
    assert!(audited(&bed));
    assert_eq!(file.poll(), Look::Same, "told once");
    // A number above the audit's is the file's next word.
    replace(&bed.path, &with_line(LEAST_LOAD, 3));
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(3)));
    assert!(!audited(&bed));

    // Shown to a replica that follows, it is no document that stood:
    // nothing is said of it, and the take tells it.
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow_audit(&bed, LEAST_LOAD.as_bytes(), RANDOM);
    shown(&bed, &mut file, &claims);
    elector.tick(Instant::now()).expect("a take");
    changed(settle(&mut file));
    assert_eq!((bed.generation(), bed.rejected()), (2, 1));
    assert!(audited(&bed));
}

/// An audit is on no file: a replica that starts reads its file, and
/// knows of no audit.
#[test]
fn a_start_reads_its_file_and_knows_of_no_audit() {
    let first = bed(LEAST_LOAD.as_bytes());
    let _watch = first.start();
    let ran = first.generations.audit_now(RANDOM);
    assert_eq!(ran.map(|ran| ran.0), Ok(2));
    assert!(audited(&first));
    // The replica starts again, over the file as it stands.
    let again = bed(b"");
    assert_eq!(again.start_on(&first.path), Ok(1));
    assert!(!audited(&again));
    assert_eq!(again.answered().2, LEAST_LOAD.as_bytes());
}

/// A file that turns to another state whose read fails, and back to the
/// state read before the audit, is read again: no state stood read behind
/// the read that failed. Its document is the file's next one, and it ends
/// the audit, as the same bytes written again do. The looks are the
/// case's own: a link that turns back names a file of the same identity.
#[test]
fn a_file_turned_back_behind_a_read_that_failed_ends_an_audit() {
    let (bed, mut file, _elector) = leader_under_an_audit(LEAST_LOAD.as_bytes());
    let base = look(&bed.path);
    replace(&bed.path, RANDOM.as_bytes());
    let other = look(&bed.path);
    assert_ne!(base, other);
    let at = |seen: &Seen| {
        let seen = seen.clone();
        move |_: &Path| seen.clone()
    };

    assert_eq!(
        file.poll_reading(at(&other), failing(NO_DESCRIPTOR)),
        Look::Settling
    );
    assert_eq!(
        file.poll_reading(at(&other), failing(NO_DESCRIPTOR)),
        unread(NO_DESCRIPTOR)
    );
    assert_eq!((bed.generation(), bed.rejected()), (2, 1));
    assert!(audited(&bed), "nothing was read");

    let stood = |_: &Identity| Some(Ok(LEAST_LOAD.as_bytes().to_vec()));
    assert_eq!(file.poll_reading(at(&base), stood), Look::Settling);
    assert_eq!(
        file.poll_reading(at(&base), stood),
        Look::Read(Ok(ApplyOutcome::Generation(3)))
    );
    assert!(!audited(&bed), "the file's next document ends the audit");
}
