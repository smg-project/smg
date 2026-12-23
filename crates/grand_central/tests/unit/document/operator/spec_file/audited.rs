use super::{
    shared_lease::{shown, standby},
    *,
};
use crate::document::operator::spec_store::SpecStore;

fn follow_audit(bed: &Bed, file: &[u8], audited: &str) {
    let dir = tempfile::tempdir().expect("tempdir");
    let leader = super::bed(b"");
    let opened = SpecStore::open(dir.path().to_owned()).expect("spec store opens");
    leader.generations.bind_store(opened).expect("binds");
    leader
        .generations
        .enforce("", file.to_vec(), Format::Yaml)
        .expect("no guard")
        .ran
        .expect("a document that runs");
    leader
        .generations
        .audit("", audited.into(), Format::Yaml)
        .expect("no guard")
        .ran
        .expect("the audit runs");
    let told = leader.generations.standing_sent().expect("it stands");
    let following = bed.generations.following(&told);
    following
        .and_then(|following| following.land(None))
        .expect("above no generation");
}

fn audited(bed: &Bed) -> bool {
    bed.generations.status().expect("a source").audit
}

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

    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow_audit(&bed, LEAST_LOAD.as_bytes(), RANDOM);
    shown(&bed, &mut file, &claims);
    elector.tick(Instant::now()).expect("a take");
    changed(settle(&mut file));
    assert_eq!((bed.generation(), bed.rejected()), (2, 1));
    assert!(audited(&bed));
}
