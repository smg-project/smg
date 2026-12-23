use super::{
    shared_lease::{shown, standby},
    *,
};
use crate::service::proto;

const AUDITED_LEAST_LOAD: &str = "\
apiVersion: smg.policy/v1
generation: 2
profiles:
  default:
    filter: [healthy]
    score: [least-load]
    pick: best
  audit/default:
    filter: [healthy]
    pick: random
bindings:
  - profile: default
    shadow: audit/default
";

fn audited_event() -> proto::GenerationEvent {
    let spec: PolicySpec = serde_yaml::from_str(AUDITED_LEAST_LOAD).expect("valid audit fixture");
    let digest = spec.digest().expect("digest").to_string();
    proto::GenerationEvent {
        status: Some(proto::SpecStatus {
            generation: 2,
            digest: digest.clone(),
            applied_unix_micros: 1_700_000_000_000_000,
            mode: proto::ApplyMode::Audit.into(),
            ..proto::SpecStatus::default()
        }),
        document: Some(proto::SpecPush {
            generation: 2,
            digest,
            document: AUDITED_LEAST_LOAD.as_bytes().to_vec(),
            format: Format::Yaml.as_str().to_owned(),
            needs: None,
        }),
    }
}

fn follow_audit(bed: &Bed) {
    let told = audited_event();
    bed.generations
        .following(&told)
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
        follow_audit(&bed);
        assert_eq!(bed.generation(), 2);
        assert!(audited(&bed), "a standby says the audit it follows");
        assert_eq!(
            bed.generations.read(0).expect("held").mode,
            proto::ApplyMode::Audit as i32
        );
        assert_eq!(
            bed.generations
                .standing_sent()
                .expect("held")
                .status
                .expect("status")
                .mode,
            proto::ApplyMode::Audit as i32
        );
        elector.tick(Instant::now()).expect("a take");
        assert_eq!(file.poll(), Look::Same, "the file holds the audit's base");
        assert_eq!((bed.generation(), bed.rejected()), (2, 0));
        assert!(audited(&bed), "the audit stands through the take-over");
        assert_eq!(
            bed.generations.read(0).expect("held").mode,
            proto::ApplyMode::Audit as i32
        );
        assert_eq!(
            bed.generations
                .standing_sent()
                .expect("held")
                .status
                .expect("status")
                .mode,
            proto::ApplyMode::Audit as i32
        );
    }
}

#[test]
fn the_same_bytes_written_again_end_an_audit_at_its_leaders_look_alone() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow_audit(&bed);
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
        follow_audit(&bed);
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
    follow_audit(&bed);
    shown(&bed, &mut file, &claims);
    elector.tick(Instant::now()).expect("a take");
    changed(settle(&mut file));
    assert_eq!((bed.generation(), bed.rejected()), (2, 1));
    assert!(audited(&bed));
}
