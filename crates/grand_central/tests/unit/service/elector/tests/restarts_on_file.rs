//! A change of leader over the lease file a controller elects on, as the
//! pages promise it for a restart, a clean shutdown and a lost file.
#![cfg(feature = "controller")]

use std::path::Path;

use super::*;

fn on_file(path: &Path, identity: &str) -> Elector {
    Elector::on_file(FileLease::new(path), identity.to_owned(), settings()).expect("valid settings")
}

fn lease_directory() -> tempfile::TempDir {
    tempfile::tempdir().expect("a lease directory")
}

fn taken_term(outcome: TickOutcome) -> u64 {
    match outcome {
        TickOutcome::Acquired { term } => term,
        other => panic!("expected a take, got {other:?}"),
    }
}

#[test]
fn a_restart_after_its_own_release_leads_at_its_first_look_above_the_old_term() {
    let dir = lease_directory();
    let path = dir.path().join("lease");
    let t0 = Instant::now() + AHEAD;
    let mut first_run = on_file(&path, "a@host:1");
    first_run.lead_at(t0);
    let old_term = first_run.fence().term();
    assert!(first_run.release().expect("the release at shutdown"));
    drop(first_run);

    let mut again = on_file(&path, "a@host:1");
    let look = t0 + S / 10;
    let term = taken_term(again.tick(look).expect("the first look"));
    assert!(term > old_term, "{term} after {old_term}");
    assert_eq!(again.fence().leader_term(look), Some(term));
}

#[test]
fn a_restart_without_its_release_waits_out_its_earlier_runs_lease() {
    let dir = lease_directory();
    let path = dir.path().join("lease");
    let t0 = Instant::now() + AHEAD;
    let mut killed = on_file(&path, "a@host:1");
    killed.lead_at(t0);
    let old_term = killed.fence().term();
    drop(killed);

    let mut again = on_file(&path, "a@host:1");
    let first_sight = t0 + S / 10;
    assert!(matches!(
        again.tick(first_sight).expect("the first look"),
        TickOutcome::Following { .. }
    ));
    assert!(matches!(
        again
            .tick(first_sight + 3 * S - Duration::from_micros(1))
            .expect("a look inside the duration"),
        TickOutcome::Following { .. }
    ));
    let term = taken_term(again.tick(first_sight + 3 * S).expect("the take"));
    assert!(term > old_term, "{term} after {old_term}");
}

#[test]
fn a_standby_on_the_file_takes_a_clean_shutdowns_release_at_its_next_look() {
    let dir = lease_directory();
    let path = dir.path().join("lease");
    let t0 = Instant::now() + AHEAD;
    let mut leader = on_file(&path, "a@host:1");
    let mut standby = on_file(&path, "b@host:2");
    leader.lead_at(t0);
    assert!(matches!(
        standby.tick(t0).expect("follow"),
        TickOutcome::Following { .. }
    ));
    let old_term = leader.fence().term();
    assert!(leader.release().expect("the release at shutdown"));
    assert_eq!(leader.fence().leader_term(t0), None);

    let look = t0 + S;
    let term = taken_term(standby.tick(look).expect("the next look"));
    assert!(term > old_term, "{term} after {old_term}");
    assert_eq!(standby.fence().leader_term(look), Some(term));
}

#[test]
fn a_lease_file_deleted_while_every_replica_is_down_repeats_no_term() {
    let dir = lease_directory();
    let path = dir.path().join("lease");
    let t0 = Instant::now() + AHEAD;
    let mut first_run = on_file(&path, "a@host:1");
    first_run.lead_at(t0);
    let old_term = first_run.fence().term();
    assert!(first_run.release().expect("the release at shutdown"));
    drop(first_run);
    std::fs::remove_file(&path).expect("the lease file is deleted");

    let mut next = on_file(&path, "b@host:2");
    let look = t0 + S;
    let term = taken_term(next.tick(look).expect("the take of no record"));
    assert!(term > old_term, "{term} after {old_term}");
    assert_eq!(
        next.fence().leader_term(look),
        None,
        "a take of no record leads a renew deadline later"
    );
}
