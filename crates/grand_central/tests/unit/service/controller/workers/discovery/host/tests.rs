use std::{collections::BTreeMap, error::Error};

use serde_json::to_value;
use smg_service_discovery::{testing::RecordedJobs, DISCOVERY_PROVIDER_LABEL};
use smg_worker::registry::WorkerRegistry;

use super::*;
use crate::{
    service::controller::workers::worker_objects::WorkerObjects,
    store::{MemoryStore, WorkerFacts},
};

const URL: &str = "http://worker:8000";
const CALLED: &str = "http://called:8000";

fn a_laid_row() -> (WorkerObjects, Option<WorkerId>) {
    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    let facts = |url: &str, labels| WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        models: vec!["m".to_owned()],
        dp_size: 1,
        labels,
        ..WorkerFacts::default()
    };
    let label = BTreeMap::from([(DISCOVERY_PROVIDER_LABEL.to_owned(), "file".to_owned())]);
    let called = facts(CALLED, label);
    let objects = workers.objects();
    assert!(objects
        .upsert(&store, called, Registrant::Control)
        .is_some());
    let found = Registrant::provider(DISCOVERY, URL).ok();
    let written =
        found.and_then(|maker| objects.upsert(&store, facts(URL, BTreeMap::new()), maker));
    let object = written.and_then(|written| objects.object(written.id()));
    (workers, object)
}

fn no_rows() -> Arc<Objects<Members>> {
    Arc::new(Objects::new(Arc::new(WorkerRegistry::new())))
}

#[test]
fn the_host_lists_the_objects_of_the_rows_the_provider_made() {
    let (workers, id) = a_laid_row();
    let host = Host::new(workers.holder(), None);
    let actual: Vec<_> = host
        .workers()
        .into_iter()
        .map(|(id, worker)| (id, worker.url().to_owned()))
        .collect();
    assert_eq!(actual, [(id.expect("the laid row"), URL.to_owned())]);
}

#[test]
fn a_worker_owed_a_registration_is_refreshed_once_matching_id_is_free_while_row_stays_listed() {
    let (workers, id) = a_laid_row();
    let host = Host::new(workers.holder(), None);
    let listed = |host: &Host| -> Vec<_> { host.workers().into_iter().map(|(id, _)| id).collect() };
    let id = id.expect("the laid row");
    let standing = std::slice::from_ref(&id);
    let key = Endpoint::parse_with_rank(URL).expect("valid url").0.key();
    assert!(host.owed().owe(URL, None));
    assert_eq!(listed(&host), standing, "no queue stands");
    assert!(!host.take_refresh(&key, "pod-1"), "no queue stands");
    let jobs = Arc::new(RecordedJobs::default());
    assert!(host.set_jobs(jobs.clone()));
    jobs.hold_for_another_job(URL);
    assert_eq!(listed(&host), standing, "a job holds the address");
    assert!(!host.take_refresh(&key, "pod-1"), "a job holds the address");
    assert!(!host.owed().answer(URL), "no pass took the refresh");
    jobs.release(URL);
    assert_eq!(listed(&host), standing, "owed worker stays visible");
    assert!(host.take_refresh(&key, "pod-1"), "free pass takes refresh");
    assert!(
        !host.take_refresh(&key, "pod-1"),
        "one pass takes the refresh"
    );
    assert!(host.owed().answer(URL), "that pass asks its registration");
    assert!(!host.owed().answer(URL), "and one registration answers it");
    assert!(host.owed().owe(URL, Some("pod-1")));
    assert!(
        !host.take_refresh(&key, "pod-2"),
        "mismatched standing id drops stale owed mark"
    );
    assert!(
        !host.take_refresh(&key, "pod-1"),
        "stale owed mark was dropped"
    );
    assert!(host.owed().owe(URL, Some("pod-1")));
    assert!(
        host.take_refresh(&key, "pod-1"),
        "matching standing id takes owed mark"
    );
    assert!(host.owed().answer(URL));
    assert!(!host.owed().owe("", None), "an address the parser refuses");
}

#[test]
fn a_laid_object_has_its_origin_and_an_unknown_id_has_none() {
    let (workers, id) = a_laid_row();
    let host = Host::new(workers.holder(), None);
    assert_eq!(
        host.origin_of(&id.expect("the laid row")),
        Some(WorkerOrigin::Local)
    );
    assert_eq!(host.origin_of(&WorkerId::new()), None);
}

#[test]
fn the_host_stamps_its_credential_and_nothing_else() -> Result<(), Box<dyn Error>> {
    for key in [Some("discovery-key"), None] {
        let host = Host::new(no_rows(), key.map(Credential::for_test));
        let mut spec = WorkerSpec::new(URL);
        spec.api_key = Some("old-key".to_owned());
        spec.max_connection_attempts = 23;
        spec.labels.insert("role".to_owned(), "worker".to_owned());
        let before = to_value(&spec)?;
        host.stamp(&mut spec);
        assert_eq!(spec.api_key.as_deref(), key);
        assert_eq!(spec.max_connection_attempts, 23);
        assert_eq!(to_value(&spec)?, before);
    }
    Ok(())
}

#[test]
fn the_host_has_no_queue_until_one_is_set_and_keeps_the_first() {
    let host = Host::new(no_rows(), None);
    let first: Arc<dyn WorkerJobs> = Arc::new(RecordedJobs::default());
    let second = Arc::new(RecordedJobs::default());
    assert!(host.jobs().is_none());
    assert!(host.set_jobs(Arc::clone(&first)));
    assert!(!host.set_jobs(second));
    assert!(Arc::ptr_eq(&host.jobs().expect("standing queue"), &first));
}

#[test]
fn an_owed_mark_is_retired_once_its_last_matching_row_is_gone_and_kept_while_draining() {
    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    let objects = workers.objects();
    let maker = Registrant::provider(DISCOVERY, URL).expect("discovery registrant");
    let rank = |rank: u16, id: &str| WorkerFacts {
        key: format!("{URL}@{rank}"),
        engine: URL.to_owned(),
        models: vec!["m".to_owned()],
        dp_size: 2,
        dp_rank: rank,
        labels: BTreeMap::from([(DISCOVERY_ID_LABEL.to_owned(), id.to_owned())]),
        ..WorkerFacts::default()
    };
    let row0 = objects
        .upsert(&store, rank(0, "pod-a"), maker.clone())
        .expect("rank 0");
    let row1 = objects
        .upsert(&store, rank(1, "pod-a"), maker.clone())
        .expect("rank 1");
    let host = Host::new(workers.holder(), None);
    let key = Endpoint::parse_with_rank(URL).expect("valid url").0.key();
    assert!(host.owed().owe(URL, Some("pod-a")));

    let _ = host.workers();
    assert!(
        host.owed().0.lock().owed.contains_key(&key),
        "mark must stay while worker stands"
    );

    let rev_of = |id| {
        objects
            .standing(&objects.object(id).expect("object"))
            .expect("standing")
            .revision
    };

    let rev0 = rev_of(row0.id());
    assert!(objects.remove(&store, row0.id(), rev0).is_some());
    let _ = host.workers();
    assert!(
        host.owed().0.lock().owed.contains_key(&key),
        "mark must stay while another rank of the same instance still stands"
    );

    let rev1 = rev_of(row1.id());
    assert!(objects.drain_row(&store, row1.id(), rev1));
    let _ = host.workers();
    assert!(
        host.owed().0.lock().owed.contains_key(&key),
        "mark must stay while sole remaining rank is draining"
    );

    let rev1 = rev_of(row1.id());
    assert!(objects.remove(&store, row1.id(), rev1).is_some());
    let _ = host.workers();
    assert!(
        host.owed().0.lock().owed.is_empty(),
        "mark must be retired once the worker's last row is gone"
    );

    let row_b = objects
        .upsert(&store, rank(0, "pod-b"), maker)
        .expect("pod-b");
    assert!(host.owed().owe(URL, Some("pod-a")));
    let _ = host.workers();
    assert!(
        host.owed().0.lock().owed.is_empty(),
        "stale mark for pod-a must retire when only pod-b stands"
    );
    assert!(host.owed().owe(URL, Some("pod-b")));
    let _ = host.workers();
    assert!(
        host.owed().0.lock().owed.contains_key(&key),
        "mark for standing pod-b must be kept"
    );
    let rev_b = rev_of(row_b.id());
    assert!(objects.remove(&store, row_b.id(), rev_b).is_some());
}

#[test]
fn retain_standing_waits_for_in_flight_replacement_before_pruning_mark() {
    use std::{
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    use crate::store::MembershipChange;

    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    let objects = workers.holder();
    let maker = Registrant::provider(DISCOVERY, URL).expect("discovery registrant");
    let facts = |incarnation: u64, model: &str| WorkerFacts {
        key: URL.to_owned(),
        engine: URL.to_owned(),
        incarnation,
        models: vec![model.to_owned()],
        dp_size: 1,
        labels: BTreeMap::from([(DISCOVERY_ID_LABEL.to_owned(), "pod-a".to_owned())]),
        ..WorkerFacts::default()
    };
    let initial = objects
        .upsert(&store, facts(0, "m1"), maker.clone())
        .expect("initial row");
    let reg_id = objects.object(initial.id()).expect("initial object");
    let host = Host::new(Arc::clone(&objects), None);
    let key = Endpoint::parse_with_rank(URL).expect("valid url").0.key();
    assert!(host.owed().owe(URL, Some("pod-a")));

    let staged = objects.lock_staged_for_test();
    let store_rep = Arc::clone(&store);
    let objects_rep = Arc::clone(&objects);
    let maker_rep = maker;
    let replace = thread::spawn(move || objects_rep.upsert(&store_rep, facts(1, "m2"), maker_rep));

    let deadline = Instant::now() + Duration::from_secs(5);
    while objects.remainder(&reg_id).is_some() {
        assert!(
            Instant::now() < deadline,
            "replacement did not enter the held.leave..replace window"
        );
        thread::yield_now();
    }
    assert!(
        objects.registry().get(&reg_id).is_some(),
        "old registry entry still stands during replacement hand-off"
    );

    let (started_tx, started_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let owed_sweep = host.owed();
    let objects_sweep = Arc::clone(&objects);
    let sweep = thread::spawn(move || {
        let _ = started_tx.send(());
        owed_sweep.retain_standing(&objects_sweep);
        let _ = done_tx.send(());
    });
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("sweep thread must start");
    let finished_mid_replacement = done_rx.recv_timeout(Duration::from_millis(50)).is_ok();

    drop(staged);
    let replaced = replace.join().expect("replacement thread");
    assert!(
        matches!(replaced, Some(MembershipChange::Replaced { .. })),
        "expected Replaced write, got {replaced:?}"
    );
    sweep.join().expect("sweep thread");

    assert!(
        host.owed().0.lock().owed.contains_key(&key),
        "in-flight model replacement preserving discovery id must not lose owed refresh mark"
    );
    assert!(
        !finished_mid_replacement,
        "retain_standing must wait for the holder's mutation lock during replacement"
    );
}

#[test]
fn an_asked_mark_is_pruned_once_its_last_discovery_row_disappears() {
    const OTHER_URL: &str = "http://worker-other:8000";

    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    let objects = workers.holder();
    let maker = Registrant::provider(DISCOVERY, URL).expect("discovery registrant");
    let other_maker = Registrant::provider(DISCOVERY, OTHER_URL).expect("other registrant");
    let rank = |rank: u16, id: &str| WorkerFacts {
        key: format!("{URL}@{rank}"),
        engine: URL.to_owned(),
        models: vec!["m".to_owned()],
        dp_size: 2,
        dp_rank: rank,
        labels: BTreeMap::from([(DISCOVERY_ID_LABEL.to_owned(), id.to_owned())]),
        ..WorkerFacts::default()
    };
    let other_facts = WorkerFacts {
        key: OTHER_URL.to_owned(),
        engine: OTHER_URL.to_owned(),
        models: vec!["m".to_owned()],
        dp_size: 1,
        labels: BTreeMap::from([(DISCOVERY_ID_LABEL.to_owned(), "pod-other".to_owned())]),
        ..WorkerFacts::default()
    };
    let row0 = objects
        .upsert(&store, rank(0, "pod-a"), maker.clone())
        .expect("rank 0");
    let row1 = objects
        .upsert(&store, rank(1, "pod-a"), maker.clone())
        .expect("rank 1");
    let _other = objects
        .upsert(&store, other_facts, other_maker)
        .expect("other row");

    let host = Host::new(Arc::clone(&objects), None);
    let jobs = Arc::new(RecordedJobs::default());
    assert!(host.set_jobs(jobs));
    let key = Endpoint::parse_with_rank(URL).expect("valid url").0.key();
    let other_key = Endpoint::parse_with_rank(OTHER_URL)
        .expect("valid other url")
        .0
        .key();

    assert!(host.owed().owe(URL, Some("pod-a")));
    assert!(host.take_refresh(&key, "pod-a"));
    assert!(host.owed().owe(OTHER_URL, Some("pod-other")));
    assert!(host.take_refresh(&other_key, "pod-other"));
    assert!(
        host.owed().0.lock().owed.is_empty(),
        "both refresh marks moved from owed to asked"
    );
    assert!(host.owed().0.lock().asked.contains(&key));
    assert!(host.owed().0.lock().asked.contains(&other_key));

    let rev_of = |id| {
        objects
            .standing(&objects.object(id).expect("object"))
            .expect("standing")
            .revision
    };

    let rev0 = rev_of(row0.id());
    assert!(objects.remove(&store, row0.id(), rev0).is_some());
    host.owed().retain_standing_for(&objects, URL);
    let _ = host.workers();
    assert!(
        host.owed().0.lock().asked.contains(&key),
        "asked mark must stay while another rank still stands"
    );

    let rev1 = rev_of(row1.id());
    assert!(objects.drain_row(&store, row1.id(), rev1));
    host.owed().retain_standing_for(&objects, URL);
    let _ = host.workers();
    assert!(
        host.owed().0.lock().asked.contains(&key),
        "asked mark must stay while sole remaining rank is draining"
    );

    let rev1 = rev_of(row1.id());
    assert!(objects.remove(&store, row1.id(), rev1).is_some());
    host.owed().retain_standing_for(&objects, URL);
    assert!(
        !host.owed().0.lock().asked.contains(&key),
        "retain_standing_for must prune asked mark once the last discovery row disappears"
    );
    assert!(
        !host.owed().answer(URL),
        "pruned asked mark must not set behind_a_return for a later Add"
    );
    assert!(
        host.owed().0.lock().asked.contains(&other_key),
        "unrelated standing endpoint's asked mark must stay"
    );

    let row_again = objects
        .upsert(&store, rank(0, "pod-a"), maker)
        .expect("re-inserted row");
    assert!(host.owed().owe(URL, Some("pod-a")));
    assert!(host.take_refresh(&key, "pod-a"));
    assert!(host.owed().0.lock().asked.contains(&key));
    let rev_again = rev_of(row_again.id());
    assert!(objects.remove(&store, row_again.id(), rev_again).is_some());
    let _ = host.workers();
    assert!(
        !host.owed().0.lock().asked.contains(&key),
        "retain_standing (host.workers) must prune asked mark once the last discovery row disappears"
    );
    assert!(!host.owed().answer(URL));
    assert!(host.owed().0.lock().asked.contains(&other_key));
}
