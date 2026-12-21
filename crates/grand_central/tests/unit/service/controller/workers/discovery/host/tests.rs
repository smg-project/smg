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
