use super::*;

/// The double refuses an addition as the job port says a host's queue
/// does: under a registration of the address, and under no other job.
#[tokio::test]
async fn an_addition_is_refused_under_a_registration_alone() {
    let (_host, jobs) = TestHost::recording();
    let url = "http://10.0.0.1:8080";

    jobs.hold_for_another_job(url);
    assert!(jobs.job_in_flight(url));
    let taken = jobs
        .add_worker(
            WorkerSpec::new(url),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await;
    assert_eq!(taken, Ok(true));
    assert!(jobs.refused().is_empty());

    jobs.hold(url);
    let refused = jobs
        .add_worker(
            WorkerSpec::new(url),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await;
    assert_eq!(refused, Ok(false));
    assert_eq!(jobs.refused(), [url]);
    assert_eq!(jobs.queued().len(), 1, "a refused addition is not queued");
}

#[tokio::test]
async fn delayed_create_only_registration_preserves_manual_worker_at_release() {
    let (host, jobs) = TestHost::applying();
    let url = "https://10.0.0.9:8443";

    jobs.register_at_release(url);
    let mut discovery_spec = WorkerSpec::new(url);
    discovery_spec
        .labels
        .insert("source".to_string(), "discovery".to_string());
    assert_eq!(
        jobs.add_worker(
            discovery_spec,
            WorkerRegistrationMode::CreateOnly,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    assert!(host.registry.get_by_url(url).is_none());

    // Manual operator claims the URL while the CreateOnly discovery job is delayed.
    let mut manual_spec = WorkerSpec::new(url);
    manual_spec
        .labels
        .insert("source".to_string(), "manual".to_string());
    host.registry
        .register(Arc::new(BasicWorkerBuilder::from_spec(manual_spec).build()))
        .expect("manual worker registers");

    // Releasing the delayed CreateOnly job must NOT overwrite the manual worker.
    jobs.release(url);
    let kept = host.registry.get_by_url(url).expect("worker present");
    assert_eq!(
        kept.metadata()
            .spec
            .labels
            .get("source")
            .map(String::as_str),
        Some("manual"),
        "delayed CreateOnly job must not overwrite a worker registered before release"
    );
}
