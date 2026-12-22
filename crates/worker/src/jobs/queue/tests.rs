use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

use super::*;
use crate::{
    jobs::{WorkerJob, WorkerJobs, WorkerRegistrationMode},
    worker::WorkerSpec,
};

#[derive(Clone, Debug)]
enum Work {
    Other(&'static str),
    Removal(&'static str),
}

impl QueueJob for Work {
    const REGISTRATION_TYPE: &'static str = "Other";

    fn job_type(&self) -> &'static str {
        match self {
            Self::Other(_) => "Other",
            Self::Removal(_) => "Removal",
        }
    }

    fn key(&self) -> &str {
        "one-key"
    }

    fn shown_key(_job_type: &str, key: &str) -> String {
        key.to_string()
    }

    fn is_removal(&self) -> bool {
        matches!(self, Self::Removal(_))
    }

    fn merge_removals(held: Self, newer: Self) -> Result<Self, (Self, Self)> {
        Err((held, newer))
    }
}

struct Script<J: QueueJob> {
    started: mpsc::UnboundedSender<J>,
    hold: Mutex<Option<oneshot::Receiver<()>>>,
    fail: bool,
    failures: Mutex<Vec<Option<String>>>,
    queue: OnceLock<Weak<JobQueue<Self>>>,
}

#[async_trait]
impl<J: QueueJob> JobHost for Script<J> {
    type Job = J;
    const NAME: &'static str = "Script";

    async fn execute(self: &Arc<Self>, job: &J, _run: &JobRun<'_>) -> Result<String, String> {
        let hold = self.hold.lock().unwrap().take();
        self.started.send(job.clone()).unwrap();
        if let Some(hold) = hold {
            hold.await.unwrap();
        }
        if self.fail {
            Err("job refused".to_string())
        } else {
            Ok("job done".to_string())
        }
    }

    fn failed(&self, job: &J) {
        let status = self
            .queue
            .get()
            .and_then(Weak::upgrade)
            .and_then(|queue| queue.get_status(job.key()))
            .map(|status| status.status);
        self.failures.lock().unwrap().push(status);
    }
}

struct ScriptQueue<J: QueueJob> {
    host: Arc<Script<J>>,
    queue: Arc<JobQueue<Script<J>>>,
    started: mpsc::UnboundedReceiver<J>,
    release: oneshot::Sender<()>,
}

impl<J: QueueJob> ScriptQueue<J> {
    fn new(fail: bool) -> Self {
        let (events, started) = mpsc::unbounded_channel();
        let (release, hold) = oneshot::channel();
        let host = Arc::new(Script {
            started: events,
            hold: Mutex::new(Some(hold)),
            fail,
            failures: Mutex::default(),
            queue: OnceLock::new(),
        });
        let queue = JobQueue::new(
            JobQueueConfig {
                queue_capacity: 1,
                ..JobQueueConfig::default()
            },
            Arc::downgrade(&host),
        );
        assert!(host.queue.set(Arc::downgrade(&queue)).is_ok());
        Self {
            host,
            queue,
            started,
            release,
        }
    }
}

async fn next<J>(started: &mut mpsc::UnboundedReceiver<J>) -> J {
    tokio::time::timeout(Duration::from_secs(1), started.recv())
        .await
        .expect("the job starts")
        .expect("the host sent a job")
}

#[tokio::test(start_paused = true)]
async fn a_second_job_of_one_key_waits_its_turn() {
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = ScriptQueue::new(false);
    assert_eq!(queue.submit_or_defer(Work::Other("first")).await, Ok(true));
    assert!(matches!(next(&mut started).await, Work::Other("first")));
    assert_eq!(queue.submit_or_defer(Work::Other("next")).await, Ok(false));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), started.recv())
            .await
            .is_err()
    );
    release.send(()).unwrap();
    assert!(matches!(next(&mut started).await, Work::Other("next")));
}

#[tokio::test(start_paused = true)]
async fn a_registration_is_refused_while_one_is_in_flight() {
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = ScriptQueue::new(false);
    let jobs: &dyn WorkerJobs = &*queue;
    let url = "http://worker:8000";
    let register = || {
        jobs.add_worker(
            WorkerSpec::new(url),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
    };
    assert_eq!(register().await, Ok(true));
    assert!(matches!(next(&mut started).await, WorkerJob::Add { .. }));
    assert_eq!(register().await, Ok(false));
    release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while jobs.job_in_flight(url) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the first registration finished");
    assert_eq!(register().await, Ok(true));
    assert!(matches!(next(&mut started).await, WorkerJob::Add { .. }));
}

#[tokio::test(start_paused = true)]
async fn the_hosts_registration_type_name_guards_its_key() {
    let script = ScriptQueue::new(false);
    let job = Work::Other("registration");
    assert!(script.queue.claim_if_idle(&job));
    assert_eq!(script.queue.submit_unless_registering(job).await, Ok(false));
}

#[tokio::test(start_paused = true)]
async fn a_label_re_read_is_kept_behind_a_job_in_flight_and_runs_after_it() {
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = ScriptQueue::new(false);
    let jobs: &dyn WorkerJobs = &*queue;
    let url = "http://worker:8000";
    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    assert!(matches!(next(&mut started).await, WorkerJob::Add { .. }));
    assert_eq!(
        jobs.refresh_worker_labels(url.to_string(), WorkerJobAsker::Health)
            .await,
        Ok(false)
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(1), started.recv())
            .await
            .is_err()
    );
    release.send(()).unwrap();
    assert!(matches!(
        next(&mut started).await,
        WorkerJob::RefreshLabels { url: seen, .. } if seen == url
    ));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), started.recv())
            .await
            .is_err()
    );
}

#[tokio::test(start_paused = true)]
async fn a_kept_removal_runs_before_a_kept_job_of_another_kind() {
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = ScriptQueue::new(false);
    assert_eq!(queue.submit_or_defer(Work::Other("holder")).await, Ok(true));
    assert!(matches!(next(&mut started).await, Work::Other("holder")));
    assert_eq!(queue.submit_or_defer(Work::Other("kept")).await, Ok(false));
    assert_eq!(
        queue.submit_or_defer(Work::Removal("kept removal")).await,
        Ok(false)
    );
    release.send(()).unwrap();
    assert!(matches!(
        next(&mut started).await,
        Work::Removal("kept removal")
    ));
    assert!(matches!(next(&mut started).await, Work::Other("kept")));
}

#[tokio::test(start_paused = true)]
async fn a_claim_dropped_before_its_slot_leaves_no_pending_record() {
    let script = ScriptQueue::new(false);
    let queue = &script.queue;
    let held = queue.tx.reserve().await.unwrap();
    let job = Work::Other("blocked");
    let key = job.key().to_string();
    assert!(queue.claim_if_idle(&job));
    let mut submit = Box::pin(queue.submit_claimed(job));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut submit)
        .await
        .is_err());
    assert_eq!(queue.get_status(&key).unwrap().status, "pending");
    drop(submit);
    assert!(queue.get_status(&key).is_none());
    drop(held);
}

#[tokio::test(start_paused = true)]
async fn a_job_kept_behind_a_claim_runs_when_the_claimant_leaves_before_its_slot() {
    let mut script = ScriptQueue::new(false);
    let queue = script.queue.clone();
    let held = queue.tx.reserve().await.unwrap();
    let mut first = Box::pin(queue.submit_or_defer(Work::Removal("first")));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut first)
        .await
        .is_err());
    assert_eq!(
        queue.submit_or_defer(Work::Removal("second")).await,
        Ok(false)
    );
    drop(first);
    drop(held);
    let Work::Removal(name) = next(&mut script.started).await else {
        panic!("the kept removal starts");
    };
    assert_eq!(name, "second");
}

#[tokio::test(start_paused = true)]
async fn a_job_kept_behind_a_refused_claim_stays_kept() {
    let mut script = ScriptQueue::new(false);
    let queue = script.queue.clone();
    let held = queue.tx.reserve().await.unwrap();
    let mut first = Box::pin(queue.submit_or_defer(Work::Removal("first")));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut first)
        .await
        .is_err());
    assert_eq!(
        queue.submit_or_defer(Work::Removal("second")).await,
        Ok(false)
    );
    // The dispatcher stops at the next job it receives, and the channel
    // refuses the slot the first submission waits for.
    queue.concurrency_limit.close();
    held.send(Queued {
        job: Work::Other("last"),
        waiter: None,
        unowned: None,
    });
    assert!(first.await.is_err());
    assert!(queue.get_status("one-key").is_none());
    assert!(
        tokio::time::timeout(Duration::from_secs(1), script.started.recv())
            .await
            .is_err()
    );
    assert!(queue.kept.contains_key("one-key"));
}

#[tokio::test(start_paused = true)]
async fn a_removal_kept_behind_a_create_runs_when_the_create_leaves_before_its_slot() {
    let mut script = ScriptQueue::<WorkerJob>::new(false);
    let queue = script.queue.clone();
    let url = "http://one:8000";
    let held = queue.tx.reserve().await.unwrap();
    let add = WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode: WorkerRegistrationMode::Upsert,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    assert!(queue.claim_if_idle(&add));
    let mut create = Box::pin(queue.submit_claimed(add));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut create)
        .await
        .is_err());
    let removal = WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(removal).await, Ok(false));
    drop(create);
    drop(held);
    assert!(matches!(
        next(&mut script.started).await,
        WorkerJob::Remove { .. }
    ));
}

#[derive(Clone)]
struct Hooked {
    name: &'static str,
    removal: bool,
    at_merge: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl QueueJob for Hooked {
    const REGISTRATION_TYPE: &'static str = "Other";

    fn job_type(&self) -> &'static str {
        if self.removal {
            "Removal"
        } else {
            "Other"
        }
    }

    fn key(&self) -> &str {
        "one-key"
    }

    fn shown_key(_job_type: &str, key: &str) -> String {
        key.to_string()
    }

    fn is_removal(&self) -> bool {
        self.removal
    }

    fn merge_removals(held: Self, newer: Self) -> Result<Self, (Self, Self)> {
        if let Some(at_merge) = &newer.at_merge {
            at_merge();
        }
        if held.name == newer.name {
            return Ok(newer);
        }
        Err((held, newer))
    }
}

async fn kept_x_and_hooked_y(
    queue: &JobQueue<Script<Hooked>>,
    started: &mut mpsc::UnboundedReceiver<Hooked>,
) -> Hooked {
    let plain = |name, removal| Hooked {
        name,
        removal,
        at_merge: None,
    };
    assert_eq!(
        queue.submit_or_defer(plain("holder", false)).await,
        Ok(true)
    );
    assert_eq!(next(started).await.name, "holder");
    assert_eq!(queue.submit_or_defer(plain("x", true)).await, Ok(false));
    let statuses = queue.status_map.clone();
    Hooked {
        name: "y",
        removal: true,
        at_merge: Some(Arc::new(move || {
            statuses.remove("one-key");
        })),
    }
}

#[tokio::test(start_paused = true)]
async fn a_kept_job_goes_back_when_the_caller_that_took_it_leaves_before_its_slot() {
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = ScriptQueue::<Hooked>::new(false);
    let y = kept_x_and_hooked_y(&queue, &mut started).await;
    let held = queue.tx.reserve().await.unwrap();
    let mut leaves = Box::pin(queue.submit_or_defer(y));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut leaves)
        .await
        .is_err());
    // A job of another kind holds the key when the caller leaves, as one
    // submitted during the wait does: the holder, its record written back.
    queue.status_map.insert(
        "one-key".to_string(),
        JobStatus::processing("Other", "one-key"),
    );
    drop(leaves);
    drop(held);
    assert!(
        tokio::time::timeout(Duration::from_millis(1), started.recv())
            .await
            .is_err(),
        "x ran beside the job that holds its key"
    );
    release.send(()).unwrap();
    assert_eq!(next(&mut started).await.name, "x", "x was answered kept");
    assert_eq!(next(&mut started).await.name, "y");
}

#[tokio::test(start_paused = true)]
async fn a_kept_job_taken_alone_runs_when_its_taker_leaves_before_its_slot() {
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release: _release,
    } = ScriptQueue::<Hooked>::new(false);
    let y = kept_x_and_hooked_y(&queue, &mut started).await;
    let x = Hooked { name: "x", ..y };
    let held = queue.tx.reserve().await.unwrap();
    let mut leaves = Box::pin(queue.submit_or_defer(x));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut leaves)
        .await
        .is_err());
    assert!(!queue.kept.contains_key("one-key"));
    drop(leaves);
    drop(held);
    assert_eq!(next(&mut started).await.name, "x");
}

#[tokio::test(start_paused = true)]
async fn a_kept_job_runs_when_the_job_in_flight_ended_before_its_taker_left() {
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = ScriptQueue::<Hooked>::new(false);
    let y = kept_x_and_hooked_y(&queue, &mut started).await;
    let held = queue.tx.reserve().await.unwrap();
    let mut leaves = Box::pin(queue.submit_or_defer(y));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut leaves)
        .await
        .is_err());
    release.send(()).unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(1), started.recv())
            .await
            .is_err(),
        "the holder's end ran a kept job past the claim"
    );
    drop(leaves);
    assert_eq!(next(&mut started).await.name, "x", "x was answered kept");
    assert_eq!(next(&mut started).await.name, "y");
    drop(held);
}

#[test]
fn a_kept_job_put_back_where_no_runtime_is_entered_stays_at_the_front() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    let (queue, leaves, _held) = runtime.block_on(async {
        let ScriptQueue {
            host,
            queue,
            mut started,
            release,
        } = ScriptQueue::<Hooked>::new(false);
        let y = kept_x_and_hooked_y(&queue, &mut started).await;
        let held = queue.tx.clone().reserve_owned().await.unwrap();
        let taker = queue.clone();
        let mut leaves = Box::pin(async move { taker.submit_or_defer(y).await });
        assert!(tokio::time::timeout(Duration::from_millis(1), &mut leaves)
            .await
            .is_err());
        (queue, leaves, (host, started, release, held))
    });
    // The caller's future is dropped outside the runtime: no task can take
    // up the turn of the kept jobs, and they wait for the next job's end.
    drop(leaves);
    let kept = queue.kept.get("one-key").expect("x and y are kept");
    let names: Vec<_> = kept.removals.iter().map(|job| job.name).collect();
    assert_eq!(names, ["x", "y"]);
}

#[tokio::test(start_paused = true)]
async fn a_kept_job_runs_once_when_the_caller_that_took_it_submits_it() {
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = ScriptQueue::<Hooked>::new(false);
    let y = kept_x_and_hooked_y(&queue, &mut started).await;
    assert_eq!(queue.submit_or_defer(y).await, Ok(true));
    assert_eq!(next(&mut started).await.name, "x");
    assert_eq!(next(&mut started).await.name, "y");
    release.send(()).unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(1), started.recv())
            .await
            .is_err(),
        "x ran twice"
    );
}

#[tokio::test(start_paused = true)]
async fn a_failed_job_calls_the_hosts_failed_hook_before_its_status_turns_terminal() {
    let ScriptQueue {
        host,
        queue,
        mut started,
        release,
    } = ScriptQueue::new(true);
    let job = Work::Other("failure");
    let waiting = queue.submit_and_wait(job.clone(), Duration::from_secs(1));
    let keep_a_second_failure = async {
        assert!(matches!(next(&mut started).await, Work::Other("failure")));
        assert_eq!(
            queue.submit_or_defer(Work::Removal("kept failure")).await,
            Ok(false)
        );
        release.send(()).unwrap();
        assert!(matches!(
            next(&mut started).await,
            Work::Removal("kept failure")
        ));
    };
    let (result, ()) = tokio::join!(waiting, keep_a_second_failure);
    assert_eq!(
        result,
        Err(JobOutcomeError::Failed("job refused".to_string()))
    );
    assert_eq!(
        *host.failures.lock().unwrap(),
        [
            Some("processing".to_string()),
            Some("processing".to_string())
        ]
    );
    assert_eq!(queue.get_status(job.key()).unwrap().status, "failed");
    assert_eq!(queue.get_status(job.key()).unwrap().job_type, "Removal");
}

#[tokio::test]
async fn a_mark_takes_the_failure_kept_under_its_id() {
    type Queue = JobQueue<Script<Work>>;
    let statuses = DashMap::new();
    let queue = ScriptQueue::<Work>::new(false).queue;
    let marks = &queue.cancelled_before_start;
    let id = WorkerId::new();
    queue.set_cancel_mark(&id);
    Queue::keep_own_failure(&statuses, marks, &id, false, "Other", "one-key", "refused");
    assert!(statuses.is_empty());
    // A mark set after the failure was kept, by a `DELETE` answered while the job ends, makes the
    // job's end take the failure with the mark.
    queue.clear_cancel_mark(&id);
    Queue::keep_own_failure(&statuses, marks, &id, false, "Other", "one-key", "refused");
    assert!(statuses.contains_key(id.as_str()));
    queue.set_cancel_mark(&id);
    queue.set_cancel_mark(&id);
    queue.clear_cancel_mark(&id);
    Queue::end_mark(&statuses, marks, &id);
    assert!(statuses.is_empty() && marks.is_empty());
    queue.set_cancel_mark(&WorkerId::new());
    assert_eq!(queue.mark_holders.len(), 1);
}

#[tokio::test(start_paused = true)]
async fn the_port_states_the_callers_asker_on_the_job() {
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = ScriptQueue::new(false);
    let jobs: &dyn WorkerJobs = &*queue;
    let id = WorkerId::from_string("one".to_string());
    release.send(()).unwrap();
    jobs.add_worker(
        WorkerSpec::new("http://add:8000"),
        WorkerRegistrationMode::Upsert,
        WorkerJobAsker::Startup,
    )
    .await
    .unwrap();
    assert!(matches!(
        next(&mut started).await,
        WorkerJob::Add {
            asker: WorkerJobAsker::Startup,
            ..
        }
    ));

    jobs.refresh_worker_labels("http://refresh:8000".to_string(), WorkerJobAsker::Health)
        .await
        .unwrap();
    assert!(matches!(
        next(&mut started).await,
        WorkerJob::RefreshLabels {
            asker: WorkerJobAsker::Health,
            ..
        }
    ));

    jobs.remove_worker(
        "http://remove:8000".to_string(),
        &id,
        7,
        WorkerJobAsker::Api,
    )
    .await
    .unwrap();
    assert!(matches!(next(&mut started).await,
        WorkerJob::Remove { url, asker: WorkerJobAsker::Api, expected_revisions: Some(pins) }
            if url == "http://remove:8000" && pins == HashMap::from([("one".to_string(), Some(7))])
    ));

    let remove_many = "http://remove-many:8000";
    assert!(queue.claim_if_idle(&WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(remove_many)),
        mode: WorkerRegistrationMode::Upsert,
        asker: WorkerJobAsker::Discovery,
        expected_pool_tls_digest: None,
    }));
    jobs.remove_workers_at(
        remove_many.to_string(),
        vec![(id, 8)],
        WorkerJobAsker::Discovery,
    )
    .await
    .unwrap();
    assert!(matches!(next(&mut started).await,
        WorkerJob::Remove { url, asker: WorkerJobAsker::Discovery, expected_revisions: Some(pins) }
            if url == "http://remove-many:8000" && pins == HashMap::from([("one".to_string(), Some(8))])
    ));
}

#[test]
fn worker_jobs_keep_their_status_names_and_address_keys() {
    let url = "http://user:password@worker:8000";
    let jobs = [
        WorkerJob::Add {
            spec: Box::new(WorkerSpec::new(url)),
            mode: WorkerRegistrationMode::Upsert,
            asker: WorkerJobAsker::Api,
            expected_pool_tls_digest: None,
        },
        WorkerJob::Update {
            url: url.to_string(),
            update: Box::new(serde_json::from_str("{}").unwrap()),
            asker: WorkerJobAsker::Api,
        },
        WorkerJob::RefreshLabels {
            url: url.to_string(),
            asker: WorkerJobAsker::Health,
        },
        WorkerJob::Remove {
            url: url.to_string(),
            expected_revisions: None,
            asker: WorkerJobAsker::Api,
        },
    ];
    for (job, name) in jobs.into_iter().zip([
        "AddWorker",
        "UpdateWorker",
        "RefreshWorkerLabels",
        "RemoveWorker",
    ]) {
        assert_eq!(job.job_type(), name);
        assert_eq!(job.key(), url);
        assert_eq!(job.is_removal(), name == "RemoveWorker");
        assert_eq!(WorkerJob::shown_key(name, url), "http://***@worker:8000");
    }
}

#[test]
fn a_merged_removal_pins_the_later_revision_of_a_worker_both_pin() {
    type Pins<'a> = &'a [(&'a str, Option<u64>)];
    fn pins(pins: Pins<'_>) -> HashMap<String, Option<u64>> {
        pins.iter()
            .map(|(id, pin)| ((*id).to_string(), *pin))
            .collect()
    }
    fn removal(held: Pins<'_>) -> WorkerJob {
        WorkerJob::Remove {
            url: "http://worker:8000".to_string(),
            expected_revisions: Some(pins(held)),
            asker: WorkerJobAsker::Health,
        }
    }

    // A revision only grows, so the earlier pin of a replaced worker matches nothing.
    let rows: [(Pins<'_>, Pins<'_>, Pins<'_>); 4] = [
        (
            &[("one", Some(7))],
            &[("one", Some(8))],
            &[("one", Some(8))],
        ),
        (
            &[("one", Some(8))],
            &[("one", Some(7))],
            &[("one", Some(8))],
        ),
        (&[("one", Some(7))], &[("one", None)], &[("one", None)]),
        (
            &[("one", Some(7))],
            &[("two", Some(3))],
            &[("one", Some(7)), ("two", Some(3))],
        ),
    ];
    for (held, newer, merged) in rows {
        let Ok(WorkerJob::Remove {
            expected_revisions: Some(kept),
            ..
        }) = WorkerJob::merge_removals(removal(held), removal(newer))
        else {
            panic!("two pinned removals of one asker merge into a pinned one");
        };
        assert_eq!(kept, pins(merged), "{held:?} then {newer:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_dropped_queue_ends_its_status_cleanup() {
    let metrics = Handle::current().metrics();
    let before = metrics.num_alive_tasks();
    let ScriptQueue { queue, .. } = ScriptQueue::<Work>::new(false);
    let statuses = Arc::downgrade(&queue.status_map);
    drop(queue);
    tokio::time::sleep(Duration::from_secs(121)).await;
    assert_eq!(
        metrics.num_alive_tasks(),
        before,
        "a task of the dropped queue is still alive"
    );
    assert!(
        statuses.upgrade().is_none(),
        "the status cleanup of a dropped queue keeps its statuses"
    );
}

#[tokio::test]
async fn failed_job_passes_start_mark_id_so_late_release_keeps_retry_reservation() {
    use crate::test_support::WorkerRegistry;

    struct ReservationHost {
        registry: Arc<WorkerRegistry>,
        retry_id: Mutex<Option<WorkerId>>,
        seen: Mutex<Vec<Option<WorkerId>>>,
    }

    #[async_trait]
    impl JobHost for ReservationHost {
        type Job = Work;
        const NAME: &'static str = "ReservationHost";

        fn mark_id(&self, job: &Work) -> Option<WorkerId> {
            self.registry.get_id_by_url_or_reservation(job.key())
        }

        async fn execute(
            self: &Arc<Self>,
            job: &Work,
            _run: &JobRun<'_>,
        ) -> Result<String, String> {
            self.registry.release_reservation(job.key());
            let retry = self.registry.reserve_id_for_url(job.key());
            *self.retry_id.lock().unwrap() = Some(retry);
            Err("create failed after removal".to_string())
        }

        fn failed_with_id(&self, job: &Work, own_id: Option<&WorkerId>) {
            self.seen.lock().unwrap().push(own_id.cloned());
            if let Some(id) = own_id {
                self.registry.release_reservation_if_id(job.key(), id);
            }
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let host = Arc::new(ReservationHost {
        registry: Arc::clone(&registry),
        retry_id: Mutex::new(None),
        seen: Mutex::new(Vec::new()),
    });
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    let url = Work::Other("first").key();
    let old_id = registry.reserve_id_for_url(url);

    let outcome = queue
        .submit_and_wait(Work::Other("first"), Duration::from_secs(5))
        .await;
    assert_eq!(
        outcome,
        Err(JobOutcomeError::Failed(
            "create failed after removal".to_string()
        ))
    );

    let retry_id = host
        .retry_id
        .lock()
        .unwrap()
        .clone()
        .expect("execute reserved retry id");
    assert_ne!(retry_id, old_id);
    assert_eq!(
        registry.get_id_by_url_or_reservation(url),
        Some(retry_id.clone()),
        "failed_with_id must pass the start mark_id so the retry reservation survives"
    );

    let kept = DashMap::new();
    let mut slot = Kept::default();
    slot.place(Work::Other("kept"), true);
    kept.insert(url.to_string(), slot);
    JobQueue::run_kept(
        url,
        &host,
        &queue.status_map,
        &queue.unowned_in_flight,
        &kept,
        &queue.cancelled_before_start,
    )
    .await;
    let kept_retry = host
        .retry_id
        .lock()
        .unwrap()
        .clone()
        .expect("run_kept reserved next retry id");
    assert_ne!(kept_retry, retry_id);
    assert_eq!(
        registry.get_id_by_url_or_reservation(url),
        Some(kept_retry),
        "run_kept must also pass the start mark_id to failed_with_id"
    );
    assert_eq!(
        *host.seen.lock().unwrap(),
        vec![Some(old_id), Some(retry_id)],
        "both process_job and run_kept must forward the start mark_id to failed_with_id"
    );
}

#[tokio::test]
async fn retire_cancel_mark_clears_mark_and_all_holders_for_abandoned_id() {
    let queue = ScriptQueue::<Work>::new(false).queue;
    let abandoned = WorkerId::new();
    let other = WorkerId::new();

    queue.set_cancel_mark(&abandoned);
    queue.set_cancel_mark(&abandoned);
    queue.set_cancel_mark(&other);
    assert_eq!(queue.mark_holders.get(&abandoned).map(|c| *c), Some(2));
    assert!(queue.cancelled_before_start.contains(&abandoned));

    queue.retire_cancel_mark(&abandoned);
    assert!(!queue.cancelled_before_start.contains(&abandoned));
    assert!(!queue.mark_holders.contains_key(&abandoned));
    assert!(queue.cancelled_before_start.contains(&other));
    assert_eq!(queue.mark_holders.get(&other).map(|c| *c), Some(1));

    queue.clear_cancel_mark(&abandoned);
    queue.retire_cancel_mark(&abandoned);
    assert!(queue.cancelled_before_start.contains(&other));
    assert_eq!(queue.mark_holders.get(&other).map(|c| *c), Some(1));
}

#[tokio::test(start_paused = true)]
async fn plain_submit_leaves_in_flight_registration_claim_intact_through_completion() {
    for (fail, job) in [
        (false, Work::Removal("late-non-reg")),
        (true, Work::Other("late-same-type")),
    ] {
        let ScriptQueue {
            host: _host,
            queue,
            mut started,
            release,
        } = ScriptQueue::new(fail);
        let registration = Work::Other("parked-registration");
        assert!(queue.claim_if_idle(&registration));
        let key = registration.key();

        release.send(()).unwrap();
        let outcome = queue.submit_and_wait(job, Duration::from_secs(1)).await;
        let _ = next(&mut started).await;
        if fail {
            assert_eq!(
                outcome,
                Err(JobOutcomeError::Failed("job refused".to_string()))
            );
        } else {
            assert_eq!(outcome, Ok("job done".to_string()));
        }

        let status = queue
            .get_status(key)
            .expect("registration claim survives plain submit execution");
        assert_eq!(
            (status.job_type.as_str(), status.status.as_str()),
            (Work::REGISTRATION_TYPE, "pending"),
            "plain submit (fail={fail}) must not overwrite or clear an active registration claim"
        );
        assert!(queue.unowned_in_flight.is_empty());
    }
}

type RunningJob<J> = (J, oneshot::Sender<Result<String, String>>);

struct GatedHost<J: QueueJob> {
    running: mpsc::UnboundedSender<RunningJob<J>>,
}

#[async_trait]
impl<J: QueueJob> JobHost for GatedHost<J> {
    type Job = J;
    const NAME: &'static str = "Gated";

    async fn execute(self: &Arc<Self>, job: &J, _run: &JobRun<'_>) -> Result<String, String> {
        let (done_tx, done_rx) = oneshot::channel();
        self.running.send((job.clone(), done_tx)).unwrap();
        done_rx.await.unwrap()
    }
}

struct GatedQueue<J: QueueJob> {
    _host: Arc<GatedHost<J>>,
    queue: Arc<JobQueue<GatedHost<J>>>,
    running: mpsc::UnboundedReceiver<RunningJob<J>>,
}

fn gated_queue<J: QueueJob>(config: JobQueueConfig) -> GatedQueue<J> {
    let (tx, rx) = mpsc::unbounded_channel();
    let host = Arc::new(GatedHost { running: tx });
    let queue = JobQueue::new(config, Arc::downgrade(&host));
    GatedQueue {
        _host: host,
        queue,
        running: rx,
    }
}

async fn wait_until(mut check: impl FnMut() -> bool, what: &str) {
    for _ in 0..200 {
        if check() {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("timed out waiting for {what}");
}

#[tokio::test]
async fn plain_removal_behind_registration_keeps_later_submit_or_defer_deferred_until_done() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 4,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;
    let url = "http://drain-race:8000";
    let id = WorkerId::from_string("w-drain".to_string());

    queue
        .submit(WorkerJob::Add {
            spec: Box::new(WorkerSpec::new(url)),
            mode: WorkerRegistrationMode::ReplaceById {
                worker_id: id.as_str().to_string(),
                expected_revision: 1,
            },
            asker: WorkerJobAsker::Api,
            expected_pool_tls_digest: None,
        })
        .await
        .unwrap();
    let (first_job, put_done) = next(&mut running).await;
    assert_eq!(first_job.job_type(), WorkerJob::REGISTRATION_TYPE);

    jobs.remove_workers_at(
        url.to_string(),
        vec![(id.clone(), 1)],
        WorkerJobAsker::Health,
    )
    .await
    .unwrap();
    let (second_job, health_done) = next(&mut running).await;
    assert_eq!(second_job.job_type(), WorkerJob::REMOVAL_TYPE);

    put_done.send(Ok("replaced".to_string())).unwrap();
    wait_until(|| queue.get_status(url).is_none(), "PUT status cleared").await;

    assert!(
        jobs.job_in_flight(url),
        "health removal must stay visible to job_in_flight after overlapping PUT ends"
    );
    let api_delete = WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: Some(HashMap::from([(id.as_str().to_string(), None)])),
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(
        queue.submit_or_defer(api_delete).await,
        Ok(false),
        "DELETE submitted after PUT ended must be deferred while health removal is still draining"
    );
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
    assert!(
        running.try_recv().is_err(),
        "deferred DELETE must not start before health removal finishes"
    );

    health_done.send(Ok("drained".to_string())).unwrap();
    let (kept_job, api_done) = next(&mut running).await;
    assert!(
        matches!(
            kept_job,
            WorkerJob::Remove {
                asker: WorkerJobAsker::Api,
                ..
            }
        ),
        "deferred DELETE must run once health removal finishes"
    );
    api_done.send(Ok("removed".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url), "kept DELETE finished").await;
    assert!(queue.get_status(url).is_none());
    assert!(queue.unowned_in_flight.is_empty());
}

#[tokio::test]
async fn failed_discovery_upsert_keeps_queued_health_removal_in_flight_and_adopts_status() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 4,
        max_concurrent_jobs: 1,
    });
    let jobs: &dyn WorkerJobs = &*queue;
    let url = "http://discovery-race:8000";
    let id = WorkerId::from_string("w-disc".to_string());

    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (upsert_job, upsert_done) = next(&mut running).await;
    assert_eq!(upsert_job.job_type(), WorkerJob::REGISTRATION_TYPE);

    let hold_permit = queue
        .concurrency_limit
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    jobs.remove_workers_at(url.to_string(), vec![(id, 2)], WorkerJobAsker::Health)
        .await
        .unwrap();

    upsert_done.send(Err("probe failed".to_string())).unwrap();
    wait_until(
        || {
            queue
                .get_status(url)
                .is_some_and(|status| status.status == "failed")
        },
        "upsert failed status",
    )
    .await;

    assert!(
        jobs.job_in_flight(url),
        "queued health removal must keep job_in_flight true after discovery upsert fails"
    );

    drop(hold_permit);
    let (removal_job, health_done) = next(&mut running).await;
    assert_eq!(removal_job.job_type(), WorkerJob::REMOVAL_TYPE);
    let status = queue
        .get_status(url)
        .expect("health removal adopts status once failed upsert ended");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        (WorkerJob::REMOVAL_TYPE, "processing")
    );

    health_done.send(Ok("removed".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url), "health removal finished").await;
    assert!(queue.get_status(url).is_none());
    assert!(queue.unowned_in_flight.is_empty());
}

#[tokio::test]
async fn failed_overlapping_put_records_terminal_status_after_first_put_clears_entry() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 4,
        max_concurrent_jobs: 2,
    });
    let jobs: &dyn WorkerJobs = &*queue;
    let put = |url: &str| WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode: WorkerRegistrationMode::ReplaceById {
            worker_id: "w-put".to_string(),
            expected_revision: 1,
        },
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };

    let concurrent_url = "http://put-concurrent:8000";
    queue.submit(put(concurrent_url)).await.unwrap();
    let (_first, put1_done) = next(&mut running).await;
    queue.submit(put(concurrent_url)).await.unwrap();
    let (_second, put2_done) = next(&mut running).await;

    put1_done.send(Ok("replaced".to_string())).unwrap();
    wait_until(
        || queue.get_status(concurrent_url).is_none(),
        "first PUT status cleared",
    )
    .await;
    assert!(
        jobs.job_in_flight(concurrent_url),
        "second running PUT must remain in flight after first PUT clears status"
    );

    put2_done
        .send(Err("revision mismatch".to_string()))
        .unwrap();
    wait_until(
        || !jobs.job_in_flight(concurrent_url),
        "second PUT completed",
    )
    .await;
    let status = queue
        .get_status(concurrent_url)
        .expect("failed overlapping PUT must record terminal status once first PUT cleared entry");
    assert_eq!(status.job_type, WorkerJob::REGISTRATION_TYPE);
    assert_eq!(status.status, "failed");
    assert_eq!(status.message.as_deref(), Some("revision mismatch"));

    let queued_url = "http://put-queued:8000";
    queue.submit(put(queued_url)).await.unwrap();
    let (_first, put1_done) = next(&mut running).await;
    let hold_permits = queue
        .concurrency_limit
        .clone()
        .acquire_many_owned(2)
        .await
        .unwrap();
    queue.submit(put(queued_url)).await.unwrap();

    put1_done.send(Ok("replaced".to_string())).unwrap();
    wait_until(
        || queue.get_status(queued_url).is_none(),
        "first PUT status cleared before second starts",
    )
    .await;
    assert!(
        jobs.job_in_flight(queued_url),
        "queued second PUT must remain in flight after first PUT clears status"
    );

    drop(hold_permits);
    let (_second, put2_done) = next(&mut running).await;
    let processing = queue
        .get_status(queued_url)
        .expect("queued second PUT adopts processing status once first PUT ended");
    assert_eq!(processing.job_type, WorkerJob::REGISTRATION_TYPE);
    assert_eq!(processing.status, "processing");

    put2_done
        .send(Err("revision mismatch".to_string()))
        .unwrap();
    wait_until(|| !jobs.job_in_flight(queued_url), "queued PUT finished").await;
    let failed = queue
        .get_status(queued_url)
        .expect("queued second PUT records failed terminal status");
    assert_eq!(failed.job_type, WorkerJob::REGISTRATION_TYPE);
    assert_eq!(failed.status, "failed");
    assert_eq!(failed.message.as_deref(), Some("revision mismatch"));
    assert!(queue.unowned_in_flight.is_empty());
}
