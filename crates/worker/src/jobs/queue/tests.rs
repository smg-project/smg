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
        reservation: None,
        active_reservation: None,
        claim_token: ClaimToken(0),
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
    let holder_token = *queue.attempts.claim_tokens.get("one-key").unwrap();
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
    queue
        .attempts
        .claim_tokens
        .insert("one-key".to_string(), holder_token);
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
    let ended_by_delete = AtomicBool::new(false);
    let run = JobRun {
        cancelled_before_start: marks,
        own_id: Some(&id),
        ended_by_delete: &ended_by_delete,
    };
    let job = Work::Other("one-key");
    queue.set_cancel_mark(&id);
    Queue::keep_own_failure(
        &statuses,
        &queue.attempts,
        &run,
        None,
        ClaimToken(0),
        FailureRecordMode::ReplaceOlderForUrl,
        &job,
        "refused",
    );
    assert!(statuses.is_empty());
    // A mark set after the failure was kept, by a `DELETE` answered while the job ends, makes the
    // job's end take the failure with the mark.
    queue.clear_cancel_mark(&id);
    Queue::keep_own_failure(
        &statuses,
        &queue.attempts,
        &run,
        None,
        ClaimToken(0),
        FailureRecordMode::ReplaceOlderForUrl,
        &job,
        "refused",
    );
    assert!(statuses.contains_key(id.as_str()));
    queue.set_cancel_mark(&id);
    queue.set_cancel_mark(&id);
    queue.clear_cancel_mark(&id);
    Queue::end_mark(
        &statuses,
        &queue.attempts.provisional_failures,
        &queue.attempts.failure_generations,
        &id,
        marks.remove(&id).is_some(),
        None,
    );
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
        &kept,
        &queue.cancelled_before_start,
        &queue.attempts,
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
async fn failed_with_reservation_preserves_adopted_same_id_status_and_cancel_mark() {
    use crate::{
        registry::{ReleaseReservationOutcome, Reservation},
        test_support::WorkerRegistry,
    };

    struct GenerationHost {
        registry: Arc<WorkerRegistry>,
        queue: Mutex<Option<Weak<JobQueue<Self>>>>,
        adopt_on_execute: AtomicBool,
        claim_retry_on_execute: AtomicBool,
        adopted: Mutex<Option<Reservation>>,
    }

    #[async_trait]
    impl JobHost for GenerationHost {
        type Job = Work;
        const NAME: &'static str = "GenerationHost";

        fn mark_reservation(&self, job: &Work) -> Option<Reservation> {
            self.registry.get_reservation_by_url(job.key())
        }

        async fn execute(
            self: &Arc<Self>,
            job: &Work,
            _run: &JobRun<'_>,
        ) -> Result<String, String> {
            if self.adopt_on_execute.load(Ordering::SeqCst) {
                let retry = self.registry.reserve_for_url(job.key());
                if let Some(queue) = self.queue.lock().unwrap().as_ref().and_then(Weak::upgrade) {
                    if self.claim_retry_on_execute.load(Ordering::SeqCst) {
                        queue.status_map.remove(job.key());
                        let token = queue
                            .claim_token_if_idle(job)
                            .expect("retry claims queue key");
                        JobQueue::<Self>::record_claimed_status(
                            &queue.status_map,
                            &queue.attempts.claim_tokens,
                            job.key(),
                            job.job_type(),
                            token,
                            Some(JobStatus::processing(job.job_type(), job.key())),
                            false,
                        );
                    }
                    queue.set_reservation_cancel_mark(&retry);
                }
                *self.adopted.lock().unwrap() = Some(retry);
            }
            Err("dp create failed".to_string())
        }

        fn failed_with_reservation(
            &self,
            job: &Work,
            reservation: &Reservation,
            keep_failure: &mut dyn FnMut(FailureRecordMode),
        ) -> bool {
            match self
                .registry
                .release_reservation_if_generation(job.key(), reservation, || {
                    keep_failure(FailureRecordMode::ReplaceOlderForUrl);
                }) {
                ReleaseReservationOutcome::Released => true,
                ReleaseReservationOutcome::WorkerLive | ReleaseReservationOutcome::NotReserved => {
                    keep_failure(FailureRecordMode::ReplaceOlderForUrl);
                    true
                }
                ReleaseReservationOutcome::Rebound => {
                    keep_failure(FailureRecordMode::KeepOtherIdsForUrl);
                    true
                }
                ReleaseReservationOutcome::Superseded => false,
            }
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let host = Arc::new(GenerationHost {
        registry: Arc::clone(&registry),
        queue: Mutex::new(None),
        adopt_on_execute: AtomicBool::new(true),
        claim_retry_on_execute: AtomicBool::new(true),
        adopted: Mutex::new(None),
    });
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    *host.queue.lock().unwrap() = Some(Arc::downgrade(&queue));

    let url = Work::Other("dp-first").key();
    let first = registry.reserve_for_url(url);
    queue.set_reservation_cancel_mark(&first);

    let outcome = queue
        .submit_and_wait(Work::Other("dp-first"), Duration::from_secs(5))
        .await;
    assert_eq!(
        outcome,
        Err(JobOutcomeError::Failed("dp create failed".to_string()))
    );

    let retry = host
        .adopted
        .lock()
        .unwrap()
        .take()
        .expect("execute adopted same base id");
    assert_eq!(retry.id(), first.id());
    assert!(retry.generation() > first.generation());
    assert_eq!(
        registry.get_reservation_by_url(url),
        Some(retry.clone()),
        "superseded failed create must preserve retry's adopted same-id reservation"
    );
    assert!(
        queue.get_status(retry.id().as_str()).is_none(),
        "superseded failed create must not record failure under the adopted id"
    );
    assert_eq!(
        queue.get_status(url).map(|status| status.status),
        Some("processing".to_string()),
        "superseded failed create must not overwrite retry's processing status"
    );
    assert!(
        !queue.attempts.reservation_cancel_marks.contains(&first),
        "superseded failed create must retire its own generation's cancel mark"
    );
    assert!(
        queue.attempts.reservation_cancel_marks.contains(&retry),
        "superseded failed create must not consume retry's generation-scoped cancel mark"
    );

    queue.clear_reservation_cancel_mark(&retry);
    assert!(!queue.attempts.reservation_cancel_marks.contains(&retry));
    queue.status_map.remove(url);
    let kept = DashMap::new();
    let mut slot = Kept::default();
    slot.place(Work::Other("dp-kept"), true);
    kept.insert(url.to_string(), slot);
    JobQueue::run_kept(
        url,
        &host,
        &queue.status_map,
        &kept,
        &queue.cancelled_before_start,
        &queue.attempts,
    )
    .await;
    let kept_retry = host
        .adopted
        .lock()
        .unwrap()
        .take()
        .expect("run_kept adopted same base id");
    assert_eq!(kept_retry.id(), retry.id());
    assert!(kept_retry.generation() > retry.generation());
    assert_eq!(
        registry.get_reservation_by_url(url),
        Some(kept_retry.clone()),
        "run_kept must also preserve an adopted same-id reservation"
    );
    assert!(queue.get_status(kept_retry.id().as_str()).is_none());
    assert_eq!(
        queue.get_status(url).map(|status| status.status),
        Some("processing".to_string())
    );
    assert!(queue
        .attempts
        .reservation_cancel_marks
        .contains(&kept_retry));

    // When the registry rebinds WITHOUT a replacement queue claim, run_kept must still mark its
    // own queue claim failed instead of stranding the URL in processing.
    queue.clear_reservation_cancel_mark(&kept_retry);
    queue.status_map.remove(url);
    host.claim_retry_on_execute.store(false, Ordering::SeqCst);
    let kept_rebind = DashMap::new();
    let mut slot = Kept::default();
    slot.place(Work::Other("dp-kept-no-claim"), true);
    kept_rebind.insert(url.to_string(), slot);
    JobQueue::run_kept(
        url,
        &host,
        &queue.status_map,
        &kept_rebind,
        &queue.cancelled_before_start,
        &queue.attempts,
    )
    .await;
    let rebind_res = host
        .adopted
        .lock()
        .unwrap()
        .take()
        .expect("run_kept rebind bumped generation");
    assert_eq!(
        queue.get_status(url).map(|status| status.status),
        Some("failed".to_string()),
        "run_kept must transition its own claim to failed when registry rebinds without a new queue claim"
    );
    queue.clear_reservation_cancel_mark(&rebind_res);

    host.adopt_on_execute.store(false, Ordering::SeqCst);
    let final_outcome = queue
        .submit_and_wait(Work::Other("dp-final"), Duration::from_secs(5))
        .await;
    assert_eq!(
        final_outcome,
        Err(JobOutcomeError::Failed("dp create failed".to_string()))
    );
    assert_eq!(
        registry.get_reservation_by_url(url),
        None,
        "non-superseded failure must release its own reservation"
    );
    assert_eq!(
        queue
            .get_status(rebind_res.id().as_str())
            .map(|status| status.status),
        Some("failed".to_string()),
        "non-superseded failure must record failure under its released id"
    );
    assert_eq!(
        queue.get_status(url).map(|status| status.status),
        Some("failed".to_string())
    );
}

#[tokio::test(start_paused = true)]
async fn a_displaced_removal_reclaims_a_vacant_key_or_defers_behind_an_in_flight_update() {
    use crate::worker::WorkerUpdateRequest;

    let url = "http://dp-displaced:8000";
    let remove = || WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    let update = || WorkerJob::Update {
        url: url.to_string(),
        update: Box::new(WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        }),
        asker: WorkerJobAsker::Api,
    };

    // Case 1: blocked DELETE displaced by PATCH, then PATCH is dropped leaving status_map vacant.
    // The waking DELETE must atomically reclaim the vacant key before dispatch so a second DELETE
    // defers instead of running concurrently.
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = ScriptQueue::<WorkerJob>::new(false);
    let held = queue.tx.reserve().await.unwrap();
    let mut delete1 = Box::pin(queue.submit_or_defer(remove()));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut delete1)
        .await
        .is_err());
    assert_eq!(
        queue.get_status(url).map(|s| (s.job_type, s.status)),
        Some(("RemoveWorker".to_string(), "pending".to_string()))
    );

    let mut patch = Box::pin(queue.submit_unless_registering(update()));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut patch)
        .await
        .is_err());
    assert_eq!(
        queue.get_status(url).map(|s| (s.job_type, s.status)),
        Some(("UpdateWorker".to_string(), "pending".to_string()))
    );

    drop(patch);
    assert!(
        queue.get_status(url).is_none(),
        "dropping the displacing PATCH vacates the URL status"
    );

    drop(held);
    assert_eq!(delete1.await, Ok(true));
    assert!(matches!(next(&mut started).await, WorkerJob::Remove { .. }));
    assert_eq!(
        queue.get_status(url).map(|s| (s.job_type, s.status)),
        Some(("RemoveWorker".to_string(), "processing".to_string())),
        "displaced DELETE must atomically reclaim the vacant key before dispatch"
    );

    assert_eq!(
        queue.submit_or_defer(remove()).await,
        Ok(false),
        "second DELETE must defer behind the running reclaimed DELETE"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(10), started.recv())
            .await
            .is_err(),
        "second DELETE must not run concurrently with the first DELETE"
    );
    release.send(()).unwrap();
    assert!(matches!(next(&mut started).await, WorkerJob::Remove { .. }));

    // Case 2: blocked DELETE wakes while the displacing PATCH still holds an in-flight claim.
    // The waking DELETE must defer into `kept` instead of dispatching untracked alongside PATCH.
    let (events, mut started2) = mpsc::unbounded_channel();
    let (release2, hold2) = oneshot::channel();
    let host2 = Arc::new(Script::<WorkerJob> {
        started: events,
        hold: Mutex::new(Some(hold2)),
        fail: false,
        failures: Mutex::default(),
        queue: OnceLock::new(),
    });
    let queue2 = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 2,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&host2),
    );
    assert!(host2.queue.set(Arc::downgrade(&queue2)).is_ok());

    let held1 = queue2.tx.reserve().await.unwrap();
    let held2 = queue2.tx.reserve().await.unwrap();
    let mut delete_displaced = Box::pin(queue2.submit_or_defer(remove()));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), &mut delete_displaced)
            .await
            .is_err()
    );
    let mut patch_active = Box::pin(queue2.submit_unless_registering(update()));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), &mut patch_active)
            .await
            .is_err()
    );
    drop(held1);
    assert_eq!(
        delete_displaced.await,
        Ok(false),
        "DELETE displaced by an in-flight PATCH must defer instead of dispatching untracked"
    );
    drop(held2);
    assert_eq!(patch_active.await, Ok(true));
    assert!(
        matches!(next(&mut started2).await, WorkerJob::Update { .. }),
        "active PATCH must run first while displaced DELETE stays deferred"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(10), started2.recv())
            .await
            .is_err(),
        "deferred DELETE must not run concurrently with active PATCH"
    );
    release2.send(()).unwrap();
    assert!(
        matches!(next(&mut started2).await, WorkerJob::Remove { .. }),
        "deferred DELETE must run after the active PATCH finishes"
    );
}

#[tokio::test(start_paused = true)]
async fn a_dropped_or_refused_blocked_create_retires_marks_and_releases_reservation() {
    use crate::{registry::ReleaseReservationOutcome, test_support::WorkerRegistry};

    struct DropHost {
        registry: Arc<WorkerRegistry>,
    }

    #[async_trait]
    impl JobHost for DropHost {
        type Job = Work;
        const NAME: &'static str = "DropHost";

        fn mark_reservation(&self, job: &Work) -> Option<Reservation> {
            self.registry.get_reservation_by_url(job.key())
        }

        async fn execute(
            self: &Arc<Self>,
            _job: &Work,
            _run: &JobRun<'_>,
        ) -> Result<String, String> {
            Ok("done".to_string())
        }

        fn failed_with_reservation(
            &self,
            job: &Work,
            reservation: &Reservation,
            keep_failure: &mut dyn FnMut(FailureRecordMode),
        ) -> bool {
            let _ = self
                .registry
                .release_reservation_if_generation(job.key(), reservation, || {
                    keep_failure(FailureRecordMode::ReplaceOlderForUrl);
                });
            true
        }

        fn release_unsubmitted(
            &self,
            job: &Work,
            reservation: &Reservation,
            before_release: &mut dyn FnMut(),
        ) -> bool {
            matches!(
                self.registry.release_reservation_if_generation(
                    job.key(),
                    reservation,
                    before_release,
                ),
                ReleaseReservationOutcome::Released
            )
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let host = Arc::new(DropHost {
        registry: Arc::clone(&registry),
    });
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&host),
    );
    let url = Work::Other("blocked-drop").key();

    // Case 1: dropped while waiting in tx.reserve().
    let held = queue.tx.reserve().await.unwrap();
    let token = queue
        .claim_token_if_idle(&Work::Other("blocked-drop"))
        .expect("claim idle key");
    let res1 = registry.reserve_for_url(url);
    let mut submit1 = Box::pin(queue.submit_claimed_with_reservation(
        Work::Other("blocked-drop"),
        token,
        res1.clone(),
    ));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut submit1)
        .await
        .is_err());
    queue.set_claim_cancel_mark(token);
    queue.set_reservation_cancel_mark(&res1);
    drop(submit1);
    drop(held);

    assert!(queue.get_status(url).is_none());
    assert!(
        !queue.attempts.claim_cancel_marks.contains(&token)
            && !queue.attempts.claim_mark_holders.contains_key(&token),
        "dropped blocked POST must retire its claim cancel mark and holder"
    );
    assert!(
        !queue.attempts.reservation_cancel_marks.contains(&res1),
        "dropped blocked POST must retire its reservation cancel mark"
    );
    assert!(
        !queue.attempts.reservation_mark_holders.contains_key(&res1),
        "dropped blocked POST must retire its reservation cancel mark holder"
    );
    assert_eq!(
        registry.get_reservation_by_url(url),
        None,
        "dropped blocked POST must release its unused reservation"
    );

    // Case 2: refused while waiting in tx.reserve() (dispatcher stops).
    let held = queue.tx.reserve().await.unwrap();
    let token2 = queue
        .claim_token_if_idle(&Work::Other("blocked-refused"))
        .expect("claim idle key for refused case");
    let res2 = registry.reserve_for_url(url);
    let mut submit2 = Box::pin(queue.submit_claimed_with_reservation(
        Work::Other("blocked-refused"),
        token2,
        res2.clone(),
    ));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut submit2)
        .await
        .is_err());
    queue.set_claim_cancel_mark(token2);
    queue.set_reservation_cancel_mark(&res2);
    queue.concurrency_limit.close();
    held.send(Queued {
        job: Work::Other("last"),
        waiter: None,
        reservation: None,
        active_reservation: None,
        claim_token: ClaimToken(0),
    });
    assert!(submit2.await.is_err());

    assert!(queue.get_status(url).is_none());
    assert!(
        !queue.attempts.claim_cancel_marks.contains(&token2)
            && !queue.attempts.claim_mark_holders.contains_key(&token2),
        "refused blocked POST must retire its claim cancel mark and holder"
    );
    assert!(
        !queue.attempts.reservation_cancel_marks.contains(&res2),
        "refused blocked POST must retire its reservation cancel mark"
    );
    assert!(
        !queue.attempts.reservation_mark_holders.contains_key(&res2),
        "refused blocked POST must retire its reservation cancel mark holder"
    );
    assert_eq!(
        registry.get_reservation_by_url(url),
        None,
        "refused blocked POST must release its unused reservation"
    );
}

#[tokio::test]
async fn cancelled_retry_generation_tombstone_blocks_older_rebound_failure_and_prunes_after() {
    use crate::{registry::ReleaseReservationOutcome, test_support::WorkerRegistry};

    struct TombstoneHost {
        registry: Arc<WorkerRegistry>,
        queue: OnceLock<Weak<JobQueue<Self>>>,
        first_pause: Mutex<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>,
    }

    #[async_trait]
    impl JobHost for TombstoneHost {
        type Job = Work;
        const NAME: &'static str = "TombstoneHost";

        fn mark_reservation(&self, job: &Work) -> Option<Reservation> {
            self.registry.get_reservation_by_url(job.key())
        }

        async fn execute(
            self: &Arc<Self>,
            _job: &Work,
            _run: &JobRun<'_>,
        ) -> Result<String, String> {
            Ok("done".to_string())
        }

        async fn execute_with_reservation(
            self: &Arc<Self>,
            job: &Work,
            run: &JobRun<'_>,
            reservation_run: &ReservationRun<'_>,
        ) -> Result<String, String> {
            if reservation_run.take_cancel_mark() {
                run.ended_by_delete.store(true, Ordering::Relaxed);
                return Err("Registration cancelled before it started".to_string());
            }
            if matches!(job, Work::Other("first")) {
                let (entered, release) = self.first_pause.lock().unwrap().take().unwrap();
                let _ = entered.send(());
                let _ = release.await;
                return Err("late first failure".to_string());
            }
            Ok("done".to_string())
        }

        fn failed_with_reservation(
            &self,
            job: &Work,
            reservation: &Reservation,
            keep_failure: &mut dyn FnMut(FailureRecordMode),
        ) -> bool {
            match self
                .registry
                .release_reservation_if_generation(job.key(), reservation, || {
                    keep_failure(FailureRecordMode::ReplaceOlderForUrl);
                }) {
                ReleaseReservationOutcome::Released => true,
                ReleaseReservationOutcome::WorkerLive | ReleaseReservationOutcome::NotReserved => {
                    keep_failure(FailureRecordMode::ReplaceOlderForUrl);
                    true
                }
                ReleaseReservationOutcome::Rebound => {
                    keep_failure(FailureRecordMode::KeepOtherIdsForUrl);
                    true
                }
                ReleaseReservationOutcome::Superseded => false,
            }
        }
    }

    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    let registry = Arc::new(WorkerRegistry::new());
    let host = Arc::new(TombstoneHost {
        registry: Arc::clone(&registry),
        queue: OnceLock::new(),
        first_pause: Mutex::new(Some((entered_tx, release_rx))),
    });
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    assert!(host.queue.set(Arc::downgrade(&queue)).is_ok());

    let url = Work::Other("first").key();
    let first_res = registry.reserve_for_url(url);
    let first_queue = Arc::clone(&queue);
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned job handle before returning"
    )]
    let first_task = tokio::spawn(async move {
        first_queue
            .submit_and_wait(Work::Other("first"), Duration::from_secs(5))
            .await
    });
    entered_rx.await.unwrap();

    // Free the URL key and run a same-ID retry that is cancelled by DELETE before start.
    queue.status_map.remove(url);
    let retry_token = queue
        .claim_token_if_idle(&Work::Other("retry"))
        .expect("retry claims key");
    queue.set_claim_cancel_mark(retry_token);
    let retry_res = registry.reserve_for_url(url);
    assert_eq!(retry_res.id(), first_res.id());
    assert!(retry_res.generation() > first_res.generation());
    queue
        .submit_claimed_with_reservation(Work::Other("retry"), retry_token, retry_res.clone())
        .await
        .unwrap();

    for _ in 0..200 {
        if registry.get_reservation_by_url(url).is_none()
            && !queue
                .get_status(url)
                .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(registry.get_reservation_by_url(url), None);
    assert!(queue.get_status(first_res.id().as_str()).is_none());
    assert_eq!(
        queue
            .attempts
            .failure_generations
            .get(first_res.id().as_str())
            .map(|g| *g),
        Some(retry_res.generation()),
        "cancelled retry generation stays recorded while older attempt is still active"
    );

    // A third POST binds a fresh UUID, so the older attempt hits the Rebound path.
    let third_res = registry.reserve_for_url(url);
    assert_ne!(third_res.id(), first_res.id());

    let _ = release_tx.send(());
    assert!(matches!(
        first_task.await.unwrap(),
        Err(JobOutcomeError::Failed(_))
    ));
    assert!(
        queue.get_status(first_res.id().as_str()).is_none(),
        "older Rebound failure must not resurrect deleted ID"
    );
    assert!(
        !queue
            .attempts
            .active_reservations
            .contains_key(first_res.id().as_str()),
        "active_reservations must be empty once all attempts finish"
    );
    assert!(
        !queue
            .attempts
            .failure_generations
            .contains_key(first_res.id().as_str()),
        "tombstone in failure_generations must prune once no older attempt remains active"
    );
}

#[tokio::test]
async fn claim_records_retain_reservation_and_published_workers_past_completion_until_ttl() {
    let registry = Arc::new(crate::test_support::WorkerRegistry::new());
    let url = "one-key";
    let rank0 = WorkerId::new();
    let rank1 = WorkerId::new();

    struct OkHost {
        rank_ids: Vec<WorkerId>,
    }

    #[async_trait]
    impl JobHost for OkHost {
        type Job = Work;
        const NAME: &'static str = "OkHost";

        async fn execute(
            self: &Arc<Self>,
            _job: &Work,
            _run: &JobRun<'_>,
        ) -> Result<String, String> {
            Ok("ok".to_string())
        }

        async fn execute_with_reservation(
            self: &Arc<Self>,
            _job: &Work,
            _run: &JobRun<'_>,
            reservation_run: &ReservationRun<'_>,
        ) -> Result<String, String> {
            reservation_run.record_published_workers(self.rank_ids.clone());
            Ok("ok".to_string())
        }
    }

    let host = Arc::new(OkHost {
        rank_ids: vec![rank0.clone(), rank1.clone()],
    });
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    // An unstarted claim owns zero published workers and has no bound reservation yet.
    let unstarted = queue
        .claim_token_if_idle(&Work::Other("unstarted"))
        .expect("claim idle key");
    assert!(queue.published_pins_for_claim(unstarted).is_empty());
    assert_eq!(queue.reservation_for_claim(unstarted), None);

    let res = registry.reserve_for_url(url);
    queue
        .submit_claimed_with_reservation(Work::Other("started"), unstarted, res.clone())
        .await
        .unwrap();

    for _ in 0..200 {
        if queue.get_status(url).is_none() {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(
        queue.active_registration_claim(url).is_none(),
        "completed claim retires active token"
    );
    assert_eq!(
        queue.reservation_for_claim(unstarted),
        Some(res.clone()),
        "reservation stays correlated with the claim token past completion"
    );
    let pins = queue.published_pins_for_claim(unstarted);
    let pins_again = queue.published_pins_for_claim(unstarted);
    let pins_by_res = queue.published_pins_for_reservation(&res);
    assert!(
        pins.ptr_eq(&pins_again) && pins.ptr_eq(&pins_by_res),
        "published pin reads must return the shared immutable snapshot handle without copying"
    );
    assert_eq!(pins.len(), 2);
    assert!(pins.contains_id(rank0.as_str()) && pins.contains_id(rank1.as_str()));
    queue.record_published_workers(unstarted, [rank0.clone(), rank1.clone()]);
    let pins_after_dedup = queue.published_pins_for_claim(unstarted);
    assert_eq!(
        pins_after_dedup.len(),
        2,
        "hash-backed published_pins deduplicates repeated worker IDs"
    );
    assert!(
        pins.ptr_eq(&pins_after_dedup),
        "re-recording existing IDs must not copy-on-write the shared snapshot"
    );

    // Pruning before TTL keeps the record; pruning past TTL removes it cleanly.
    let now = AttemptState::now_unix_secs();
    queue.attempts.prune_expired_claims(now + 100, 300);
    assert!(queue.reservation_for_claim(unstarted).is_some());
    assert!(!queue.published_pins_for_reservation(&res).is_empty());
    queue.attempts.prune_expired_claims(now + 400, 300);
    assert_eq!(queue.reservation_for_claim(unstarted), None);
    assert!(queue.published_pins_for_claim(unstarted).is_empty());
    assert!(queue.published_pins_for_reservation(&res).is_empty());
    assert!(!queue.attempts.reservation_claims.contains_key(&res));
}

#[tokio::test]
async fn active_registration_claim_tracks_mode_and_ignores_upsert_and_replace() {
    let script = ScriptQueue::<WorkerJob>::new(false);
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 4,
            max_concurrent_jobs: 1,
        },
        Arc::downgrade(&script.host),
    );
    let url_create = "http://mode-create:8000";
    let url_upsert = "http://mode-upsert:8000";
    let url_replace = "http://mode-replace:8000";
    let make_add = |url: &str, mode: WorkerRegistrationMode| WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };

    let create_job = make_add(url_create, WorkerRegistrationMode::CreateOnly);
    let create_token = queue
        .claim_token_if_idle(&create_job)
        .expect("CreateOnly claims idle URL");
    assert_eq!(
        queue.active_registration_claim(url_create),
        Some(create_token)
    );
    assert_eq!(
        queue.claim_registration_mode(create_token),
        Some(WorkerRegistrationMode::CreateOnly)
    );

    let _permits = queue.concurrency_limit.acquire_many(1).await.unwrap();
    let upsert_job = make_add(url_upsert, WorkerRegistrationMode::Upsert);
    assert_eq!(queue.submit_unless_registering(upsert_job).await, Ok(true));
    assert_eq!(
        queue.active_registration_claim(url_upsert),
        None,
        "queued Upsert claim must not be reported as a cancellable CreateOnly claim"
    );
    let upsert_token = ClaimToken(*queue.attempts.claim_tokens.get(url_upsert).unwrap());
    assert_eq!(
        queue.claim_registration_mode(upsert_token),
        Some(WorkerRegistrationMode::Upsert)
    );

    let replace_job = make_add(
        url_replace,
        WorkerRegistrationMode::ReplaceById {
            worker_id: "w-1".to_string(),
            expected_revision: 1,
        },
    );
    queue
        .submit(replace_job)
        .await
        .expect("ReplaceById submits");
    assert_eq!(
        queue.active_registration_claim(url_replace),
        None,
        "queued ReplaceById claim must not be reported as a cancellable CreateOnly claim"
    );
    drop(script);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_a_cancelled_blocked_retry_suppresses_older_failure_before_unbinding() {
    use std::sync::mpsc as std_mpsc;

    use crate::{registry::ReleaseReservationOutcome, test_support::WorkerRegistry};

    struct DropOrderHost {
        registry: Arc<WorkerRegistry>,
        first_pause: Mutex<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>,
        release_first: Mutex<Option<oneshot::Sender<()>>>,
        first_finished: Mutex<Option<std_mpsc::Receiver<()>>>,
    }

    #[async_trait]
    impl JobHost for DropOrderHost {
        type Job = Work;
        const NAME: &'static str = "DropOrderHost";

        fn mark_reservation(&self, job: &Work) -> Option<Reservation> {
            self.registry.get_reservation_by_url(job.key())
        }

        async fn execute(
            self: &Arc<Self>,
            _job: &Work,
            _run: &JobRun<'_>,
        ) -> Result<String, String> {
            Ok("done".to_string())
        }

        async fn execute_with_reservation(
            self: &Arc<Self>,
            job: &Work,
            _run: &JobRun<'_>,
            _reservation_run: &ReservationRun<'_>,
        ) -> Result<String, String> {
            if matches!(job, Work::Other("first")) {
                let (entered, release) = self.first_pause.lock().unwrap().take().unwrap();
                let _ = entered.send(());
                let _ = release.await;
                return Err("late first failure after unbind".to_string());
            }
            Ok("done".to_string())
        }

        fn failed_with_reservation(
            &self,
            job: &Work,
            reservation: &Reservation,
            keep_failure: &mut dyn FnMut(FailureRecordMode),
        ) -> bool {
            match self
                .registry
                .release_reservation_if_generation(job.key(), reservation, || {
                    keep_failure(FailureRecordMode::ReplaceOlderForUrl);
                }) {
                ReleaseReservationOutcome::Released => true,
                ReleaseReservationOutcome::WorkerLive | ReleaseReservationOutcome::NotReserved => {
                    keep_failure(FailureRecordMode::ReplaceOlderForUrl);
                    true
                }
                ReleaseReservationOutcome::Rebound => {
                    keep_failure(FailureRecordMode::KeepOtherIdsForUrl);
                    true
                }
                ReleaseReservationOutcome::Superseded => false,
            }
        }

        fn release_unsubmitted(
            &self,
            job: &Work,
            reservation: &Reservation,
            before_release: &mut dyn FnMut(),
        ) -> bool {
            let released = matches!(
                self.registry.release_reservation_if_generation(
                    job.key(),
                    reservation,
                    before_release,
                ),
                ReleaseReservationOutcome::Released
            );
            if let Some(tx) = self.release_first.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.first_finished.lock().unwrap().take() {
                rx.recv_timeout(Duration::from_secs(5))
                    .expect("older attempt finishes during release_unsubmitted");
            }
            released
        }
    }

    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    let (first_done_tx, first_done_rx) = std_mpsc::channel();
    let registry = Arc::new(WorkerRegistry::new());
    let host = Arc::new(DropOrderHost {
        registry: Arc::clone(&registry),
        first_pause: Mutex::new(Some((entered_tx, release_rx))),
        release_first: Mutex::new(Some(release_tx)),
        first_finished: Mutex::new(Some(first_done_rx)),
    });
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 2,
        },
        Arc::downgrade(&host),
    );

    let url = Work::Other("first").key();
    let first_res = registry.reserve_for_url(url);
    let first_queue = Arc::clone(&queue);
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned job handle before returning"
    )]
    let first_task = tokio::spawn(async move {
        let outcome = first_queue
            .submit_and_wait(Work::Other("first"), Duration::from_secs(5))
            .await;
        let _ = first_done_tx.send(());
        outcome
    });
    entered_rx.await.unwrap();

    queue.status_map.remove(url);
    let held = queue.tx.reserve().await.unwrap();
    let retry_token = queue
        .claim_token_if_idle(&Work::Other("retry"))
        .expect("retry claims idle key");
    let retry_res = registry.reserve_for_url(url);
    assert_eq!(retry_res.id(), first_res.id());
    assert!(retry_res.generation() > first_res.generation());

    let mut retry_submit = Box::pin(queue.submit_claimed_with_reservation(
        Work::Other("retry"),
        retry_token,
        retry_res.clone(),
    ));
    assert!(
        tokio::time::timeout(Duration::from_millis(5), &mut retry_submit)
            .await
            .is_err()
    );
    queue.set_claim_cancel_mark(retry_token);

    drop(retry_submit);
    drop(held);
    assert!(matches!(
        first_task.await.unwrap(),
        Err(JobOutcomeError::Failed(_))
    ));
    assert!(
        queue.get_status(first_res.id().as_str()).is_none(),
        "older attempt must not resurrect a cancelled retry's deleted ID between release and drop cleanup"
    );
    assert!(
        !queue
            .attempts
            .failure_generations
            .contains_key(first_res.id().as_str()),
        "suppression tombstone must prune once all attempts finish"
    );
    assert!(
        !queue
            .attempts
            .active_reservations
            .contains_key(first_res.id().as_str()),
        "active_reservations must be empty once all attempts finish"
    );
}

#[tokio::test]
async fn deferred_registration_preserves_explicit_claim_token_and_abandon_retires_marks() {
    let registry = Arc::new(crate::test_support::WorkerRegistry::new());
    let script = ScriptQueue::<WorkerJob>::new(false);
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 4,
            max_concurrent_jobs: 1,
        },
        Arc::downgrade(&script.host),
    );
    let url = "http://deferred-token-preserve:8000";
    let add = WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };

    // Conditional claim ownership detects displacement and abandons cleanly without leaking marks.
    let token_a = queue.claim_token_if_idle(&add).expect("claim A");
    assert!(queue.owns_active_claim(url, add.job_type(), token_a));
    queue.set_claim_cancel_mark(token_a);
    queue
        .status_map
        .insert(url.to_string(), JobStatus::processing("UpdateWorker", url));
    assert!(!queue.owns_active_claim(url, add.job_type(), token_a));
    queue.abandon_unsubmitted_claim(url, add.job_type(), token_a);
    assert!(!queue.attempts.claim_cancel_marks.contains(&token_a));
    assert!(!queue.attempts.claim_mark_holders.contains_key(&token_a));

    // A CreateOnly job deferred behind UpdateWorker receives a stable ClaimToken kept through run_kept.
    assert_eq!(queue.submit_or_defer(add).await, Ok(false));
    let deferred_token = queue
        .active_registration_claim(url)
        .expect("deferred CreateOnly exposes explicit ClaimToken");
    assert_ne!(deferred_token, token_a);

    // suppress_failures_for_reservation removes terminal + provisional failures and prunes when idle.
    let res1 = registry.reserve_for_url(url);
    let res2 = registry.reserve_for_url(url);
    queue.attempts.record_provisional_failure(
        res1.id().as_str(),
        res1.generation(),
        JobStatus::failed("AddWorker", url, "old".to_string()),
    );
    queue.attempts.restore_provisional_failure(
        &queue.status_map,
        res1.id().as_str(),
        res2.generation(),
    );
    assert!(queue.get_status(res1.id().as_str()).is_some());
    queue.suppress_failures_for_reservation(&res2);
    assert!(queue.get_status(res1.id().as_str()).is_none());
    assert!(!queue
        .attempts
        .failure_generations
        .contains_key(res1.id().as_str()));
    drop(script);
}
