use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
    time::Instant,
};

use super::*;
use crate::{
    jobs::{WorkerJob, WorkerJobs, WorkerRegistrationMode},
    worker::{WorkerSpec, WorkerUpdateRequest},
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
    assert!(script.queue.claim_if_idle(&job).is_some());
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
    let claim = queue.claim_if_idle(&job).expect("claim acquired");
    let mut submit = Box::pin(queue.submit_claimed(job, claim));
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
        slot: InFlightSlot {
            track: Arc::clone(&queue.track),
            key: String::new(),
            seq: 0,
            status_key: None,
            is_removal: false,
            pins: None,
            armed: false,
        },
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
    let claim = queue.claim_if_idle(&add).expect("claim acquired");
    let mut create = Box::pin(queue.submit_claimed(add, claim));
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
    assert!(queue
        .claim_if_idle(&WorkerJob::Add {
            spec: Box::new(WorkerSpec::new(remove_many)),
            mode: WorkerRegistrationMode::Upsert,
            asker: WorkerJobAsker::Discovery,
            expected_pool_tls_digest: None,
        })
        .is_some());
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
        &queue.track,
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
        assert!(queue.claim_if_idle(&registration).is_some());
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
        assert!(!queue
            .track
            .urls
            .get(key)
            .is_some_and(|meta| !meta.unowned.is_empty()));
    }
}

type RunningJob<J> = (J, oneshot::Sender<Result<String, String>>);

type StandingCheck = Box<dyn Fn(&str, &[String]) -> bool + Send + Sync>;

struct GatedHost<J: QueueJob> {
    running: mpsc::UnboundedSender<RunningJob<J>>,
    fresh_urls: DashSet<String>,
    registered_ids: DashMap<String, Vec<String>>,
    standing_check: OnceLock<StandingCheck>,
}

#[async_trait]
impl<J: QueueJob> JobHost for GatedHost<J> {
    type Job = J;
    const NAME: &'static str = "Gated";

    fn registration_stands(&self, job: &J, registered_ids: &[String]) -> bool {
        self.standing_check
            .get()
            .is_none_or(|check| check(job.key(), registered_ids))
    }

    async fn execute(self: &Arc<Self>, job: &J, run: &JobRun<'_>) -> Result<String, String> {
        let (done_tx, done_rx) = oneshot::channel();
        self.running.send((job.clone(), done_tx)).unwrap();
        let outcome = done_rx.await.unwrap();
        if outcome.is_ok() {
            if self.fresh_urls.contains(job.key()) {
                run.registered_fresh_id.store(true, Ordering::Relaxed);
            }
            if let Some(ids) = self.registered_ids.get(job.key()) {
                let _ = run.registered_worker_ids.set(ids.clone());
            }
        }
        outcome
    }
}

struct GatedQueue<J: QueueJob> {
    _host: Arc<GatedHost<J>>,
    queue: Arc<JobQueue<GatedHost<J>>>,
    running: mpsc::UnboundedReceiver<RunningJob<J>>,
}

fn gated_queue<J: QueueJob>(config: JobQueueConfig) -> GatedQueue<J> {
    let (tx, rx) = mpsc::unbounded_channel();
    let host = Arc::new(GatedHost {
        running: tx,
        fresh_urls: DashSet::new(),
        registered_ids: DashMap::new(),
        standing_check: OnceLock::new(),
    });
    let queue = JobQueue::new(config, Arc::downgrade(&host));
    GatedQueue {
        _host: host,
        queue,
        running: rx,
    }
}

async fn wait_until(mut check: impl FnMut() -> bool, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !check() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::task::yield_now().await;
    }
}

async fn start_waiting<H: JobHost>(
    queue: &JobQueue<H>,
    job: H::Job,
) -> std::pin::Pin<Box<impl std::future::Future<Output = Result<String, JobOutcomeError>> + '_>> {
    let mut fut = Box::pin(queue.submit_and_wait(job, Duration::from_secs(5)));
    let polled = std::future::poll_fn(|cx| {
        std::task::Poll::Ready(std::future::Future::poll(fut.as_mut(), cx))
    })
    .await;
    assert!(polled.is_pending(), "submitted job awaits completion");
    fut
}

#[tokio::test]
async fn plain_removal_behind_registration_keeps_later_submit_or_defer_deferred_until_done() {
    for (url, id_str, mode) in [
        (
            "http://drain-race-put:8000",
            "w-drain-put",
            WorkerRegistrationMode::ReplaceById {
                worker_id: "w-drain-put".to_string(),
                expected_revision: 1,
            },
        ),
        (
            "http://drain-race-upsert:8000",
            "w-drain-upsert",
            WorkerRegistrationMode::Upsert,
        ),
    ] {
        let GatedQueue {
            _host,
            queue,
            mut running,
        } = gated_queue::<WorkerJob>(JobQueueConfig {
            queue_capacity: 4,
            max_concurrent_jobs: 4,
        });
        let jobs: &dyn WorkerJobs = &*queue;
        let id = WorkerId::from_string(id_str.to_string());

        let reg_job = WorkerJob::Add {
            spec: Box::new(WorkerSpec::new(url)),
            mode,
            asker: WorkerJobAsker::Api,
            expected_pool_tls_digest: None,
        };
        let reg_wait = start_waiting(&queue, reg_job).await;
        let (first_job, reg_done) = next(&mut running).await;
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

        reg_done.send(Ok("replaced".to_string())).unwrap();
        assert_eq!(reg_wait.await, Ok("replaced".to_string()));

        assert!(
            jobs.job_in_flight(url),
            "health removal must stay visible to job_in_flight after overlapping registration ends"
        );
        let api_delete = WorkerJob::Remove {
            url: url.to_string(),
            expected_revisions: Some(HashMap::from([(id.as_str().to_string(), None)])),
            asker: WorkerJobAsker::Api,
        };
        assert_eq!(
            queue.submit_or_defer(api_delete).await,
            Ok(false),
            "DELETE submitted after registration ended must be deferred while health removal drains"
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
        assert!(queue.track.urls.is_empty());
    }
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
    assert!(queue.track.urls.is_empty());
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
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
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
        .get_worker_status(concurrent_url, "w-put")
        .expect("failed overlapping PUT must record terminal status bound to worker id");
    assert_eq!(status.job_type, WorkerJob::REGISTRATION_TYPE);
    assert_eq!(status.status, "failed");
    assert_eq!(status.message.as_deref(), Some("revision mismatch"));
    assert!(queue.get_status(concurrent_url).is_none());
    assert!(queue
        .get_worker_status(concurrent_url, "w-successor")
        .is_none());

    let queued_url = "http://put-queued:8000";
    let put_queued = |id: &str| WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(queued_url)),
        mode: WorkerRegistrationMode::ReplaceById {
            worker_id: id.to_string(),
            expected_revision: 1,
        },
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    queue.submit(put_queued("w-put-q")).await.unwrap();
    let (_first, put1_done) = next(&mut running).await;
    let hold_permits = queue
        .concurrency_limit
        .clone()
        .acquire_many_owned(2)
        .await
        .unwrap();
    queue.submit(put_queued("w-put-q")).await.unwrap();

    put1_done.send(Ok("replaced".to_string())).unwrap();
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    assert!(
        jobs.job_in_flight(queued_url),
        "queued second PUT must remain in flight after first PUT clears status"
    );

    drop(hold_permits);
    let (_second, put2_done) = next(&mut running).await;
    let processing = queue
        .get_worker_status(queued_url, "w-put-q")
        .expect("queued second PUT records processing status under worker id");
    assert_eq!(processing.job_type, WorkerJob::REGISTRATION_TYPE);
    assert_eq!(processing.status, "processing");

    put2_done
        .send(Err("revision mismatch".to_string()))
        .unwrap();
    wait_until(|| !jobs.job_in_flight(queued_url), "queued PUT finished").await;
    let failed = queue
        .get_worker_status(queued_url, "w-put-q")
        .expect("queued second PUT records failed terminal status under worker id");
    assert_eq!(failed.job_type, WorkerJob::REGISTRATION_TYPE);
    assert_eq!(failed.status, "failed");
    assert_eq!(failed.message.as_deref(), Some("revision mismatch"));
    assert!(!queue
        .track
        .urls
        .get(queued_url)
        .is_some_and(|meta| !meta.unowned.is_empty()));
}

fn patch_job(url: &str) -> WorkerJob {
    WorkerJob::Update {
        url: url.to_string(),
        update: Box::new(WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        }),
        asker: WorkerJobAsker::Api,
    }
}

#[tokio::test]
async fn unowned_removal_refuses_same_type_claim_if_idle_until_finished() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 4,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;
    let url = "http://claim-removal-race:8000";
    let id = WorkerId::from_string("w-claim".to_string());

    let registration = WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let reg_claim = queue.claim_if_idle(&registration).expect("claim acquired");
    queue.submit_claimed(registration, reg_claim).await.unwrap();
    let (_reg, reg_done) = next(&mut running).await;

    jobs.remove_workers_at(
        url.to_string(),
        vec![(id.clone(), 1)],
        WorkerJobAsker::Health,
    )
    .await
    .unwrap();
    let (_health, health_done) = next(&mut running).await;

    let cleanup = WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: Some(HashMap::from([(id.as_str().to_string(), Some(1))])),
        asker: WorkerJobAsker::Api,
    };
    assert!(
        queue.claim_if_idle(&cleanup).is_none(),
        "unowned removal in flight must refuse same-type claim_if_idle"
    );

    reg_done.send(Err("post failed".to_string())).unwrap();
    wait_until(
        || queue.get_status(url).is_some_and(|s| s.status == "failed"),
        "registration failed",
    )
    .await;
    assert!(
        queue.claim_if_idle(&cleanup).is_none(),
        "same-type claim_if_idle must stay refused after registration ends while removal runs"
    );

    health_done.send(Ok("drained".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url), "health removal finished").await;
    assert!(
        queue.claim_if_idle(&cleanup).is_some(),
        "same-type claim_if_idle succeeds once the unowned removal finishes"
    );
}

#[tokio::test]
async fn adopted_patch_completion_does_not_clear_newer_patch_or_release_deferred_delete() {
    for (url, reg_job) in [
        (
            "http://adopt-patch-put:8000",
            WorkerJob::Add {
                spec: Box::new(WorkerSpec::new("http://adopt-patch-put:8000")),
                mode: WorkerRegistrationMode::ReplaceById {
                    worker_id: "w-adopt".to_string(),
                    expected_revision: 1,
                },
                asker: WorkerJobAsker::Api,
                expected_pool_tls_digest: None,
            },
        ),
        (
            "http://adopt-patch-upsert:8000",
            WorkerJob::Add {
                spec: Box::new(WorkerSpec::new("http://adopt-patch-upsert:8000")),
                mode: WorkerRegistrationMode::Upsert,
                asker: WorkerJobAsker::Discovery,
                expected_pool_tls_digest: None,
            },
        ),
    ] {
        let GatedQueue {
            _host,
            queue,
            mut running,
        } = gated_queue::<WorkerJob>(JobQueueConfig {
            queue_capacity: 8,
            max_concurrent_jobs: 4,
        });
        let jobs: &dyn WorkerJobs = &*queue;

        queue.submit(reg_job).await.unwrap();
        let (_reg, reg_done) = next(&mut running).await;

        let hold_permits = queue
            .concurrency_limit
            .clone()
            .acquire_many_owned(4)
            .await
            .unwrap();
        let patch1_wait = start_waiting(&queue, patch_job(url)).await;

        reg_done.send(Ok("reg done".to_string())).unwrap();
        wait_until(
            || {
                queue
                    .get_worker_status(url, "w-adopt")
                    .is_none_or(|s| s.job_type != WorkerJob::REGISTRATION_TYPE)
            },
            "registration finished",
        )
        .await;

        drop(hold_permits);
        let (p1, p1_done) = next(&mut running).await;
        assert_eq!(p1.job_type(), WorkerJob::UPDATE_TYPE);

        queue.submit(patch_job(url)).await.unwrap();
        let (p2, p2_done) = next(&mut running).await;
        assert_eq!(p2.job_type(), WorkerJob::UPDATE_TYPE);

        let delete = WorkerJob::Remove {
            url: url.to_string(),
            expected_revisions: None,
            asker: WorkerJobAsker::Api,
        };
        assert_eq!(queue.submit_or_defer(delete).await, Ok(false));

        p1_done.send(Ok("patch 1 done".to_string())).unwrap();
        assert_eq!(patch1_wait.await, Ok("patch 1 done".to_string()));
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }

        assert!(
            jobs.job_in_flight(url),
            "second PATCH must stay in flight after adopted first PATCH finishes ({url})"
        );
        let status = queue.get_status(url).expect(
            "adopted first PATCH completion must not clear newer second PATCH's active status",
        );
        assert_eq!(status.job_type, WorkerJob::UPDATE_TYPE);
        assert_eq!(status.status, "processing");
        assert!(
            running.try_recv().is_err(),
            "deferred DELETE must not start while second PATCH is still running ({url})"
        );

        p2_done.send(Ok("patch 2 done".to_string())).unwrap();
        let (kept_delete, delete_done) = next(&mut running).await;
        assert_eq!(kept_delete.job_type(), WorkerJob::REMOVAL_TYPE);
        delete_done.send(Ok("deleted".to_string())).unwrap();
        wait_until(|| !jobs.job_in_flight(url), "deferred delete done").await;
    }
}

#[tokio::test]
async fn later_successful_patch_retires_earlier_patch_failure_without_clearing_newer_claim() {
    for (url, reg_job) in [
        (
            "http://retire-patch-put:8000",
            WorkerJob::Add {
                spec: Box::new(WorkerSpec::new("http://retire-patch-put:8000")),
                mode: WorkerRegistrationMode::ReplaceById {
                    worker_id: "w-retire".to_string(),
                    expected_revision: 1,
                },
                asker: WorkerJobAsker::Api,
                expected_pool_tls_digest: None,
            },
        ),
        (
            "http://retire-patch-upsert:8000",
            WorkerJob::Add {
                spec: Box::new(WorkerSpec::new("http://retire-patch-upsert:8000")),
                mode: WorkerRegistrationMode::Upsert,
                asker: WorkerJobAsker::Discovery,
                expected_pool_tls_digest: None,
            },
        ),
    ] {
        let GatedQueue {
            _host,
            queue,
            mut running,
        } = gated_queue::<WorkerJob>(JobQueueConfig {
            queue_capacity: 8,
            max_concurrent_jobs: 4,
        });
        let jobs: &dyn WorkerJobs = &*queue;

        let reg_wait = start_waiting(&queue, reg_job).await;
        let (_reg, reg_done) = next(&mut running).await;

        queue.submit(patch_job(url)).await.unwrap();
        let (_p1, p1_done) = next(&mut running).await;
        queue.submit(patch_job(url)).await.unwrap();
        let (_p2, p2_done) = next(&mut running).await;

        reg_done.send(Ok("reg done".to_string())).unwrap();
        assert_eq!(reg_wait.await, Ok("reg done".to_string()));

        p1_done.send(Err("patch 1 failed".to_string())).unwrap();
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
        p2_done.send(Ok("patch 2 succeeded".to_string())).unwrap();
        wait_until(|| !jobs.job_in_flight(url), "both patches finished").await;

        assert!(
            queue.get_status(url).is_none(),
            "later successful PATCH must retire earlier PATCH failure ({url})"
        );
    }

    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 8,
        max_concurrent_jobs: 4,
    });
    let url = "http://retire-patch-newer-claim:8000";
    let upsert = WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode: WorkerRegistrationMode::Upsert,
        asker: WorkerJobAsker::Discovery,
        expected_pool_tls_digest: None,
    };
    queue.submit(upsert).await.unwrap();
    let (_reg, reg_done) = next(&mut running).await;

    queue.submit(patch_job(url)).await.unwrap();
    let (_p1, p1_done) = next(&mut running).await;
    let p2_wait = start_waiting(&queue, patch_job(url)).await;
    let (_p2, p2_done) = next(&mut running).await;

    reg_done.send(Ok("reg done".to_string())).unwrap();
    wait_until(|| queue.get_status(url).is_none(), "reg cleared").await;

    p1_done.send(Err("patch 1 failed".to_string())).unwrap();
    wait_until(
        || queue.get_status(url).is_some_and(|s| s.status == "failed"),
        "patch 1 failure recorded",
    )
    .await;

    let newer_post = WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    assert!(queue.claim_if_idle(&newer_post).is_some());

    p2_done.send(Ok("patch 2 succeeded".to_string())).unwrap();
    assert_eq!(p2_wait.await, Ok("patch 2 succeeded".to_string()));
    let status = queue
        .get_status(url)
        .expect("earlier PATCH completion must not clear a newer claim");
    assert_eq!(status.job_type, WorkerJob::REGISTRATION_TYPE);
    assert_eq!(status.status, "pending");
}

#[tokio::test]
async fn overlapping_put_failing_before_first_put_clears_status_keeps_failure() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 4,
        max_concurrent_jobs: 2,
    });
    let jobs: &dyn WorkerJobs = &*queue;
    let url = "http://put-fail-before-first-clears:8000";
    let put = move || WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode: WorkerRegistrationMode::ReplaceById {
            worker_id: "w-put-race".to_string(),
            expected_revision: 1,
        },
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };

    queue.submit(put()).await.unwrap();
    let (_put1, put1_done) = next(&mut running).await;

    let put2_wait = start_waiting(&queue, put()).await;
    let (_put2, put2_done) = next(&mut running).await;

    put2_done
        .send(Err("revision mismatch".to_string()))
        .unwrap();
    assert_eq!(
        put2_wait.await,
        Err(JobOutcomeError::Failed("revision mismatch".to_string()))
    );

    put1_done.send(Ok("replaced".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url), "both PUTs finished").await;

    let status = queue
        .get_worker_status(url, "w-put-race")
        .expect("second PUT failure before first PUT clears status must not be discarded");
    assert_eq!(status.job_type, WorkerJob::REGISTRATION_TYPE);
    assert_eq!(status.status, "failed");
    assert_eq!(status.message.as_deref(), Some("revision mismatch"));
    assert!(queue.get_status(url).is_none());
    assert!(queue.get_worker_status(url, "w-other").is_none());
}

#[tokio::test]
async fn newer_successful_patch_or_put_suppresses_older_failure_when_last_unowned_completes() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 8,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;

    let patch_url = "http://patch2-ok-patch1-fail:8000";
    let p1_wait = start_waiting(&queue, patch_job(patch_url)).await;
    let (_p1, p1_done) = next(&mut running).await;
    queue.submit(patch_job(patch_url)).await.unwrap();
    let (_p2, p2_done) = next(&mut running).await;

    p2_done.send(Ok("patch 2 succeeded".to_string())).unwrap();
    wait_until(
        || queue.get_status(patch_url).is_none(),
        "patch 2 cleared status",
    )
    .await;
    p1_done
        .send(Err("stale patch 1 failed".to_string()))
        .unwrap();
    assert_eq!(
        p1_wait.await,
        Err(JobOutcomeError::Failed("stale patch 1 failed".to_string()))
    );
    wait_until(|| !jobs.job_in_flight(patch_url), "both patches finished").await;
    assert!(
        queue.get_status(patch_url).is_none(),
        "older PATCH failure must not resurface after newer PATCH succeeded"
    );

    let reg_url = "http://reg-patch2-ok-patch1-fail:8000";
    let upsert = WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(reg_url)),
        mode: WorkerRegistrationMode::Upsert,
        asker: WorkerJobAsker::Discovery,
        expected_pool_tls_digest: None,
    };
    let reg_wait = start_waiting(&queue, upsert).await;
    let (_reg, reg_done) = next(&mut running).await;
    queue.submit(patch_job(reg_url)).await.unwrap();
    let (_p1, p1_done) = next(&mut running).await;
    queue.submit(patch_job(reg_url)).await.unwrap();
    let (_p2, p2_done) = next(&mut running).await;

    reg_done.send(Ok("reg done".to_string())).unwrap();
    assert_eq!(reg_wait.await, Ok("reg done".to_string()));
    p2_done.send(Ok("patch 2 succeeded".to_string())).unwrap();
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    p1_done
        .send(Err("stale patch 1 failed".to_string()))
        .unwrap();
    wait_until(|| !jobs.job_in_flight(reg_url), "all jobs finished").await;
    assert!(
        queue.get_status(reg_url).is_none(),
        "older queued PATCH failure behind registration must not resurface after newer PATCH succeeded"
    );

    let put_url = "http://put2-ok-put1-fail:8000";
    let put = move || WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(put_url)),
        mode: WorkerRegistrationMode::ReplaceById {
            worker_id: "w-put-rev".to_string(),
            expected_revision: 1,
        },
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let put1_wait = start_waiting(&queue, put()).await;
    let (_put1, put1_done) = next(&mut running).await;
    queue.submit(put()).await.unwrap();
    let (_put2, put2_done) = next(&mut running).await;

    put2_done
        .send(Ok("put 2 won revision race".to_string()))
        .unwrap();
    wait_until(
        || queue.get_worker_status(put_url, "w-put-rev").is_none(),
        "put 2 cleared replacement status",
    )
    .await;
    put1_done
        .send(Err("stale put 1 revision mismatch".to_string()))
        .unwrap();
    assert_eq!(
        put1_wait.await,
        Err(JobOutcomeError::Failed(
            "stale put 1 revision mismatch".to_string()
        ))
    );
    wait_until(|| !jobs.job_in_flight(put_url), "both PUTs finished").await;
    assert!(
        queue.get_worker_status(put_url, "w-put-rev").is_none(),
        "older PUT failure must not resurface after newer PUT succeeded"
    );
    assert!(queue.get_status(put_url).is_none());
    assert!(queue.track.urls.is_empty());
}

#[tokio::test]
async fn displaced_cleanup_claim_does_not_leak_unowned_or_block_future_delete() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 4,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;

    let url = "http://displaced-claim-submit:8000";
    let cleanup = WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    let claim = queue.claim_if_idle(&cleanup).expect("claim acquired");
    queue.submit(patch_job(url)).await.unwrap();
    let (_patch, patch_done) = next(&mut running).await;

    queue.submit_claimed(cleanup, claim).await.unwrap();
    let (_cleanup_job, cleanup_done) = next(&mut running).await;

    patch_done.send(Ok("patched".to_string())).unwrap();
    cleanup_done.send(Ok("cleaned".to_string())).unwrap();
    for _ in 0..40 {
        tokio::task::yield_now().await;
    }
    assert!(
        !jobs.job_in_flight(url),
        "displaced cleanup claim must not stay stuck in unowned after completion"
    );
    let later_delete = WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(
        queue.submit_or_defer(later_delete).await,
        Ok(true),
        "future DELETE must submit immediately rather than deferring behind a leaked claim"
    );
    let (_del, del_done) = next(&mut running).await;
    del_done.send(Ok("deleted".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url), "later delete finished").await;

    let same_type_url = "http://displaced-claim-same-type:8000";
    let cleanup2 = WorkerJob::Remove {
        url: same_type_url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    let claim2 = queue.claim_if_idle(&cleanup2).expect("claim acquired");
    jobs.remove_workers_at(
        same_type_url.to_string(),
        vec![(WorkerId::from_string("w-same".to_string()), 1)],
        WorkerJobAsker::Health,
    )
    .await
    .unwrap();
    let (_health, health_done) = next(&mut running).await;
    queue.submit_claimed(cleanup2, claim2).await.unwrap();
    let (_cleanup2_job, cleanup2_done) = next(&mut running).await;

    cleanup2_done.send(Ok("cleanup done".to_string())).unwrap();
    for _ in 0..40 {
        tokio::task::yield_now().await;
    }
    assert!(
        jobs.job_in_flight(same_type_url),
        "health removal must stay in flight after displaced cleanup finishes"
    );
    health_done.send(Ok("health done".to_string())).unwrap();
    wait_until(
        || !jobs.job_in_flight(same_type_url),
        "same-type removals finished",
    )
    .await;

    let cancel_queue = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 1,
        max_concurrent_jobs: 4,
    });
    let cancel_jobs: &dyn WorkerJobs = &*cancel_queue.queue;
    let cancel_url = "http://displaced-claim-cancel:8000";
    let mut cancel_running = cancel_queue.running;
    let cleanup3 = WorkerJob::Remove {
        url: cancel_url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    let claim3 = cancel_queue
        .queue
        .claim_if_idle(&cleanup3)
        .expect("claim acquired");
    cancel_queue
        .queue
        .submit(patch_job(cancel_url))
        .await
        .unwrap();
    let (_patch3, patch3_done) = next(&mut cancel_running).await;

    let held_slot = cancel_queue.queue.tx.reserve().await.unwrap();
    let mut parked = Box::pin(cancel_queue.queue.submit_claimed(cleanup3, claim3));
    let polled = std::future::poll_fn(|cx| {
        std::task::Poll::Ready(std::future::Future::poll(parked.as_mut(), cx))
    })
    .await;
    assert!(polled.is_pending());
    drop(parked);
    drop(held_slot);

    patch3_done.send(Ok("patched".to_string())).unwrap();
    for _ in 0..40 {
        tokio::task::yield_now().await;
    }
    assert!(
        !cancel_jobs.job_in_flight(cancel_url),
        "cancelled displaced claim must clear its unowned entry"
    );
    assert!(cancel_queue.queue.track.urls.is_empty());
}

#[tokio::test]
async fn add_worker_replace_by_id_clears_url_claim_on_success_and_failure() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 4,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;

    let ok_url = "http://add-worker-replace-ok:8000";
    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(ok_url),
            WorkerRegistrationMode::ReplaceById {
                worker_id: "w-rep-ok".to_string(),
                expected_revision: 1,
            },
            WorkerJobAsker::Api,
        )
        .await,
        Ok(true)
    );
    let (_rep_ok, rep_ok_done) = next(&mut running).await;
    assert!(jobs.job_in_flight(ok_url));
    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(ok_url),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(false),
        "overlapping registration must be refused while replacement is running"
    );
    let delete_ok = WorkerJob::Remove {
        url: ok_url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(
        queue.submit_or_defer(delete_ok).await,
        Ok(false),
        "DELETE must defer while replacement is running"
    );

    rep_ok_done.send(Ok("replaced".to_string())).unwrap();
    let (kept_del, del_done) = tokio::time::timeout(Duration::from_secs(1), next(&mut running))
        .await
        .expect("deferred DELETE must run after replacement completes");
    assert_eq!(kept_del.job_type(), WorkerJob::REMOVAL_TYPE);
    del_done.send(Ok("removed".to_string())).unwrap();
    wait_until(
        || !jobs.job_in_flight(ok_url),
        "ok replacement + delete done",
    )
    .await;
    assert!(queue.get_status(ok_url).is_none());
    assert!(queue.get_worker_status(ok_url, "w-rep-ok").is_none());
    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(ok_url),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true),
        "subsequent registration must not be blocked after successful replacement"
    );
    let (_next_reg, next_reg_done) = next(&mut running).await;
    next_reg_done.send(Ok("ok".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(ok_url), "next reg finished").await;

    let fail_url = "http://add-worker-replace-fail:8000";
    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(fail_url),
            WorkerRegistrationMode::ReplaceById {
                worker_id: "w-rep-fail".to_string(),
                expected_revision: 2,
            },
            WorkerJobAsker::Api,
        )
        .await,
        Ok(true)
    );
    let (_rep_fail, rep_fail_done) = next(&mut running).await;
    rep_fail_done
        .send(Err("revision mismatch".to_string()))
        .unwrap();
    for _ in 0..40 {
        tokio::task::yield_now().await;
    }
    assert!(
        !jobs.job_in_flight(fail_url),
        "failed replacement through add_worker must not leave URL permanently in flight"
    );
    assert!(
        queue.get_status(fail_url).is_none(),
        "failed replacement must not leave a pending registration on the URL"
    );
    let failed = queue
        .get_worker_status(fail_url, "w-rep-fail")
        .expect("failed replacement status must remain visible under worker id");
    assert_eq!(failed.status, "failed");
    assert_eq!(failed.message.as_deref(), Some("revision mismatch"));
    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(fail_url),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true),
        "subsequent registration must succeed after failed replacement"
    );
    let (_after_fail, after_fail_done) = next(&mut running).await;
    after_fail_done.send(Ok("ok".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(fail_url), "after-fail reg finished").await;
}

#[test]
fn claim_unless_in_flight_holds_status_lock_through_owner_update() {
    use dashmap::try_result::TryResult;

    let status_map = Arc::new(DashMap::<String, JobStatus>::new());
    let urls = Arc::new(DashMap::<String, slots::UrlMeta>::new());
    let url = "http://claim-lock-order:8000";
    urls.insert(url.to_string(), slots::UrlMeta::default());

    let shard_reader = urls.get(url).expect("read lock on urls shard");
    let started = Arc::new(std::sync::Barrier::new(2));
    let s_status = Arc::clone(&status_map);
    let s_urls = Arc::clone(&urls);
    let s_started = Arc::clone(&started);
    let claimer = std::thread::spawn(move || {
        s_started.wait();
        StatusTrack::claim_unless_in_flight_in(
            &s_status,
            &s_urls,
            url,
            "RemoveWorker",
            true,
            None,
            1,
        )
    });
    started.wait();

    let deadline = Instant::now() + Duration::from_secs(2);
    let mut saw_locked = None;
    let mut unlocked_without_owner = false;
    while Instant::now() < deadline {
        match status_map.try_get(url) {
            TryResult::Locked => {
                let first = *saw_locked.get_or_insert_with(Instant::now);
                if first.elapsed() >= Duration::from_millis(30) {
                    break;
                }
                std::thread::yield_now();
            }
            TryResult::Present(_) => {
                unlocked_without_owner = urls.get(url).and_then(|m| m.owner_seq()).is_none();
                break;
            }
            TryResult::Absent => std::thread::yield_now(),
        }
    }
    drop(shard_reader);
    assert!(claimer.join().unwrap());
    assert!(
        !unlocked_without_owner,
        "claim_unless_in_flight_in released status lock before writing urls owner"
    );
    assert_eq!(
        urls.get(url).and_then(|m| m.owner_seq()),
        Some(1),
        "owner must be recorded once claim finishes"
    );
}

#[tokio::test]
async fn has_in_flight_stays_true_across_unowned_health_removal_start() {
    let GatedQueue {
        _host,
        queue,
        running: _running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 4,
        max_concurrent_jobs: 4,
    });

    for i in 0..4_000 {
        let url = format!("http://start-race-{i}:8000");
        let mut upsert_slot = queue.track.admit(
            &url,
            WorkerJob::REGISTRATION_TYPE,
            WorkerJob::REGISTRATION_TYPE,
            false,
            None,
            None,
            None,
        );
        let mut rem_slot = queue.track.admit(
            &url,
            WorkerJob::REMOVAL_TYPE,
            WorkerJob::REGISTRATION_TYPE,
            true,
            None,
            None,
            None,
        );
        queue.track.finish(
            &url,
            WorkerJob::REGISTRATION_TYPE,
            WorkerJob::REGISTRATION_TYPE,
            &Err("probe failed".to_string()),
            false,
            &[],
            || true,
            &mut upsert_slot,
        );

        let barrier = std::sync::Barrier::new(2);
        let done = AtomicBool::new(false);
        let observed_idle = AtomicBool::new(false);

        std::thread::scope(|scope| {
            let queue_ref = &queue;
            let url_ref = &url;
            let barrier_ref = &barrier;
            let done_ref = &done;
            let observed_ref = &observed_idle;
            scope.spawn(move || {
                barrier_ref.wait();
                while !done_ref.load(Ordering::Acquire) {
                    if !queue_ref.has_in_flight(url_ref) {
                        observed_ref.store(true, Ordering::Release);
                        break;
                    }
                }
            });
            barrier.wait();
            queue.track.start(&url, WorkerJob::REMOVAL_TYPE, &rem_slot);
            done.store(true, Ordering::Release);
        });

        queue.track.finish(
            &url,
            WorkerJob::REMOVAL_TYPE,
            WorkerJob::REGISTRATION_TYPE,
            &Ok("removed".to_string()),
            false,
            &[],
            || true,
            &mut rem_slot,
        );
        assert!(
            !observed_idle.load(Ordering::Acquire),
            "has_in_flight observed idle URL while health removal transitioned from unowned to active (iter {i})"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_replacement_completion_retires_same_url_replacements_without_scanning_unrelated_keys()
{
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 8,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;

    let url1 = "http://retire-index-1:8000";
    let url2 = "http://retire-index-2:8000";
    let put = |url: &str, worker_id: &str| WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode: WorkerRegistrationMode::ReplaceById {
            worker_id: worker_id.to_string(),
            expected_revision: 1,
        },
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };

    let p1 = start_waiting(&queue, put(url1, "w-idx-1")).await;
    let (_j1, d1) = next(&mut running).await;
    d1.send(Err("put1 failed".to_string())).unwrap();
    assert!(matches!(p1.await, Err(JobOutcomeError::Failed(_))));

    let p2 = start_waiting(&queue, put(url2, "w-idx-2")).await;
    let (_j2, d2) = next(&mut running).await;
    d2.send(Err("put2 failed".to_string())).unwrap();
    assert!(matches!(p2.await, Err(JobOutcomeError::Failed(_))));

    let unrelated = {
        use dashmap::try_result::TryResult;
        let rep1 = replace_key("w-idx-1");
        let _u1 = queue.status_map.entry(url1.to_string());
        let _r1 = queue.status_map.try_get_mut(&rep1);
        (0..10_000)
            .map(|i| format!("wasm-unrelated-{i}"))
            .find(|k| matches!(queue.status_map.try_get(k), TryResult::Absent))
            .expect("find unrelated status shard")
    };
    queue.status_map.insert(
        unrelated.clone(),
        JobStatus::failed("AddWasmModule", &unrelated, "err".to_string()),
    );
    let unrelated_guard = queue
        .status_map
        .get(&unrelated)
        .expect("hold read lock on unrelated status shard");

    let patch_fut = queue.submit_and_wait(patch_job(url1), Duration::from_secs(5));
    let (patch_res, ()) = tokio::join!(patch_fut, async {
        let (_pj, pd) = next(&mut running).await;
        pd.send(Ok("patched".to_string())).unwrap();
    });
    drop(unrelated_guard);

    assert_eq!(
        patch_res,
        Ok("patched".to_string()),
        "non-replacement completion must not scan or write-lock unrelated status shards"
    );
    wait_until(|| !jobs.job_in_flight(url1), "patch on url1 finished").await;
    assert!(
        queue.get_worker_status(url1, "w-idx-1").is_none(),
        "stale replacement failure on url1 must be retired by newer successful PATCH"
    );
    assert!(
        queue.track.replace_keys.get(url1).is_none(),
        "retired replacement key must be pruned from the URL index"
    );
    assert!(
        queue.get_worker_status(url2, "w-idx-2").is_some(),
        "replacement failure on unrelated url2 must remain untouched"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unclaimed_replacement_installs_url_slot_before_publishing_scoped_status() {
    use dashmap::try_result::TryResult;

    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 8,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;

    let url = "http://put-slot-before-scoped:8000";
    let worker_id = {
        let _url_status = queue.status_map.entry(url.to_string());
        let _url_meta = queue.track.urls.entry(url.to_string());
        (0..10_000)
            .map(|i| format!("w-put-order-{i}"))
            .find(|id| {
                let rk = replace_key(id);
                matches!(queue.status_map.try_get(&rk), TryResult::Absent)
                    && matches!(queue.track.urls.try_get(&rk), TryResult::Absent)
            })
            .expect("find worker id on shards distinct from url")
    };
    let rep_key = replace_key(&worker_id);
    let rep_guard = queue.status_map.entry(rep_key.clone());
    assert!(
        matches!(rep_guard, Entry::Vacant(_)),
        "scoped replacement entry starts vacant while locked"
    );

    let put = WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode: WorkerRegistrationMode::ReplaceById {
            worker_id: worker_id.clone(),
            expected_revision: 1,
        },
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let (started_tx, started_rx) = oneshot::channel();
    let q_submit = Arc::clone(&queue);
    let submit_task = Handle::current().spawn(async move {
        let _ = started_tx.send(());
        q_submit.submit(put).await.unwrap();
    });
    started_rx.await.unwrap();

    wait_until(
        || {
            matches!(
                queue.track.urls.try_get(url),
                TryResult::Present(meta) if meta.has_in_flight()
            )
        },
        "unclaimed PUT to install and unlock URL slot before acquiring replace:<id> lock",
    )
    .await;

    assert!(
        !submit_task.is_finished(),
        "unclaimed PUT must remain blocked before publishing replace:<id> while its shard is held"
    );
    assert!(
        matches!(queue.status_map.try_get(&rep_key), TryResult::Locked),
        "scoped replacement shard must still be held unpublished"
    );

    let delete = WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    let delete_admitted =
        tokio::time::timeout(Duration::from_secs(5), queue.submit_or_defer(delete))
            .await
            .expect(
                "submit_or_defer must not deadlock on url guards held across scoped status publish",
            )
            .unwrap();

    drop(rep_guard);
    submit_task.await.unwrap();

    assert!(
        !delete_admitted,
        "concurrent DELETE via submit_or_defer must defer once PUT installs URL slot"
    );

    let (first_job, first_done) = next(&mut running).await;
    assert_eq!(first_job.job_type(), WorkerJob::REGISTRATION_TYPE);
    assert!(
        queue.get_worker_status(url, &worker_id).is_some(),
        "scoped replacement status must be published once replacement shard is released"
    );
    first_done.send(Ok("replaced".to_string())).unwrap();

    let (kept_del, del_done) = tokio::time::timeout(Duration::from_secs(5), next(&mut running))
        .await
        .expect("deferred DELETE must run after PUT finishes");
    assert_eq!(kept_del.job_type(), WorkerJob::REMOVAL_TYPE);
    del_done.send(Ok("removed".to_string())).unwrap();
    wait_until(
        || !jobs.job_in_flight(url),
        "put and deferred delete finished",
    )
    .await;
}

#[tokio::test]
async fn successful_patch_during_drain_does_not_hide_failed_delete() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 8,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;

    let url1 = "http://patch-ok-then-delete-fail:8000";
    let del1 = WorkerJob::Remove {
        url: url1.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(del1).await, Ok(true));
    let (j_del1, del1_done) = next(&mut running).await;
    assert_eq!(j_del1.job_type(), WorkerJob::REMOVAL_TYPE);

    queue.submit(patch_job(url1)).await.unwrap();
    let (j_patch1, patch1_done) = next(&mut running).await;
    assert_eq!(j_patch1.job_type(), WorkerJob::UPDATE_TYPE);

    patch1_done.send(Ok("patched".to_string())).unwrap();
    wait_until(|| queue.get_status(url1).is_none(), "patch1 cleared status").await;

    del1_done.send(Err("drain timed out".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url1), "del1 finished").await;

    let status1 = queue
        .get_status(url1)
        .expect("successful PATCH during drain must not hide failed DELETE");
    assert_eq!(status1.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status1.status, "failed");
    assert_eq!(status1.message.as_deref(), Some("drain timed out"));

    let url2 = "http://delete-fail-then-patch-ok:8000";
    let del2 = WorkerJob::Remove {
        url: url2.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(del2).await, Ok(true));
    let (_j_del2, del2_done) = next(&mut running).await;

    queue.submit(patch_job(url2)).await.unwrap();
    let (_j_patch2, patch2_done) = next(&mut running).await;

    del2_done.send(Err("drain timed out".to_string())).unwrap();
    wait_until(
        || {
            queue
                .track
                .urls
                .get(url2)
                .is_some_and(|m| m.unowned.is_empty())
        },
        "del2 failure processed while patch2 still running",
    )
    .await;

    patch2_done.send(Ok("patched".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url2), "patch2 finished").await;

    let status2 = queue
        .get_status(url2)
        .expect("PATCH completing after DELETE failed during overlap must preserve failed DELETE");
    assert_eq!(status2.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status2.status, "failed");
    assert_eq!(status2.message.as_deref(), Some("drain timed out"));

    let url3 = "http://newer-delete-ok-suppresses-older-delete-fail:8000";
    jobs.remove_workers_at(
        url3.to_string(),
        vec![(WorkerId::from_string("w-del-1".to_string()), 1)],
        WorkerJobAsker::Health,
    )
    .await
    .unwrap();
    let (_old_del, old_del_done) = next(&mut running).await;
    jobs.remove_workers_at(
        url3.to_string(),
        vec![(WorkerId::from_string("w-del-1".to_string()), 2)],
        WorkerJobAsker::Health,
    )
    .await
    .unwrap();
    let (_new_del, new_del_done) = next(&mut running).await;

    new_del_done.send(Ok("removed".to_string())).unwrap();
    wait_until(
        || queue.get_status(url3).is_none(),
        "newer removal cleared status",
    )
    .await;
    old_del_done
        .send(Err("stale revision mismatch".to_string()))
        .unwrap();
    wait_until(|| !jobs.job_in_flight(url3), "both removals finished").await;
    assert!(
        queue.get_status(url3).is_none(),
        "newer successful removal must still suppress older removal failure"
    );
}

#[tokio::test]
async fn dropping_unpolled_submit_claimed_future_releases_claim() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 8,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;

    let url1 = "http://unpolled-select-loser:8000";
    let reg1 = WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url1)),
        mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let claim1 = queue.claim_if_idle(&reg1).expect("claim acquired");
    tokio::select! {
        biased;
        () = std::future::ready(()) => {}
        _ = queue.submit_claimed(reg1.clone(), claim1) => {
            panic!("ready arm must win before submit_claimed is polled");
        }
    }
    assert!(
        queue.get_status(url1).is_none(),
        "dropping unpolled submit_claimed in losing select! branch must clear pending status"
    );
    assert!(
        !jobs.job_in_flight(url1),
        "dropping unpolled submit_claimed must clear in-flight state"
    );
    assert!(
        queue.track.urls.is_empty(),
        "dropping unpolled submit_claimed must remove UrlMeta"
    );
    let retry1 = queue
        .claim_if_idle(&reg1)
        .expect("URL claim must be available for retry after unpolled drop");
    queue.submit_claimed(reg1, retry1).await.unwrap();
    let (_j1, d1) = next(&mut running).await;
    d1.send(Ok("registered".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url1), "retry finished").await;

    let url2 = "http://unpolled-starts-kept:8000";
    let reg2 = WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url2)),
        mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let claim2 = queue.claim_if_idle(&reg2).expect("claim acquired");
    let deferred_del = WorkerJob::Remove {
        url: url2.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(deferred_del).await, Ok(false));

    drop(queue.submit_claimed(reg2, claim2));

    let (kept_del, kept_del_done) =
        tokio::time::timeout(Duration::from_secs(2), next(&mut running))
            .await
            .expect("dropping unpolled submit_claimed must start deferred kept jobs");
    assert_eq!(kept_del.job_type(), WorkerJob::REMOVAL_TYPE);
    kept_del_done.send(Ok("removed".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url2), "kept removal finished").await;

    let url3 = "http://unpolled-displaced-claim:8000";
    let cleanup = WorkerJob::Remove {
        url: url3.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    let claim3 = queue.claim_if_idle(&cleanup).expect("claim acquired");
    queue.submit(patch_job(url3)).await.unwrap();
    let (_patch, patch_done) = next(&mut running).await;

    drop(queue.submit_claimed(cleanup, claim3));

    patch_done.send(Ok("patched".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url3), "patch finished").await;
    assert!(
        queue.track.urls.is_empty(),
        "dropping unpolled submit_claimed for a displaced claim must remove its unowned slot"
    );
}

#[tokio::test]
async fn late_delete_failure_does_not_appear_after_fresh_registration_succeeds() {
    let GatedQueue {
        _host: host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 8,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;

    let url1 = "http://delete-fail-after-create-ok:8000";
    let del1 = WorkerJob::Remove {
        url: url1.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(del1).await, Ok(true));
    let (j_del1, del1_done) = next(&mut running).await;
    assert_eq!(j_del1.job_type(), WorkerJob::REMOVAL_TYPE);

    let post_b = WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url1)),
        mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let claim_b = queue
        .claim_if_idle(&post_b)
        .expect("fresh POST claims URL while DELETE cleanup runs");
    queue.submit_claimed(post_b, claim_b).await.unwrap();
    let (j_post_b, post_b_done) = next(&mut running).await;
    assert_eq!(j_post_b.job_type(), WorkerJob::REGISTRATION_TYPE);

    post_b_done.send(Ok("registered".to_string())).unwrap();
    wait_until(|| queue.get_status(url1).is_none(), "post_b cleared status").await;

    del1_done
        .send(Err("policy cleanup timed out".to_string()))
        .unwrap();
    wait_until(|| !jobs.job_in_flight(url1), "del1 finished").await;

    assert!(
        queue.get_status(url1).is_none(),
        "late DELETE failure must not appear after fresh CreateOnly registration succeeded"
    );
    assert!(
        queue.get_worker_status(url1, "w-post-b").is_none(),
        "late DELETE failure must not appear on newly registered worker GET"
    );
    assert!(
        queue.track.urls.get(url1).is_none(),
        "completed URL metadata must be removed"
    );

    let url2 = "http://delete-fail-after-upsert-ok:8000";
    host.fresh_urls.insert(url2.to_string());
    let del2 = WorkerJob::Remove {
        url: url2.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(del2).await, Ok(true));
    let (_j_del2, del2_done) = next(&mut running).await;

    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url2),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (_j_upsert, upsert_done) = next(&mut running).await;

    upsert_done.send(Ok("registered".to_string())).unwrap();
    wait_until(|| queue.get_status(url2).is_none(), "upsert cleared status").await;

    del2_done
        .send(Err("policy cleanup timed out".to_string()))
        .unwrap();
    wait_until(|| !jobs.job_in_flight(url2), "del2 finished").await;

    assert!(
        queue.get_status(url2).is_none(),
        "late DELETE failure must not appear after fresh Upsert registration succeeded"
    );
    assert!(
        queue.track.urls.get(url2).is_none(),
        "completed Upsert URL metadata must be removed"
    );

    let url2b = "http://delete-fail-before-fresh-upsert-ok:8000";
    host.fresh_urls.insert(url2b.to_string());
    let del2b = WorkerJob::Remove {
        url: url2b.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(del2b).await, Ok(true));
    let (_j_del2b, del2b_done) = next(&mut running).await;

    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url2b),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (_j_upsert2b, upsert2b_done) = next(&mut running).await;

    del2b_done
        .send(Err("policy cleanup timed out".to_string()))
        .unwrap();
    wait_until(
        || {
            queue
                .track
                .urls
                .get(url2b)
                .is_some_and(|m| m.unowned.is_empty())
        },
        "del2b failure processed while fresh upsert still active",
    )
    .await;

    upsert2b_done.send(Ok("registered".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url2b), "upsert2b finished").await;

    assert!(
        queue.get_status(url2b).is_none(),
        "fresh Upsert succeeding after DELETE failed must clear deferred DELETE failure"
    );
    assert!(
        queue.track.urls.get(url2b).is_none(),
        "completed fresh Upsert URL metadata must be removed"
    );

    let url3 = "http://delete-fail-after-replace-ok:8000";
    let del3 = WorkerJob::Remove {
        url: url3.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(del3).await, Ok(true));
    let (_j_del3, del3_done) = next(&mut running).await;

    queue.submit(patch_job(url3)).await.unwrap();
    let (_j_patch3, patch3_done) = next(&mut running).await;
    patch3_done.send(Ok("patched".to_string())).unwrap();
    wait_until(|| queue.get_status(url3).is_none(), "patch3 cleared status").await;

    let put3 = WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url3)),
        mode: WorkerRegistrationMode::ReplaceById {
            worker_id: "w-put-3".to_string(),
            expected_revision: 1,
        },
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    queue.submit(put3).await.unwrap();
    let (_j_put3, put3_done) = next(&mut running).await;
    put3_done.send(Ok("replaced".to_string())).unwrap();
    wait_until(
        || queue.get_status(&replace_key("w-put-3")).is_none(),
        "put3 cleared replacement status",
    )
    .await;

    del3_done.send(Err("drain timed out".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url3), "del3 finished").await;

    let status3 = queue
        .get_status(url3)
        .expect("ReplaceById completion must not advance removal watermark or hide failed DELETE");
    assert_eq!(status3.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status3.status, "failed");
    assert_eq!(status3.message.as_deref(), Some("drain timed out"));
}

#[tokio::test]
async fn older_health_removal_start_preserves_newer_patch_failure_unless_removal_fails() {
    let GatedQueue {
        _host,
        queue,
        running: _running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 8,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;

    let url1 = "http://older-health-noop-keeps-patch-fail:8000";
    let mut rem1 = queue.track.admit(
        url1,
        WorkerJob::REMOVAL_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        true,
        None,
        None,
        None,
    );
    let mut patch1 = queue.track.admit(
        url1,
        WorkerJob::UPDATE_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        false,
        None,
        None,
        None,
    );
    queue.track.start(url1, WorkerJob::UPDATE_TYPE, &patch1);
    queue.track.finish(
        url1,
        WorkerJob::UPDATE_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Err("patch failed".to_string()),
        false,
        &[],
        || true,
        &mut patch1,
    );

    queue.track.start(url1, WorkerJob::REMOVAL_TYPE, &rem1);
    let after_start = queue
        .get_status(url1)
        .expect("newer PATCH failure must remain visible when older removal starts");
    assert_eq!(
        after_start.job_type,
        WorkerJob::UPDATE_TYPE,
        "older health removal must not overwrite newer PATCH failure on start"
    );
    assert_eq!(after_start.status, "failed");
    assert_eq!(after_start.message.as_deref(), Some("patch failed"));
    assert!(
        jobs.job_in_flight(url1),
        "unowned older removal must stay in flight until completion"
    );

    queue.track.finish(
        url1,
        WorkerJob::REMOVAL_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Ok("stale revision skipped".to_string()),
        false,
        &[],
        || true,
        &mut rem1,
    );
    let after_noop = queue
        .get_status(url1)
        .expect("stale-revision no-op removal must not erase newer PATCH failure");
    assert_eq!(after_noop.job_type, WorkerJob::UPDATE_TYPE);
    assert_eq!(after_noop.status, "failed");
    assert_eq!(after_noop.message.as_deref(), Some("patch failed"));
    assert!(!jobs.job_in_flight(url1));

    let url2 = "http://older-removal-err-publishes-over-patch-fail:8000";
    let mut rem2 = queue.track.admit(
        url2,
        WorkerJob::REMOVAL_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        true,
        None,
        None,
        None,
    );
    let mut patch2 = queue.track.admit(
        url2,
        WorkerJob::UPDATE_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        false,
        None,
        None,
        None,
    );
    queue.track.start(url2, WorkerJob::UPDATE_TYPE, &patch2);
    queue.track.finish(
        url2,
        WorkerJob::UPDATE_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Err("patch failed".to_string()),
        false,
        &[],
        || true,
        &mut patch2,
    );

    queue.track.start(url2, WorkerJob::REMOVAL_TYPE, &rem2);
    let during_rem2 = queue
        .get_status(url2)
        .expect("newer PATCH failure stays visible while older removal runs");
    assert_eq!(during_rem2.job_type, WorkerJob::UPDATE_TYPE);
    assert_eq!(during_rem2.status, "failed");

    queue.track.finish(
        url2,
        WorkerJob::REMOVAL_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Err("drain timed out".to_string()),
        false,
        &[],
        || true,
        &mut rem2,
    );
    let after_err = queue
        .get_status(url2)
        .expect("actual removal failure must publish over non-removal failure");
    assert_eq!(after_err.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(after_err.status, "failed");
    assert_eq!(after_err.message.as_deref(), Some("drain timed out"));
    assert!(!jobs.job_in_flight(url2));

    let url3 = "http://newer-removal-start-adopts-over-older-patch-fail:8000";
    let mut reg3 = queue.track.admit(
        url3,
        WorkerJob::REGISTRATION_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        false,
        None,
        None,
        None,
    );
    let mut patch3 = queue.track.admit(
        url3,
        WorkerJob::UPDATE_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        false,
        None,
        None,
        None,
    );
    let mut rem3 = queue.track.admit(
        url3,
        WorkerJob::REMOVAL_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        true,
        None,
        None,
        None,
    );
    queue.track.finish(
        url3,
        WorkerJob::REGISTRATION_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Ok("registered".to_string()),
        true,
        &[],
        || true,
        &mut reg3,
    );
    queue.track.finish(
        url3,
        WorkerJob::UPDATE_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Err("older patch failed".to_string()),
        false,
        &[],
        || true,
        &mut patch3,
    );

    queue.track.start(url3, WorkerJob::REMOVAL_TYPE, &rem3);
    let during_rem3 = queue
        .get_status(url3)
        .expect("newer health removal must adopt processing over older PATCH failure");
    assert_eq!(during_rem3.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(during_rem3.status, "processing");

    queue.track.finish(
        url3,
        WorkerJob::REMOVAL_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Ok("removed".to_string()),
        false,
        &[],
        || true,
        &mut rem3,
    );
    assert!(queue.get_status(url3).is_none());
    assert!(!jobs.job_in_flight(url3));
}

#[tokio::test]
async fn same_id_upsert_does_not_hide_failed_delete() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 8,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;

    let url1 = "http://same-id-upsert-ok-then-delete-fail:8000";
    let del1 = WorkerJob::Remove {
        url: url1.to_string(),
        expected_revisions: Some(HashMap::from([("w-same-1".to_string(), None)])),
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(del1).await, Ok(true));
    let (_j_del1, del1_done) = next(&mut running).await;

    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url1),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (_j_upsert1, upsert1_done) = next(&mut running).await;

    upsert1_done
        .send(Ok("replaced in place".to_string()))
        .unwrap();
    wait_until(
        || queue.get_status(url1).is_none(),
        "upsert1 cleared status",
    )
    .await;

    del1_done.send(Err("drain timed out".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url1), "del1 finished").await;

    let status1 = queue
        .get_worker_status(url1, "w-same-1")
        .expect("in-place same-ID Upsert must not hide a later DELETE failure");
    assert_eq!(status1.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status1.status, "failed");
    assert_eq!(status1.message.as_deref(), Some("drain timed out"));

    let url2 = "http://delete-fail-then-same-id-upsert-ok:8000";
    let del2 = WorkerJob::Remove {
        url: url2.to_string(),
        expected_revisions: Some(HashMap::from([("w-same-2".to_string(), None)])),
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(del2).await, Ok(true));
    let (_j_del2, del2_done) = next(&mut running).await;

    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url2),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (_j_upsert2, upsert2_done) = next(&mut running).await;

    del2_done.send(Err("drain timed out".to_string())).unwrap();
    wait_until(
        || {
            queue
                .track
                .urls
                .get(url2)
                .is_some_and(|m| m.unowned.is_empty())
        },
        "del2 failure processed while upsert2 still active",
    )
    .await;

    upsert2_done
        .send(Ok("replaced in place".to_string()))
        .unwrap();
    wait_until(|| !jobs.job_in_flight(url2), "upsert2 finished").await;

    let status2 = queue
        .get_worker_status(url2, "w-same-2")
        .expect("in-place same-ID Upsert finishing after DELETE failed must restore failed DELETE");
    assert_eq!(status2.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status2.status, "failed");
    assert_eq!(status2.message.as_deref(), Some("drain timed out"));
}

#[tokio::test]
async fn deferred_removal_failure_gets_fresh_timestamp_on_restore() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 8,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;
    let now_secs = || {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    };

    let url = "http://deferred-removal-fresh-ts:8000";
    let del = WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: Some(HashMap::from([("w-ts".to_string(), None)])),
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(del).await, Ok(true));
    let (_j_del, del_done) = next(&mut running).await;

    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (_j_upsert, upsert_done) = next(&mut running).await;

    del_done.send(Err("drain timed out".to_string())).unwrap();
    wait_until(
        || {
            queue
                .track
                .urls
                .get(url)
                .is_some_and(|m| m.unowned.is_empty())
        },
        "removal failure deferred while upsert active",
    )
    .await;
    let deferred_at = now_secs();

    while now_secs() <= deferred_at {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let before_restore = now_secs();

    upsert_done
        .send(Ok("replaced in place".to_string()))
        .unwrap();
    wait_until(|| !jobs.job_in_flight(url), "upsert finished").await;

    let restored = queue
        .get_worker_status(url, "w-ts")
        .expect("deferred removal failure must be restored");
    assert_eq!(restored.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(restored.status, "failed");
    assert_eq!(restored.message.as_deref(), Some("drain timed out"));
    assert!(
        restored.timestamp >= before_restore,
        "restored failure must carry restore-time timestamp ({} >= {before_restore}, deferred at {deferred_at})",
        restored.timestamp
    );
}

#[tokio::test]
async fn target_id_matching_retires_predecessor_removals_and_preserves_later_workers() {
    let GatedQueue {
        _host: host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 16,
        max_concurrent_jobs: 8,
    });
    let jobs: &dyn WorkerJobs = &*queue;

    let url1 = "http://upsert-first-health-deferred:8000";
    host.registered_ids
        .insert(url1.to_string(), vec!["w-b-1".to_string()]);
    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url1),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (_j_up1, up1_done) = next(&mut running).await;
    jobs.remove_workers_at(
        url1.to_string(),
        vec![(WorkerId::from_string("w-a-1".to_string()), 1)],
        WorkerJobAsker::Health,
    )
    .await
    .unwrap();
    let (_j_rem1, rem1_done) = next(&mut running).await;
    rem1_done
        .send(Err("policy cleanup timed out".to_string()))
        .unwrap();
    wait_until(
        || {
            queue
                .track
                .urls
                .get(url1)
                .is_some_and(|m| m.unowned.is_empty())
        },
        "health removal deferred while upsert active",
    )
    .await;
    up1_done.send(Ok("registered B".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url1), "upsert1 finished").await;
    assert!(queue.get_status(url1).is_none());
    assert!(queue.get_worker_status(url1, "w-b-1").is_none());
    assert!(queue.track.urls.get(url1).is_none());

    let url2 = "http://upsert-first-health-late:8000";
    host.registered_ids
        .insert(url2.to_string(), vec!["w-b-2".to_string()]);
    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url2),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (_j_up2, up2_done) = next(&mut running).await;
    jobs.remove_workers_at(
        url2.to_string(),
        vec![(WorkerId::from_string("w-a-2".to_string()), 1)],
        WorkerJobAsker::Health,
    )
    .await
    .unwrap();
    let (_j_rem2, rem2_done) = next(&mut running).await;
    up2_done.send(Ok("registered B".to_string())).unwrap();
    wait_until(|| queue.get_status(url2).is_none(), "upsert2 cleared").await;
    rem2_done
        .send(Err("policy cleanup timed out".to_string()))
        .unwrap();
    wait_until(|| !jobs.job_in_flight(url2), "rem2 finished").await;
    assert!(queue.get_status(url2).is_none());
    assert!(queue.get_worker_status(url2, "w-b-2").is_none());
    assert!(queue.track.urls.get(url2).is_none());

    let url3 = "http://mesh-id-and-later-worker-c:8000";
    host.registered_ids
        .insert(url3.to_string(), vec!["w-mesh-b".to_string()]);
    let del_a = WorkerJob::Remove {
        url: url3.to_string(),
        expected_revisions: Some(HashMap::from([("w-a-3".to_string(), None)])),
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(del_a).await, Ok(true));
    let (_j_del_a, del_a_done) = next(&mut running).await;
    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url3),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (_j_up3, up3_done) = next(&mut running).await;
    up3_done.send(Ok("retained mesh B".to_string())).unwrap();
    wait_until(|| queue.get_status(url3).is_none(), "upsert3 cleared").await;

    jobs.remove_workers_at(
        url3.to_string(),
        vec![(WorkerId::from_string("w-mesh-c".to_string()), 1)],
        WorkerJobAsker::Health,
    )
    .await
    .unwrap();
    let (_j_del_c, del_c_done) = next(&mut running).await;
    del_c_done
        .send(Err("drain timed out on C".to_string()))
        .unwrap();
    wait_until(
        || queue.get_status(url3).is_some_and(|s| s.status == "failed"),
        "later removal for C published failure",
    )
    .await;

    del_a_done
        .send(Err("stale cleanup on A".to_string()))
        .unwrap();
    wait_until(|| !jobs.job_in_flight(url3), "del_a finished").await;

    let status_c = queue
        .get_worker_status(url3, "w-mesh-c")
        .expect("later worker C removal failure must not be suppressed by earlier upsert of B");
    assert_eq!(status_c.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status_c.status, "failed");
    assert_eq!(status_c.message.as_deref(), Some("drain timed out on C"));
    assert!(
        queue.get_worker_status(url3, "w-other").is_none(),
        "pinned removal failure for C must not leak onto an unrelated worker ID"
    );
}

#[tokio::test]
async fn failing_registration_publishes_deferred_removal_failure_in_both_orders() {
    let GatedQueue {
        _host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 8,
        max_concurrent_jobs: 4,
    });
    let jobs: &dyn WorkerJobs = &*queue;

    let url1 = "http://defer-rem-then-reg-fail:8000";
    let del1 = WorkerJob::Remove {
        url: url1.to_string(),
        expected_revisions: Some(HashMap::from([("w-defer-fail-1".to_string(), None)])),
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(del1).await, Ok(true));
    let (_j_del1, del1_done) = next(&mut running).await;

    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url1),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (_j_up1, up1_done) = next(&mut running).await;

    del1_done.send(Err("drain timed out".to_string())).unwrap();
    wait_until(
        || {
            queue
                .track
                .urls
                .get(url1)
                .is_some_and(|m| m.unowned.is_empty())
        },
        "del1 deferred under active upsert",
    )
    .await;

    up1_done.send(Err("probe timed out".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url1), "up1 finished").await;

    let status1 = queue
        .get_worker_status(url1, "w-defer-fail-1")
        .expect("deferred removal failure must surface when active registration fails");
    assert_eq!(
        status1.job_type,
        WorkerJob::REMOVAL_TYPE,
        "failing registration must publish deferred removal failure, not its own"
    );
    assert_eq!(status1.status, "failed");
    assert_eq!(status1.message.as_deref(), Some("drain timed out"));
    assert!(queue.get_worker_status(url1, "w-other").is_none());

    let url2 = "http://reg-fail-then-rem-fail:8000";
    let del2 = WorkerJob::Remove {
        url: url2.to_string(),
        expected_revisions: Some(HashMap::from([("w-defer-fail-2".to_string(), None)])),
        asker: WorkerJobAsker::Api,
    };
    assert_eq!(queue.submit_or_defer(del2).await, Ok(true));
    let (_j_del2, del2_done) = next(&mut running).await;

    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url2),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (_j_up2, up2_done) = next(&mut running).await;

    up2_done.send(Err("probe timed out".to_string())).unwrap();
    wait_until(
        || queue.get_status(url2).is_some_and(|s| s.status == "failed"),
        "up2 failed",
    )
    .await;

    del2_done.send(Err("drain timed out".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url2), "del2 finished").await;

    let status2 = queue
        .get_worker_status(url2, "w-defer-fail-2")
        .expect("later removal failure must overwrite registration failure");
    assert_eq!(status2.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status2.status, "failed");
    assert_eq!(status2.message.as_deref(), Some("drain timed out"));
}

#[tokio::test]
async fn a_pinned_url_status_shows_only_to_the_workers_it_names() {
    let GatedQueue {
        _host,
        queue,
        running: _running,
    } = gated_queue::<WorkerJob>(JobQueueConfig::default());
    let url = "http://pinned-update:8000";
    let pins: HashSet<String> = ["w-c", "w-a", "w-b"]
        .into_iter()
        .map(String::from)
        .collect();
    let claim = queue.track.claim(
        url,
        WorkerJob::REGISTRATION_TYPE,
        WorkerJob::UPDATE_TYPE,
        false,
        Some(pins.clone()),
    );
    assert!(claim.is_some());

    for id in ["w-a", "w-b", "w-c"] {
        let status = queue
            .get_worker_status(url, id)
            .expect("a worker the update names reads its status");
        assert_eq!(status.job_type, WorkerJob::UPDATE_TYPE);
    }
    assert!(
        queue.get_worker_status(url, "w-d").is_none(),
        "an update's status must not show to a worker it does not name"
    );

    let slot = InFlightSlot {
        track: Arc::clone(&queue.track),
        key: url.to_string(),
        seq: claim.expect("the claim holds the URL"),
        status_key: None,
        is_removal: false,
        pins: Some(Arc::new(pins)),
        armed: false,
    };
    queue.track.start(url, WorkerJob::UPDATE_TYPE, &slot);
    let started = queue
        .get_worker_status(url, "w-c")
        .expect("a started update still shows to a worker it names");
    assert_eq!(started.status, "processing");
    assert!(
        queue.get_worker_status(url, "w-d").is_none(),
        "a started update's status must not show to a worker it does not name"
    );
}

#[tokio::test]
async fn disjoint_deferred_removal_does_not_overwrite_failing_pinned_job() {
    let GatedQueue {
        _host,
        queue,
        running: _running,
    } = gated_queue::<WorkerJob>(JobQueueConfig::default());
    let pin = |id: &str| Some(HashSet::from([id.to_string()]));

    let url1 = "http://disjoint-defer-then-fail:8000";
    let mut del1 = queue.track.admit(
        url1,
        WorkerJob::REMOVAL_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        true,
        None,
        None,
        pin("w-a"),
    );
    let mut upd1 = queue.track.admit(
        url1,
        WorkerJob::UPDATE_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        false,
        None,
        None,
        pin("w-b"),
    );
    queue.track.start(url1, WorkerJob::UPDATE_TYPE, &upd1);
    queue.track.finish(
        url1,
        WorkerJob::REMOVAL_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Err("cleanup timed out".to_string()),
        false,
        &[],
        || true,
        &mut del1,
    );
    queue.track.finish(
        url1,
        WorkerJob::UPDATE_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Err("bad labels on B".to_string()),
        false,
        &[],
        || true,
        &mut upd1,
    );
    let status1 = queue
        .get_worker_status(url1, "w-b")
        .expect("disjoint deferred DELETE(A) must not erase failing job pinned to B");
    assert_eq!(status1.job_type, WorkerJob::UPDATE_TYPE);
    assert_eq!(status1.message.as_deref(), Some("bad labels on B"));

    let url2 = "http://disjoint-fail-then-rem-fail:8000";
    let mut del2 = queue.track.admit(
        url2,
        WorkerJob::REMOVAL_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        true,
        None,
        None,
        pin("w-a"),
    );
    let mut upd2 = queue.track.admit(
        url2,
        WorkerJob::UPDATE_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        false,
        None,
        None,
        pin("w-b"),
    );
    queue.track.start(url2, WorkerJob::UPDATE_TYPE, &upd2);
    queue.track.finish(
        url2,
        WorkerJob::UPDATE_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Err("bad labels on B".to_string()),
        false,
        &[],
        || true,
        &mut upd2,
    );
    queue.track.finish(
        url2,
        WorkerJob::REMOVAL_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Err("cleanup timed out".to_string()),
        false,
        &[],
        || true,
        &mut del2,
    );
    let status2 = queue
        .get_worker_status(url2, "w-b")
        .expect("older disjoint DELETE(A) failure must not overwrite failed job pinned to B");
    assert_eq!(status2.job_type, WorkerJob::UPDATE_TYPE);
    assert_eq!(status2.message.as_deref(), Some("bad labels on B"));

    let url3 = "http://overlap-defer-then-fail:8000";
    let mut del3 = queue.track.admit(
        url3,
        WorkerJob::REMOVAL_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        true,
        None,
        None,
        pin("w-a"),
    );
    let mut upd3 = queue.track.admit(
        url3,
        WorkerJob::UPDATE_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        false,
        None,
        None,
        pin("w-a"),
    );
    queue.track.start(url3, WorkerJob::UPDATE_TYPE, &upd3);
    queue.track.finish(
        url3,
        WorkerJob::REMOVAL_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Err("drain timed out".to_string()),
        false,
        &[],
        || true,
        &mut del3,
    );
    queue.track.finish(
        url3,
        WorkerJob::UPDATE_TYPE,
        WorkerJob::REGISTRATION_TYPE,
        &Err("bad labels on A".to_string()),
        false,
        &[],
        || true,
        &mut upd3,
    );
    let status3 = queue
        .get_worker_status(url3, "w-a")
        .expect("overlapping deferred DELETE(A) keeps precedence over failed job pinned to A");
    assert_eq!(status3.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status3.message.as_deref(), Some("drain timed out"));
}

#[tokio::test]
async fn registration_stands_runs_under_status_and_metadata_locks_and_preserves_successor_removal()
{
    let GatedQueue {
        _host: host,
        queue,
        mut running,
    } = gated_queue::<WorkerJob>(JobQueueConfig {
        queue_capacity: 16,
        max_concurrent_jobs: 8,
    });
    let jobs: &dyn WorkerJobs = &*queue;
    let saw_both_locked = Arc::new(AtomicBool::new(false));
    let track = Arc::clone(&queue.track);
    let locked_flag = Arc::clone(&saw_both_locked);
    assert!(host
        .standing_check
        .set(Box::new(move |url, ids| {
            let status_locked = track.status.try_entry(url.to_string()).is_none();
            let urls_locked = track.urls.try_entry(url.to_string()).is_none();
            assert!(
                status_locked && urls_locked,
                "registration_stands must run while both status and urls locks are held"
            );
            locked_flag.store(true, Ordering::SeqCst);
            !ids.iter().any(|id| id == "w-departed-b")
        }))
        .is_ok());

    let url1 = "http://stands-under-lock-unowned:8000";
    host.fresh_urls.insert(url1.to_string());
    host.registered_ids
        .insert(url1.to_string(), vec!["w-departed-b".to_string()]);
    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url1),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (_, up1_done) = next(&mut running).await;

    jobs.remove_workers_at(
        url1.to_string(),
        vec![(WorkerId::from_string("w-c".to_string()), 1)],
        WorkerJobAsker::Health,
    )
    .await
    .unwrap();
    let (_, rem1_done) = next(&mut running).await;

    up1_done.send(Ok("registered B".to_string())).unwrap();
    wait_until(|| queue.get_status(url1).is_none(), "up1 finished").await;

    rem1_done
        .send(Err("drain timed out on C".to_string()))
        .unwrap();
    wait_until(|| !jobs.job_in_flight(url1), "rem1 finished").await;

    let status1 = queue
        .get_worker_status(url1, "w-c")
        .expect("departed registration must not suppress successor's unowned removal");
    assert_eq!(status1.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status1.message.as_deref(), Some("drain timed out on C"));

    let url2 = "http://stands-under-lock-deferred:8000";
    host.fresh_urls.insert(url2.to_string());
    host.registered_ids
        .insert(url2.to_string(), vec!["w-departed-b".to_string()]);
    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new(url2),
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        )
        .await,
        Ok(true)
    );
    let (_, up2_done) = next(&mut running).await;

    jobs.remove_workers_at(
        url2.to_string(),
        vec![(WorkerId::from_string("w-c".to_string()), 1)],
        WorkerJobAsker::Health,
    )
    .await
    .unwrap();
    let (_, rem2_done) = next(&mut running).await;

    rem2_done
        .send(Err("deferred failure on C".to_string()))
        .unwrap();
    wait_until(
        || {
            queue
                .track
                .urls
                .get(url2)
                .is_some_and(|m| m.unowned.is_empty())
        },
        "rem2 deferred under up2",
    )
    .await;

    up2_done.send(Ok("registered B".to_string())).unwrap();
    wait_until(|| !jobs.job_in_flight(url2), "up2 finished").await;

    let status2 = queue
        .get_worker_status(url2, "w-c")
        .expect("departed registration must not drop successor's deferred removal failure");
    assert_eq!(status2.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status2.message.as_deref(), Some("deferred failure on C"));

    let url3 = "http://stands-under-lock-active-owner:8000";
    host.fresh_urls.insert(url3.to_string());
    host.registered_ids
        .insert(url3.to_string(), vec!["w-departed-b".to_string()]);
    queue
        .submit(WorkerJob::Add {
            spec: Box::new(WorkerSpec::new(url3)),
            mode: WorkerRegistrationMode::Upsert,
            asker: WorkerJobAsker::Startup,
            expected_pool_tls_digest: None,
        })
        .await
        .unwrap();
    let (_, up3_done) = next(&mut running).await;

    let rem3_job = WorkerJob::Remove {
        url: url3.to_string(),
        expected_revisions: Some(HashMap::from([("w-c".to_string(), Some(1))])),
        asker: WorkerJobAsker::Health,
    };
    let claim = queue
        .claim_if_idle(&rem3_job)
        .expect("removal claims URL over active upsert");
    queue.submit_claimed(rem3_job, claim).await.unwrap();
    let (_, rem3_done) = next(&mut running).await;

    up3_done.send(Ok("registered B".to_string())).unwrap();
    wait_until(
        || {
            queue
                .track
                .urls
                .get(url3)
                .is_some_and(|m| m.unowned.is_empty())
        },
        "up3 finished while rem3 owns URL",
    )
    .await;

    rem3_done
        .send(Err("active removal failure on C".to_string()))
        .unwrap();
    wait_until(|| !jobs.job_in_flight(url3), "rem3 finished").await;

    let status3 = queue
        .get_worker_status(url3, "w-c")
        .expect("departed registration must not suppress successor's active-owner removal");
    assert_eq!(status3.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(
        status3.message.as_deref(),
        Some("active removal failure on C")
    );
    assert!(saw_both_locked.load(Ordering::SeqCst));
}
