use std::{
    collections::HashMap,
    sync::{mpsc as sync_mpsc, Mutex, OnceLock},
};

use dashmap::{mapref::one::Ref, try_result::TryResult};

use super::*;
use crate::{
    jobs::{WorkerJob, WorkerJobs, WorkerRegistrationMode},
    test_support::WorkerRegistry,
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
        reg_guard: None,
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
    const REGISTRATION_TYPE: &'static str = "Registration";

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

#[tokio::test]
async fn a_take_back_tells_whether_its_mark_still_stood() {
    type Queue = JobQueue<Script<Work>>;
    let queue = ScriptQueue::<Work>::new(false).queue;
    let marks = &queue.cancelled_before_start;
    let id = WorkerId::new();

    queue.set_cancel_mark(&id);
    assert!(queue.take_back_cancel_mark(&id), "the mark stood");
    assert!(marks.is_empty() && queue.mark_holders.is_empty());

    queue.set_cancel_mark(&id);
    queue.set_cancel_mark(&id);
    assert!(queue.take_back_cancel_mark(&id));
    assert!(marks.contains(&id));
    Queue::end_mark(&DashMap::new(), marks, &id);
    assert!(!queue.take_back_cancel_mark(&id), "the mark was taken");
    assert!(queue.mark_holders.is_empty());
    assert!(!queue.take_back_cancel_mark(&id), "no hold is left");

    queue.set_cancel_mark(&id);
    queue.set_cancel_mark(&id);
    Queue::end_mark(&DashMap::new(), marks, &id);
    assert!(
        !queue.take_back_cancel_mark(&id),
        "the first of two holders learns that the mark was taken"
    );
    assert!(!queue.take_back_cancel_mark(&id), "and so does the second");
    assert!(queue.mark_holders.is_empty());

    queue.set_cancel_mark(&id);
    queue.set_cancel_mark(&id);
    assert!(queue.take_back_cancel_mark(&id));
    assert!(
        queue.take_back_cancel_mark(&id),
        "the last holder takes back a mark that stood"
    );
    assert!(marks.is_empty() && queue.mark_holders.is_empty());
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
        &queue.active_registrations,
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
async fn a_counted_registration_keeps_its_url_after_another_job_takes_its_entry() {
    let ScriptQueue {
        host,
        queue,
        mut started,
        release,
    } = ScriptQueue::<Work>::new(false);
    let url = Work::Other("held").key();
    queue.submit(Work::Other("held")).await.unwrap();
    assert!(matches!(next(&mut started).await, Work::Other("held")));

    // A plain submission writes its own entry over the registration's and takes it out at its end:
    // a second registration, whose end leaves the first counted, then a job of another type.
    for job in [Work::Other("second"), Work::Removal("late")] {
        let late = queue.submit_and_wait(job, Duration::from_secs(5));
        late.await.expect("the plain submission ended");
        next(&mut started).await;
        assert!(queue.get_status(url).is_none());
    }

    let other = JobStatus::processing("Update", url);
    for (entry, status) in [("another job's", Some(other)), ("no", None)] {
        queue.status_map.remove(url);
        if let Some(status) = status {
            queue.status_map.insert(url.to_string(), status);
        }
        assert!(
            !queue.claim_if_idle(&Work::Other("third")),
            "another registration yields to the counted one under {entry} entry"
        );
        assert_eq!(
            queue
                .submit_unless_registering(Work::Removal("update"))
                .await,
            Ok(false),
            "a job that yields to registrations yields to the counted one under {entry} entry"
        );
    }
    assert_eq!(
        queue.submit_unless_in_flight(Work::Removal("idle")).await,
        Ok(false),
        "a job that yields to any job yields to the counted registration"
    );
    assert_eq!(
        queue.submit_or_defer(Work::Removal("kept")).await,
        Ok(false),
        "a deferred job is kept behind the counted registration"
    );

    // The kept job has its turn when the registration ends.
    release.send(()).unwrap();
    assert!(matches!(next(&mut started).await, Work::Removal("kept")));
    drop(host);
}

#[tokio::test]
async fn a_counted_registration_is_a_job_in_flight_without_a_status_entry() {
    let ScriptQueue {
        host,
        queue,
        mut started,
        release,
    } = ScriptQueue::<WorkerJob>::new(false);
    let jobs: &dyn WorkerJobs = &*queue;
    let url = "http://worker:8000";
    let spec = WorkerSpec::new(url);
    let mode = WorkerRegistrationMode::CreateOnly;
    assert_eq!(
        jobs.add_worker(spec, mode, WorkerJobAsker::Api).await,
        Ok(true)
    );
    next(&mut started).await;
    queue.status_map.remove(url);

    assert!(
        jobs.job_in_flight(url),
        "the counted registration is a job in flight"
    );
    release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while jobs.job_in_flight(url) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the registration ended");
    drop(host);
}

struct CountAtFailure {
    queue: OnceLock<Weak<JobQueue<Self>>>,
    counted: mpsc::UnboundedSender<bool>,
}

#[async_trait]
impl JobHost for CountAtFailure {
    type Job = Work;
    const NAME: &'static str = "CountAtFailure";

    async fn execute(self: &Arc<Self>, _job: &Work, _run: &JobRun<'_>) -> Result<String, String> {
        Err("job refused".to_string())
    }

    fn failed(&self, job: &Work) {
        let queue = self.queue.get().and_then(Weak::upgrade).expect("the queue");
        let counted = queue.has_registration_in_flight(job.key());
        self.counted.send(counted).unwrap();
    }
}

#[tokio::test]
async fn a_registrations_count_stands_while_its_failure_is_told() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let host = Arc::new(CountAtFailure {
        queue: OnceLock::new(),
        counted: tx,
    });
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    assert!(host.queue.set(Arc::downgrade(&queue)).is_ok());
    let add = Work::Other("fails");
    let url = add.key().to_string();

    // Through the dispatcher.
    queue.submit(add.clone()).await.unwrap();
    let dispatched = tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await
        .expect("the dispatched job failed")
        .expect("the host recorded the count");

    // As a kept turn.
    JobQueue::<CountAtFailure>::keep(&queue.kept, &url, add);
    JobQueue::run_kept(
        &url,
        &host,
        &queue.status_map,
        &queue.active_registrations,
        &queue.kept,
        &queue.cancelled_before_start,
    )
    .await;
    let kept = rx.try_recv().expect("the kept job recorded the count");

    assert_eq!(
        [dispatched, kept],
        [true, true],
        "the count stands while the host is told and releases the id: a retry is still refused"
    );
}

#[tokio::test]
async fn a_registration_counts_from_its_slot_to_its_end() {
    for claimed in [true, false] {
        let ScriptQueue {
            host,
            queue,
            mut started,
            release,
        } = ScriptQueue::<Work>::new(false);
        let add = Work::Other("counted");
        let url = Work::Other("counted").key();
        if claimed {
            assert!(queue.claim_if_idle(&add));
            assert!(
                !queue.has_registration_in_flight(url),
                "a claim holds the entry and no count"
            );
            queue.submit_claimed(add).await.unwrap();
        } else {
            queue.submit(add).await.unwrap();
        }
        assert!(
            queue.has_registration_in_flight(url),
            "the queued registration counts (claimed: {claimed})"
        );
        assert!(matches!(next(&mut started).await, Work::Other("counted")));
        assert!(
            queue.has_registration_in_flight(url),
            "the running registration counts (claimed: {claimed})"
        );

        // A deferred removal runs only after `process_job` finishes and drops the count.
        assert_eq!(
            queue.submit_or_defer(Work::Removal("after")).await,
            Ok(false)
        );
        release.send(()).unwrap();
        assert!(matches!(next(&mut started).await, Work::Removal("after")));
        assert!(
            !queue.has_registration_in_flight(url),
            "the count goes with the job's end (claimed: {claimed})"
        );
        drop(host);
    }
}

#[tokio::test]
async fn a_kept_registration_counts_while_its_turn_runs() {
    let ScriptQueue {
        host,
        queue,
        mut started,
        release,
    } = ScriptQueue::<Work>::new(false);
    let url = Work::Other("kept").key();
    JobQueue::<Script<Work>>::keep(&queue.kept, url, Work::Other("kept"));
    let turn = JobQueue::run_kept(
        url,
        &host,
        &queue.status_map,
        &queue.active_registrations,
        &queue.kept,
        &queue.cancelled_before_start,
    );
    tokio::pin!(turn);
    tokio::select! {
        biased;
        () = &mut turn => panic!("the host holds the kept job"),
        job = next(&mut started) => assert!(matches!(job, Work::Other("kept"))),
    }
    assert!(
        queue.has_registration_in_flight(url),
        "a kept registration counts while it runs"
    );

    release.send(()).unwrap();
    turn.await;
    assert!(
        !queue.has_registration_in_flight(url),
        "its count goes at its end"
    );
}

fn wait_for_locked_status(
    status_map: &DashMap<String, JobStatus>,
    url: &str,
    allowed_before: &[&str],
) -> Result<(), String> {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    let mut locked_since: Option<std::time::Instant> = None;
    loop {
        match status_map.try_get(url) {
            TryResult::Locked => {
                let start = *locked_since.get_or_insert_with(std::time::Instant::now);
                if start.elapsed() >= Duration::from_millis(20) {
                    return Ok(());
                }
            }
            TryResult::Absent => {
                return Err(
                    "status entry was removed while registration count still stood".to_string(),
                );
            }
            TryResult::Present(status) => {
                locked_since = None;
                let current = status.status.clone();
                let current_type = status.job_type.clone();
                drop(status);
                if !allowed_before.contains(&current.as_str()) {
                    return Err(format!(
                        "status changed to {current_type}/{current} while registration count still stood"
                    ));
                }
            }
        }
        if std::time::Instant::now() >= deadline {
            return Err(
                "registration count drop blocked before acquiring status entry lock".to_string(),
            );
        }
        std::thread::yield_now();
    }
}

fn race_retry_while_status_locked(
    queue: &JobQueue<Script<Work>>,
    url: &str,
    pin_count: Ref<'_, String, usize>,
) {
    let lock_result = wait_for_locked_status(&queue.status_map, url, &["failed"]);
    assert!(
        lock_result.is_ok(),
        "retirement after late PATCH must hold status lock while dropping count: {lock_result:?}"
    );
    let retry = Work::Other("retry");
    let retry_status = std::thread::scope(|scope| {
        let (ready_tx, ready_rx) = sync_mpsc::channel();
        let retry_handle = scope.spawn(move || {
            ready_tx.send(()).unwrap();
            assert!(
                queue.claim_if_idle(&retry),
                "retry claims URL once old retirement releases status lock"
            );
            queue.get_status(url)
        });
        ready_rx.recv().unwrap();
        drop(pin_count);
        let status = retry_handle.join().unwrap();
        (status, queue.get_status(url))
    });
    assert_eq!(
        retry_status.0.map(|s| (s.job_type, s.status)),
        Some(("Other".to_string(), "pending".to_string())),
        "competing retry must keep its pending status"
    );
    assert_eq!(
        retry_status.1.map(|s| (s.job_type, s.status)),
        Some(("Other".to_string(), "pending".to_string())),
        "old retirement must not erase or overwrite the retry's pending status"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retirement_on_success_drops_count_under_status_lock() {
    for late_patch in [false, true] {
        // Through the dispatcher (`process_job`).
        let ScriptQueue {
            host,
            queue,
            mut started,
            release,
        } = ScriptQueue::<Work>::new(false);
        let add = Work::Other("ok-dispatched");
        let url = add.key().to_string();
        queue.submit(add).await.unwrap();
        assert!(matches!(
            next(&mut started).await,
            Work::Other("ok-dispatched")
        ));
        if late_patch {
            queue.status_map.insert(
                url.clone(),
                JobStatus::failed("Update", &url, "stale".to_string()),
            );
        }
        let queue_clone = Arc::clone(&queue);
        let url_clone = url.clone();
        tokio::task::spawn_blocking(move || {
            let pin_count = queue_clone
                .active_registrations
                .get(&url_clone)
                .expect("counted");
            release.send(()).unwrap();
            if late_patch {
                race_retry_while_status_locked(&queue_clone, &url_clone, pin_count);
            } else {
                let locked =
                    wait_for_locked_status(&queue_clone.status_map, &url_clone, &["processing"]);
                drop(pin_count);
                assert!(locked.is_ok(), "process_job success: {locked:?}");
            }
        })
        .await
        .unwrap();
        drop(host);

        // As a kept turn (`run_kept`).
        let ScriptQueue {
            host,
            queue,
            mut started,
            release,
        } = ScriptQueue::<Work>::new(false);
        let add = Work::Other("ok-kept");
        let url = add.key().to_string();
        JobQueue::<Script<Work>>::keep(&queue.kept, &url, add);
        tokio::join!(
            JobQueue::run_kept(
                &url,
                &host,
                &queue.status_map,
                &queue.active_registrations,
                &queue.kept,
                &queue.cancelled_before_start,
            ),
            async {
                assert!(matches!(next(&mut started).await, Work::Other("ok-kept")));
                if late_patch {
                    queue.status_map.insert(
                        url.clone(),
                        JobStatus::failed("Update", &url, "stale".to_string()),
                    );
                }
                let queue_clone = Arc::clone(&queue);
                let url_clone = url.clone();
                tokio::task::spawn_blocking(move || {
                    let pin_count = queue_clone
                        .active_registrations
                        .get(&url_clone)
                        .expect("counted");
                    release.send(()).unwrap();
                    if late_patch {
                        race_retry_while_status_locked(&queue_clone, &url_clone, pin_count);
                    } else {
                        let locked = wait_for_locked_status(
                            &queue_clone.status_map,
                            &url_clone,
                            &["processing"],
                        );
                        drop(pin_count);
                        assert!(locked.is_ok(), "run_kept success: {locked:?}");
                    }
                })
                .await
                .unwrap();
            }
        );
        assert!(!queue.has_registration_in_flight(&url));
        if !late_patch {
            assert!(queue.get_status(&url).is_none());
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retirement_on_failure_drops_count_under_status_lock() {
    for late_patch in [false, true] {
        // Through the dispatcher (`process_job`).
        let ScriptQueue {
            host,
            queue,
            mut started,
            release,
        } = ScriptQueue::<Work>::new(true);
        let add = Work::Other("err-dispatched");
        let url = add.key().to_string();
        queue.submit(add).await.unwrap();
        assert!(matches!(
            next(&mut started).await,
            Work::Other("err-dispatched")
        ));
        if late_patch {
            queue.status_map.insert(
                url.clone(),
                JobStatus::failed("Update", &url, "stale".to_string()),
            );
        }
        let queue_clone = Arc::clone(&queue);
        let url_clone = url.clone();
        tokio::task::spawn_blocking(move || {
            let pin_count = queue_clone
                .active_registrations
                .get(&url_clone)
                .expect("counted");
            release.send(()).unwrap();
            if late_patch {
                race_retry_while_status_locked(&queue_clone, &url_clone, pin_count);
            } else {
                let locked =
                    wait_for_locked_status(&queue_clone.status_map, &url_clone, &["processing"]);
                drop(pin_count);
                assert!(locked.is_ok(), "process_job failure: {locked:?}");
            }
        })
        .await
        .unwrap();
        drop(host);

        // As a kept turn (`run_kept`).
        let ScriptQueue {
            host,
            queue,
            mut started,
            release,
        } = ScriptQueue::<Work>::new(true);
        let add = Work::Other("err-kept");
        let url = add.key().to_string();
        JobQueue::<Script<Work>>::keep(&queue.kept, &url, add);
        tokio::join!(
            JobQueue::run_kept(
                &url,
                &host,
                &queue.status_map,
                &queue.active_registrations,
                &queue.kept,
                &queue.cancelled_before_start,
            ),
            async {
                assert!(matches!(next(&mut started).await, Work::Other("err-kept")));
                if late_patch {
                    queue.status_map.insert(
                        url.clone(),
                        JobStatus::failed("Update", &url, "stale".to_string()),
                    );
                }
                let queue_clone = Arc::clone(&queue);
                let url_clone = url.clone();
                tokio::task::spawn_blocking(move || {
                    let pin_count = queue_clone
                        .active_registrations
                        .get(&url_clone)
                        .expect("counted");
                    release.send(()).unwrap();
                    if late_patch {
                        race_retry_while_status_locked(&queue_clone, &url_clone, pin_count);
                    } else {
                        let locked = wait_for_locked_status(
                            &queue_clone.status_map,
                            &url_clone,
                            &["processing"],
                        );
                        drop(pin_count);
                        assert!(locked.is_ok(), "run_kept failure: {locked:?}");
                    }
                })
                .await
                .unwrap();
            }
        );
        assert!(!queue.has_registration_in_flight(&url));
        if !late_patch {
            assert_eq!(
                queue.get_status(&url).map(|s| s.status),
                Some("failed".to_string())
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retirement_when_host_dropped_drops_count_under_status_lock() {
    let (events, _started) = mpsc::unbounded_channel::<Work>();
    let (_release, hold) = oneshot::channel();
    let host = Arc::new(Script {
        started: events,
        hold: Mutex::new(Some(hold)),
        fail: false,
        failures: Mutex::default(),
        queue: OnceLock::new(),
    });
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 1,
        },
        Arc::downgrade(&host),
    );
    let permit = Arc::clone(&queue.concurrency_limit)
        .acquire_owned()
        .await
        .unwrap();
    let add = Work::Other("host-dropped");
    let url = add.key().to_string();
    queue.submit(add).await.unwrap();

    // Wait until the dispatcher pulls the job from the channel and parks on the semaphore.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.get_load_info().0 > 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "dispatcher did not pull queued job"
        );
        tokio::task::yield_now().await;
    }

    drop(host);
    let queue_clone = Arc::clone(&queue);
    let url_clone = url.clone();
    let locked = tokio::task::spawn_blocking(move || {
        let pin_count = queue_clone
            .active_registrations
            .get(&url_clone)
            .expect("counted");
        drop(permit);
        let result = wait_for_locked_status(
            &queue_clone.status_map,
            &url_clone,
            &["pending", "processing"],
        );
        drop(pin_count);
        result
    })
    .await
    .unwrap();
    assert!(locked.is_ok(), "host-dropped arm: {locked:?}");

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.has_registration_in_flight(&url) {
        assert!(
            std::time::Instant::now() < deadline,
            "host-dropped arm did not clear active_registrations"
        );
        tokio::task::yield_now().await;
    }
    assert_eq!(
        queue.get_status(&url).map(|s| s.status),
        Some("failed".to_string())
    );
}

/// Its own drop panics.
struct Bomb;

impl Drop for Bomb {
    fn drop(&mut self) {
        panic!("the payload's drop panics");
    }
}

/// A job named "panics" waits for its release and panics; one named "bomb" panics at once with a
/// payload that panics again when dropped.
struct PanicHost {
    registry: WorkerRegistry,
    release: Mutex<Option<oneshot::Receiver<()>>>,
    started: mpsc::UnboundedSender<(&'static str, Option<WorkerId>)>,
}

#[async_trait]
impl JobHost for PanicHost {
    type Job = Work;
    const NAME: &'static str = "PanicHost";

    fn mark_id(&self, job: &Work) -> Option<WorkerId> {
        let registers = matches!(job, Work::Other(_));
        registers
            .then(|| self.registry.get_id_by_url_or_reservation(job.key()))
            .flatten()
    }

    async fn execute(self: &Arc<Self>, job: &Work, _run: &JobRun<'_>) -> Result<String, String> {
        let (Work::Other(name) | Work::Removal(name)) = job;
        let id = self.registry.get_id_by_url_or_reservation(job.key());
        self.started.send((*name, id)).unwrap();
        match *name {
            "panics" => {
                let release = self.release.lock().unwrap().take();
                release.expect("one job waits").await.unwrap();
                panic!("planted");
            }
            "bomb" => std::panic::panic_any(Bomb),
            _ => Ok("done".to_string()),
        }
    }

    fn failed_with_id(&self, job: &Work, own_id: Option<&WorkerId>) {
        if let Some(id) = own_id {
            self.registry.release_reservation_if_id(job.key(), id);
        }
    }
}

struct PanicQueue {
    host: Arc<PanicHost>,
    queue: Arc<JobQueue<PanicHost>>,
    started: mpsc::UnboundedReceiver<(&'static str, Option<WorkerId>)>,
    release: oneshot::Sender<()>,
}

impl PanicQueue {
    fn new() -> Self {
        let (events, started) = mpsc::unbounded_channel();
        let (release, released) = oneshot::channel();
        let host = Arc::new(PanicHost {
            registry: WorkerRegistry::new(),
            release: Mutex::new(Some(released)),
            started: events,
        });
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
        Self {
            host,
            queue,
            started,
            release,
        }
    }
}

#[tokio::test]
async fn a_removal_kept_behind_a_registration_that_panics_runs_before_a_retry() {
    let PanicQueue {
        host,
        queue,
        mut started,
        release,
    } = PanicQueue::new();
    let url = Work::Other("panics").key();
    let first_id = host.registry.reserve_id_for_url(url);
    queue.submit(Work::Other("panics")).await.unwrap();
    assert_eq!(next(&mut started).await, ("panics", Some(first_id.clone())));

    // A late plain job takes the registration's entry and ends; then a `DELETE` comes.
    let late = queue.submit_and_wait(Work::Removal("late"), Duration::from_secs(5));
    late.await.expect("the plain job ended");
    assert_eq!(next(&mut started).await.0, "late");
    assert_eq!(
        queue.submit_or_defer(Work::Removal("delete")).await,
        Ok(false)
    );

    release.send(()).unwrap();
    assert_eq!(
        next(&mut started).await,
        ("delete", None),
        "the kept removal has its turn, and the id it names is given back"
    );
    let retry = Work::Other("retry");
    assert!(queue.claim_if_idle(&retry), "the retry is admitted");
    let retry_id = host.registry.reserve_id_for_url(url);
    assert_ne!(retry_id, first_id, "the retry has an id of its own");
    queue.submit_claimed(retry).await.unwrap();
    assert_eq!(next(&mut started).await, ("retry", Some(retry_id)));
}

#[tokio::test]
async fn a_registration_that_panics_ends_as_a_failed_one() {
    for (kept_turn, deleted) in [(false, false), (false, true), (true, false), (true, true)] {
        let case = format!("kept turn: {kept_turn}, deleted: {deleted}");
        let PanicQueue {
            host,
            queue,
            mut started,
            release,
        } = PanicQueue::new();
        let add = Work::Other("panics");
        let url = Work::Other("panics").key();
        let id = host.registry.reserve_id_for_url(url);
        let run = async {
            if kept_turn {
                JobQueue::<PanicHost>::keep(&queue.kept, url, add);
                let (counts, marks) = (&queue.active_registrations, &queue.cancelled_before_start);
                JobQueue::run_kept(url, &host, &queue.status_map, counts, &queue.kept, marks).await;
            } else {
                let outcome = queue.submit_and_wait(add, Duration::from_secs(5)).await;
                assert!(
                    matches!(&outcome, Err(JobOutcomeError::Failed(why)) if why.contains("panicked")),
                    "{case}: the waiter is told: {outcome:?}"
                );
            }
        };
        let events = async {
            assert_eq!(next(&mut started).await.0, "panics", "{case}");
            if deleted {
                queue.set_cancel_mark(&id);
            }
            assert_eq!(
                queue.submit_or_defer(Work::Removal("after")).await,
                Ok(false),
                "{case}"
            );
            release.send(()).unwrap();
            assert_eq!(
                next(&mut started).await,
                ("after", None),
                "{case}: the kept job has its turn, with the id given back"
            );
        };
        tokio::join!(run, events);

        let failure = queue.get_status(id.as_str()).map(|status| status.status);
        let shown = (!deleted).then(|| "failed".to_string());
        assert_eq!(failure, shown, "{case}: the status under the id");
        assert!(!queue.cancelled_before_start.contains(&id), "{case}");
        assert!(!queue.has_registration_in_flight(url), "{case}");
        let retry = Work::Other("retry");
        assert!(queue.claim_if_idle(&retry), "{case}: a retry is admitted");
    }
}

#[tokio::test]
async fn a_job_that_panics_frees_its_url_whatever_its_payload_does() {
    let PanicQueue {
        host,
        queue,
        mut started,
        ..
    } = PanicQueue::new();
    let url = Work::Other("bomb").key();
    for job in [Work::Removal("bomb"), Work::Other("bomb")] {
        let outcome = queue.submit_and_wait(job, Duration::from_secs(5)).await;
        assert_eq!(next(&mut started).await.0, "bomb");
        assert!(
            matches!(&outcome, Err(JobOutcomeError::Failed(why)) if why.contains("panicked")),
            "{outcome:?}"
        );
        let status = queue.get_status(url).map(|status| status.status);
        assert_eq!(status.as_deref(), Some("failed"));
    }
    assert_eq!(
        queue.submit_unless_in_flight(Work::Removal("next")).await,
        Ok(true)
    );
    drop(host);
}

#[tokio::test]
#[tracing_test::traced_test]
async fn a_jobs_panic_is_logged_once_without_its_raw_address() {
    struct Panics;
    #[async_trait]
    impl JobHost for Panics {
        type Job = WorkerJob;
        const NAME: &'static str = "Panics";

        async fn execute(
            self: &Arc<Self>,
            _job: &WorkerJob,
            _run: &JobRun<'_>,
        ) -> Result<String, String> {
            panic!("planted");
        }
    }
    let job = WorkerJob::RefreshLabels {
        url: "http://user:secret@worker:8000".to_string(),
        asker: WorkerJobAsker::Health,
    };
    let run = JobRun {
        cancelled_before_start: &DashSet::new(),
        own_id: None,
        ended_by_delete: &AtomicBool::new(false),
    };
    let result = JobQueue::execute_job(&Arc::new(Panics), &job, &run).await;
    assert!(result.is_err_and(|why| !why.contains("planted")));
    logs_assert(|lines| match lines {
        [line]
            if line.contains("planted")
                && line.contains("type=RefreshWorkerLabels, worker=http://***@worker:8000") =>
        {
            Ok(())
        }
        lines => Err(format!("{lines:?}")),
    });
}
