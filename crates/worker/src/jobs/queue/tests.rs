use std::{
    collections::HashMap,
    sync::{mpsc as sync_mpsc, Mutex, OnceLock},
};

use dashmap::{mapref::one::Ref, try_result::TryResult};

use super::*;
use crate::{
    jobs::{WorkerJob, WorkerJobs, WorkerRegistrationMode},
    worker::WorkerSpec,
};

#[derive(Clone, Debug)]
enum Work {
    Other(&'static str),
    Removal(&'static str),
    /// A removal that tells each time the queue asks whether it is one. The queue asks when it
    /// keeps the job, right after it has refused the job's claim, and when `submit_or_defer` takes
    /// it back out to submit it.
    Told(&'static str, sync_mpsc::Sender<()>),
}

impl QueueJob for Work {
    const REGISTRATION_TYPE: &'static str = "Other";

    fn job_type(&self) -> &'static str {
        match self {
            Self::Other(_) => "Other",
            Self::Removal(_) | Self::Told(..) => "Removal",
        }
    }

    fn key(&self) -> &str {
        "one-key"
    }

    fn shown_key(_job_type: &str, key: &str) -> String {
        key.to_string()
    }

    fn is_removal(&self) -> bool {
        if let Self::Told(_, asks) = self {
            let _ = asks.send(());
        }
        matches!(self, Self::Removal(_) | Self::Told(..))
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
    tokio::time::timeout(Duration::from_secs(10), started.recv())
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
    let mut first = Box::pin(
        queue.submit_or_defer_with_requeue(Work::Removal("first"), || {
            panic!("a direct claim was never kept")
        }),
    );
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
        held: uncounted(),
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
    let mut notified = 0;
    let mut leaves = Box::pin(queue.submit_or_defer_with_requeue(x, || notified += 1));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut leaves)
        .await
        .is_err());
    assert!(!queue.kept.contains_key("one-key"));
    drop(leaves);
    assert_eq!(notified, 1);
    drop(held);
    assert_eq!(next(&mut started).await.name, "x");
    assert!(
        tokio::time::timeout(Duration::from_millis(1), started.recv())
            .await
            .is_err()
    );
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
    let mut notified = 0;
    let mut leaves = Box::pin(queue.submit_or_defer_with_requeue(y, || {
        assert_eq!(queue.kept.get("one-key").unwrap().removals.len(), 2);
        notified += 1;
    }));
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
    assert_eq!(notified, 1);
    assert_eq!(next(&mut started).await.name, "x", "x was answered kept");
    assert_eq!(next(&mut started).await.name, "y");
    assert!(
        tokio::time::timeout(Duration::from_millis(1), started.recv())
            .await
            .is_err()
    );
    drop(held);
}

#[tokio::test(start_paused = true)]
async fn a_refused_reclaimed_job_does_not_notify_requeue() {
    let mut script = ScriptQueue::<Hooked>::new(false);
    let queue = &script.queue;
    let y = kept_x_and_hooked_y(queue, &mut script.started).await;
    let held = queue.tx.reserve().await.unwrap();
    let mut submit = Box::pin(queue.submit_or_defer_with_requeue(y.clone(), || panic!("refused")));
    assert!(futures::poll!(&mut submit).is_pending());
    queue.concurrency_limit.close();
    held.send(Queued {
        job: y,
        waiter: None,
        held: uncounted(),
    });
    assert!(submit.await.is_err());
    assert_eq!(
        queue
            .kept
            .get("one-key")
            .unwrap()
            .removals
            .front()
            .unwrap()
            .name,
        "y"
    );
    script.release.send(()).unwrap();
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
    assert_eq!(
        queue
            .submit_or_defer_with_requeue(y, || panic!("accepted"))
            .await,
        Ok(true)
    );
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
    assert!(queue.take_back_cancel_mark(&id, false), "the mark stood");
    assert!(marks.is_empty() && queue.mark_holders.is_empty());

    queue.set_cancel_mark(&id);
    queue.set_cancel_mark(&id);
    assert!(queue.take_back_cancel_mark(&id, false));
    assert!(marks.contains(&id));
    Queue::end_mark(&DashMap::new(), marks, &id);
    assert!(
        !queue.take_back_cancel_mark(&id, false),
        "the mark was taken"
    );
    assert!(queue.mark_holders.is_empty());
    assert!(!queue.take_back_cancel_mark(&id, false), "no hold is left");

    queue.set_cancel_mark(&id);
    queue.set_cancel_mark(&id);
    Queue::end_mark(&DashMap::new(), marks, &id);
    assert!(
        !queue.take_back_cancel_mark(&id, false),
        "the first of two holders learns that the mark was taken"
    );
    assert!(
        !queue.take_back_cancel_mark(&id, false),
        "and so does the second"
    );
    assert!(queue.mark_holders.is_empty());

    queue.set_cancel_mark(&id);
    queue.set_cancel_mark(&id);
    assert!(queue.take_back_cancel_mark(&id, false));
    assert!(
        queue.take_back_cancel_mark(&id, false),
        "the last holder takes back a mark that stood"
    );
    assert!(marks.is_empty() && queue.mark_holders.is_empty());
}

#[tokio::test]
async fn a_mark_taken_back_takes_the_failure_along_if_one_holder_was_accepted() {
    type Queue = JobQueue<Script<Work>>;
    let queue = ScriptQueue::<Work>::new(false).queue;
    let (statuses, marks) = (&queue.status_map, &queue.cancelled_before_start);
    let id = WorkerId::new();
    for (first, last) in [(true, false), (false, true), (true, true), (false, false)] {
        Queue::keep_own_failure(statuses, marks, &id, false, "Other", "one-key", "refused");
        queue.set_cancel_mark(&id);
        queue.set_cancel_mark(&id);
        assert!(queue.take_back_cancel_mark(&id, first));
        assert!(
            statuses.contains_key(id.as_str()),
            "another `DELETE` still holds the mark"
        );
        assert!(queue.take_back_cancel_mark(&id, last));
        let kept = statuses.remove(id.as_str()).is_some();
        assert_eq!(kept, !first && !last, "accepted: {first}, then {last}");
        assert!(marks.is_empty() && queue.mark_holders.is_empty());
    }

    // A holder joins after an accepted take-back: the last holder still takes the failure along.
    Queue::keep_own_failure(statuses, marks, &id, false, "Other", "one-key", "refused");
    queue.set_cancel_mark(&id);
    queue.set_cancel_mark(&id);
    assert!(queue.take_back_cancel_mark(&id, true));
    queue.set_cancel_mark(&id);
    assert!(queue.take_back_cancel_mark(&id, false));
    assert!(queue.take_back_cancel_mark(&id, false));
    assert!(statuses.is_empty() && marks.is_empty());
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
    let mut none = uncounted();
    JobQueue::run_kept(
        url,
        &host,
        &queue.status_map,
        &queue.active_registrations,
        &kept,
        &queue.cancelled_before_start,
        &mut none,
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

#[tokio::test]
async fn job_in_flight_reads_the_count_while_it_holds_the_entry() {
    let ScriptQueue {
        host: _host, queue, ..
    } = ScriptQueue::<WorkerJob>::new(false);
    let url = "http://worker:8000";
    assert!(!queue.job_in_flight(url));
    assert!(queue.status_map.is_empty(), "the read leaves no entry");

    // Read apart in any order, the two maps can both miss a registration that takes its slot
    // while another job's entry goes.
    let counted = ActiveRegGuard::acquire(&queue.active_registrations, url);
    let failed = JobStatus::failed("UpdateWorker", url, "refused".to_string());
    queue.status_map.insert(url.to_string(), failed);
    let count = queue.active_registrations.get_mut(url).expect("counted");
    let (locked, seen) = std::thread::scope(|scope| {
        let read = scope.spawn(|| queue.job_in_flight(url));
        let locked = wait_for_locked_status(&queue.status_map, url, &["failed"]);
        drop(count);
        (locked, read.join().unwrap())
    });
    assert!(locked.is_ok(), "the count is read apart: {locked:?}");
    assert!(seen, "the counted registration is a job in flight");
    drop(counted);
    assert!(!queue.job_in_flight(url));
}

#[tokio::test]
async fn a_registration_whose_job_panics_is_no_longer_counted() {
    use futures::FutureExt;

    struct Panics;
    #[async_trait]
    impl JobHost for Panics {
        type Job = Work;
        const NAME: &'static str = "Panics";

        async fn execute(
            self: &Arc<Self>,
            _job: &Work,
            _run: &JobRun<'_>,
        ) -> Result<String, String> {
            panic!("planted");
        }
    }

    for kept_turn in [false, true] {
        let host = Arc::new(Panics);
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
        let url = Work::Other("panics").key();
        if kept_turn {
            JobQueue::<Panics>::keep(&queue.kept, url, Work::Other("panics"));
            let (counts, marks) = (&queue.active_registrations, &queue.cancelled_before_start);
            let mut none = uncounted();
            let turn = JobQueue::run_kept(
                url,
                &host,
                &queue.status_map,
                counts,
                &queue.kept,
                marks,
                &mut none,
            );
            let ended = std::panic::AssertUnwindSafe(turn).catch_unwind().await;
            assert!(ended.is_err(), "the panic leaves the kept turn");
        } else {
            queue.submit(Work::Other("panics")).await.unwrap();
            assert!(queue.has_registration_in_flight(url));
        }
        let gone = async {
            while queue.has_registration_in_flight(url) {
                tokio::task::yield_now().await;
            }
        };
        let gone = tokio::time::timeout(Duration::from_secs(5), gone).await;
        assert!(gone.is_ok(), "still counted (kept turn: {kept_turn})");

        // Its own entry blocks the URL still; under a late PATCH there is none.
        assert!(!queue.claim_if_idle(&Work::Other("retry")));
        queue.status_map.remove(url);
        assert!(queue.claim_if_idle(&Work::Other("retry")));
    }
}

fn uncounted<H: JobHost>() -> HeldCount<H> {
    HeldCount {
        queue: SyncWeak::default(),
        count: None,
    }
}

/// Its "panics" job waits for its release and panics, "post" registers a worker, and "delete" takes
/// out the worker under the id it is pinned to.
struct PanicHost {
    registry: crate::test_support::WorkerRegistry,
    pinned: WorkerId,
    release: Mutex<Option<oneshot::Receiver<()>>>,
    queue: OnceLock<Weak<JobQueue<Self>>>,
    panicked: AtomicBool,
    /// Each job, and whether a registration is counted for its URL: "panics" when it starts, the
    /// others when their work is done.
    ran: mpsc::UnboundedSender<(&'static str, bool)>,
}

#[async_trait]
impl JobHost for PanicHost {
    type Job = Work;
    const NAME: &'static str = "PanicHost";

    async fn execute(self: &Arc<Self>, job: &Work, _run: &JobRun<'_>) -> Result<String, String> {
        let (Work::Other(name) | Work::Removal(name) | Work::Told(name, _)) = job;
        let queue = self.queue.get().and_then(Weak::upgrade).expect("the queue");
        let ran = (*name, queue.has_registration_in_flight(job.key()));
        match *name {
            "panics" => {
                self.ran.send(ran).unwrap();
                let release = self.release.lock().unwrap().take();
                release.expect("one job waits").await.unwrap();
                self.panicked.store(true, Ordering::Relaxed);
                panic!("planted");
            }
            "post" => {
                let worker = crate::test_support::BasicWorkerBuilder::new(job.key()).build();
                self.registry.register(Arc::new(worker));
            }
            "delete" => {
                self.registry.remove(&self.pinned);
            }
            _ => {}
        }
        self.ran.send(ran).unwrap();
        Ok("done".to_string())
    }
}

struct PanicQueue {
    host: Arc<PanicHost>,
    queue: Arc<JobQueue<PanicHost>>,
    started: mpsc::UnboundedReceiver<(&'static str, bool)>,
    release: oneshot::Sender<()>,
}

impl PanicQueue {
    /// A registration runs, as a job of its own or as a kept one, a late plain job has taken its
    /// entry and ended, and its count alone keeps a removal back.
    async fn with_a_removal_kept_by_the_count(kept_turn: bool) -> Self {
        let (events, mut started) = mpsc::unbounded_channel();
        let (release, released) = oneshot::channel();
        let registry = crate::test_support::WorkerRegistry::new();
        let url = Work::Other("panics").key();
        let host = Arc::new(PanicHost {
            pinned: registry.reserve_id_for_url(url),
            registry,
            release: Mutex::new(Some(released)),
            queue: OnceLock::new(),
            panicked: AtomicBool::new(false),
            ran: events,
        });
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
        assert!(host.queue.set(Arc::downgrade(&queue)).is_ok());
        if kept_turn {
            JobQueue::<PanicHost>::keep(&queue.kept, url, Work::Other("panics"));
            queue.start_kept_turn("Removal", url, None);
        } else {
            queue.submit(Work::Other("panics")).await.unwrap();
        }
        assert_eq!(next(&mut started).await, ("panics", true));
        let late = queue.submit_and_wait(Work::Removal("late"), Duration::from_secs(5));
        late.await.expect("the plain job ended");
        assert_eq!(next(&mut started).await, ("late", true));
        assert!(queue.get_status(url).is_none());
        // Its task has looked at the kept jobs too: the registration's task alone holds the host.
        tokio::time::timeout(Duration::from_secs(10), async {
            while Arc::strong_count(&host) > 2 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the plain job's task ended");
        assert_eq!(
            queue.submit_or_defer(Work::Removal("delete")).await,
            Ok(false)
        );
        Self {
            host,
            queue,
            started,
            release,
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_removal_kept_by_the_count_alone_runs_when_the_registration_panics() {
    for kept_turn in [false, true] {
        let PanicQueue {
            host: _host,
            queue,
            mut started,
            release,
        } = PanicQueue::with_a_removal_kept_by_the_count(kept_turn).await;
        release.send(()).unwrap();
        let ran = tokio::time::timeout(Duration::from_secs(5), started.recv()).await;
        assert_eq!(
            ran,
            Ok(Some(("delete", true))),
            "the kept removal has its turn, with the count still held (the registration a kept job: {kept_turn})"
        );
        assert!(queue.kept.is_empty());
    }
}

/// On one thread, tasks run in the order they are woken: the `POST` tries right after the panic,
/// before the task of the kept removal has run.
#[tokio::test]
async fn a_post_right_after_a_registrations_panic_keeps_its_worker() {
    for kept_turn in [false, true] {
        let PanicQueue {
            host,
            queue,
            started: _started,
            release,
        } = PanicQueue::with_a_removal_kept_by_the_count(kept_turn).await;
        let url = Work::Other("post").key();
        release.send(()).unwrap();
        let (posting, registry) = (Arc::clone(&queue), Arc::clone(&host));
        let posted = Handle::current().spawn(async move {
            let mut refused_after_the_panic = false;
            while !posting.claim_if_idle(&Work::Other("post")) {
                refused_after_the_panic |= registry.panicked.load(Ordering::Relaxed);
                tokio::task::yield_now().await;
            }
            let id = registry.registry.reserve_id_for_url(url);
            posting.submit_claimed(Work::Other("post")).await.unwrap();
            (id, refused_after_the_panic)
        });
        let ended = async {
            let posted = posted.await.unwrap();
            while !queue.kept.is_empty() || queue.any_in_flight(url) {
                tokio::task::yield_now().await;
            }
            posted
        };
        let (id, refused_after_the_panic) = tokio::time::timeout(Duration::from_secs(5), ended)
            .await
            .expect("the POST is admitted and its job ends");
        assert_eq!(id, host.pinned, "it adopts the id that the panic left");
        assert!(
            host.registry.get(&id).is_some(),
            "the removal kept before the POST took its worker out (the registration a kept job: {kept_turn})"
        );
        assert!(refused_after_the_panic, "the POST tried too late");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn after_a_panic_the_count_goes_when_the_jobs_kept_so_far_have_run() {
    let PanicQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = PanicQueue::with_a_removal_kept_by_the_count(false).await;
    let url = Work::Other("panics").key();
    JobQueue::<PanicHost>::keep(&queue.kept, url, Work::Removal("another"));
    release.send(()).unwrap();
    assert_eq!(next(&mut started).await, ("delete", true));
    assert_eq!(next(&mut started).await, ("another", true));
    tokio::time::timeout(Duration::from_secs(5), async {
        while queue.has_registration_in_flight(url) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the count goes with the last of them");
    assert!(queue.claim_if_idle(&Work::Other("post")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn after_a_panic_a_removal_still_waits_for_another_counted_registration() {
    let PanicQueue {
        host: _host,
        queue,
        started: _started,
        release,
    } = PanicQueue::with_a_removal_kept_by_the_count(false).await;
    let url = Work::Other("panics").key();
    let _other = ActiveRegGuard::acquire(&queue.active_registrations, url);
    release.send(()).unwrap();
    let count = || {
        queue
            .active_registrations
            .get(url)
            .map(|active| active.admissions.len())
    };
    tokio::time::timeout(Duration::from_secs(5), async {
        while count() != Some(1) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the panicked registration's own count goes");
    assert!(queue.kept.contains_key(url), "it ran beside a registration");
}

/// Whether the kept jobs come to stay locked. Seen open once, the wait starts over.
fn kept_jobs_stay_locked(queue: &JobQueue<PanicHost>, url: &str) -> bool {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut since = None;
    while std::time::Instant::now() < deadline {
        if !queue.kept.try_get(url).is_locked() {
            since = None;
            std::thread::yield_now();
        } else if since.get_or_insert_with(std::time::Instant::now).elapsed()
            >= Duration::from_millis(20)
        {
            return true;
        }
    }
    false
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn after_a_panic_no_delete_is_kept_between_the_last_look_and_the_end_of_the_count() {
    let PanicQueue {
        host,
        queue,
        mut started,
        release,
    } = PanicQueue::with_a_removal_kept_by_the_count(false).await;
    let url = Work::Other("panics").key();
    let post_gets_in = || queue.claim_if_idle(&Work::Other("post"));
    queue.kept.remove(url);

    // The turn finds nothing kept, and its count cannot go while the test reads it.
    let count = queue.active_registrations.get(url).expect("counted");
    release.send(()).unwrap();
    assert!(
        kept_jobs_stay_locked(&queue, url),
        "a DELETE can be kept and answered after the last look"
    );
    assert!(!post_gets_in(), "the count stands");

    // The count refuses the claim of a DELETE, which then waits for the kept jobs.
    let (asks, asked) = sync_mpsc::channel();
    let deleting = Arc::clone(&queue);
    let delete = Handle::current()
        .spawn(async move { deleting.submit_or_defer(Work::Told("delete", asks)).await });
    let refused = asked.recv_timeout(Duration::from_secs(10));
    refused.expect("the first claim of the DELETE is refused");
    assert!(!post_gets_in(), "the count stands while the DELETE waits");
    assert!(!delete.is_finished(), "the DELETE has no answer yet");

    // The count goes. The DELETE has the URL itself, so its removal does not wait for a POST that
    // comes with the answer.
    drop(count);
    let answer = tokio::time::timeout(Duration::from_secs(10), delete).await;
    assert_eq!(answer.expect("answered").unwrap(), Ok(true));
    assert!(queue.kept.is_empty(), "no job and no empty entry is left");
    assert!(post_gets_in(), "a POST yields to registrations alone");
    let id = host.registry.reserve_id_for_url(url);
    assert_eq!(next(&mut started).await.0, "delete");
    queue.submit_claimed(Work::Other("post")).await.unwrap();
    assert_eq!(next(&mut started).await, ("post", true));
    assert!(host.registry.get(&id).is_some(), "the POST has its worker");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn after_a_panic_a_removal_behind_another_job_runs_at_that_jobs_end() {
    let PanicQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = PanicQueue::with_a_removal_kept_by_the_count(false).await;
    let url = Work::Other("panics").key();
    let (asks, asked) = sync_mpsc::channel();
    queue.kept.remove(url);
    JobQueue::<PanicHost>::keep(&queue.kept, url, Work::Told("delete", asks));
    asked.recv().expect("asked when it is kept");
    let update = JobStatus::processing("Update", url);
    queue.status_map.insert(url.to_string(), update);

    // The update refuses the turn, and the turn's count cannot go while the test reads it.
    let count = queue.active_registrations.get(url).expect("counted");
    release.send(()).unwrap();
    let refused = asked.recv_timeout(Duration::from_secs(10));
    refused.expect("the turn puts the refused removal back");
    assert!(
        kept_jobs_stay_locked(&queue, url),
        "the update's end can look at the kept jobs while the count still stands"
    );

    // The update ends. Its look waits for the kept jobs, and the count is gone by then.
    queue.status_map.remove(url);
    drop(count);
    queue.start_kept_turn("Update", url, None);
    assert_eq!(next(&mut started).await, ("delete", false));
}

/// On one thread the turn's task has not run when `start_kept_turn` returns.
#[tokio::test]
async fn after_a_panic_a_turn_holds_the_count_with_nothing_kept_yet() {
    let PanicQueue {
        host: _host,
        queue,
        mut started,
        release: _release,
    } = PanicQueue::with_a_removal_kept_by_the_count(false).await;
    let url = Work::Other("panics").key();
    queue.kept.remove(url);
    queue.active_registrations.remove(url);
    let count = ActiveRegGuard::acquire(&queue.active_registrations, url);
    queue.start_kept_turn("Other", url, Some(count));
    assert!(queue.has_registration_in_flight(url), "the turn has it");
    JobQueue::<PanicHost>::keep(&queue.kept, url, Work::Removal("kept late"));
    assert_eq!(next(&mut started).await, ("kept late", true));
}

#[test]
fn a_panic_that_takes_the_runtime_down_keeps_the_removal_and_frees_the_url() {
    let mut held = None;
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            held = Some(PanicQueue::with_a_removal_kept_by_the_count(false).await);
            panic!("the runtime goes down with this panic");
        });
    }));
    assert!(ended.is_err());
    let queue = held.expect("the queue outlives its runtime").queue;
    let url = Work::Other("panics").key();
    let left = |case: &str| {
        assert!(!queue.has_registration_in_flight(url), "{case}");
        assert!(queue.kept.contains_key(url), "{case}: the removal is kept");
        assert!(queue.get_status(url).is_none(), "{case}: the URL is free");
    };
    left("the runtime shut down");

    let held = HeldCount {
        queue: SyncWeak::from_weak(Arc::downgrade(&queue)),
        count: Some(ActiveRegGuard::acquire(&queue.active_registrations, url)),
    };
    let panicked = std::thread::spawn(move || {
        let _held = held;
        panic!("no runtime is entered");
    });
    assert!(panicked.join().is_err());
    left("no runtime entered");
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
    let mut none = uncounted();
    JobQueue::run_kept(
        &url,
        &host,
        &queue.status_map,
        &queue.active_registrations,
        &queue.kept,
        &queue.cancelled_before_start,
        &mut none,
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
async fn a_registration_counts_from_its_claim_or_its_slot_to_its_end() {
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
                queue.has_registration_in_flight(url),
                "the claimed registration counts"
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

/// Its registrations own the id that their URL names. Each job tells that id and whether its cancel
/// mark stands when it starts; a registration that failed tells its id and whether it still counts.
struct IdHost {
    registry: crate::test_support::WorkerRegistry,
    queue: OnceLock<Weak<JobQueue<Self>>>,
    started: mpsc::UnboundedSender<(&'static str, Option<WorkerId>, bool)>,
    failed: Mutex<Vec<(Option<WorkerId>, bool)>>,
}

#[async_trait]
impl JobHost for IdHost {
    type Job = Work;
    const NAME: &'static str = "IdHost";

    async fn execute(self: &Arc<Self>, job: &Work, run: &JobRun<'_>) -> Result<String, String> {
        let (Work::Other(name) | Work::Removal(name) | Work::Told(name, _)) = job;
        let id = self.registry.get_id_by_url_or_reservation(job.key());
        let marked = id
            .as_ref()
            .is_some_and(|id| run.cancelled_before_start.contains(id));
        self.started.send((*name, id, marked)).unwrap();
        Ok("done".to_string())
    }

    fn mark_id(&self, job: &Work) -> Option<WorkerId> {
        matches!(job, Work::Other(_))
            .then(|| self.registry.get_id_by_url_or_reservation(job.key()))
            .flatten()
    }

    fn failed_with_id(&self, job: &Work, own_id: Option<&WorkerId>) {
        let queue = self.queue.get().and_then(Weak::upgrade).expect("the queue");
        let counted = queue.has_registration_in_flight(job.key());
        self.failed.lock().unwrap().push((own_id.cloned(), counted));
        if let Some(id) = own_id {
            self.registry.release_reservation_if_id(job.key(), id);
        }
    }
}

type IdStarted = mpsc::UnboundedReceiver<(&'static str, Option<WorkerId>, bool)>;

fn id_queue() -> (Arc<IdHost>, Arc<JobQueue<IdHost>>, IdStarted) {
    let (events, started) = mpsc::unbounded_channel();
    let host = Arc::new(IdHost {
        registry: crate::test_support::WorkerRegistry::new(),
        queue: OnceLock::new(),
        started: events,
        failed: Mutex::default(),
    });
    let config = JobQueueConfig {
        queue_capacity: 1,
        max_concurrent_jobs: 1,
    };
    let queue = JobQueue::new(config, Arc::downgrade(&host));
    assert!(host.queue.set(Arc::downgrade(&queue)).is_ok());
    (host, queue, started)
}

async fn polled_once<F: std::future::Future + Unpin>(future: &mut F) -> bool {
    std::future::poll_fn(|cx| std::task::Poll::Ready(std::pin::Pin::new(&mut *future).poll(cx)))
        .await
        .is_pending()
}

#[tokio::test]
async fn a_claimed_registration_that_waits_for_its_slot_counts_and_gives_back_its_id_when_dropped()
{
    let (host, queue, mut started) = id_queue();
    let url = Work::Other("post").key();
    let slot = queue.tx.reserve().await.unwrap();

    assert!(queue.claim_if_idle(&Work::Other("post")));
    let id = host.registry.reserve_id_for_url(url);
    let mut post = Box::pin(queue.submit_claimed(Work::Other("post")));
    assert!(polled_once(&mut post).await, "it waits for its slot");

    // A late job wrote its own entry over the registration's, and ended.
    queue.status_map.remove(url);
    assert!(!queue.claim_if_idle(&Work::Other("second")));
    let update = queue.submit_unless_registering(Work::Removal("update"));
    assert_eq!(update.await, Ok(false));
    assert!(queue.any_in_flight(url));
    assert_eq!(
        queue.submit_or_defer(Work::Removal("kept")).await,
        Ok(false)
    );
    queue.set_cancel_mark(&id);

    drop(post);
    assert_eq!(
        *host.failed.lock().unwrap(),
        [(Some(id.clone()), true)],
        "the host takes the id back while the URL is still held"
    );
    assert!(queue.cancelled_before_start.is_empty(), "the mark is gone");
    assert!(!queue.has_registration_in_flight(url));
    drop(slot);
    assert_eq!(
        next(&mut started).await,
        ("kept", None, false),
        "the job kept behind it has its turn, and the id names nothing"
    );
}

#[tokio::test]
async fn a_claimed_registration_that_the_queue_refuses_gives_back_its_id() {
    let (host, queue, _started) = id_queue();
    let url = Work::Other("post").key();
    // The dispatcher stops at its next job.
    queue.concurrency_limit.close();
    queue.submit(Work::Removal("last")).await.unwrap();
    queue.tx.closed().await;

    assert!(queue.claim_if_idle(&Work::Other("post")));
    let id = host.registry.reserve_id_for_url(url);
    assert!(queue.submit_claimed(Work::Other("post")).await.is_err());
    assert_eq!(
        *host.failed.lock().unwrap(),
        [(Some(id), false)],
        "the host takes the id back once the refused claim has freed the URL"
    );
    assert_eq!(host.registry.get_id_by_url_or_reservation(url), None);
    assert!(!queue.has_registration_in_flight(url));
}

#[tokio::test]
async fn a_dropped_registration_gives_back_the_id_it_had_and_not_a_later_one() {
    let (host, queue, _started) = id_queue();
    let url = Work::Other("post").key();
    let _slot = queue.tx.reserve().await.unwrap();
    assert!(queue.claim_if_idle(&Work::Other("post")));
    let id = host.registry.reserve_id_for_url(url);
    let mut post = Box::pin(queue.submit_claimed(Work::Other("post")));
    assert!(polled_once(&mut post).await, "it waits for its slot");
    queue.set_cancel_mark(&id);

    // The URL is bound to another id during the wait.
    host.registry.release_reservation_if_id(url, &id);
    let later = host.registry.reserve_id_for_url(url);
    drop(post);
    assert_eq!(*host.failed.lock().unwrap(), [(Some(id), true)]);
    assert_eq!(
        host.registry.get_id_by_url_or_reservation(url),
        Some(later),
        "the later id is another registration's"
    );
    assert!(
        queue.cancelled_before_start.is_empty(),
        "its own mark is gone"
    );
}

#[tokio::test]
async fn a_mark_cancels_the_registration_it_was_set_for_and_no_later_one() {
    let (host, queue, mut started) = id_queue();
    let url = Work::Other("post").key();
    let id = host.registry.reserve_id_for_url(url);
    for (name, marks_it) in [
        ("marked before its claim", false),
        ("marked after its claim", true),
        ("marked in its wait", true),
    ] {
        if name == "marked before its claim" {
            queue.set_cancel_mark(&id);
        }
        let slot = queue.tx.reserve().await.unwrap();
        assert!(queue.claim_if_idle(&Work::Other(name)));
        if name == "marked after its claim" {
            queue.set_cancel_mark(&id);
        }
        let mut post = Box::pin(queue.submit_claimed(Work::Other(name)));
        assert!(polled_once(&mut post).await, "it waits for its slot");
        if name == "marked in its wait" {
            queue.set_cancel_mark(&id);
        }
        assert!(!queue.claim_if_idle(&Work::Other("refused")));
        drop(slot);
        post.await.unwrap();
        assert_eq!(next(&mut started).await, (name, Some(id.clone()), marks_it));
        tokio::time::timeout(Duration::from_secs(5), async {
            while queue.any_in_flight(url) || !queue.cancelled_before_start.is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the job ends");
    }
}

#[tokio::test]
async fn an_old_mark_goes_before_the_claim_can_be_seen() {
    let (host, queue, _started) = id_queue();
    let url = Work::Other("post").key();
    let id = host.registry.reserve_id_for_url(url);
    queue.set_cancel_mark(&id);
    let ended = JobStatus::failed("Other", url, "ended".to_string());
    queue.status_map.insert(url.to_string(), ended);

    // The mark cannot go while the test reads it, and a `DELETE` cannot read the entry meanwhile.
    let mark = queue.cancelled_before_start.get(&id).expect("the mark");
    let (locked, claimed) = std::thread::scope(|scope| {
        let claim = scope.spawn(|| queue.claim_if_idle(&Work::Other("post")));
        let locked = wait_for_locked_status(&queue.status_map, url, &["failed"]);
        drop(mark);
        (locked, claim.join().unwrap())
    });
    assert!(claimed);
    assert_eq!(
        locked,
        Ok(()),
        "the claim shows before the old mark is gone"
    );
    assert!(queue.cancelled_before_start.is_empty());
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
    let mut none = uncounted();
    let turn = JobQueue::run_kept(
        url,
        &host,
        &queue.status_map,
        &queue.active_registrations,
        &queue.kept,
        &queue.cancelled_before_start,
        &mut none,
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
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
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
    pin_count: Ref<'_, String, ActiveKey>,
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
        let mut none = uncounted();
        tokio::join!(
            JobQueue::run_kept(
                &url,
                &host,
                &queue.status_map,
                &queue.active_registrations,
                &queue.kept,
                &queue.cancelled_before_start,
                &mut none,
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
        // The retry's claim counts.
        assert_eq!(queue.has_registration_in_flight(&url), late_patch);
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
        let mut none = uncounted();
        tokio::join!(
            JobQueue::run_kept(
                &url,
                &host,
                &queue.status_map,
                &queue.active_registrations,
                &queue.kept,
                &queue.cancelled_before_start,
                &mut none,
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
        // The retry's claim counts.
        assert_eq!(queue.has_registration_in_flight(&url), late_patch);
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

#[tokio::test]
async fn a_panicking_job_ends_submit_and_wait_and_allows_retry() {
    let (events, mut started) = mpsc::unbounded_channel();
    let (release, released) = oneshot::channel();
    let registry = crate::test_support::WorkerRegistry::new();
    let url = Work::Other("panics").key();
    let host = Arc::new(PanicHost {
        pinned: registry.reserve_id_for_url(url),
        registry,
        release: Mutex::new(Some(released)),
        queue: OnceLock::new(),
        panicked: AtomicBool::new(false),
        ran: events,
    });
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    assert!(host.queue.set(Arc::downgrade(&queue)).is_ok());

    let waiting = queue.submit_and_wait(Work::Other("panics"), Duration::from_secs(60));
    let trigger = async {
        assert_eq!(next(&mut started).await, ("panics", true));
        release.send(()).unwrap();
    };
    let (outcome, ()) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::join!(waiting, trigger)
    })
    .await
    .expect("panicking job must wake submit_and_wait before its timeout");
    assert_eq!(
        outcome,
        Err(JobOutcomeError::Failed(
            "the job ended without an outcome".to_string()
        ))
    );
    assert!(queue.outcomes.is_empty());

    let retry = queue
        .submit_and_wait(Work::Other("retry"), Duration::from_secs(5))
        .await;
    assert_eq!(retry, Ok("done".to_string()));
    assert!(queue.outcomes.is_empty());
}

#[tokio::test]
async fn a_panicking_job_after_caller_timeout_keeps_a_later_waiter() {
    let (events, mut started) = mpsc::unbounded_channel();
    let (release, released) = oneshot::channel();
    let registry = crate::test_support::WorkerRegistry::new();
    let url = Work::Removal("panics").key();
    let host = Arc::new(PanicHost {
        pinned: registry.reserve_id_for_url(url),
        registry,
        release: Mutex::new(Some(released)),
        queue: OnceLock::new(),
        panicked: AtomicBool::new(false),
        ran: events,
    });
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 4,
            max_concurrent_jobs: 1,
        },
        Arc::downgrade(&host),
    );
    assert!(host.queue.set(Arc::downgrade(&queue)).is_ok());

    let first = queue.submit_and_wait(Work::Removal("panics"), Duration::from_millis(30));
    let (first, ()) = tokio::join!(first, async {
        assert_eq!(next(&mut started).await, ("panics", false));
    });
    assert!(matches!(first, Err(JobOutcomeError::TimedOut(_))));
    assert!(queue.outcomes.is_empty());

    let permit = Arc::clone(&queue.concurrency_limit)
        .acquire_owned()
        .await
        .unwrap();
    let second = queue.submit_and_wait(Work::Removal("second"), Duration::from_secs(5));
    let drive = async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while queue.outcomes.get(url).map(|w| w.id) != Some(2) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("second waiter registered");
        release.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while !host.panicked.load(Ordering::Relaxed) || Arc::strong_count(&queue.status_map) > 2
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("panicking task unwound");
        assert_eq!(queue.outcomes.get(url).map(|w| w.id), Some(2));
        drop(permit);
    };
    let (second, ()) = tokio::join!(second, drive);
    assert_eq!(second, Ok("done".to_string()));
    assert!(queue.outcomes.is_empty());
}

#[tokio::test]
async fn closing_the_dispatcher_wakes_queued_submit_and_wait() {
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
    let url = Work::Other("queued").key();
    let _permit = Arc::clone(&queue.concurrency_limit)
        .acquire_owned()
        .await
        .unwrap();

    let waiting = queue.submit_and_wait(Work::Other("queued"), Duration::from_secs(60));
    let close = async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while !queue.outcomes.contains_key(url) || queue.get_load_info().0 > 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("dispatcher pulled queued job");
        queue.concurrency_limit.close();
    };
    let (outcome, ()) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::join!(waiting, close)
    })
    .await
    .expect("closing dispatcher must wake queued submit_and_wait");
    assert_eq!(
        outcome,
        Err(JobOutcomeError::Failed(
            "the job ended without an outcome".to_string()
        ))
    );
    assert!(queue.outcomes.is_empty());
    assert!(!queue.has_registration_in_flight(url));
}

#[tokio::test]
async fn a_dropped_host_still_delivers_its_reason_to_submit_and_wait() {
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
    let url = Work::Other("host-dropped").key();
    let permit = Arc::clone(&queue.concurrency_limit)
        .acquire_owned()
        .await
        .unwrap();

    let waiting = queue.submit_and_wait(Work::Other("host-dropped"), Duration::from_secs(5));
    let drop_host = async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while !queue.outcomes.contains_key(url) || queue.get_load_info().0 > 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("dispatcher pulled queued job");
        drop(host);
        drop(permit);
    };
    let (outcome, ()) = tokio::join!(waiting, drop_host);
    assert_eq!(
        outcome,
        Err(JobOutcomeError::Failed("Script dropped".to_string()))
    );
    assert!(queue.outcomes.is_empty());
}

#[tokio::test]
async fn active_registration_ids_track_each_admission_independently() {
    struct AdmissionHost {
        seen: mpsc::UnboundedSender<(&'static str, Option<u64>)>,
    }

    #[async_trait]
    impl JobHost for AdmissionHost {
        type Job = Work;
        const NAME: &'static str = "AdmissionHost";

        async fn execute(
            self: &Arc<Self>,
            _job: &Work,
            _run: &JobRun<'_>,
        ) -> Result<String, String> {
            Err("queue invokes execute_with_admission".to_string())
        }

        async fn execute_with_admission(
            self: &Arc<Self>,
            job: &Work,
            _run: &JobRun<'_>,
            admission_id: Option<u64>,
        ) -> Result<String, String> {
            let (Work::Other(name) | Work::Removal(name) | Work::Told(name, _)) = *job;
            let _ = self.seen.send((name, admission_id));
            Ok(String::new())
        }
    }

    let (seen_tx, mut seen_rx) = mpsc::unbounded_channel();
    let host = Arc::new(AdmissionHost { seen: seen_tx });
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    let url = "http://worker:8000";
    assert!(queue.active_registration_ids(url).is_empty());

    let first = ActiveRegGuard::acquire(&queue.active_registrations, url);
    let ids = queue.active_registration_ids(url);
    assert_eq!(ids.len(), 1);
    let id1 = ids[0];

    let overlap = ActiveRegGuard::acquire(&queue.active_registrations, url);
    let ids = queue.active_registration_ids(url);
    assert_eq!(ids.len(), 2);
    let id2 = *ids.iter().find(|&&id| id != id1).expect("second admission");
    drop(overlap);
    assert_eq!(queue.active_registration_ids(url), [id1]);

    let third = ActiveRegGuard::acquire(&queue.active_registrations, url);
    let ids = queue.active_registration_ids(url);
    assert_eq!(ids.len(), 2);
    let id3 = *ids.iter().find(|&&id| id != id1).expect("third admission");
    assert_ne!(id3, id2);
    drop(first);
    assert_eq!(queue.active_registration_ids(url), [id3]);
    drop(third);
    assert!(queue.active_registration_ids(url).is_empty());

    let next = ActiveRegGuard::acquire(&queue.active_registrations, url);
    let ids = queue.active_registration_ids(url);
    assert_eq!(ids.len(), 1);
    assert_ne!(ids[0], id1);
    assert_ne!(ids[0], id2);
    assert_ne!(ids[0], id3);
    drop(next);
    assert!(queue.active_registration_ids(url).is_empty());

    let key = Work::Other("post").key();
    assert!(queue.claim_if_idle(&Work::Other("post")));
    let claimed_ids = queue.active_registration_ids(key);
    assert_eq!(claimed_ids.len(), 1);
    let post_id = claimed_ids[0];

    queue
        .submit_and_wait(Work::Other("startup"), Duration::from_secs(5))
        .await
        .expect("overlapping startup completes");
    let (first_name, first_admission) =
        tokio::time::timeout(Duration::from_secs(5), seen_rx.recv())
            .await
            .expect("startup runs")
            .expect("channel open");
    assert_eq!(first_name, "startup");
    let startup_id = first_admission.expect("startup receives its own admission id");
    assert_ne!(
        startup_id, post_id,
        "overlapping submit must not inherit the idle-claimed registration's admission id"
    );
    assert_eq!(
        queue.active_registration_ids(key),
        [post_id],
        "completing the overlapping startup must retire its own admission and keep post_id active"
    );

    queue
        .submit_claimed(Work::Other("post"))
        .await
        .expect("claimed POST submit succeeds");
    let (second_name, second_admission) =
        tokio::time::timeout(Duration::from_secs(5), seen_rx.recv())
            .await
            .expect("POST runs")
            .expect("channel open");
    assert_eq!(second_name, "post");
    assert_eq!(
        second_admission,
        Some(post_id),
        "submit_claimed must receive the admission id recorded by claim_if_idle"
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        while queue.has_registration_in_flight(key) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("registrations drain");
    assert!(queue.active_registration_ids(key).is_empty());
}
