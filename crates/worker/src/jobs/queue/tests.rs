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
    Update(&'static str),
}

impl QueueJob for Work {
    const REGISTRATION_TYPE: &'static str = "Other";

    fn job_type(&self) -> &'static str {
        match self {
            Self::Other(_) => "Other",
            Self::Removal(_) => "Removal",
            Self::Update(_) => "Update",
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
    let _claim = script.queue.claim_status_if_idle(&job).unwrap();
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

#[expect(
    deprecated,
    reason = "exercises the SemVer-retained tokenless claim API"
)]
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
        claim_id: 0,
        live: None,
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

#[expect(
    deprecated,
    reason = "exercises the SemVer-retained tokenless claim API"
)]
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
    asker: Option<WorkerJobAsker>,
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

    fn asker(&self) -> Option<&WorkerJobAsker> {
        self.asker.as_ref()
    }
}

async fn kept_x_and_hooked_y(
    queue: &JobQueue<Script<Hooked>>,
    started: &mut mpsc::UnboundedReceiver<Hooked>,
) -> Hooked {
    let plain = |name, removal| Hooked {
        name,
        removal,
        asker: None,
        at_merge: None,
    };
    assert_eq!(
        queue.submit_or_defer(plain("holder", false)).await,
        Ok(true)
    );
    assert_eq!(next(started).await.name, "holder");
    assert_eq!(queue.submit_or_defer(plain("x", true)).await, Ok(false));
    let statuses = queue.status_map.clone();
    let claims = queue.status_claims.clone();
    Hooked {
        name: "y",
        removal: true,
        asker: None,
        at_merge: Some(Arc::new(move || {
            if let Entry::Occupied(entry) = statuses.entry("one-key".to_string()) {
                claims.slots.remove("one-key");
                claims.live_regs.remove("one-key");
                entry.remove();
            }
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
    let holder_claim = queue.status_claims.slots.get("one-key").unwrap().id;
    let held = queue.tx.reserve().await.unwrap();
    let mut leaves = Box::pin(queue.submit_or_defer(y));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut leaves)
        .await
        .is_err());
    // A job of another kind holds the key when the caller leaves, as one
    // submitted during the wait does: the holder, its record written back.
    let _guard = queue
        .status_map
        .entry("one-key".to_string())
        .insert(JobStatus::processing("Other", "one-key"));
    queue.status_claims.slots.insert(
        "one-key".to_string(),
        ClaimSlot {
            id: holder_claim,
            displaced: Vec::new(),
        },
    );
    drop(_guard);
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
    let _claim = queue
        .claim_status_if_idle(&WorkerJob::Add {
            spec: Box::new(WorkerSpec::new(remove_many)),
            mode: WorkerRegistrationMode::Upsert,
            asker: WorkerJobAsker::Discovery,
            expected_pool_tls_digest: None,
        })
        .unwrap();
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
    let claims = Arc::downgrade(&queue.status_claims);
    drop(queue);
    tokio::time::sleep(Duration::from_secs(121)).await;
    assert_eq!(
        metrics.num_alive_tasks(),
        before,
        "a task of the dropped queue is still alive"
    );
    assert!(
        statuses.upgrade().is_none() && claims.upgrade().is_none(),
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
        &queue.status_claims,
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

struct RaceHost {
    started: mpsc::UnboundedSender<&'static str>,
    failed: mpsc::UnboundedSender<&'static str>,
    holds: Mutex<HashMap<&'static str, oneshot::Receiver<()>>>,
}

impl RaceHost {
    fn new(
        holds: Vec<(&'static str, oneshot::Receiver<()>)>,
    ) -> (
        Arc<Self>,
        mpsc::UnboundedReceiver<&'static str>,
        mpsc::UnboundedReceiver<&'static str>,
    ) {
        let (started_tx, started_rx) = mpsc::unbounded_channel();
        let (failed_tx, failed_rx) = mpsc::unbounded_channel();
        let host = Arc::new(Self {
            started: started_tx,
            failed: failed_tx,
            holds: Mutex::new(holds.into_iter().collect()),
        });
        (host, started_rx, failed_rx)
    }
}

#[async_trait]
impl JobHost for RaceHost {
    type Job = Work;
    const NAME: &'static str = "RaceHost";

    async fn execute(self: &Arc<Self>, job: &Work, _run: &JobRun<'_>) -> Result<String, String> {
        let name = match job {
            Work::Other(name) | Work::Removal(name) | Work::Update(name) => *name,
        };
        self.started.send(name).unwrap();
        let hold = self.holds.lock().unwrap().remove(name);
        if let Some(hold) = hold {
            let _ = hold.await;
        }
        if name == "first" || name.starts_with("fail_") {
            Err(format!("{name} create failed"))
        } else {
            Ok(format!("{name} done"))
        }
    }

    fn failed(&self, job: &Work) {
        let name = match job {
            Work::Other(name) | Work::Removal(name) | Work::Update(name) => *name,
        };
        let _ = self.failed.send(name);
    }
}

async fn wait_status_cleared<H: JobHost>(queue: &JobQueue<H>, key: &str) {
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue.get_status(key).is_some() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("status clears");
}

#[tokio::test(start_paused = true)]
async fn a_late_failed_job_does_not_overwrite_a_retrys_in_flight_status() {
    let (first_tx, first_rx) = oneshot::channel();
    let (retry_tx, retry_rx) = oneshot::channel();
    let (host, mut started, mut failed) =
        RaceHost::new(vec![("first", first_rx), ("retry", retry_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    let key = Work::Other("first").key();

    let first_claim = queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("first claims");
    queue
        .submit_with_claim(Work::Other("first"), first_claim)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "first");

    let cleanup_claim = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("cleanup claims");
    queue
        .submit_with_claim(Work::Removal("cleanup"), cleanup_claim)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "cleanup");
    wait_status_cleared(&queue, key).await;

    let retry_claim = queue
        .claim_status_if_idle(&Work::Other("retry"))
        .expect("retry claims");
    queue
        .submit_with_claim(Work::Other("retry"), retry_claim)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "retry");

    first_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "first");

    let status = queue.get_status(key).expect("retry status stays");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    assert!(
        queue.claim_status_if_idle(&Work::Other("third")).is_none(),
        "third claim must be rejected while retry is in flight"
    );

    retry_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
}

#[tokio::test(start_paused = true)]
async fn a_late_failed_job_does_not_resurrect_status_after_retry_completes() {
    let (first_tx, first_rx) = oneshot::channel();
    let (retry_tx, retry_rx) = oneshot::channel();
    let (host, mut started, mut failed) =
        RaceHost::new(vec![("first", first_rx), ("retry", retry_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    let key = Work::Other("first").key();

    let first_claim = queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("first claims");
    queue
        .submit_with_claim(Work::Other("first"), first_claim)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "first");

    let cleanup_claim = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("cleanup claims");
    queue
        .submit_with_claim(Work::Removal("cleanup"), cleanup_claim)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "cleanup");
    wait_status_cleared(&queue, key).await;

    let retry_claim = queue
        .claim_status_if_idle(&Work::Other("retry"))
        .expect("retry claims");
    queue
        .submit_with_claim(Work::Other("retry"), retry_claim)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "retry");
    retry_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;

    first_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "first");
    assert!(
        queue.get_status(key).is_none(),
        "late failure must not write back over a cleared status"
    );
}

#[tokio::test(start_paused = true)]
async fn a_late_failed_kept_job_does_not_overwrite_a_retrys_in_flight_status() {
    let (holder_tx, holder_rx) = oneshot::channel();
    let (first_tx, first_rx) = oneshot::channel();
    let (retry_tx, retry_rx) = oneshot::channel();
    let (host, mut started, mut failed) = RaceHost::new(vec![
        ("holder", holder_rx),
        ("first", first_rx),
        ("retry", retry_rx),
    ]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    let key = Work::Other("first").key();

    assert_eq!(
        queue.submit_or_defer(Work::Removal("holder")).await,
        Ok(true)
    );
    assert_eq!(next(&mut started).await, "holder");
    assert_eq!(queue.submit_or_defer(Work::Other("first")).await, Ok(false));
    holder_tx.send(()).unwrap();
    assert_eq!(next(&mut started).await, "first");

    let cleanup_claim = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("cleanup claims");
    queue
        .submit_with_claim(Work::Removal("cleanup"), cleanup_claim)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "cleanup");
    wait_status_cleared(&queue, key).await;

    let retry_claim = queue
        .claim_status_if_idle(&Work::Other("retry"))
        .expect("retry claims");
    queue
        .submit_with_claim(Work::Other("retry"), retry_claim)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "retry");

    first_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "first");

    let status = queue.get_status(key).expect("retry status stays");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    assert!(queue.claim_status_if_idle(&Work::Other("third")).is_none());

    retry_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
}

#[tokio::test(start_paused = true)]
async fn submit_with_claim_prevents_toctou_between_claim_and_submit() {
    let (first_tx, first_rx) = oneshot::channel();
    let (retry_tx, retry_rx) = oneshot::channel();
    let (host, mut started, mut failed) =
        RaceHost::new(vec![("first", first_rx), ("retry", retry_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    let key = Work::Other("first").key();

    let first_claim = queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("first claims");
    let cleanup_claim = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("cleanup claims");
    queue
        .submit_with_claim(Work::Removal("cleanup"), cleanup_claim)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "cleanup");
    wait_status_cleared(&queue, key).await;

    let retry_claim = queue
        .claim_status_if_idle(&Work::Other("retry"))
        .expect("retry claims");
    assert_ne!(first_claim.claim_id, retry_claim.claim_id);
    queue
        .submit_with_claim(Work::Other("retry"), retry_claim)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "retry");

    queue
        .submit_with_claim(Work::Other("first"), first_claim)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "first");
    first_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "first");

    let status = queue.get_status(key).expect("retry status stays");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    assert!(queue.claim_status_if_idle(&Work::Other("third")).is_none());

    retry_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
}

#[tokio::test(start_paused = true)]
async fn a_dropped_superseded_claim_leaves_the_newer_same_type_claim() {
    let mut script = ScriptQueue::new(false);
    let queue = script.queue.clone();
    let key = Work::Other("first").key();
    let held = queue.tx.reserve().await.unwrap();

    let first_claim = queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("first claims");
    let mut submit = Box::pin(queue.submit_with_claim(Work::Other("first"), first_claim));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut submit)
        .await
        .is_err());

    let mut cleanup = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("cleanup claims");
    cleanup.held = true;
    JobQueue::<Script<Work>>::record_own_status(
        &queue.status_map,
        key,
        "Removal",
        Some((&queue.status_claims, cleanup.claim_id)),
        None,
        None,
    );
    let retry_claim = queue
        .claim_status_if_idle(&Work::Other("retry"))
        .expect("retry claims");

    drop(submit);
    let status = queue.get_status(key).expect("retry pending status stays");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "pending")
    );
    assert_eq!(
        queue.status_claims.slots.get(key).map(|entry| entry.id),
        Some(retry_claim.claim_id)
    );

    drop(held);
    queue
        .submit_with_claim(Work::Other("retry"), retry_claim)
        .await
        .unwrap();
    assert!(matches!(
        next(&mut script.started).await,
        Work::Other("retry")
    ));
    let status = queue
        .get_status(key)
        .expect("retry transitions to processing");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    script.release.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
}

#[tokio::test(start_paused = true)]
async fn cleanup_old_statuses_removes_expired_claim_ids_and_keeps_in_flight_ones() {
    type Queue = JobQueue<Script<Work>>;
    let ScriptQueue { queue, .. } = ScriptQueue::<Work>::new(false);

    let expired_id = Queue::claim(
        &queue.status_map,
        Some(&queue.status_claims),
        "expired",
        "Other",
        false,
        false,
    )
    .unwrap();
    let mut failed = JobStatus::failed("Other", "expired", "boom".to_string());
    failed.timestamp = 0;
    Queue::record_own_status(
        &queue.status_map,
        "expired",
        "Other",
        Some((&queue.status_claims, expired_id)),
        Some(failed),
        None,
    );
    let active_id = Queue::claim(
        &queue.status_map,
        Some(&queue.status_claims),
        "active",
        "Other",
        false,
        false,
    )
    .unwrap();

    tokio::time::sleep(Duration::from_secs(61)).await;

    assert!(queue.status_map.get("expired").is_none());
    assert!(queue.status_claims.slots.get("expired").is_none());
    assert!(queue.status_map.get("active").is_some());
    assert_eq!(
        queue
            .status_claims
            .slots
            .get("active")
            .map(|entry| entry.id),
        Some(active_id)
    );
}

#[tokio::test(start_paused = true)]
async fn cancelling_a_newer_submit_unless_registering_keeps_the_older_job_tracked() {
    let mut script = ScriptQueue::<WorkerJob>::new(true);
    let queue = script.queue.clone();
    let url = "http://dp-group:8000";
    let update = || WorkerJob::Update {
        url: url.to_string(),
        update: Box::new(serde_json::from_str("{}").unwrap()),
        asker: WorkerJobAsker::Api,
    };
    let held = queue.tx.reserve().await.unwrap();

    let mut first = Box::pin(queue.submit_unless_registering(update()));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut first)
        .await
        .is_err());

    let mut second = Box::pin(queue.submit_unless_registering(update()));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut second)
        .await
        .is_err());

    drop(second);
    let restored = queue
        .get_status(url)
        .expect("cancelling newer claim restores older pending claim");
    assert_eq!(
        (restored.job_type.as_str(), restored.status.as_str()),
        ("UpdateWorker", "pending")
    );

    drop(held);
    assert_eq!(first.await, Ok(true));
    assert!(matches!(
        next(&mut script.started).await,
        WorkerJob::Update { .. }
    ));

    let status = queue
        .get_status(url)
        .expect("older accepted job must keep tracking status");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("UpdateWorker", "processing")
    );

    script.release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .get_status(url)
            .is_none_or(|status| status.status != "failed")
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("older job records terminal failure");
}

#[tokio::test(start_paused = true)]
async fn write_pending_with_real_claims_restores_vacant_handoff_and_leaves_other_claims_alone() {
    type Queue = JobQueue<Script<Work>>;
    let ScriptQueue { queue, .. } = ScriptQueue::<Work>::new(false);
    let key = Work::Other("first").key();

    let mut older_claim = queue
        .claim_status_if_idle(&Work::Removal("older"))
        .expect("older claims");
    let older_id = older_claim.claim_id;
    let other_claim = queue
        .claim_status_if_idle(&Work::Other("other"))
        .expect("other claims");
    let (skipped, _) = Queue::write_pending(
        &queue.status_map,
        Some((&queue.status_map, &queue.status_claims)),
        key,
        "Removal",
        Some(older_id),
        true,
        None,
    )
    .unwrap();
    assert_eq!(skipped, older_id);
    let status = queue.get_status(key).expect("other claim stays");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "pending")
    );
    assert_eq!(
        queue.status_claims.slots.get(key).map(|s| s.id),
        Some(other_claim.claim_id)
    );

    older_claim.held = true;
    drop(other_claim);
    queue.status_map.remove(key);
    queue.status_claims.slots.remove(key);

    let (restored, _) = Queue::write_pending(
        &queue.status_map,
        Some((&queue.status_map, &queue.status_claims)),
        key,
        "Removal",
        Some(older_id),
        true,
        None,
    )
    .unwrap();
    assert_eq!(restored, older_id);
    let status = queue
        .get_status(key)
        .expect("vacant handoff restores pending ownership");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Removal", "pending")
    );
    assert!(queue
        .claim_status_if_idle(&Work::Removal("second"))
        .is_none());
}

#[tokio::test(start_paused = true)]
async fn dropping_an_unpolled_submit_with_claim_future_releases_the_claim_and_runs_kept_jobs() {
    let mut script = ScriptQueue::<WorkerJob>::new(false);
    let queue = script.queue.clone();
    let url = "http://unpolled:8000";
    let add = WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let removal = WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };

    let claim = queue.claim_status_if_idle(&add).expect("first claims");
    assert_eq!(queue.submit_or_defer(removal).await, Ok(false));
    let submit = queue.submit_with_claim(add.clone(), claim);
    drop(submit);

    assert!(matches!(
        next(&mut script.started).await,
        WorkerJob::Remove { .. }
    ));
    script.release.send(()).unwrap();
    wait_status_cleared(&queue, url).await;

    let standalone = queue.claim_status_if_idle(&add).expect("reclaims key");
    assert_eq!(queue.get_status(url).unwrap().status, "pending");
    drop(standalone);
    assert!(queue.get_status(url).is_none());
}

#[expect(
    deprecated,
    reason = "exercises the SemVer-retained tokenless claim API"
)]
#[tokio::test(start_paused = true)]
async fn legacy_submit_claimed_cannot_steal_a_pending_status_claim() {
    let mut script = ScriptQueue::<Work>::new(false);
    let queue = script.queue.clone();
    let key = Work::Other("first").key();
    let held = queue.tx.reserve().await.unwrap();

    assert!(queue.claim_if_idle(&Work::Other("first")));
    let mut cleanup = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("cleanup claims");
    cleanup.held = true;
    JobQueue::<Script<Work>>::record_own_status(
        &queue.status_map,
        key,
        "Removal",
        Some((&queue.status_claims, cleanup.claim_id)),
        None,
        None,
    );

    let retry_claim = queue
        .claim_status_if_idle(&Work::Other("retry"))
        .expect("retry claims");

    let mut legacy_submit = Box::pin(queue.submit_claimed(Work::Other("first")));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), &mut legacy_submit)
            .await
            .is_err()
    );
    drop(legacy_submit);

    let status = queue
        .get_status(key)
        .expect("cancelled legacy submit_claimed must not remove retry pending claim");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "pending")
    );

    drop(held);
    queue
        .submit_with_claim(Work::Other("retry"), retry_claim)
        .await
        .unwrap();
    assert!(matches!(
        next(&mut script.started).await,
        Work::Other("retry")
    ));
    script.release.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
}

#[expect(
    deprecated,
    reason = "exercises the SemVer-retained tokenless claim API"
)]
#[tokio::test(start_paused = true)]
async fn legacy_submit_claimed_on_vacant_key_tracks_status_at_handoff() {
    let mut script = ScriptQueue::<Work>::new(true);
    let queue = script.queue.clone();
    let key = Work::Other("vacant").key();

    queue.submit_claimed(Work::Other("vacant")).await.unwrap();
    assert!(matches!(
        next(&mut script.started).await,
        Work::Other("vacant")
    ));

    let status = queue
        .get_status(key)
        .expect("vacant legacy submit_claimed tracks processing status");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );

    script.release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .get_status(key)
            .is_none_or(|status| status.status != "failed")
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("vacant legacy submit_claimed records terminal failure");
}

#[expect(
    deprecated,
    reason = "exercises the SemVer-retained tokenless claim API"
)]
#[tokio::test(start_paused = true)]
async fn second_legacy_submit_claimed_cannot_steal_an_already_submitted_legacy_claim() {
    let script = ScriptQueue::<Work>::new(false);
    let queue = script.queue.clone();
    let key = Work::Other("first").key();
    let held = queue.tx.reserve().await.unwrap();

    assert!(queue.claim_if_idle(&Work::Other("first")));
    let mut first = Box::pin(queue.submit_claimed(Work::Other("first")));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut first)
        .await
        .is_err());

    let mut stray = Box::pin(queue.submit_claimed(Work::Other("stray")));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut stray)
        .await
        .is_err());
    drop(stray);

    let status = queue
        .get_status(key)
        .expect("stray legacy submit_claimed must not drop first caller's pending claim");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "pending")
    );
    drop(first);
    assert!(queue.get_status(key).is_none());
    drop(held);
}

#[tokio::test(start_paused = true)]
async fn mismatched_status_claim_is_rejected_and_releases_its_own_key() {
    let script_a = ScriptQueue::<Work>::new(false);
    let script_b = ScriptQueue::<Work>::new(false);
    let key = Work::Other("first").key();

    let wrong_type = script_a
        .queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("claims key");
    assert!(script_a
        .queue
        .submit_with_claim(Work::Removal("mismatch"), wrong_type)
        .await
        .is_err());
    assert!(script_a.queue.get_status(key).is_none());

    let wrong_queue = script_a
        .queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("claims on queue A");
    assert!(script_b
        .queue
        .submit_with_claim(Work::Other("first"), wrong_queue)
        .await
        .is_err());
    assert!(script_a.queue.get_status(key).is_none());
    assert!(script_b.queue.get_status(key).is_none());
}

#[tokio::test(start_paused = true)]
async fn cancelling_a_newer_submit_unless_registering_after_older_handoff_keeps_older_tracked() {
    let mut script = ScriptQueue::<WorkerJob>::new(true);
    let queue = script.queue.clone();
    let url = "http://dp-group-handoff:8000";
    let update = || WorkerJob::Update {
        url: url.to_string(),
        update: Box::new(serde_json::from_str("{}").unwrap()),
        asker: WorkerJobAsker::Api,
    };
    let remove = WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    let held = queue.tx.reserve().await.unwrap();

    let mut first = Box::pin(queue.submit_unless_registering(update()));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut first)
        .await
        .is_err());

    let mut second = Box::pin(queue.submit_unless_registering(update()));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut second)
        .await
        .is_err());

    drop(held);
    assert_eq!(first.await, Ok(true));
    drop(second);

    assert!(matches!(
        next(&mut script.started).await,
        WorkerJob::Update { .. }
    ));
    let status = queue
        .get_status(url)
        .expect("older accepted job must stay tracked after newer claim drops");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("UpdateWorker", "processing")
    );
    assert_eq!(queue.submit_unless_in_flight(remove).await, Ok(false));

    script.release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .get_status(url)
            .is_none_or(|status| status.status != "failed")
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("older job records terminal failure");
}

#[tokio::test(start_paused = true)]
async fn cancelling_a_newer_claim_after_displaced_job_starts_or_ends_preserves_live_state_only() {
    let url = "http://dp-group-displaced:8000";
    let update = || WorkerJob::Update {
        url: url.to_string(),
        update: Box::new(serde_json::from_str("{}").unwrap()),
        asker: WorkerJobAsker::Api,
    };

    // Case 1: older job transitions to processing while displaced, then newer claim drops.
    let mut script = ScriptQueue::<WorkerJob>::new(true);
    let queue = script.queue.clone();
    let held = queue.tx.reserve().await.unwrap();
    let mut first = Box::pin(queue.submit_unless_registering(update()));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut first)
        .await
        .is_err());
    let mut second = Box::pin(queue.submit_unless_registering(update()));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut second)
        .await
        .is_err());
    drop(held);
    assert_eq!(first.await, Ok(true));
    assert!(matches!(
        next(&mut script.started).await,
        WorkerJob::Update { .. }
    ));
    drop(second);
    let status = queue
        .get_status(url)
        .expect("restored displaced job keeps processing status");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("UpdateWorker", "processing")
    );
    script.release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .get_status(url)
            .is_none_or(|status| status.status != "failed")
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("restored job records terminal failure");

    // Case 2: older job ends (Ok and Err) while displaced, then newer claim drops without resurrecting.
    for fail in [false, true] {
        let mut script = ScriptQueue::<WorkerJob>::new(fail);
        let queue = script.queue.clone();
        let held = queue.tx.reserve().await.unwrap();
        let mut first = Box::pin(queue.submit_unless_registering(update()));
        assert!(tokio::time::timeout(Duration::from_millis(1), &mut first)
            .await
            .is_err());
        let mut second = Box::pin(queue.submit_unless_registering(update()));
        assert!(tokio::time::timeout(Duration::from_millis(1), &mut second)
            .await
            .is_err());
        drop(held);
        assert_eq!(first.await, Ok(true));
        assert!(matches!(
            next(&mut script.started).await,
            WorkerJob::Update { .. }
        ));
        script.release.send(()).unwrap();
        tokio::time::sleep(Duration::from_millis(1)).await;
        drop(second);
        assert!(
            queue.get_status(url).is_none(),
            "dropping newer claim must not resurrect a finished displaced job (fail={fail})"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn cancelling_submit_unless_in_flight_rolls_back_after_arc_try_unwrap() {
    let (events, mut started) = mpsc::unbounded_channel();
    let host = Arc::new(Script {
        started: events,
        hold: Mutex::new(None),
        fail: false,
        failures: Mutex::default(),
        queue: OnceLock::new(),
    });
    let queue = Arc::try_unwrap(JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&host),
    ))
    .expect("JobQueue unwraps from its initial Arc");
    let key = Work::Other("unwrapped").key();
    let held = queue.tx.reserve().await.unwrap();

    let mut submit = Box::pin(queue.submit_unless_in_flight(Work::Other("unwrapped")));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut submit)
        .await
        .is_err());
    let status = queue.get_status(key).expect("pending while waiting");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "pending")
    );

    drop(submit);
    assert!(
        queue.get_status(key).is_none(),
        "unwrapped JobQueue must still roll back a cancelled pending claim"
    );

    drop(held);
    let claim = queue
        .claim_status_if_idle(&Work::Other("after"))
        .expect("reclaims key on unwrapped queue");
    queue
        .submit_with_claim(Work::Other("after"), claim)
        .await
        .unwrap();
    assert!(matches!(next(&mut started).await, Work::Other("after")));
    wait_status_cleared(&queue, key).await;
}

#[expect(
    deprecated,
    reason = "exercises the SemVer-retained tokenless claim API"
)]
#[tokio::test(start_paused = true)]
async fn deprecated_claim_if_idle_prevents_delayed_submit_claimed_from_stealing_retry_legacy_claim()
{
    let (retry_tx, retry_rx) = oneshot::channel();
    let (host, mut started, _failed) = RaceHost::new(vec![("retry", retry_rx)]);
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&host),
    );
    let key = Work::Other("first").key();

    assert!(queue.claim_if_idle(&Work::Other("first")));
    let cleanup = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("cleanup claims");
    queue
        .submit_with_claim(Work::Removal("cleanup"), cleanup)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "cleanup");
    wait_status_cleared(&queue, key).await;

    let held = queue.tx.reserve().await.unwrap();
    assert!(
        !queue.claim_if_idle(&Work::Other("retry")),
        "second legacy claim must be refused until the first is consumed"
    );

    let mut delayed_a = Box::pin(queue.submit_claimed(Work::Other("first")));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), &mut delayed_a)
            .await
            .is_err()
    );
    assert!(
        queue.claim_if_idle(&Work::Other("retry")),
        "retry legacy claim succeeds once first legacy claim is consumed"
    );

    drop(delayed_a);
    let status = queue
        .get_status(key)
        .expect("cancelled delayed submit_claimed must not remove retry pending claim");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "pending")
    );

    drop(held);
    queue.submit_claimed(Work::Other("retry")).await.unwrap();
    assert_eq!(next(&mut started).await, "retry");
    let status = queue
        .get_status(key)
        .expect("retry legacy job tracks processing status");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    retry_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
}

#[tokio::test(start_paused = true)]
async fn cancelled_superseded_claim_wakes_kept_jobs_when_owner_already_failed() {
    let ScriptQueue {
        host,
        queue,
        mut started,
        release,
    } = ScriptQueue::<Hooked>::new(true);
    let y = kept_x_and_hooked_y(&queue, &mut started).await;
    let x = Hooked { name: "x", ..y };
    let held = queue.tx.reserve().await.unwrap();

    let mut plain = Box::pin(queue.submit(Hooked {
        name: "plain",
        removal: false,
        asker: None,
        at_merge: None,
    }));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut plain)
        .await
        .is_err());

    let mut leaves = Box::pin(queue.submit_or_defer(x));
    assert!(tokio::time::timeout(Duration::from_millis(1), &mut leaves)
        .await
        .is_err());
    assert!(!queue.kept.contains_key("one-key"));

    drop(held);
    plain.await.unwrap();
    assert_eq!(next(&mut started).await.name, "plain");
    release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while host.failures.lock().unwrap().len() < 2
            || queue
                .get_status("one-key")
                .is_none_or(|status| status.status != "failed")
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("displacing plain job and initial holder finish");
    tokio::time::sleep(Duration::from_millis(5)).await;
    assert!(!queue.kept.contains_key("one-key"));
    let status = queue
        .get_status("one-key")
        .expect("failed plain job retains its terminal status");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "failed")
    );

    drop(leaves);
    let woken = tokio::time::timeout(Duration::from_millis(100), started.recv())
        .await
        .expect("cancelling superseded claim must wake deferred removal once owner failed")
        .expect("started channel stays open");
    assert_eq!(woken.name, "x");
    tokio::time::timeout(Duration::from_secs(1), async {
        while host.failures.lock().unwrap().len() < 3 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("woken removal runs to completion");
    let status = queue
        .get_status("one-key")
        .expect("woken removal records its terminal status");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Removal", "failed")
    );
}

#[expect(
    deprecated,
    reason = "exercises the SemVer-retained tokenless claim API"
)]
#[tokio::test(start_paused = true)]
async fn dropping_an_unpolled_legacy_submit_claimed_future_clears_legacy_claim_and_rolls_back() {
    let mut script = ScriptQueue::<Work>::new(false);
    let queue = script.queue.clone();
    let key = Work::Other("first").key();

    assert!(queue.claim_if_idle(&Work::Other("first")));
    let cleanup = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("cleanup claims");
    queue
        .submit_with_claim(Work::Removal("cleanup"), cleanup)
        .await
        .unwrap();
    assert!(matches!(
        next(&mut script.started).await,
        Work::Removal("cleanup")
    ));
    script.release.send(()).unwrap();
    wait_status_cleared(&queue, key).await;

    assert!(
        !queue.claim_if_idle(&Work::Other("blocked")),
        "unconsumed legacy claim blocks retries until submit_claimed consumes it"
    );

    let unpolled = queue.submit_claimed(Work::Other("first"));
    drop(unpolled);

    assert!(
        queue.claim_if_idle(&Work::Other("retry")),
        "dropping unpolled submit_claimed must clear Claims::legacy for later legacy retries"
    );
    queue.submit_claimed(Work::Other("retry")).await.unwrap();
    assert!(matches!(
        next(&mut script.started).await,
        Work::Other("retry")
    ));
    wait_status_cleared(&queue, key).await;

    assert!(queue.claim_if_idle(&Work::Other("unpolled")));
    assert_eq!(
        queue.submit_or_defer(Work::Removal("kept")).await,
        Ok(false)
    );
    let unpolled = queue.submit_claimed(Work::Other("unpolled"));
    drop(unpolled);
    let woken = tokio::time::timeout(Duration::from_millis(100), script.started.recv())
        .await
        .expect("dropping unpolled submit_claimed must roll back pending status and wake kept jobs")
        .expect("started channel stays open");
    assert!(matches!(woken, Work::Removal("kept")));
    wait_status_cleared(&queue, key).await;

    assert!(queue.claim_if_idle(&Work::Other("after")));
    drop(queue.submit_claimed(Work::Other("after")));
    assert!(queue.get_status(key).is_none());
}

#[tokio::test(start_paused = true)]
async fn displaced_claim_completion_retires_older_prefix_and_preserves_newer_claims() {
    let key = Work::Other("first").key();

    // Case 1: [A running, B accepted & succeeds, C pending & cancelled] retires A with B.
    let (a_tx, a_rx) = oneshot::channel();
    let (b_tx, b_rx) = oneshot::channel();
    let (host, mut started, mut failed) = RaceHost::new(vec![("first", a_rx), ("cleanup", b_rx)]);
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&host),
    );

    let claim_a = queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("A claims");
    queue
        .submit_with_claim(Work::Other("first"), claim_a)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "first");

    let claim_b = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("B claims");
    queue
        .submit_with_claim(Work::Removal("cleanup"), claim_b)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "cleanup");

    let held = queue.tx.reserve().await.unwrap();
    let claim_c = queue
        .claim_status_if_idle(&Work::Other("retry"))
        .expect("C claims");
    let mut submit_c = Box::pin(queue.submit_with_claim(Work::Other("retry"), claim_c));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), &mut submit_c)
            .await
            .is_err()
    );

    b_tx.send(()).unwrap();
    tokio::time::sleep(Duration::from_millis(5)).await;
    drop(submit_c);
    drop(held);

    assert!(
        queue.get_status(key).is_none(),
        "cancelling C after B succeeded must not restore obsolete registration A"
    );
    let fresh = queue
        .claim_status_if_idle(&Work::Other("fresh"))
        .expect("fresh registration must not be blocked by retired registration A");
    drop(fresh);

    a_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "first");
    tokio::time::sleep(Duration::from_millis(5)).await;
    assert!(
        queue.get_status(key).is_none(),
        "late failure of retired registration A must not reappear"
    );

    // Case 2: [A running, B running & succeeds, C running, D pending & cancelled] keeps C.
    let (a_tx, a_rx) = oneshot::channel();
    let (b_tx, b_rx) = oneshot::channel();
    let (c_tx, c_rx) = oneshot::channel();
    let (host, mut started, mut failed) =
        RaceHost::new(vec![("first", a_rx), ("cleanup", b_rx), ("newer", c_rx)]);
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&host),
    );

    let claim_a = queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("A claims");
    queue
        .submit_with_claim(Work::Other("first"), claim_a)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "first");

    let claim_b = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("B claims");
    queue
        .submit_with_claim(Work::Removal("cleanup"), claim_b)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "cleanup");

    let claim_c = queue
        .claim_status_if_idle(&Work::Other("newer"))
        .expect("C claims");
    queue
        .submit_with_claim(Work::Other("newer"), claim_c)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "newer");

    assert!(
        queue
            .claim_status_if_idle(&Work::Removal("blocked"))
            .is_none(),
        "live removal B must block another removal claim even under C"
    );
    let claim_d = queue
        .claim_status_if_idle(&Work::Update("fourth"))
        .expect("D claims");
    b_tx.send(()).unwrap();
    tokio::time::sleep(Duration::from_millis(5)).await;
    drop(claim_d);

    let status = queue
        .get_status(key)
        .expect("cancelling D must restore newer live claim C");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    assert!(queue
        .claim_status_if_idle(&Work::Other("blocked"))
        .is_none());

    a_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "first");
    tokio::time::sleep(Duration::from_millis(5)).await;
    let status = queue
        .get_status(key)
        .expect("retired A's late failure must not overwrite restored C");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );

    c_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
}

#[tokio::test(start_paused = true)]
async fn unsubmitted_claim_handed_off_after_cleanup_reattaches_beneath_pending_owner() {
    let key = Work::Other("first").key();

    // Case 1: A claimed unsubmitted, B runs, C claimed, B finishes, A submits & starts, C drops.
    let (a_tx, a_rx) = oneshot::channel();
    let (b_tx, b_rx) = oneshot::channel();
    let (host, mut started, mut failed) = RaceHost::new(vec![("first", a_rx), ("cleanup", b_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    let claim_a = queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("A claims");
    let claim_b = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("B claims");
    queue
        .submit_with_claim(Work::Removal("cleanup"), claim_b)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "cleanup");

    let claim_c = queue
        .claim_status_if_idle(&Work::Other("retry"))
        .expect("C claims");
    b_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .status_claims
            .slots
            .get(key)
            .is_none_or(|s| !s.displaced.is_empty())
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("B completion drains displaced stack");

    queue
        .submit_with_claim(Work::Other("first"), claim_a)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "first");
    assert_eq!(
        queue.status_claims.slots.get(key).map(|s| s.id),
        Some(claim_c.claim_id),
        "C must keep owning the slot after older A starts"
    );
    let before_drop = queue
        .get_status(key)
        .expect("pending C must stay visible after older A starts");
    assert_eq!(
        (before_drop.job_type.as_str(), before_drop.status.as_str()),
        ("Other", "pending")
    );
    drop(claim_c);

    let status = queue
        .get_status(key)
        .expect("dropping C must restore A's processing status after post-cleanup handoff");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    assert!(
        queue.claim_status_if_idle(&Work::Other("second")).is_none(),
        "second registration claim must be refused while A is still running"
    );

    a_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "first");
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .get_status(key)
            .is_none_or(|status| status.status != "failed")
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("restored A records its terminal failure");

    // Case 2: A dispatched before B finishes is still retired by B's completion.
    let (a_tx, a_rx) = oneshot::channel();
    let (b_tx, b_rx) = oneshot::channel();
    let (host, mut started, mut failed) = RaceHost::new(vec![("first", a_rx), ("cleanup", b_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    let claim_a = queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("A claims");
    let claim_b = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("B claims");
    queue
        .submit_with_claim(Work::Removal("cleanup"), claim_b)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "cleanup");

    let claim_c = queue
        .claim_status_if_idle(&Work::Other("retry"))
        .expect("C claims");
    queue
        .submit_with_claim(Work::Other("first"), claim_a)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "first");

    b_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .status_claims
            .slots
            .get(key)
            .is_none_or(|s| !s.displaced.is_empty())
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("B completion drains pre-cleanup A and B");
    drop(claim_c);

    assert!(
        queue.get_status(key).is_none(),
        "A dispatched before B finished must not be restored when C drops"
    );
    let fresh = queue
        .claim_status_if_idle(&Work::Other("fresh"))
        .expect("fresh claim succeeds once pre-cleanup A is retired");
    drop(fresh);

    a_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "first");
    tokio::time::sleep(Duration::from_millis(5)).await;
    assert!(
        queue.get_status(key).is_none(),
        "late failure of pre-cleanup A must not reappear"
    );

    // Case 3: B fails leaving a terminal entry (no C); A handed off after B tracks processing.
    let (a_tx, a_rx) = oneshot::channel();
    let (b_tx, b_rx) = oneshot::channel();
    let (host, mut started, mut failed) = RaceHost::new(vec![("late", a_rx), ("first", b_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    let claim_a = queue
        .claim_status_if_idle(&Work::Other("late"))
        .expect("A claims");
    let claim_b = queue
        .claim_status_if_idle(&Work::Removal("first"))
        .expect("B claims");
    queue
        .submit_with_claim(Work::Removal("first"), claim_b)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "first");
    b_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "first");
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .get_status(key)
            .is_none_or(|status| status.status != "failed")
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("B records terminal failure");

    queue
        .submit_with_claim(Work::Other("late"), claim_a)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "late");
    let status = queue
        .get_status(key)
        .expect("A handed off over terminal failure tracks processing");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    assert!(queue.claim_status_if_idle(&Work::Other("second")).is_none());

    a_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
}

#[tokio::test(start_paused = true)]
async fn newer_claim_promotes_over_restored_pending_or_processing_owner() {
    let key = Work::Other("reg2").key();

    // Case 1: claim 1 and 2 unsubmitted, 3 finishes, 4 claims, 1 submits, 4 drops restoring pending
    // owner 1, then 2 submits while 1 is pending.
    let (r1_tx, r1_rx) = oneshot::channel();
    let (reg2_tx, reg2_rx) = oneshot::channel();
    let (host, mut started, _) = RaceHost::new(vec![("r1", r1_rx), ("reg2", reg2_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    let claim_1 = queue
        .claim_status_if_idle(&Work::Removal("r1"))
        .expect("removal 1 claims");
    let id_1 = claim_1.claim_id;
    let claim_2 = queue
        .claim_status_if_idle(&Work::Other("reg2"))
        .expect("registration 2 claims");
    let id_2 = claim_2.claim_id;
    let claim_3 = queue
        .claim_status_if_idle(&Work::Removal("r3"))
        .expect("removal 3 claims");
    queue
        .submit_with_claim(Work::Removal("r3"), claim_3)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "r3");
    wait_status_cleared(&queue, key).await;

    let claim_4 = queue
        .claim_status_if_idle(&Work::Other("reg4"))
        .expect("registration 4 claims");
    queue
        .submit_with_claim(Work::Removal("r1"), claim_1)
        .await
        .unwrap();
    drop(claim_4);
    assert_eq!(queue.status_claims.slots.get(key).map(|s| s.id), Some(id_1));
    let restored = queue
        .get_status(key)
        .expect("dropping 4 restores pending removal 1");
    assert_eq!(
        (restored.job_type.as_str(), restored.status.as_str()),
        ("Removal", "pending")
    );

    queue
        .submit_with_claim(Work::Other("reg2"), claim_2)
        .await
        .unwrap();
    assert_eq!(
        queue
            .status_claims
            .slots
            .get(key)
            .map(|s| (s.id, s.displaced.len())),
        Some((id_2, 1)),
        "submitting newer registration 2 must atomically promote over restored pending owner 1"
    );
    let promoted = queue
        .get_status(key)
        .expect("promoted registration 2 sets pending status");
    assert_eq!(
        (promoted.job_type.as_str(), promoted.status.as_str()),
        ("Other", "pending")
    );

    let mut seen = [next(&mut started).await, next(&mut started).await];
    seen.sort_unstable();
    assert_eq!(seen, ["r1", "reg2"]);
    let status = queue
        .get_status(key)
        .expect("promoted registration 2 tracks processing");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    assert!(
        queue.claim_status_if_idle(&Work::Other("dup")).is_none(),
        "duplicate registration must be refused while promoted 2 runs"
    );

    r1_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .status_claims
            .slots
            .get(key)
            .is_none_or(|s| !s.displaced.is_empty())
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("displaced removal 1 drains on completion");
    let status = queue
        .get_status(key)
        .expect("finishing older removal 1 leaves promoted 2 active");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    assert!(queue.claim_status_if_idle(&Work::Other("dup2")).is_none());

    reg2_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;

    // Case 2: same ordering when 1 has already started processing before 4 drops and 2 submits.
    let (r1_tx, r1_rx) = oneshot::channel();
    let (reg2_tx, reg2_rx) = oneshot::channel();
    let (host, mut started, mut failed) = RaceHost::new(vec![("r1", r1_rx), ("first", reg2_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    let claim_1 = queue
        .claim_status_if_idle(&Work::Removal("r1"))
        .expect("removal 1 claims");
    let id_1 = claim_1.claim_id;
    let claim_2 = queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("registration 2 claims");
    let id_2 = claim_2.claim_id;
    let claim_3 = queue
        .claim_status_if_idle(&Work::Removal("r3"))
        .expect("removal 3 claims");
    queue
        .submit_with_claim(Work::Removal("r3"), claim_3)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "r3");
    wait_status_cleared(&queue, key).await;

    let claim_4 = queue
        .claim_status_if_idle(&Work::Other("reg4"))
        .expect("registration 4 claims");
    queue
        .submit_with_claim(Work::Removal("r1"), claim_1)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "r1");
    drop(claim_4);
    assert_eq!(queue.status_claims.slots.get(key).map(|s| s.id), Some(id_1));
    let restored = queue
        .get_status(key)
        .expect("dropping 4 restores processing removal 1");
    assert_eq!(
        (restored.job_type.as_str(), restored.status.as_str()),
        ("Removal", "processing")
    );

    queue
        .submit_with_claim(Work::Other("first"), claim_2)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "first");
    assert_eq!(
        queue
            .status_claims
            .slots
            .get(key)
            .map(|s| (s.id, s.displaced.len())),
        Some((id_2, 1)),
        "submitting newer registration 2 must atomically promote over restored processing owner 1"
    );
    let status = queue
        .get_status(key)
        .expect("promoted registration 2 tracks processing over restored processing owner");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    assert!(
        queue.claim_status_if_idle(&Work::Other("dup")).is_none(),
        "duplicate registration must be refused while promoted 2 runs"
    );

    r1_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .status_claims
            .slots
            .get(key)
            .is_none_or(|s| !s.displaced.is_empty())
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("displaced removal 1 drains on completion");
    let status = queue
        .get_status(key)
        .expect("finishing older removal 1 leaves promoted 2 active");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    assert!(queue.claim_status_if_idle(&Work::Other("dup2")).is_none());

    reg2_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "first");
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .get_status(key)
            .is_none_or(|status| status.status != "failed")
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("promoted registration 2 records its terminal failure");
}

#[tokio::test(start_paused = true)]
async fn deferred_removal_waits_for_displaced_live_removal_after_promoted_registration_ends() {
    let key = Work::Other("first").key();

    // Case 1: promoted registration 2 fails before displaced live removal r1 finishes.
    let (r1_tx, r1_rx) = oneshot::channel();
    let (reg2_tx, reg2_rx) = oneshot::channel();
    let (deferred_tx, deferred_rx) = oneshot::channel();
    let (host, mut started, mut failed) = RaceHost::new(vec![
        ("r1", r1_rx),
        ("first", reg2_rx),
        ("deferred", deferred_rx),
    ]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    let claim_1 = queue
        .claim_status_if_idle(&Work::Removal("r1"))
        .expect("removal 1 claims");
    let claim_2 = queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("registration 2 claims");
    let claim_3 = queue
        .claim_status_if_idle(&Work::Removal("r3"))
        .expect("removal 3 claims");
    queue
        .submit_with_claim(Work::Removal("r3"), claim_3)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "r3");
    wait_status_cleared(&queue, key).await;

    let claim_4 = queue
        .claim_status_if_idle(&Work::Other("reg4"))
        .expect("registration 4 claims");
    queue
        .submit_with_claim(Work::Removal("r1"), claim_1)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "r1");
    drop(claim_4);

    assert_eq!(
        queue.submit_or_defer(Work::Removal("deferred")).await,
        Ok(false),
        "second removal must defer behind restored live removal r1"
    );

    queue
        .submit_with_claim(Work::Other("first"), claim_2)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "first");

    reg2_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "first");
    assert!(
        tokio::time::timeout(Duration::from_millis(10), started.recv())
            .await
            .is_err(),
        "deferred removal must not start while displaced live removal r1 is still running"
    );
    let status = queue
        .get_status(key)
        .expect("promoted registration 2 records its terminal failure");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "failed")
    );
    assert!(
        queue
            .claim_status_if_idle(&Work::Removal("cleanup"))
            .is_none(),
        "removal claim must stay blocked while r1 is still running"
    );

    r1_tx.send(()).unwrap();
    assert_eq!(next(&mut started).await, "deferred");
    let status = queue
        .get_status(key)
        .expect("deferred removal tracks processing once r1 completes");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Removal", "processing")
    );
    deferred_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
    assert!(queue.status_claims.live_removals.is_empty());

    // Case 2: direct registration claimed over a run_kept live removal succeeds before r1 finishes.
    let (holder_tx, holder_rx) = oneshot::channel();
    let (r1_tx, r1_rx) = oneshot::channel();
    let (reg_tx, reg_rx) = oneshot::channel();
    let (deferred_tx, deferred_rx) = oneshot::channel();
    let (host, mut started, _) = RaceHost::new(vec![
        ("holder", holder_rx),
        ("r1", r1_rx),
        ("reg_ok", reg_rx),
        ("deferred", deferred_rx),
    ]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    assert_eq!(queue.submit_or_defer(Work::Other("holder")).await, Ok(true));
    assert_eq!(next(&mut started).await, "holder");
    assert_eq!(queue.submit_or_defer(Work::Removal("r1")).await, Ok(false));
    holder_tx.send(()).unwrap();
    assert_eq!(next(&mut started).await, "r1");

    assert_eq!(
        queue.submit_or_defer(Work::Removal("deferred")).await,
        Ok(false)
    );
    let reg_claim = queue
        .claim_status_if_idle(&Work::Other("reg_ok"))
        .expect("registration claims over live run_kept removal");
    queue
        .submit_with_claim(Work::Other("reg_ok"), reg_claim)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "reg_ok");

    reg_tx.send(()).unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(10), started.recv())
            .await
            .is_err(),
        "deferred removal must not start while run_kept removal r1 is still running"
    );
    assert!(queue.get_status(key).is_none());
    assert_eq!(
        queue.submit_or_defer(Work::Removal("late")).await,
        Ok(false),
        "fresh submit_or_defer must defer while run_kept removal r1 is still running"
    );

    r1_tx.send(()).unwrap();
    assert_eq!(next(&mut started).await, "deferred");
    deferred_tx.send(()).unwrap();
    assert_eq!(next(&mut started).await, "late");
    wait_status_cleared(&queue, key).await;
    assert!(queue.status_claims.live_removals.is_empty());
}

#[tokio::test(start_paused = true)]
async fn delayed_split_removal_claim_defers_while_another_removal_is_live() {
    let key = Work::Other("first").key();
    let (r3_tx, r3_rx) = oneshot::channel();
    let (r1_tx, r1_rx) = oneshot::channel();
    let (host, mut started, _) = RaceHost::new(vec![("r3", r3_rx), ("r1", r1_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    let claim_1 = queue
        .claim_status_if_idle(&Work::Removal("r1"))
        .expect("removal 1 claims");
    let id_1 = claim_1.claim_id;
    let claim_2 = queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("registration 2 claims");
    let claim_3 = queue
        .claim_status_if_idle(&Work::Removal("r3"))
        .expect("removal 3 claims");
    let id_3 = claim_3.claim_id;

    assert_eq!(
        queue.submit_with_claim(Work::Removal("r3"), claim_3).await,
        Ok(true)
    );
    assert_eq!(next(&mut started).await, "r3");

    assert_eq!(
        queue.submit_with_claim(Work::Removal("r1"), claim_1).await,
        Ok(false)
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(10), started.recv())
            .await
            .is_err(),
        "delayed split removal r1 must defer while live removal r3 is still running"
    );
    let status = queue
        .get_status(key)
        .expect("running removal r3 keeps visible processing status");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Removal", "processing")
    );
    assert!(
        queue
            .status_claims
            .slots
            .get(key)
            .is_some_and(|s| s.id == id_3 && !s.displaced.iter().any(|(id, _)| *id == id_1)),
        "deferred split claim must not remain in the displaced stack"
    );
    assert_eq!(
        queue
            .submit_and_wait(Work::Removal("waited"), Duration::from_secs(1))
            .await,
        Err(JobOutcomeError::InFlight(key.to_string())),
        "submit_and_wait must refuse a conflicting removal instead of running concurrently or hanging"
    );

    drop(claim_2);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), started.recv())
            .await
            .is_err(),
        "dropping displaced claim 2 must not start deferred r1 while r3 runs"
    );

    r3_tx.send(()).unwrap();
    assert_eq!(next(&mut started).await, "r1");
    let status = queue
        .get_status(key)
        .expect("deferred removal r1 tracks processing once r3 finishes");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Removal", "processing")
    );

    r1_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
    assert!(queue.status_claims.live_removals.is_empty());
}

#[tokio::test(start_paused = true)]
async fn worker_jobs_in_flight_stays_true_during_live_removal_after_patch_clears_status() {
    let url = "http://draining:8000";
    let remove = || WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    let patch = || WorkerJob::Update {
        url: url.to_string(),
        update: Box::new(serde_json::from_str("{}").unwrap()),
        asker: WorkerJobAsker::Api,
    };

    // Case 1: PATCH succeeds during the first drain while a second DELETE is deferred.
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = ScriptQueue::<WorkerJob>::new(false);
    let jobs: &dyn WorkerJobs = &*queue;

    assert_eq!(queue.submit_or_defer(remove()).await, Ok(true));
    assert!(matches!(next(&mut started).await, WorkerJob::Remove { .. }));
    assert!(jobs.job_in_flight(url));

    assert_eq!(queue.submit_or_defer(remove()).await, Ok(false));
    queue.submit(patch()).await.unwrap();
    assert!(matches!(next(&mut started).await, WorkerJob::Update { .. }));
    wait_status_cleared(&queue, url).await;
    assert!(
        tokio::time::timeout(Duration::from_millis(10), started.recv())
            .await
            .is_err(),
        "second DELETE must stay deferred while the first drain is still live"
    );
    assert!(
        jobs.job_in_flight(url),
        "discovery must see the draining worker as in flight after PATCH clears visible status"
    );

    release.send(()).unwrap();
    assert!(matches!(next(&mut started).await, WorkerJob::Remove { .. }));
    tokio::time::timeout(Duration::from_secs(1), async {
        while jobs.job_in_flight(url) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("deferred second DELETE finishes and clears in-flight state");
    assert!(queue.status_claims.live_removals.is_empty());

    // Case 2: PATCH fails during the first drain, leaving a terminal failed entry.
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = ScriptQueue::<WorkerJob>::new(true);
    let jobs: &dyn WorkerJobs = &*queue;

    assert_eq!(queue.submit_or_defer(remove()).await, Ok(true));
    assert!(matches!(next(&mut started).await, WorkerJob::Remove { .. }));
    assert_eq!(queue.submit_or_defer(remove()).await, Ok(false));
    queue.submit(patch()).await.unwrap();
    assert!(matches!(next(&mut started).await, WorkerJob::Update { .. }));
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .get_status(url)
            .is_none_or(|status| status.status != "failed")
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("failed PATCH records terminal status");
    assert!(
        jobs.job_in_flight(url),
        "discovery must see the draining worker as in flight even when a failed PATCH owns status"
    );

    release.send(()).unwrap();
    assert!(matches!(next(&mut started).await, WorkerJob::Remove { .. }));
    tokio::time::timeout(Duration::from_secs(1), async {
        while !queue.status_claims.live_removals.is_empty() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("deferred second DELETE finishes and releases live_removals");
    assert!(!jobs.job_in_flight(url));
}

#[tokio::test(start_paused = true)]
async fn dropping_deferred_removal_guard_outside_tokio_still_wakes_acknowledged_plain_removal() {
    let key = Work::Removal("a").key();
    let (a_tx, a_rx) = oneshot::channel();
    let (host, mut started, _) = RaceHost::new(vec![("a", a_rx)]);
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 4,
        },
        Arc::downgrade(&host),
    );

    let held = queue.tx.reserve().await.unwrap();

    let mut submit_a = Box::pin(queue.submit(Work::Removal("a")));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), &mut submit_a)
            .await
            .is_err()
    );

    let mut submit_b = Box::pin({
        let queue = Arc::clone(&queue);
        async move { queue.submit_or_defer(Work::Removal("b")).await }
    });
    assert!(
        tokio::time::timeout(Duration::from_millis(1), &mut submit_b)
            .await
            .is_err()
    );
    assert!(
        queue.status_claims.live_removals.contains_key(key),
        "submit_or_defer(B) must hold the live removal guard before its slot opens"
    );

    drop(held);
    assert_eq!(submit_a.await, Ok(()));
    assert!(
        queue.kept.get(key).is_some_and(|slots| !slots.is_empty()),
        "plain removal A is acknowledged and deferred behind B's guard"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(10), started.recv())
            .await
            .is_err(),
        "A must not run while B still holds the removal guard"
    );

    std::thread::spawn(move || {
        assert!(Handle::try_current().is_err());
        drop(submit_b);
    })
    .join()
    .unwrap();

    let started_job = tokio::time::timeout(Duration::from_secs(1), started.recv())
        .await
        .expect(
            "dropping B outside Tokio must wake acknowledged removal A while the runtime is alive",
        )
        .expect("host stays alive");
    assert_eq!(started_job, "a");

    let status = queue
        .get_status(key)
        .expect("woken removal A tracks processing status");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Removal", "processing")
    );
    a_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
    assert!(queue.status_claims.live_removals.is_empty());
    assert!(queue.kept.get(key).is_none());
}

#[tokio::test(start_paused = true)]
async fn claimed_removal_reports_deferred_when_plain_removal_wins_slot_first() {
    let url = "http://cleanup-race:8000";
    let health = WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Health,
    };
    let cleanup = WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    let ScriptQueue {
        host: _host,
        queue,
        mut started,
        release,
    } = ScriptQueue::<WorkerJob>::new(false);

    let held = queue.tx.reserve().await.unwrap();
    let mut health_submit = Box::pin(queue.submit(health));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), &mut health_submit)
            .await
            .is_err()
    );

    let claim = queue
        .claim_status_if_idle(&cleanup)
        .expect("cleanup claims before health removal gets the slot");
    let mut cleanup_submit = Box::pin(queue.submit_with_claim(cleanup, claim));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), &mut cleanup_submit)
            .await
            .is_err()
    );

    drop(held);
    assert_eq!(health_submit.await, Ok(()));
    assert!(matches!(
        next(&mut started).await,
        WorkerJob::Remove {
            asker: WorkerJobAsker::Health,
            ..
        }
    ));
    assert_eq!(
        cleanup_submit.await,
        Ok(false),
        "claimed removal deferred behind a live health removal must report false"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(10), started.recv())
            .await
            .is_err(),
        "deferred cleanup must wait until the live health removal finishes"
    );

    release.send(()).unwrap();
    assert!(matches!(
        next(&mut started).await,
        WorkerJob::Remove {
            asker: WorkerJobAsker::Api,
            ..
        }
    ));
    wait_status_cleared(&queue, url).await;
    assert!(queue.status_claims.live_removals.is_empty());
}

#[tokio::test(start_paused = true)]
async fn claimed_removal_disposition_reflects_dispatched_kept_asker_when_blocker_clears() {
    for (kept_name, kept_asker, expected_dispatched, expected_runs) in [
        (
            "health-kept",
            WorkerJobAsker::Health,
            false,
            &["health-kept", "cleanup"][..],
        ),
        ("cleanup", WorkerJobAsker::Api, true, &["cleanup"][..]),
    ] {
        let ScriptQueue {
            host: _host,
            queue,
            mut started,
            release,
        } = ScriptQueue::<Hooked>::new(false);

        let statuses = queue.status_map.clone();
        let claims = queue.status_claims.clone();
        let merged = Arc::new(AtomicBool::new(false));
        let merged_hook = Arc::clone(&merged);
        let cleanup = Hooked {
            name: "cleanup",
            removal: true,
            asker: Some(WorkerJobAsker::Api),
            at_merge: Some(Arc::new(move || {
                merged_hook.store(true, Ordering::SeqCst);
                if let Entry::Occupied(entry) = statuses.entry("one-key".to_string()) {
                    claims.slots.remove("one-key");
                    claims.live_removals.remove("one-key");
                    entry.remove();
                }
            })),
        };
        let claim = queue
            .claim_status_if_idle(&cleanup)
            .expect("cleanup claims before blocker removal starts");

        let blocker = Hooked {
            name: "blocker",
            removal: true,
            asker: Some(WorkerJobAsker::Health),
            at_merge: None,
        };
        assert_eq!(queue.submit(blocker).await, Ok(()));
        assert_eq!(next(&mut started).await.name, "blocker");

        let kept = Hooked {
            name: kept_name,
            removal: true,
            asker: Some(kept_asker.clone()),
            at_merge: None,
        };
        assert_eq!(queue.submit_or_defer(kept).await, Ok(false));

        assert_eq!(
            queue.submit_with_claim(cleanup, claim).await,
            Ok(expected_dispatched),
            "kept={kept_name} asker={kept_asker:?}"
        );
        assert!(
            merged.load(Ordering::SeqCst),
            "merge hook must clear the blocker before take_next runs"
        );
        for expected in expected_runs {
            assert_eq!(next(&mut started).await.name, *expected);
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(10), started.recv())
                .await
                .is_err(),
            "no extra removal should run for kept={kept_name}"
        );
        wait_status_cleared(&queue, "one-key").await;

        release.send(()).unwrap();
        tokio::task::yield_now().await;
        assert!(queue.status_claims.live_removals.is_empty());
        assert!(queue.kept.get("one-key").is_none());
    }
}

#[tokio::test(start_paused = true)]
async fn vacant_or_terminal_handoff_preserves_claim_id_ordering_for_newer_retry() {
    let key = Work::Other("first").key();

    for (case, a_starts_first, d_fails) in [
        ("vacant_a_processing", true, false),
        ("vacant_a_pending", false, false),
        ("terminal_failed_a_processing", true, true),
        ("terminal_failed_a_pending", false, true),
    ] {
        let (a_tx, a_rx) = oneshot::channel();
        let (c_tx, c_rx) = oneshot::channel();
        let mut a_hold = Some(a_rx);
        let initial_holds = if d_fails {
            vec![("retry", c_rx)]
        } else {
            vec![("first", a_hold.take().unwrap()), ("retry", c_rx)]
        };
        let (host, mut started, mut failed) = RaceHost::new(initial_holds);
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

        let claim_a = queue
            .claim_status_if_idle(&Work::Other("first"))
            .expect("older registration A claims");
        let id_a = claim_a.claim_id;
        let _claim_b = queue
            .claim_status_if_idle(&Work::Removal("b"))
            .expect("unsubmitted removal B claims");
        let claim_c = queue
            .claim_status_if_idle(&Work::Other("retry"))
            .expect("newer retry C claims");
        let id_c = claim_c.claim_id;
        assert!(
            id_c > id_a,
            "{case}: retry claim id must outrank older claim"
        );

        let d_job = if d_fails {
            Work::Update("first")
        } else {
            Work::Update("d")
        };
        let claim_d = queue.claim_status_if_idle(&d_job).expect("D claims");
        let id_d = claim_d.claim_id;
        queue.submit_with_claim(d_job, claim_d).await.unwrap();
        if d_fails {
            assert_eq!(next(&mut started).await, "first");
            assert_eq!(next(&mut failed).await, "first");
            let st = queue.get_status(key).expect("D leaves terminal failed");
            assert_eq!(
                (st.job_type.as_str(), st.status.as_str()),
                ("Update", "failed")
            );
            assert_eq!(queue.status_claims.slots.get(key).map(|s| s.id), Some(id_d));
            host.holds
                .lock()
                .unwrap()
                .insert("first", a_hold.take().unwrap());
        } else {
            assert_eq!(next(&mut started).await, "d");
            wait_status_cleared(&queue, key).await;
            assert!(queue.status_claims.slots.get(key).is_none());
        }

        queue
            .submit_with_claim(Work::Other("first"), claim_a)
            .await
            .unwrap();
        if a_starts_first {
            assert_eq!(next(&mut started).await, "first");
        }
        let a_id_at_handoff = queue.status_claims.slots.get(key).map(|s| s.id);

        queue
            .submit_with_claim(Work::Other("retry"), claim_c)
            .await
            .unwrap();
        let slot_after_c = queue
            .status_claims
            .slots
            .get(key)
            .map(|s| (s.id, s.displaced.len()));

        if a_starts_first {
            assert_eq!(next(&mut started).await, "retry");
        } else {
            let mut seen = [next(&mut started).await, next(&mut started).await];
            seen.sort_unstable();
            assert_eq!(seen, ["first", "retry"]);
        }

        a_tx.send(()).unwrap();
        assert_eq!(next(&mut failed).await, "first");

        let status = queue
            .get_status(key)
            .expect("retry C must keep visible status after older A fails");
        assert_eq!(
            (status.job_type.as_str(), status.status.as_str()),
            ("Other", "processing"),
            "{case}: older A failing must not overwrite newer retry C"
        );
        assert!(
            queue.claim_status_if_idle(&Work::Other("third")).is_none(),
            "{case}: third registration must be rejected while retry C runs"
        );
        assert_eq!(
            a_id_at_handoff,
            Some(id_a),
            "{case}: vacant/terminal handoff must keep A's original claim id"
        );
        assert_eq!(
            slot_after_c,
            Some((id_c, 1)),
            "{case}: newer retry C must promote over older A"
        );
        assert_eq!(
            queue
                .status_claims
                .slots
                .get(key)
                .map(|s| (s.id, s.displaced.len())),
            Some((id_c, 0)),
            "{case}: A's failure must drain only its own displaced record"
        );

        c_tx.send(()).unwrap();
        wait_status_cleared(&queue, key).await;
        assert!(queue.status_claims.slots.get(key).is_none());
    }
}

#[tokio::test(start_paused = true)]
async fn retry_finishing_first_keeps_older_post_cleanup_registration_guarded() {
    let key = Work::Other("first").key();

    for (case, a_starts_first, d_fails, c_fails) in [
        ("vacant_a_processing_c_ok", true, false, false),
        ("vacant_a_pending_c_ok", false, false, false),
        ("terminal_a_processing_c_ok", true, true, false),
        ("terminal_a_pending_c_ok", false, true, false),
        ("vacant_a_processing_c_fail", true, false, true),
        ("vacant_a_pending_c_fail", false, false, true),
        ("terminal_a_processing_c_fail", true, true, true),
        ("terminal_a_pending_c_fail", false, true, true),
    ] {
        let c_name = if c_fails { "fail_retry" } else { "retry" };
        let (a_tx, a_rx) = oneshot::channel();
        let (c_tx, c_rx) = oneshot::channel();
        let (host, mut started, mut failed) = RaceHost::new(vec![("first", a_rx), (c_name, c_rx)]);
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

        let claim_a = queue
            .claim_status_if_idle(&Work::Other("first"))
            .expect("older registration A claims");
        let id_a = claim_a.claim_id;
        let _claim_b = queue
            .claim_status_if_idle(&Work::Removal("b"))
            .expect("unsubmitted removal B claims");
        let claim_c = queue
            .claim_status_if_idle(&Work::Other(c_name))
            .expect("newer retry C claims");
        let id_c = claim_c.claim_id;
        assert!(id_c > id_a);

        let d_job = if d_fails {
            Work::Update("fail_d")
        } else {
            Work::Update("d")
        };
        let claim_d = queue.claim_status_if_idle(&d_job).expect("D claims");
        queue.submit_with_claim(d_job, claim_d).await.unwrap();
        if d_fails {
            assert_eq!(next(&mut started).await, "fail_d");
            assert_eq!(next(&mut failed).await, "fail_d");
            tokio::time::sleep(Duration::from_millis(5)).await;
        } else {
            assert_eq!(next(&mut started).await, "d");
            wait_status_cleared(&queue, key).await;
        }

        queue
            .submit_with_claim(Work::Other("first"), claim_a)
            .await
            .unwrap();
        if a_starts_first {
            assert_eq!(next(&mut started).await, "first");
        }
        queue
            .submit_with_claim(Work::Other(c_name), claim_c)
            .await
            .unwrap();
        if a_starts_first {
            assert_eq!(next(&mut started).await, c_name);
        } else {
            let mut seen = [next(&mut started).await, next(&mut started).await];
            seen.sort_unstable();
            let mut expected = ["first", c_name];
            expected.sort_unstable();
            assert_eq!(seen, expected);
        }

        c_tx.send(()).unwrap();
        if c_fails {
            assert_eq!(next(&mut failed).await, c_name);
            tokio::time::timeout(Duration::from_secs(1), async {
                while queue.get_status(key).is_none_or(|st| st.status != "failed") {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("retry C records failure");
            let status = queue
                .get_status(key)
                .unwrap_or_else(|| panic!("{case}: C's terminal failure must stay visible"));
            assert_eq!(
                (
                    status.job_type.as_str(),
                    status.status.as_str(),
                    status.message.as_deref(),
                ),
                ("Other", "failed", Some("fail_retry create failed")),
                "{case}: newer retry C failure must be preserved while older A stays guarded"
            );
        } else {
            tokio::time::timeout(Duration::from_secs(1), async {
                while queue
                    .status_claims
                    .slots
                    .get(key)
                    .is_some_and(|s| s.id == id_c)
                {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("retry C completes");
            assert!(
                queue.get_status(key).is_none(),
                "{case}: newer retry C success must not be overwritten by older A"
            );
        }

        assert!(
            queue.claim_status_if_idle(&Work::Other("third")).is_none(),
            "{case}: third registration must be refused while older A still runs"
        );
        assert_eq!(
            queue.submit_unless_registering(Work::Update("patch")).await,
            Ok(false),
            "{case}: PATCH must see older A as an in-flight registration"
        );
        assert!(
            queue.has_job_in_flight(key),
            "{case}: key must report in flight while older A still runs"
        );

        a_tx.send(()).unwrap();
        assert_eq!(next(&mut failed).await, "first");
        tokio::time::timeout(Duration::from_secs(1), async {
            while queue.has_job_in_flight(key) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("older A completes and releases live registration guard");

        if c_fails {
            let status = queue
                .get_status(key)
                .unwrap_or_else(|| panic!("{case}: C's failure must survive older A finishing"));
            assert_eq!(
                (
                    status.job_type.as_str(),
                    status.status.as_str(),
                    status.message.as_deref(),
                ),
                ("Other", "failed", Some("fail_retry create failed")),
                "{case}: older A must not overwrite newer C's failure"
            );
        } else {
            assert!(
                queue.get_status(key).is_none(),
                "{case}: older A failing must not clobber newer C's success"
            );
        }

        let third = queue
            .claim_status_if_idle(&Work::Other("third"))
            .unwrap_or_else(|| panic!("{case}: third registration must be admitted once A ends"));
        drop(third);
        assert!(queue.get_status(key).is_none());
    }

    // Reverse handoff order: C starts processing first after cleanup, then older A hands off
    // beneath processing C, then C finishes first (both success and failure).
    for c_fails in [false, true] {
        let c_name = if c_fails { "fail_retry" } else { "retry" };
        let (a_tx, a_rx) = oneshot::channel();
        let (c_tx, c_rx) = oneshot::channel();
        let (deferred_tx, deferred_rx) = oneshot::channel();
        let (host, mut started, mut failed) = RaceHost::new(vec![
            ("older_ok", a_rx),
            (c_name, c_rx),
            ("deferred", deferred_rx),
        ]);
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

        let claim_a = queue
            .claim_status_if_idle(&Work::Other("older_ok"))
            .expect("A claims");
        let claim_b = queue
            .claim_status_if_idle(&Work::Removal("cleanup"))
            .expect("cleanup claims");
        queue
            .submit_with_claim(Work::Removal("cleanup"), claim_b)
            .await
            .unwrap();
        assert_eq!(next(&mut started).await, "cleanup");
        wait_status_cleared(&queue, key).await;

        let claim_c = queue
            .claim_status_if_idle(&Work::Other(c_name))
            .expect("C claims");
        let id_c = claim_c.claim_id;
        queue
            .submit_with_claim(Work::Other(c_name), claim_c)
            .await
            .unwrap();
        assert_eq!(next(&mut started).await, c_name);

        queue
            .submit_with_claim(Work::Other("older_ok"), claim_a)
            .await
            .unwrap();
        assert_eq!(next(&mut started).await, "older_ok");
        assert_eq!(
            queue.status_claims.slots.get(key).map(|s| s.id),
            Some(id_c),
            "C must still own the slot after older A starts (c_fails={c_fails})"
        );
        assert_eq!(
            queue.submit_or_defer(Work::Removal("deferred")).await,
            Ok(false)
        );

        c_tx.send(()).unwrap();
        if c_fails {
            assert_eq!(next(&mut failed).await, c_name);
            tokio::time::timeout(Duration::from_secs(1), async {
                while queue.get_status(key).is_none_or(|st| st.status != "failed") {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("C records failure");
            let status = queue
                .get_status(key)
                .expect("C's failure must remain visible while post-cleanup A runs");
            assert_eq!(
                (
                    status.job_type.as_str(),
                    status.status.as_str(),
                    status.message.as_deref(),
                ),
                ("Other", "failed", Some("fail_retry create failed"))
            );
        } else {
            tokio::time::timeout(Duration::from_secs(1), async {
                while queue
                    .status_claims
                    .slots
                    .get(key)
                    .is_some_and(|s| s.id == id_c)
                {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("C completes");
            assert!(queue.get_status(key).is_none());
        }

        assert!(
            queue.has_job_in_flight(key),
            "post-cleanup A must keep key in flight (c_fails={c_fails})"
        );
        assert!(
            queue.claim_status_if_idle(&Work::Other("third")).is_none(),
            "third registration must be refused while post-cleanup A runs (c_fails={c_fails})"
        );
        assert_eq!(
            queue.submit_unless_registering(Work::Update("patch")).await,
            Ok(false),
            "PATCH must see post-cleanup A in flight (c_fails={c_fails})"
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(10), started.recv())
                .await
                .is_err(),
            "deferred removal must wait for older A (c_fails={c_fails})"
        );

        a_tx.send(()).unwrap();
        assert_eq!(next(&mut started).await, "deferred");
        deferred_tx.send(()).unwrap();
        wait_status_cleared(&queue, key).await;

        let third = queue
            .claim_status_if_idle(&Work::Other("third"))
            .expect("third registration admitted once A and deferred removal finish");
        drop(third);
    }

    // Plain Update completing over a live registration must not drop the registration guard,
    // while a cleanup Removal completing over a pre-cleanup registration still retires it.
    let (a_tx, a_rx) = oneshot::channel();
    let (u_tx, u_rx) = oneshot::channel();
    let (host, mut started, _) = RaceHost::new(vec![("reg_ok", a_rx), ("patch", u_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    let claim_a = queue
        .claim_status_if_idle(&Work::Other("reg_ok"))
        .expect("A claims");
    queue
        .submit_with_claim(Work::Other("reg_ok"), claim_a)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "reg_ok");

    queue.submit(Work::Update("patch")).await.unwrap();
    assert_eq!(next(&mut started).await, "patch");
    assert!(
        queue.claim_status_if_idle(&Work::Other("dup")).is_none(),
        "duplicate registration must be refused while A runs beneath plain Update"
    );
    u_tx.send(()).unwrap();
    tokio::time::sleep(Duration::from_millis(5)).await;
    let status = queue
        .get_status(key)
        .expect("finishing non-removal Update must restore live registration A");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("Other", "processing")
    );
    assert!(queue.claim_status_if_idle(&Work::Other("dup2")).is_none());

    a_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
    let after = queue
        .claim_status_if_idle(&Work::Other("after"))
        .expect("registration admitted once A finishes");
    drop(after);

    // Unsubmitted Removal over live A must not admit a duplicate registration.
    let (a_tx, a_rx) = oneshot::channel();
    let (host, mut started, _) = RaceHost::new(vec![("reg_ok", a_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    let claim_a = queue
        .claim_status_if_idle(&Work::Other("reg_ok"))
        .expect("A claims");
    queue
        .submit_with_claim(Work::Other("reg_ok"), claim_a)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "reg_ok");
    let unsubmitted_b = queue
        .claim_status_if_idle(&Work::Removal("unsubmitted"))
        .expect("unsubmitted removal claims over A");
    assert!(
        queue.claim_status_if_idle(&Work::Other("dup")).is_none(),
        "unsubmitted removal must not admit a duplicate registration while A runs"
    );
    drop(unsubmitted_b);
    assert_eq!(
        queue.get_status(key).map(|st| (st.job_type, st.status)),
        Some(("Other".to_string(), "processing".to_string()))
    );
    a_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;

    // Dispatched cleanup Removal B still retires pre-cleanup A even if retry C finishes before B.
    let (a_tx, a_rx) = oneshot::channel();
    let (b_tx, b_rx) = oneshot::channel();
    let (c_tx, c_rx) = oneshot::channel();
    let (host, mut started, mut failed) =
        RaceHost::new(vec![("first", a_rx), ("cleanup", b_rx), ("retry", c_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    let claim_a = queue
        .claim_status_if_idle(&Work::Other("first"))
        .expect("A claims");
    queue
        .submit_with_claim(Work::Other("first"), claim_a)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "first");
    let claim_b = queue
        .claim_status_if_idle(&Work::Removal("cleanup"))
        .expect("B claims");
    queue
        .submit_with_claim(Work::Removal("cleanup"), claim_b)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "cleanup");
    let claim_c = queue
        .claim_status_if_idle(&Work::Other("retry"))
        .expect("C claims over dispatched cleanup B");
    queue
        .submit_with_claim(Work::Other("retry"), claim_c)
        .await
        .unwrap();
    assert_eq!(next(&mut started).await, "retry");

    c_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
    assert!(
        queue.status_claims.live_removals.contains_key(key),
        "dispatched cleanup B keeps its live_removals guard after C succeeds"
    );
    b_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue.status_claims.live_removals.contains_key(key) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("cleanup B completes");
    a_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "first");
    tokio::time::sleep(Duration::from_millis(5)).await;
    assert!(
        queue.get_status(key).is_none(),
        "pre-cleanup A must not resurrect after C and B finish"
    );
}

#[tokio::test(start_paused = true)]
async fn fallback_dispatched_removal_marks_dispatched_and_admits_retry_over_older_reg() {
    struct HookedHoldHost {
        started: mpsc::UnboundedSender<&'static str>,
        holds: Mutex<HashMap<&'static str, oneshot::Receiver<()>>>,
    }

    #[async_trait]
    impl JobHost for HookedHoldHost {
        type Job = Hooked;
        const NAME: &'static str = "HookedHoldHost";

        async fn execute(
            self: &Arc<Self>,
            job: &Hooked,
            _run: &JobRun<'_>,
        ) -> Result<String, String> {
            self.started.send(job.name).unwrap();
            let hold = self.holds.lock().unwrap().remove(job.name);
            if let Some(hold) = hold {
                let _ = hold.await;
            }
            Ok(format!("{} done", job.name))
        }
    }

    let (blocker_tx, blocker_rx) = oneshot::channel();
    let (cleanup_tx, cleanup_rx) = oneshot::channel();
    let (older_tx, older_rx) = oneshot::channel();
    let (started_tx, mut started) = mpsc::unbounded_channel();
    let host = Arc::new(HookedHoldHost {
        started: started_tx,
        holds: Mutex::new(HashMap::from([
            ("blocker", blocker_rx),
            ("cleanup", cleanup_rx),
            ("older_reg", older_rx),
        ])),
    });
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    let key = "one-key";

    let older_reg = Hooked {
        name: "older_reg",
        removal: false,
        asker: Some(WorkerJobAsker::Api),
        at_merge: None,
    };
    let claim_a = queue
        .claim_status_if_idle(&older_reg)
        .expect("older registration claims before removals");

    let blocker = Hooked {
        name: "blocker",
        removal: true,
        asker: Some(WorkerJobAsker::Health),
        at_merge: None,
    };
    assert_eq!(queue.submit(blocker).await, Ok(()));
    assert_eq!(next(&mut started).await, "blocker");

    let kept_cleanup = Hooked {
        name: "cleanup",
        removal: true,
        asker: Some(WorkerJobAsker::Api),
        at_merge: None,
    };
    assert_eq!(queue.submit_or_defer(kept_cleanup).await, Ok(false));

    let statuses = queue.status_map.clone();
    let claims = queue.status_claims.clone();
    let merged = Arc::new(AtomicBool::new(false));
    let merged_hook = Arc::clone(&merged);
    let fallback_cleanup = Hooked {
        name: "cleanup",
        removal: true,
        asker: Some(WorkerJobAsker::Api),
        at_merge: Some(Arc::new(move || {
            merged_hook.store(true, Ordering::SeqCst);
            if let Entry::Occupied(entry) = statuses.entry(key.to_string()) {
                claims.slots.remove(key);
                claims.live_removals.remove(key);
                entry.remove();
            }
        })),
    };
    assert_eq!(queue.submit(fallback_cleanup).await, Ok(()));
    assert!(merged.load(Ordering::SeqCst));
    assert_eq!(next(&mut started).await, "cleanup");

    assert_eq!(queue.submit_with_claim(older_reg, claim_a).await, Ok(true));
    assert_eq!(next(&mut started).await, "older_reg");

    let retry = Hooked {
        name: "retry",
        removal: false,
        asker: Some(WorkerJobAsker::Api),
        at_merge: None,
    };
    let retry_claim = queue
        .claim_status_if_idle(&retry)
        .expect("retry registration must be admitted over fallback-dispatched removal");
    drop(retry_claim);

    cleanup_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;
    older_tx.send(()).unwrap();
    blocker_tx.send(()).unwrap();
    tokio::time::sleep(Duration::from_millis(5)).await;
    assert!(queue.status_claims.live_removals.is_empty());
}

#[tokio::test(start_paused = true)]
async fn obsolete_registration_handed_off_after_patch_clears_slot_retires_when_removal_finishes() {
    let key = Work::Other("first").key();

    for (case, has_p2, b_finishes_first) in [
        ("b_then_p2", true, true),
        ("p2_then_b", true, false),
        ("vacant_no_p2", false, true),
    ] {
        let (a_tx, a_rx) = oneshot::channel();
        let (b_tx, b_rx) = oneshot::channel();
        let (p2_tx, p2_rx) = oneshot::channel();
        let mut holds = vec![("first", a_rx), ("cleanup", b_rx)];
        if has_p2 {
            holds.push(("patch2", p2_rx));
        }
        let (host, mut started, mut failed) = RaceHost::new(holds);
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

        let claim_a = queue
            .claim_status_if_idle(&Work::Other("first"))
            .expect("A claims");
        let claim_b = queue
            .claim_status_if_idle(&Work::Removal("cleanup"))
            .expect("B claims");
        assert_eq!(
            queue
                .submit_with_claim(Work::Removal("cleanup"), claim_b)
                .await,
            Ok(true)
        );
        assert_eq!(next(&mut started).await, "cleanup");

        assert_eq!(queue.submit(Work::Update("patch1")).await, Ok(()));
        assert_eq!(next(&mut started).await, "patch1");
        wait_status_cleared(&queue, key).await;
        assert!(
            !queue.status_claims.live_removals.is_empty(),
            "{case}: removal B must remain live after P1 clears slot"
        );

        if has_p2 {
            assert_eq!(queue.submit(Work::Update("patch2")).await, Ok(()));
            assert_eq!(next(&mut started).await, "patch2");
        }

        assert_eq!(
            queue.submit_with_claim(Work::Other("first"), claim_a).await,
            Ok(true)
        );
        assert_eq!(next(&mut started).await, "first");

        if b_finishes_first {
            b_tx.send(()).unwrap();
            tokio::time::timeout(Duration::from_secs(1), async {
                while !queue.status_claims.live_removals.is_empty() {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("B finishes");
            if has_p2 {
                p2_tx.send(()).unwrap();
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        } else {
            p2_tx.send(()).unwrap();
            tokio::time::sleep(Duration::from_millis(5)).await;
            assert!(
                queue.get_status(key).is_none(),
                "{case}: P2 finishing while B still runs must not restore obsolete A"
            );
            let while_b = queue
                .claim_status_if_idle(&Work::Other("retry_during_b"))
                .unwrap_or_else(|| {
                    panic!("{case}: retry must be admitted while B runs after P2 finishes")
                });
            drop(while_b);
            b_tx.send(()).unwrap();
            tokio::time::timeout(Duration::from_secs(1), async {
                while !queue.status_claims.live_removals.is_empty() {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("B finishes");
        }

        assert!(
            queue.get_status(key).is_none(),
            "{case}: obsolete A must not reappear after B and P2 finish"
        );
        let retry = queue
            .claim_status_if_idle(&Work::Other("retry"))
            .unwrap_or_else(|| {
                panic!("{case}: retry registration must not be blocked by obsolete A")
            });
        drop(retry);

        a_tx.send(()).unwrap();
        assert_eq!(next(&mut failed).await, "first");
        tokio::time::sleep(Duration::from_millis(5)).await;
        assert!(
            queue.get_status(key).is_none(),
            "{case}: obsolete A's late failure must not appear after cleanup"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn failing_newer_patch_over_live_registration_preserves_patch_failure_and_keeps_reg_guarded()
{
    let key = Work::Other("put_ok").key();

    for (case, put_name, put_fails) in [
        ("put_succeeds", "put_ok", false),
        ("put_fails", "fail_put", true),
    ] {
        let (put_tx, put_rx) = oneshot::channel();
        let (patch_tx, patch_rx) = oneshot::channel();
        let (host, mut started, mut failed) =
            RaceHost::new(vec![(put_name, put_rx), ("fail_patch", patch_rx)]);
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

        assert_eq!(queue.submit(Work::Other(put_name)).await, Ok(()));
        assert_eq!(next(&mut started).await, put_name);
        assert_eq!(queue.submit(Work::Update("fail_patch")).await, Ok(()));
        assert_eq!(next(&mut started).await, "fail_patch");

        patch_tx.send(()).unwrap();
        assert_eq!(next(&mut failed).await, "fail_patch");
        tokio::time::sleep(Duration::from_millis(5)).await;

        let status = queue
            .get_status(key)
            .unwrap_or_else(|| panic!("{case}: newer PATCH failure must stay visible"));
        assert_eq!(
            (
                status.job_type.as_str(),
                status.status.as_str(),
                status.message.as_deref(),
            ),
            ("Update", "failed", Some("fail_patch create failed")),
            "{case}: failing PATCH must not be overwritten by older PUT's processing status"
        );
        assert!(
            queue.claim_status_if_idle(&Work::Other("dup")).is_none(),
            "{case}: live PUT must still block duplicate registration while PATCH failure is shown"
        );
        assert_eq!(
            queue
                .submit_unless_registering(Work::Update("other_patch"))
                .await,
            Ok(false),
            "{case}: submit_unless_registering must still see live PUT"
        );
        assert!(
            queue.has_job_in_flight(key),
            "{case}: has_job_in_flight must stay true while PUT executes"
        );

        put_tx.send(()).unwrap();
        if put_fails {
            assert_eq!(next(&mut failed).await, put_name);
        }
        tokio::time::timeout(Duration::from_secs(1), async {
            while queue.has_job_in_flight(key) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("PUT completes and releases live registration guard");

        let after_put = queue
            .get_status(key)
            .unwrap_or_else(|| panic!("{case}: PATCH failure must survive PUT completion"));
        assert_eq!(
            (
                after_put.job_type.as_str(),
                after_put.status.as_str(),
                after_put.message.as_deref(),
            ),
            ("Update", "failed", Some("fail_patch create failed")),
            "{case}: PATCH failure must remain visible after PUT finishes"
        );
        let after = queue
            .claim_status_if_idle(&Work::Other("after"))
            .unwrap_or_else(|| panic!("{case}: registration must be admitted once PUT finishes"));
        drop(after);
    }

    // A deferred removal must wait for the live PUT even while the newer PATCH failure is visible.
    let (put_tx, put_rx) = oneshot::channel();
    let (patch_tx, patch_rx) = oneshot::channel();
    let (rem_tx, rem_rx) = oneshot::channel();
    let (host, mut started, mut failed) = RaceHost::new(vec![
        ("put_ok", put_rx),
        ("fail_patch", patch_rx),
        ("deferred", rem_rx),
    ]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    assert_eq!(queue.submit(Work::Other("put_ok")).await, Ok(()));
    assert_eq!(next(&mut started).await, "put_ok");
    assert_eq!(queue.submit(Work::Update("fail_patch")).await, Ok(()));
    assert_eq!(next(&mut started).await, "fail_patch");
    assert_eq!(
        queue.submit_or_defer(Work::Removal("deferred")).await,
        Ok(false)
    );
    patch_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "fail_patch");
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert!(
        tokio::time::timeout(Duration::from_millis(10), started.recv())
            .await
            .is_err(),
        "deferred removal must wait for live PUT even after PATCH fails"
    );
    put_tx.send(()).unwrap();
    assert_eq!(next(&mut started).await, "deferred");
    rem_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;

    // A succeeding PATCH over a live PUT still restores PUT visibility so a later PUT failure shows.
    let (put_tx, put_rx) = oneshot::channel();
    let (patch_tx, patch_rx) = oneshot::channel();
    let (host, mut started, mut failed) =
        RaceHost::new(vec![("fail_put", put_rx), ("patch_ok", patch_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));
    assert_eq!(queue.submit(Work::Other("fail_put")).await, Ok(()));
    assert_eq!(next(&mut started).await, "fail_put");
    assert_eq!(queue.submit(Work::Update("patch_ok")).await, Ok(()));
    assert_eq!(next(&mut started).await, "patch_ok");
    patch_tx.send(()).unwrap();
    tokio::time::sleep(Duration::from_millis(5)).await;
    let restored = queue
        .get_status(key)
        .expect("succeeding PATCH must restore live PUT processing status");
    assert_eq!(
        (restored.job_type.as_str(), restored.status.as_str()),
        ("Other", "processing")
    );
    put_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "fail_put");
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue.get_status(key).is_none_or(|st| st.status != "failed") {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("PUT failure must be recorded after succeeding PATCH");
}

#[tokio::test]
async fn dropping_superseded_claim_on_vacant_key_releases_status_lock_before_starting_kept_jobs() {
    let key = Work::Removal("superseded").key();
    let (host, mut started, _) = RaceHost::new(vec![]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    let claim_a = queue
        .claim_if_free(&Work::Removal("superseded"), false)
        .expect("removal claim acquires status and live_removals");
    assert!(queue.status_claims.live_removals.contains_key(key));

    // A newer non-removal supersedes claim_a and clears status_map on success, leaving the key
    // vacant while claim_a still owns live_removals.
    assert_eq!(queue.submit(Work::Update("clearer")).await, Ok(()));
    assert_eq!(next(&mut started).await, "clearer");
    wait_status_cleared(&queue, key).await;

    JobQueue::<RaceHost>::keep(&queue.kept, key, Work::Removal("kept_job"));
    let kept_guard = queue.kept.get_mut(key).expect("kept entry present");

    let dropper = std::thread::spawn(move || drop(claim_a));

    let entered = std::time::Instant::now();
    while queue.status_claims.live_removals.contains_key(key) {
        assert!(
            entered.elapsed() < Duration::from_secs(2),
            "dropper must reach live_removals release inside StatusClaim::drop"
        );
        std::thread::sleep(Duration::from_millis(1));
    }

    let deadline = std::time::Instant::now() + Duration::from_millis(200);
    let mut status_unlocked = false;
    while std::time::Instant::now() < deadline {
        if !queue.status_map.try_get_mut(key).is_locked() {
            status_unlocked = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }

    drop(kept_guard);
    dropper.join().expect("dropper thread joins cleanly");

    assert!(
        status_unlocked,
        "vacant StatusClaim::drop must release status_map lock before starting kept jobs"
    );
    assert_eq!(
        next(&mut started).await,
        "kept_job",
        "kept job must run once kept_guard is released"
    );
    wait_status_cleared(&queue, key).await;
}

#[tokio::test(start_paused = true)]
async fn retired_registration_finishing_does_not_suppress_older_post_cleanup_registration_failure()
{
    let key = Work::Other("fail_a").key();

    for b_fails in [false, true] {
        let b_name = if b_fails { "fail_b" } else { "b_ok" };
        let (a_tx, a_rx) = oneshot::channel();
        let (b_tx, b_rx) = oneshot::channel();
        let (host, mut started, mut failed) = RaceHost::new(vec![("fail_a", a_rx), (b_name, b_rx)]);
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

        let claim_a = queue
            .claim_status_if_idle(&Work::Other("fail_a"))
            .expect("A claims");
        let id_a = claim_a.claim_id;
        assert_eq!(queue.submit(Work::Other(b_name)).await, Ok(()));
        assert_eq!(next(&mut started).await, b_name);
        let id_b = queue.status_claims.slots.get(key).expect("B owns slot").id;
        assert!(id_b > id_a);

        assert_eq!(queue.submit(Work::Removal("cleanup")).await, Ok(()));
        assert_eq!(next(&mut started).await, "cleanup");
        wait_status_cleared(&queue, key).await;

        assert_eq!(
            queue
                .submit_with_claim(Work::Other("fail_a"), claim_a)
                .await,
            Ok(true)
        );
        assert_eq!(next(&mut started).await, "fail_a");

        b_tx.send(()).unwrap();
        if b_fails {
            assert_eq!(next(&mut failed).await, b_name);
        }
        tokio::time::sleep(Duration::from_millis(10)).await;

        assert_eq!(queue.submit(Work::Update("patch_ok")).await, Ok(()));
        assert_eq!(next(&mut started).await, "patch_ok");
        tokio::time::sleep(Duration::from_millis(10)).await;
        let restored = queue.get_status(key).unwrap_or_else(|| {
            panic!(
                "b_fails={b_fails}: retired registration B must not suppress post-cleanup A's restorable status"
            )
        });
        assert_eq!(
            (restored.job_type.as_str(), restored.status.as_str()),
            ("Other", "processing")
        );

        a_tx.send(()).unwrap();
        assert_eq!(next(&mut failed).await, "fail_a");
        tokio::time::timeout(Duration::from_secs(1), async {
            while queue.get_status(key).is_none_or(|st| st.status != "failed") {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("post-cleanup A records terminal failure after PATCH");
        let status = queue.get_status(key).expect("A failure visible");
        assert_eq!(
            (
                status.job_type.as_str(),
                status.status.as_str(),
                status.message.as_deref(),
            ),
            ("Other", "failed", Some("fail_a create failed"))
        );
    }
}

#[tokio::test(start_paused = true)]
async fn cancelling_pending_claim_after_retry_finishes_does_not_restore_superseded_registration() {
    let key = Work::Other("fail_a").key();

    for c_fails in [false, true] {
        let c_name = if c_fails { "fail_retry" } else { "retry" };
        let (a_tx, a_rx) = oneshot::channel();
        let (c_tx, c_rx) = oneshot::channel();
        let (host, mut started, mut failed) = RaceHost::new(vec![("fail_a", a_rx), (c_name, c_rx)]);
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

        let claim_a = queue
            .claim_status_if_idle(&Work::Other("fail_a"))
            .expect("A claims");
        let _claim_b = queue
            .claim_status_if_idle(&Work::Removal("b"))
            .expect("unsubmitted B claims");
        let claim_c = queue
            .claim_status_if_idle(&Work::Other(c_name))
            .expect("retry C claims");
        let id_c = claim_c.claim_id;

        let claim_d = queue
            .claim_status_if_idle(&Work::Update("d"))
            .expect("D claims");
        assert_eq!(
            queue.submit_with_claim(Work::Update("d"), claim_d).await,
            Ok(true)
        );
        assert_eq!(next(&mut started).await, "d");
        wait_status_cleared(&queue, key).await;

        assert_eq!(
            queue
                .submit_with_claim(Work::Other("fail_a"), claim_a)
                .await,
            Ok(true)
        );
        assert_eq!(next(&mut started).await, "fail_a");
        assert_eq!(
            queue.submit_with_claim(Work::Other(c_name), claim_c).await,
            Ok(true)
        );
        assert_eq!(next(&mut started).await, c_name);

        let claim_rem = queue
            .claim_status_if_idle(&Work::Removal("pending_rem"))
            .expect("pending removal claims over running C");

        c_tx.send(()).unwrap();
        if c_fails {
            assert_eq!(next(&mut failed).await, c_name);
        }
        tokio::time::timeout(Duration::from_secs(1), async {
            while queue
                .status_claims
                .slots
                .get(key)
                .is_some_and(|s| s.displaced.iter().any(|(id, _)| *id == id_c))
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("C removes itself from displaced stack on completion");

        drop(claim_rem);

        assert!(
            queue.get_status(key).is_none(),
            "c_fails={c_fails}: dropping pending claim after retry C finished must not restore superseded registration A"
        );
        assert!(
            queue.claim_status_if_idle(&Work::Other("third")).is_none(),
            "c_fails={c_fails}: older A must stay guarded in live_regs until it exits"
        );

        a_tx.send(()).unwrap();
        assert_eq!(next(&mut failed).await, "fail_a");
        tokio::time::timeout(Duration::from_secs(1), async {
            while queue.has_job_in_flight(key) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("A releases live registration guard");
        assert!(
            queue.get_status(key).is_none(),
            "c_fails={c_fails}: superseded registration A's late failure must not appear after retry C finished"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn has_registration_in_flight_sees_live_registration_hidden_by_failed_upsert_and_visible_pending_claims(
) {
    let key = Work::Other("post").key();
    let (post_tx, post_rx) = oneshot::channel();
    let (rem_tx, rem_rx) = oneshot::channel();
    let (host, mut started, mut failed) =
        RaceHost::new(vec![("post", post_rx), ("cleanup", rem_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    assert!(!queue.has_registration_in_flight(key));

    // Visible pending claim (not yet dispatched into live_regs).
    let pending = queue
        .claim_status_if_idle(&Work::Other("pending_only"))
        .expect("pending claim succeeds");
    assert!(
        queue.has_registration_in_flight(key),
        "visible pending registration claim must report in flight"
    );
    drop(pending);
    assert!(!queue.has_registration_in_flight(key));

    // Non-registration in-flight job must not report as registration in flight.
    let update_claim = queue
        .claim_status_if_idle(&Work::Update("upd"))
        .expect("update claims");
    assert!(!queue.has_registration_in_flight(key));
    drop(update_claim);

    // Live registration hidden by a newer failing registration submitted via plain submit.
    let post_claim = queue
        .claim_status_if_idle(&Work::Other("post"))
        .expect("POST claims");
    assert_eq!(
        queue
            .submit_with_claim(Work::Other("post"), post_claim)
            .await,
        Ok(true)
    );
    assert_eq!(next(&mut started).await, "post");

    assert_eq!(queue.submit(Work::Other("fail_upsert")).await, Ok(()));
    assert_eq!(next(&mut started).await, "fail_upsert");
    assert_eq!(next(&mut failed).await, "fail_upsert");
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue.get_status(key).is_none_or(|st| st.status != "failed") {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("failing upsert writes terminal failed status");

    assert!(
        queue.has_registration_in_flight(key),
        "live registration hidden behind failed upsert must still report in flight"
    );

    // A dispatched removal retires the live registration so has_registration_in_flight becomes false.
    assert_eq!(queue.submit(Work::Removal("cleanup")).await, Ok(()));
    assert_eq!(next(&mut started).await, "cleanup");
    assert!(
        !queue.has_registration_in_flight(key),
        "registration retired by a removal must no longer report in flight"
    );
    rem_tx.send(()).unwrap();
    wait_status_cleared(&queue, key).await;

    post_tx.send(()).unwrap();
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert!(!queue.has_registration_in_flight(key));
}

#[tokio::test(start_paused = true)]
async fn delayed_registration_handed_off_after_failed_patch_does_not_promote_over_newer_live_registration(
) {
    let key = Work::Other("fail_a").key();

    for (b_fails, clear_patch_after_b) in
        [(false, false), (true, false), (false, true), (true, true)]
    {
        let b_name = if b_fails { "fail_b" } else { "b_ok" };
        let (a_tx, a_rx) = oneshot::channel();
        let (b_tx, b_rx) = oneshot::channel();
        let (host, mut started, mut failed) = RaceHost::new(vec![("fail_a", a_rx), (b_name, b_rx)]);
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

        let claim_a = queue
            .claim_status_if_idle(&Work::Other("fail_a"))
            .expect("A claims");
        let id_a = claim_a.claim_id;

        assert_eq!(queue.submit(Work::Other(b_name)).await, Ok(()));
        assert_eq!(next(&mut started).await, b_name);

        assert_eq!(queue.submit(Work::Update("fail_patch")).await, Ok(()));
        assert_eq!(next(&mut started).await, "fail_patch");
        assert_eq!(next(&mut failed).await, "fail_patch");
        tokio::time::timeout(Duration::from_secs(1), async {
            while queue
                .get_status(key)
                .is_none_or(|st| st.job_type != "Update" || st.status != "failed")
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("failing PATCH records terminal failure");

        assert_eq!(
            queue
                .submit_with_claim(Work::Other("fail_a"), claim_a)
                .await,
            Ok(true)
        );
        assert_eq!(next(&mut started).await, "fail_a");
        assert_ne!(
            queue.status_claims.slots.get(key).map(|s| s.id),
            Some(id_a),
            "b_fails={b_fails} clear={clear_patch_after_b}: delayed A must not install itself as slot owner over newer live B"
        );

        b_tx.send(()).unwrap();
        if b_fails {
            assert_eq!(next(&mut failed).await, b_name);
        }
        tokio::time::sleep(Duration::from_millis(10)).await;

        assert!(
            queue.claim_status_if_idle(&Work::Other("third")).is_none(),
            "b_fails={b_fails} clear={clear_patch_after_b}: delayed A must stay guarded while still running"
        );
        assert_eq!(
            queue
                .submit_unless_registering(Work::Update("blocked_patch"))
                .await,
            Ok(false),
            "b_fails={b_fails} clear={clear_patch_after_b}: submit_unless_registering must see guarded A"
        );
        assert!(queue.has_job_in_flight(key));

        if clear_patch_after_b {
            assert_eq!(queue.submit(Work::Update("patch_ok")).await, Ok(()));
            assert_eq!(next(&mut started).await, "patch_ok");
            wait_status_cleared(&queue, key).await;
            assert!(
                queue.claim_status_if_idle(&Work::Other("third")).is_none(),
                "b_fails={b_fails}: guarded A must still block new registration after PATCH clears slot"
            );
        }

        a_tx.send(()).unwrap();
        assert_eq!(next(&mut failed).await, "fail_a");
        tokio::time::timeout(Duration::from_secs(1), async {
            while queue.has_job_in_flight(key) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("delayed A completes and releases live registration guard");

        if clear_patch_after_b {
            assert!(
                queue.get_status(key).is_none(),
                "b_fails={b_fails}: superseded A's late failure must not appear after newer PATCH cleared slot"
            );
        } else {
            let status = queue
                .get_status(key)
                .expect("PATCH failure must remain visible");
            assert_eq!(
                (
                    status.job_type.as_str(),
                    status.status.as_str(),
                    status.message.as_deref(),
                ),
                ("Update", "failed", Some("fail_patch create failed")),
                "b_fails={b_fails}: superseded A's late failure must not overwrite newer PATCH failure"
            );
        }
        let third = queue
            .claim_status_if_idle(&Work::Other("third"))
            .expect("third registration admitted once delayed A exits");
        drop(third);
    }
}

#[tokio::test(start_paused = true)]
async fn dispatched_label_refresh_keeps_key_in_flight_after_plain_patch_clears_slot() {
    struct RefreshPatchHost {
        started: mpsc::UnboundedSender<&'static str>,
        refresh_hold: Mutex<Option<oneshot::Receiver<()>>>,
    }

    #[async_trait]
    impl JobHost for RefreshPatchHost {
        type Job = WorkerJob;
        const NAME: &'static str = "RefreshPatchHost";

        async fn execute(
            self: &Arc<Self>,
            job: &WorkerJob,
            _run: &JobRun<'_>,
        ) -> Result<String, String> {
            let jt = job.job_type();
            self.started.send(jt).unwrap();
            if jt == WorkerJob::REFRESH_LABELS_TYPE {
                let hold = self.refresh_hold.lock().unwrap().take();
                if let Some(rx) = hold {
                    let _ = rx.await;
                }
            }
            Ok(format!("{jt} done"))
        }
    }

    let url = "http://refresh-race:8000";
    let (started_tx, mut started) = mpsc::unbounded_channel();
    let (refresh_tx, refresh_rx) = oneshot::channel();
    let host = Arc::new(RefreshPatchHost {
        started: started_tx,
        refresh_hold: Mutex::new(Some(refresh_rx)),
    });
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 0,
        },
        Arc::downgrade(&host),
    );
    let jobs: &dyn WorkerJobs = &*queue;

    let patch = WorkerJob::Update {
        url: url.to_string(),
        update: Box::new(serde_json::from_str("{}").unwrap()),
        asker: WorkerJobAsker::Api,
    };
    let refresh = WorkerJob::RefreshLabels {
        url: url.to_string(),
        asker: WorkerJobAsker::Health,
    };
    let removal = WorkerJob::Remove {
        url: url.to_string(),
        expected_revisions: None,
        asker: WorkerJobAsker::Api,
    };

    // Hold the single channel slot so plain PATCH queues first at tx.reserve(), while
    // submit_or_defer claims the URL for refresh A before waiting behind PATCH.
    let held = queue.tx.reserve().await.unwrap();
    let mut patch_submit = Box::pin(queue.submit(patch));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), &mut patch_submit)
            .await
            .is_err()
    );
    let mut refresh_submit = Box::pin(queue.submit_or_defer(refresh));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), &mut refresh_submit)
            .await
            .is_err()
    );
    assert_eq!(
        queue.get_status(url).as_ref().map(|s| s.job_type.as_str()),
        Some(WorkerJob::REFRESH_LABELS_TYPE),
        "refresh A claimed the URL before waiting for channel capacity"
    );

    // Releasing capacity lets PATCH win first, dispatcher pulls PATCH out of the channel, and
    // refresh A then hands off beneath PATCH.
    drop(held);
    assert_eq!(patch_submit.await, Ok(()));
    assert_eq!(refresh_submit.await, Ok(true));

    // Allow PATCH to run and clear the slot before refresh A starts, then wait for refresh A to
    // enter execute.
    queue.concurrency_limit.add_permits(1);
    assert_eq!(next(&mut started).await, WorkerJob::UPDATE_TYPE);
    assert_eq!(next(&mut started).await, WorkerJob::REFRESH_LABELS_TYPE);
    wait_status_cleared(&queue, url).await;

    assert!(
        jobs.job_in_flight(url),
        "dispatched label refresh must keep key in flight after plain PATCH clears slot"
    );
    assert_eq!(
        queue.submit_or_defer(removal).await,
        Ok(false),
        "submit_or_defer must defer behind an executing label refresh"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(10), started.recv())
            .await
            .is_err(),
        "deferred removal must not execute concurrently alongside label refresh"
    );

    refresh_tx.send(()).unwrap();
    assert_eq!(next(&mut started).await, WorkerJob::REMOVAL_TYPE);
    tokio::time::timeout(Duration::from_secs(1), async {
        while jobs.job_in_flight(url) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("deferred removal finishes after label refresh exits");
}

#[tokio::test(start_paused = true)]
async fn failing_removal_preserves_failure_after_successful_patch_clears_slot() {
    let key = Work::Removal("fail_remove").key();

    // Case 1: still-current removal displaced only by a successful PATCH preserves its failure.
    let (rem_tx, rem_rx) = oneshot::channel();
    let (host, mut started, mut failed) = RaceHost::new(vec![("fail_remove", rem_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    assert_eq!(
        queue.submit_or_defer(Work::Removal("fail_remove")).await,
        Ok(true)
    );
    assert_eq!(next(&mut started).await, "fail_remove");
    assert!(queue.has_job_in_flight(key));

    assert_eq!(queue.submit(Work::Update("patch_ok")).await, Ok(()));
    assert_eq!(next(&mut started).await, "patch_ok");
    wait_status_cleared(&queue, key).await;
    assert!(queue.has_job_in_flight(key));

    rem_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "fail_remove");
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue.has_job_in_flight(key) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("removal finishes and releases live guard");

    let status = queue.get_status(key).expect(
        "still-current removal failure must remain visible after successful PATCH cleared slot",
    );
    assert_eq!(
        (
            status.job_type.as_str(),
            status.status.as_str(),
            status.message.as_deref(),
        ),
        ("Removal", "failed", Some("fail_remove create failed"))
    );

    // Case 2: a removal superseded by a newer successful registration must not overwrite it.
    let (rem_tx, rem_rx) = oneshot::channel();
    let (host, mut started, mut failed) = RaceHost::new(vec![("fail_remove", rem_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    assert_eq!(
        queue.submit_or_defer(Work::Removal("fail_remove")).await,
        Ok(true)
    );
    assert_eq!(next(&mut started).await, "fail_remove");

    assert_eq!(queue.submit(Work::Update("patch_ok")).await, Ok(()));
    assert_eq!(next(&mut started).await, "patch_ok");
    wait_status_cleared(&queue, key).await;

    assert_eq!(queue.submit(Work::Other("reg_ok")).await, Ok(()));
    assert_eq!(next(&mut started).await, "reg_ok");
    wait_status_cleared(&queue, key).await;

    rem_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "fail_remove");
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue.has_job_in_flight(key) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("superseded removal finishes");

    assert!(
        queue.get_status(key).is_none(),
        "removal superseded by a newer registration must not publish failure over registration success"
    );
}

#[tokio::test(start_paused = true)]
async fn superseded_removal_handed_off_after_failed_patch_stays_guarded_without_publishing_failure()
{
    let key = Work::Removal("fail_r").key();

    for clear_patch_after_b in [false, true] {
        let (r_tx, r_rx) = oneshot::channel();
        let (a_tx, a_rx) = oneshot::channel();
        let (b_tx, b_rx) = oneshot::channel();
        let (host, mut started, mut failed) =
            RaceHost::new(vec![("fail_r", r_rx), ("a_ok", a_rx), ("b_ok", b_rx)]);
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

        let claim_r = queue
            .claim_status_if_idle(&Work::Removal("fail_r"))
            .expect("R claims");
        let id_r = claim_r.claim_id;
        let claim_a = queue
            .claim_status_if_idle(&Work::Other("a_ok"))
            .expect("A claims");

        assert_eq!(queue.submit(Work::Other("b_ok")).await, Ok(()));
        assert_eq!(next(&mut started).await, "b_ok");

        assert_eq!(queue.submit(Work::Update("fail_patch")).await, Ok(()));
        assert_eq!(next(&mut started).await, "fail_patch");
        assert_eq!(next(&mut failed).await, "fail_patch");
        tokio::time::timeout(Duration::from_secs(1), async {
            while queue
                .get_status(key)
                .is_none_or(|st| st.job_type != "Update" || st.status != "failed")
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("failing PATCH records terminal failure");

        assert_eq!(
            queue.submit_with_claim(Work::Other("a_ok"), claim_a).await,
            Ok(true)
        );
        assert_eq!(next(&mut started).await, "a_ok");

        assert_eq!(
            queue
                .submit_with_claim(Work::Removal("fail_r"), claim_r)
                .await,
            Ok(true)
        );
        assert_eq!(next(&mut started).await, "fail_r");
        assert_ne!(
            queue.status_claims.slots.get(key).map(|s| s.id),
            Some(id_r),
            "clear={clear_patch_after_b}: superseded removal R must not install itself as slot owner over newer PATCH failure"
        );

        b_tx.send(()).unwrap();
        a_tx.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while queue.has_registration_in_flight(key) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("B and A finish and release live_regs");

        assert!(
            queue.has_job_in_flight(key),
            "clear={clear_patch_after_b}: superseded removal R must stay guarded while running"
        );
        assert!(
            queue
                .claim_status_if_idle(&Work::Removal("blocked_r2"))
                .is_none(),
            "clear={clear_patch_after_b}: guarded superseded removal R must block concurrent removal claims"
        );

        if clear_patch_after_b {
            assert_eq!(queue.submit(Work::Update("patch_ok")).await, Ok(()));
            assert_eq!(next(&mut started).await, "patch_ok");
            wait_status_cleared(&queue, key).await;
            assert!(
                queue.has_job_in_flight(key),
                "guarded superseded removal R must remain in flight after PATCH clears slot"
            );
        }

        r_tx.send(()).unwrap();
        assert_eq!(next(&mut failed).await, "fail_r");
        tokio::time::timeout(Duration::from_secs(1), async {
            while queue.has_job_in_flight(key) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("superseded removal R finishes and releases live guard");

        if clear_patch_after_b {
            assert!(
                queue.get_status(key).is_none(),
                "superseded removal R's late failure must not appear after newer PATCH cleared slot"
            );
        } else {
            let status = queue
                .get_status(key)
                .expect("newer PATCH failure must remain visible");
            assert_eq!(
                (
                    status.job_type.as_str(),
                    status.status.as_str(),
                    status.message.as_deref(),
                ),
                ("Update", "failed", Some("fail_patch create failed")),
                "superseded removal R's late failure must not overwrite newer PATCH failure"
            );
        }
    }

    // Verify a deferred removal stays queued behind guarded superseded removal R until R exits.
    let (r_tx, r_rx) = oneshot::channel();
    let (a_tx, a_rx) = oneshot::channel();
    let (b_tx, b_rx) = oneshot::channel();
    let (host, mut started, mut failed) =
        RaceHost::new(vec![("fail_r", r_rx), ("a_ok", a_rx), ("b_ok", b_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    let claim_r = queue
        .claim_status_if_idle(&Work::Removal("fail_r"))
        .expect("R claims");
    let claim_a = queue
        .claim_status_if_idle(&Work::Other("a_ok"))
        .expect("A claims");
    assert_eq!(queue.submit(Work::Other("b_ok")).await, Ok(()));
    assert_eq!(next(&mut started).await, "b_ok");
    assert_eq!(queue.submit(Work::Update("fail_patch")).await, Ok(()));
    assert_eq!(next(&mut started).await, "fail_patch");
    assert_eq!(next(&mut failed).await, "fail_patch");
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue
            .get_status(key)
            .is_none_or(|st| st.job_type != "Update" || st.status != "failed")
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("failing PATCH records terminal failure");

    assert_eq!(
        queue.submit_with_claim(Work::Other("a_ok"), claim_a).await,
        Ok(true)
    );
    assert_eq!(next(&mut started).await, "a_ok");
    assert_eq!(
        queue
            .submit_with_claim(Work::Removal("fail_r"), claim_r)
            .await,
        Ok(true)
    );
    assert_eq!(next(&mut started).await, "fail_r");
    b_tx.send(()).unwrap();
    a_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue.has_registration_in_flight(key) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("B and A finish");

    assert_eq!(
        queue.submit_or_defer(Work::Removal("r2_ok")).await,
        Ok(false),
        "second removal must defer while guarded superseded removal R is still running"
    );
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert!(
        started.try_recv().is_err(),
        "deferred removal must not start while superseded removal R runs"
    );
    r_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "fail_r");
    assert_eq!(
        next(&mut started).await,
        "r2_ok",
        "deferred removal runs once guarded superseded removal R exits"
    );
}

#[tokio::test(start_paused = true)]
async fn displaced_superseded_removal_is_pruned_when_newer_registration_succeeds_under_claim() {
    let key = Work::Removal("fail_r").key();
    let (r_tx, r_rx) = oneshot::channel();
    let (b_tx, b_rx) = oneshot::channel();
    let (host, mut started, mut failed) = RaceHost::new(vec![("fail_r", r_rx), ("b_ok", b_rx)]);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&host));

    let claim_r = queue
        .claim_status_if_idle(&Work::Removal("fail_r"))
        .expect("R claims");
    let claim_x = queue
        .claim_status_if_idle(&Work::Update("x_cancel"))
        .expect("X claims above R");

    assert_eq!(
        queue
            .submit_with_claim(Work::Removal("fail_r"), claim_r)
            .await,
        Ok(true)
    );
    assert_eq!(next(&mut started).await, "fail_r");

    assert_eq!(queue.submit(Work::Other("b_ok")).await, Ok(()));
    assert_eq!(next(&mut started).await, "b_ok");

    let claim_y = queue
        .claim_status_if_idle(&Work::Update("y_cancel"))
        .expect("Y claims above B");

    b_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue.has_registration_in_flight(key) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("B finishes and releases live_regs");

    drop(claim_y);
    assert_eq!(
        queue.status_claims.slots.get(key).map(|s| s.id),
        Some(claim_x.claim_id),
        "dropping Y must restore X as the slot owner while pruning only superseded R"
    );
    let restored = queue
        .get_status(key)
        .expect("dropping Y must restore X's pending Update status");
    assert_eq!(
        (restored.job_type.as_str(), restored.status.as_str()),
        ("Update", "pending")
    );
    drop(claim_x);
    assert!(
        queue.get_status(key).is_none(),
        "dropping Y and X must not restore superseded removal R from displaced"
    );

    r_tx.send(()).unwrap();
    assert_eq!(next(&mut failed).await, "fail_r");
    tokio::time::timeout(Duration::from_secs(1), async {
        while queue.has_job_in_flight(key) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("superseded removal R finishes and releases live guard");

    assert!(
        queue.get_status(key).is_none(),
        "superseded removal R failing after B succeeded must not publish failure"
    );
}
