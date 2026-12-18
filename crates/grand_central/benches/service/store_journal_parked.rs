//! `policy_store_journal/status_write_parked/<n>`, Linux only: the `told`
//! status write of `store_journal` at 8, 64 and 512 members, while the watch
//! feed's thread sleeps in its park, so the write wakes it. A target of its own:
//! `store_journal` is a gate's binary, and a row added there moves its rows.
#![cfg_attr(
    target_os = "linux",
    expect(
        clippy::expect_used,
        reason = "a bench's setup has no caller to answer"
    )
)]

#[cfg(target_os = "linux")]
#[path = "../common/filled.rs"]
mod filled;

#[cfg(target_os = "linux")]
mod parked {
    use std::{
        fs,
        hint::black_box,
        path::{Path, PathBuf},
        sync::{
            atomic::{AtomicU64, Ordering},
            mpsc, Arc,
        },
        thread,
        time::{Duration, Instant},
    };

    use criterion::{criterion_group, BenchmarkId, Criterion};
    use smg_grand_central::{
        engine::WorkerId,
        service::replication::Log,
        store::{
            identity, MembershipChange, MemoryStore, Position, Registrant, WorkerFacts, WorkerRow,
            WorkerStatus,
        },
    };
    use tokio::{
        runtime::Builder,
        sync::{oneshot, Notify},
    };

    const SIZES: [usize; 3] = [8, 64, 512];
    const MODEL: &str = "m";
    const WATCHED: usize = 4_096;
    const PATIENCE: Duration = Duration::from_secs(10);

    criterion_group!(benches, status_write_parked);

    fn status_write_parked(c: &mut Criterion) {
        let mut group = c.benchmark_group("policy_store_journal/status_write_parked");
        // Short: the untimed waits add half again to the run Criterion plans.
        group.warm_up_time(Duration::from_millis(100));
        group.measurement_time(Duration::from_millis(500));
        for n in SIZES {
            let feed_wake = Arc::new(Notify::new());
            let (store, ids) = pool(n, Arc::clone(&feed_wake));
            let id = ids[n / 2];
            let (mut from, mut to) = (WorkerStatus::Ready, WorkerStatus::NotReady);
            let mut epoch = MemoryStore::epoch(&store);
            // Started by the first routine: a filtered run or a listing starts none.
            let mut feed: Option<ParkedFeed> = None;
            group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
                let feed =
                    &*feed.get_or_insert_with(|| ParkedFeed::start(Arc::clone(&feed_wake), epoch));
                b.iter_custom(|iters| {
                    let mut spent = Duration::ZERO;
                    for _ in 0..iters {
                        feed.wait_blocked(epoch);
                        epoch += 1;
                        feed.writes(epoch);
                        let start = Instant::now();
                        moved(&store, epoch, black_box(id), from, to);
                        spent += start.elapsed();
                        (from, to) = (to, from);
                    }
                    spent
                });
            });
            assert_eq!(MemoryStore::epoch(&store), epoch, "a write did not land");
            if let Some(feed) = feed {
                feed.wait_blocked(epoch);
                feed.end();
            }
        }
        group.finish();
    }

    /// `n` ready members in a store whose log's listener wakes `feed_wake`.
    fn pool(n: usize, feed_wake: Arc<Notify>) -> (MemoryStore, Vec<WorkerId>) {
        let log = Log::new(WATCHED).on_watched(move || feed_wake.notify_one());
        let store = MemoryStore::journaled(Arc::new(log) as _);
        store.set_term(1);
        let now = Instant::now();
        let mut epoch = MemoryStore::epoch(&store);
        let ids: Vec<WorkerId> = (0..n)
            .map(|index| {
                let key = format!("http://w{index}:8000");
                let facts = WorkerFacts {
                    key: key.clone(),
                    engine: key,
                    incarnation: 1,
                    models: vec![MODEL.to_string()],
                    dp_size: 1,
                    max_running: Some(4),
                    ..WorkerFacts::default()
                };
                let id = identity(&facts.key, facts.incarnation);
                let row = WorkerRow {
                    id,
                    facts,
                    status: WorkerStatus::Pending,
                    overloaded: false,
                    revision: 1,
                    admitted_at: now,
                    maker: Registrant::Control,
                };
                let registered = MembershipChange::Registered { id };
                store.follow(Position::default(), epoch + 1, registered, Some(row));
                epoch += 2;
                moved(
                    &store,
                    epoch,
                    id,
                    WorkerStatus::Pending,
                    WorkerStatus::Ready,
                );
                id
            })
            .collect();
        assert_eq!(MemoryStore::epoch(&store), epoch, "a write did not land");
        super::filled::filled(&ids, MODEL);
        (store, ids)
    }

    fn moved(store: &MemoryStore, epoch: u64, id: WorkerId, from: WorkerStatus, to: WorkerStatus) {
        let change = MembershipChange::StatusChanged {
            id,
            from,
            to,
            overloaded: false,
        };
        store.follow(Position::default(), epoch, change, None);
    }

    /// The watch feed's task, alone on a current-thread runtime's thread.
    struct ParkedFeed {
        writing: Arc<AtomicU64>,
        /// The epoch the task last woke for, as the park hook saw it: the
        /// runtime also parks with no wake between.
        parked_after: Arc<AtomicU64>,
        stat: PathBuf,
        ender: oneshot::Sender<()>,
        thread: thread::JoinHandle<()>,
    }

    impl ParkedFeed {
        /// The feed of a store whose last write is `epoch`.
        fn start(wake: Arc<Notify>, epoch: u64) -> Self {
            let cpus = thread::available_parallelism()
                .expect("the bench reads how many CPUs it may use")
                .get();
            assert!(
                cpus >= 2,
                "the feed's thread and the writer need two CPUs, {cpus} allowed"
            );
            let writing = Arc::new(AtomicU64::new(epoch));
            let parked_after = Arc::new(AtomicU64::new(0));
            let (ender, ended) = oneshot::channel();
            let (stat_sender, stat) = mpsc::channel();
            let thread = {
                let writing = Arc::clone(&writing);
                let parked_after = Arc::clone(&parked_after);
                let woken_for = Arc::new(AtomicU64::new(epoch));
                let hook_woken_for = Arc::clone(&woken_for);
                thread::spawn(move || {
                    let task = fs::read_link("/proc/thread-self").expect("the feed's task");
                    stat_sender
                        .send(Path::new("/proc").join(task).join("stat"))
                        .expect("the bench waits for the feed's task");
                    let runtime = Builder::new_current_thread()
                        .on_thread_park(move || {
                            let epoch = hook_woken_for.load(Ordering::Acquire);
                            parked_after.store(epoch, Ordering::Release);
                        })
                        .build()
                        .expect("the feed's runtime");
                    runtime.spawn(async move {
                        loop {
                            wake.notified().await;
                            let epoch = writing.load(Ordering::Acquire);
                            woken_for.store(epoch, Ordering::Release);
                        }
                    });
                    runtime.block_on(ended).expect("the feed's end");
                })
            };
            Self {
                writing,
                parked_after,
                stat: stat.recv().expect("the feed's task"),
                ender,
                thread,
            }
        }

        /// Tells the task that the next write is `epoch`.
        fn writes(&self, epoch: u64) {
            self.writing.store(epoch, Ordering::Release);
        }

        /// Returns once the feed's task has woken for the write of `epoch`
        /// and its thread has parked again and sleeps there.
        fn wait_blocked(&self, epoch: u64) {
            self.wait_for(epoch, "park once its task woke", || {
                self.parked_after.load(Ordering::Acquire) == epoch
            });
            self.wait_for(epoch, "sleep in its park", || self.sleeps());
        }

        /// Spins until `done`; panics if the feed's thread ends or [`PATIENCE`] passes.
        fn wait_for(&self, epoch: u64, what: &str, mut done: impl FnMut() -> bool) {
            let deadline = Instant::now() + PATIENCE;
            while !done() {
                assert!(
                    !self.thread.is_finished(),
                    "the feed's thread ended before its {what} after the write of epoch {epoch}"
                );
                assert!(
                    Instant::now() < deadline,
                    "the feed's thread showed no {what} within {PATIENCE:?} after the write of epoch {epoch}"
                );
                thread::yield_now();
            }
        }

        /// The thread sleeps (`S`): after the park hook, only in the park.
        fn sleeps(&self) -> bool {
            let stat = fs::read_to_string(&self.stat).expect("the feed's stat");
            // The state follows the thread's name, which ends at the last `)`.
            let state = stat
                .rsplit_once(')')
                .and_then(|(_, rest)| rest.trim_start().chars().next());
            state == Some('S')
        }

        fn end(self) {
            self.ender.send(()).expect("the feed runs");
            self.thread.join().expect("the feed's thread");
        }
    }
}

#[cfg(target_os = "linux")]
criterion::criterion_main!(parked::benches);

/// The wait for the park reads the thread's state in `/proc`.
#[cfg(not(target_os = "linux"))]
fn main() {}
