//! Global rayon pool tests; each runs in a child process so the one-time pool starts fresh.

use std::{
    env, io,
    num::NonZeroUsize,
    process::Command,
    sync::{mpsc, Arc, OnceLock},
    thread,
    time::Duration,
};

use llm_tokenizer::registry::TokenizerRegistry;
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
};
use tokio::runtime::Builder;

use super::*;
use crate::{
    app_context::{AppContext, AppContextBuilder},
    config::RouterConfig,
    observability::logging::test_support::every_line,
    routers::common::{placement::hold::placing_by, snapshot::WorkerRegistry},
    server::http_client,
};

const CHILD: &str = "SMG_TEST_RAYON_POOL_CHILD";
const WAIT: Duration = Duration::from_secs(10);

fn in_its_own_process(case: &str) -> bool {
    in_a_process_stating(case, None)
}

fn in_a_process_stating(case: &str, stated: Option<&str>) -> bool {
    if env::var_os(CHILD).is_some() {
        return true;
    }
    let output = Command::new(env::current_exe().unwrap())
        .arg("--exact")
        .arg(format!("rayon_pool::tests::{case}"))
        .env(CHILD, "1")
        .env_remove("RAYON_NUM_THREADS")
        .envs(stated.map(|stated| ("RAYON_NUM_THREADS", stated)))
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout}\n{stderr}");
    // A name that matches no case exits with success too.
    assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
    false
}

fn threads(count: usize) -> NonZeroUsize {
    NonZeroUsize::new(count).unwrap()
}

fn real_threads() -> (impl Fn(usize, Wait) -> io::Result<()>, impl Fn(usize)) {
    let (ended, ends) = mpsc::channel();
    let start = move |_: usize, wait: Wait| {
        let ended = ended.clone();
        let waits = move || {
            wait();
            let _ = ended.send(());
        };
        thread::Builder::new()
            .name("waiter".to_owned())
            .spawn(waits)
            .map(drop)
    };
    let end = move |count: usize| {
        for _ in 0..count {
            ends.recv_timeout(WAIT)
                .expect("a thread with no worker ends");
        }
    };
    (start, end)
}

#[test]
fn a_context_assembled_by_hand_builds_rayons_pool_on_its_runtime() {
    if !in_its_own_process("a_context_assembled_by_hand_builds_rayons_pool_on_its_runtime") {
        return;
    }
    let runtime = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let _entered = runtime.enter();
    let config = RouterConfig::default();
    AppContext::builder()
        .client(http_client())
        .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
        .worker_registry(Arc::new(WorkerRegistry::new()))
        .policy_registry(Arc::new(placing_by(&config, &WorkerRegistry::new())))
        .router_config(config)
        .response_storage(Arc::new(MemoryResponseStorage::new()))
        .conversation_storage(Arc::new(MemoryConversationStorage::new()))
        .conversation_item_storage(Arc::new(MemoryConversationItemStorage::new()))
        .worker_job_queue(Arc::new(OnceLock::new()))
        .workflow_engines(Arc::default())
        .mcp_orchestrator(Arc::new(OnceLock::new()))
        .build()
        .expect("a context");
    let names = rayon::broadcast(|_| thread::current().name().map(str::to_owned));
    let cpus = thread::available_parallelism().map_or(1, usize::from);
    let named = (0..cpus.min(2)).map(|index| Some(format!("smg-rayon-{index}")));
    assert_eq!(names, named.collect::<Vec<_>>());
}

/// Skips `.build()` so only `from_config`'s call builds the pool.
#[test]
fn from_config_builds_the_pool_itself_with_the_count_rayon_is_stated() {
    let case = "from_config_builds_the_pool_itself_with_the_count_rayon_is_stated";
    if !in_a_process_stating(case, Some("3")) {
        return;
    }
    let runtime = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let from_config = AppContextBuilder::from_config(RouterConfig::default(), 30, None, None);
    let _unbuilt = runtime.block_on(from_config).expect("a builder");
    let names = rayon::broadcast(|_| thread::current().name().map(str::to_owned));
    let named = (0..3).map(|index| Some(format!("smg-rayon-{index}")));
    assert_eq!(names, named.collect::<Vec<_>>());
}

#[test]
fn from_config_fails_where_rayon_is_stated_more_threads_than_it_takes() {
    let case = "from_config_fails_where_rayon_is_stated_more_threads_than_it_takes";
    let above = (rayon::max_num_threads() + 1).to_string();
    if !in_a_process_stating(case, Some(above.as_str())) {
        return;
    }
    let runtime = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let from_config = AppContextBuilder::from_config(RouterConfig::default(), 30, None, None);
    let failed = runtime.block_on(from_config).err();
    let capped = |message: &String| message.contains("rayon's pool takes at most");
    assert!(failed.as_ref().is_some_and(capped), "{failed:?}");
}

#[test]
fn a_refused_thread_fails_the_build_and_leaves_the_pool_for_the_next_one() {
    if !in_its_own_process("a_refused_thread_fails_the_build_and_leaves_the_pool_for_the_next_one")
    {
        return;
    }
    let (start, end) = real_threads();
    let refused = build_on(threads(4), |index, wait| match index {
        2 => Err(io::ErrorKind::WouldBlock.into()),
        _ => start(index, wait),
    });
    let third = |message: &String| message.starts_with("the host refused thread 3 of the 4 ");
    assert!(refused.as_ref().is_err_and(third), "{refused:?}");
    end(2);

    let next = build_on(threads(2), &start);
    assert_eq!(next, Ok(true));
    assert_eq!(rayon::current_num_threads(), 2);
    assert_eq!(rayon::join(|| 1, || 2), (1, 2));

    let behind = build_on(threads(3), |_, _| {
        panic!("a thread starts behind a settled pool")
    });
    assert_eq!(behind, Ok(false));
    assert_eq!(rayon::current_num_threads(), 2);
}

#[test]
fn a_pool_that_failed_at_an_earlier_first_use_fails_the_start_and_is_not_remembered() {
    let case = "a_pool_that_failed_at_an_earlier_first_use_fails_the_start_and_is_not_remembered";
    if !in_its_own_process(case) {
        return;
    }
    let refused = ThreadPoolBuilder::new()
        .num_threads(1)
        .spawn_handler(|_| Err(io::ErrorKind::WouldBlock.into()));
    refused
        .build_global()
        .expect_err("a first use that is refused its thread");
    let private = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let (private_build, private_adopt) = private.install(|| {
        let (start, end) = real_threads();
        let taken = build_on(threads(1), &start);
        end(1);
        (taken, adopt())
    });
    let inside = |message: &String| message.contains("inside a rayon worker thread");
    assert!(
        private_build.as_ref().is_err_and(inside),
        "{private_build:?}"
    );
    assert!(
        private_adopt.as_ref().is_err_and(inside),
        "{private_adopt:?}"
    );
    assert!(adopt().is_err(), "a pool that runs no job is adopted");
    let (start, end) = real_threads();
    for _ in 0..2 {
        let taken = build_on(threads(2), &start);
        let failed = |message: &String| message.starts_with("rayon's global pool runs no job");
        assert!(taken.as_ref().is_err_and(failed), "{taken:?}");
        end(2);
    }
}

#[test]
fn a_thread_that_ends_ahead_of_its_worker_fails_the_build() {
    if !in_its_own_process("a_thread_that_ends_ahead_of_its_worker_fails_the_build") {
        return;
    }
    let lost = build_on(threads(1), |_, wait| {
        drop(wait);
        Ok(())
    });
    let failed = |message: &String| {
        message.starts_with("rayon's pool handoff failed:") && message.contains("broken pipe")
    };
    assert!(lost.as_ref().is_err_and(failed), "{lost:?}");
    let again = build_on(threads(1), |_, wait| {
        drop(wait);
        Ok(())
    });
    assert!(again.is_err(), "a failed handoff must not settle the pool");
}

#[test]
fn a_count_above_rayons_maximum_is_refused_before_a_thread_starts() {
    if !in_its_own_process("a_count_above_rayons_maximum_is_refused_before_a_thread_starts") {
        return;
    }
    let above = threads(rayon::max_num_threads() + 1);
    let refused = build_on(above, |_, _| panic!("a thread starts"));
    let named = |message: &String| message.contains("RAYON_NUM_THREADS");
    assert!(refused.as_ref().is_err_and(named), "{refused:?}");
    // Rayon heard nothing of that count.
    let (start, _end) = real_threads();
    assert_eq!(build_on(threads(1), &start), Ok(true));
}

#[test]
fn a_hosts_pool_is_adopted_where_every_further_thread_is_refused() {
    if !in_its_own_process("a_hosts_pool_is_adopted_where_every_further_thread_is_refused") {
        return;
    }
    let hosts = ThreadPoolBuilder::new().num_threads(2);
    hosts.build_global().expect("the host's pool");
    adopt().expect("a pool that runs a job");
    let behind = build_on(threads(3), |_, _| Err(io::ErrorKind::WouldBlock.into()));
    assert_eq!(behind, Ok(false));
    assert_eq!(rayon::current_num_threads(), 2);
}

#[test]
fn a_pool_rayon_held_before_the_start_stays_with_a_warning() {
    if !in_its_own_process("a_pool_rayon_held_before_the_start_stays_with_a_warning") {
        return;
    }
    let held = ThreadPoolBuilder::new().num_threads(2);
    held.build_global().expect("a pool ahead of the start");
    let logs = every_line();
    let (start, end) = real_threads();
    assert_eq!(build_on(threads(3), &start), Ok(false));
    end(3);
    assert_eq!(rayon::current_num_threads(), 2);
    logs.assert(|lines| {
        let count = lines
            .iter()
            .filter(|line| {
                line.contains("WARN") && line.contains("Rayon pool not built by the gateway")
            })
            .count();
        (count == 1)
            .then_some(())
            .ok_or_else(|| format!("expected one WARN line, got {count}"))
    });
    let second = build_on(threads(3), |_, _| {
        panic!("a thread starts behind a settled pool")
    });
    assert_eq!(second, Ok(false));
}

#[cfg(target_os = "linux")]
fn wait_until_parked(thread_name: &str) {
    use std::{fs, path::Path, time::Instant};

    use rustix::io::Errno;

    let read_task = |path: &Path| match fs::read_to_string(path) {
        Ok(text) => Some(text),
        Err(error)
            if error.kind() == io::ErrorKind::NotFound
                || error.raw_os_error() == Some(Errno::SRCH.raw_os_error()) =>
        {
            None
        }
        Err(error) => panic!("read {}: {error}", path.display()),
    };
    let deadline = Instant::now() + WAIT;
    while Instant::now() < deadline {
        let tasks = fs::read_dir("/proc/self/task").expect("read /proc/self/task");
        for entry in tasks {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => panic!("read /proc/self/task entry: {error}"),
            };
            let Some(stat) = read_task(&entry.path().join("stat")) else {
                continue;
            };
            // One read for name and state: a new thread has its creator's name until it sets one.
            let parked = stat.rsplit_once(')').is_some_and(|(head, rest)| {
                head.split_once(" (")
                    .is_some_and(|(_, name)| name == thread_name)
                    && rest.split_whitespace().next() == Some("S")
            });
            if parked {
                return;
            }
        }
        thread::sleep(Duration::from_millis(1));
    }
    panic!("{thread_name} did not park in rayon::scope within {WAIT:?}");
}

#[cfg(target_os = "linux")]
#[test]
fn adopt_does_not_deadlock_when_the_sole_global_worker_calls_it() {
    let case = "adopt_does_not_deadlock_when_the_sole_global_worker_calls_it";
    if !in_its_own_process(case) {
        return;
    }
    ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .expect("a one-thread global pool");
    let (busy, is_busy) = mpsc::channel();
    let (go, can_go) = mpsc::channel();
    let (worker_done, worker_result) = mpsc::channel();
    rayon::spawn(move || {
        let _ = busy.send(());
        let _ = can_go.recv();
        let _ = worker_done.send(adopt());
    });
    is_busy.recv_timeout(WAIT).expect("the sole worker is busy");

    let (entering, entered) = mpsc::channel();
    let (done, result) = mpsc::channel();
    thread::Builder::new()
        .name("adopt-probe".to_owned())
        .spawn(move || {
            let _ = entering.send(());
            let _ = done.send(adopt());
        })
        .expect("spawn adopt caller");
    entered.recv_timeout(WAIT).expect("caller entered");
    wait_until_parked("adopt-probe");
    let _ = go.send(());

    let outside = result
        .recv_timeout(Duration::from_secs(2))
        .expect("adopt() deadlocked with the sole global worker");
    assert_eq!(outside, Ok(()));
    let inside = worker_result
        .recv_timeout(WAIT)
        .expect("the worker finished");
    assert!(inside.is_err(), "{inside:?}");
}

#[cfg(target_os = "linux")]
#[test]
fn build_on_does_not_deadlock_when_the_sole_global_worker_calls_it() {
    let case = "build_on_does_not_deadlock_when_the_sole_global_worker_calls_it";
    if !in_its_own_process(case) {
        return;
    }
    ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .expect("a one-thread global pool");
    let (busy, is_busy) = mpsc::channel();
    let (go, can_go) = mpsc::channel();
    let (worker_done, worker_result) = mpsc::channel();
    rayon::spawn(move || {
        let _ = busy.send(());
        let _ = can_go.recv();
        let (start, end) = real_threads();
        let taken = build_on(threads(1), &start);
        end(1);
        let _ = worker_done.send(taken);
    });
    is_busy.recv_timeout(WAIT).expect("the sole worker is busy");

    let (started, is_started) = mpsc::channel();
    let (done, result) = mpsc::channel();
    thread::Builder::new()
        .name("build-probe".to_owned())
        .spawn(move || {
            let (start, end) = real_threads();
            let taken = build_on(threads(1), |index, wait| {
                let spawned = start(index, wait);
                let _ = started.send(());
                spawned
            });
            end(1);
            let _ = done.send(taken);
        })
        .expect("spawn build_on caller");
    is_started
        .recv_timeout(WAIT)
        .expect("caller spawned waiter");
    wait_until_parked("build-probe");
    let _ = go.send(());

    let outside = result
        .recv_timeout(Duration::from_secs(2))
        .expect("build_on() deadlocked with the sole global worker");
    assert_eq!(outside, Ok(false));
    let inside = worker_result
        .recv_timeout(WAIT)
        .expect("the worker finished");
    assert!(inside.is_err(), "{inside:?}");
}

#[test]
fn the_pool_takes_rayons_stated_count_else_the_runtimes_up_to_the_cpus() {
    let threads = |stated, workers, cpus| threads_of(stated, workers, cpus).get();
    assert_eq!(threads(None, 6, 8), 6);
    assert_eq!(threads(None, 600, 8), 8);
    assert_eq!(
        threads(None, usize::MAX, usize::MAX),
        rayon::max_num_threads()
    );
    assert_eq!(threads(Some("3"), 6, 8), 3);
    assert_eq!(threads(Some("30"), 6, 8), 30);
    let above = rayon::max_num_threads() + 1;
    assert_eq!(threads_of(Some(&above.to_string()), 6, 8).get(), above);
    // Rayon reads a zero, and what is no count, as nothing stated.
    assert_eq!(threads(Some("0"), 6, 8), 6);
    assert_eq!(threads(Some("many"), 6, 8), 6);
}
