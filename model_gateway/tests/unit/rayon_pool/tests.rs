//! Rayon's global pool is the process's and is built once, so a case that builds it runs in a
//! child of its own: this test binary again, on that one case.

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
    app_context::AppContext, config::RouterConfig, policies::PolicyRegistry,
    routers::common::snapshot::WorkerRegistry, server::http_client,
};

const CHILD: &str = "SMG_TEST_RAYON_POOL_CHILD";
const WAIT: Duration = Duration::from_secs(10);

/// Whether this process is the child that runs `case`. Elsewhere the case runs in one, with
/// `RAYON_NUM_THREADS` unset, and a failure there fails the caller.
fn in_its_own_process(case: &str) -> bool {
    if env::var_os(CHILD).is_some() {
        return true;
    }
    let output = Command::new(env::current_exe().unwrap())
        .arg("--exact")
        .arg(format!("rayon_pool::tests::{case}"))
        .env(CHILD, "1")
        .env_remove("RAYON_NUM_THREADS")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout}\n{stderr}");
    // A name that matches no case exits with success too.
    assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
    false
}

/// A context assembled by hand builds the pool: a named thread for each worker of its runtime.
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
        .policy_registry(Arc::new(PolicyRegistry::new(config.policy.clone())))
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

/// A refused thread ends the threads before it, and rayon hears nothing: the next build succeeds.
#[test]
fn a_refused_thread_fails_the_build_and_leaves_the_pool_for_the_next_one() {
    if !in_its_own_process("a_refused_thread_fails_the_build_and_leaves_the_pool_for_the_next_one")
    {
        return;
    }
    let (ended, ends) = mpsc::channel();
    let started = |_: usize, wait: Wait| {
        let ended = ended.clone();
        let waits = move || {
            wait();
            let _ = ended.send(());
        };
        thread::Builder::new().spawn(waits).map(drop)
    };
    let threads = |count| NonZeroUsize::new(count).unwrap();
    let refused = build_on(threads(4), |index, wait| match index {
        2 => Err(io::ErrorKind::WouldBlock.into()),
        _ => started(index, wait),
    });
    let refused = refused.map_err(|(before, error)| (before, error.kind()));
    assert_eq!(refused, Err((2, io::ErrorKind::WouldBlock)));
    let end = |count: usize| {
        for _ in 0..count {
            ends.recv_timeout(WAIT)
                .expect("a thread with no worker ends");
        }
    };
    end(2);

    let next = build_on(threads(2), started);
    assert_eq!(rayon::current_num_threads(), 2, "{next:?}");
    assert!(matches!(next, Ok(true)), "{next:?}");
    assert_eq!(rayon::join(|| 1, || 2), (1, 2));

    let behind = build_on(threads(3), started);
    assert!(matches!(behind, Ok(false)), "{behind:?}");
    end(3);
    assert_eq!(rayon::current_num_threads(), 2);
}

#[test]
fn the_pool_takes_rayons_stated_count_else_the_runtimes_up_to_the_cpus() {
    let threads = |stated, workers, cpus| threads_of(stated, workers, cpus).get();
    assert_eq!(threads(None, 6, 8), 6);
    // A runtime of more workers than CPUs leaves the pool at rayon's own count.
    assert_eq!(threads(None, 600, 8), 8);
    assert_eq!(threads(Some("3"), 6, 8), 3);
    assert_eq!(threads(Some("30"), 6, 8), 30);
    // Rayon reads a zero, and what is no count, as nothing stated.
    assert_eq!(threads(Some("0"), 6, 8), 6);
    assert_eq!(threads(Some("many"), 6, 8), 6);
}
