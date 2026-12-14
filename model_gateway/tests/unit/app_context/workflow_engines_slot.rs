//! Unit tests for [`WorkflowEnginesSlot`]: single-init `OnceLock` semantics,
//! rejected-value recovery on duplicate `set`, concurrent racing `set`, and
//! `Send`/`Sync`/`Unpin` auto-trait bounds.

use std::sync::Arc;

use super::{AppContext, RouterConfig, WorkflowEngines, WorkflowEnginesSlot};

#[test]
fn preserves_send_sync_and_unpin_auto_traits() {
    fn assert_auto_traits<T: Send + Sync + Unpin>() {}

    assert_auto_traits::<WorkflowEnginesSlot>();
    assert_auto_traits::<AppContext>();
}

#[test]
fn default_and_new_start_uninitialized() {
    let from_new = WorkflowEnginesSlot::new();
    let from_default = WorkflowEnginesSlot::default();

    assert!(from_new.get().is_none());
    assert!(from_default.get().is_none());
    assert!(format!("{from_new:?}").contains("initialized: false"));
    assert!(format!("{from_default:?}").contains("initialized: false"));
}

#[tokio::test]
async fn single_init_and_duplicate_set_returns_rejected_value() {
    let slot = WorkflowEnginesSlot::new();
    assert!(slot.get().is_none());
    assert!(format!("{slot:?}").contains("initialized: false"));

    let cfg = RouterConfig::builder().build_unchecked();
    let first = WorkflowEngines::new(&cfg);
    let first_mcp = Arc::clone(&first.mcp);
    assert!(slot.set(first).is_ok());
    assert!(slot.get().is_some());
    assert!(format!("{slot:?}").contains("initialized: true"));

    let second = WorkflowEngines::new(&cfg);
    let second_mcp = Arc::clone(&second.mcp);
    let returned = slot.set(second).expect_err("second set must return Err");
    let stored = slot.get().expect("slot must remain initialized");
    assert!(
        Arc::ptr_eq(&stored.mcp, &first_mcp),
        "duplicate set must keep the first WorkflowEngines instance"
    );
    assert!(
        Arc::ptr_eq(&returned.mcp, &second_mcp),
        "duplicate set must return the rejected second WorkflowEngines instance"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_set_admits_exactly_one_winner() {
    let slot = Arc::new(WorkflowEnginesSlot::new());
    let cfg = RouterConfig::builder().build_unchecked();
    let barrier = Arc::new(tokio::sync::Barrier::new(4));

    let mut handles = Vec::with_capacity(4);
    for _ in 0..4 {
        let slot = Arc::clone(&slot);
        let barrier = Arc::clone(&barrier);
        let engines = WorkflowEngines::new(&cfg);
        let mcp_ptr = Arc::clone(&engines.mcp);
        #[expect(
            clippy::disallowed_methods,
            reason = "test awaits every spawned JoinHandle before returning"
        )]
        handles.push(tokio::spawn(async move {
            barrier.wait().await;
            let res = slot.set(engines);
            (res, mcp_ptr)
        }));
    }

    let mut winner_mcp = None;
    let mut rejected = 0usize;
    for handle in handles {
        let (res, mcp_ptr) = handle.await.expect("task must not panic");
        match res {
            Ok(()) => {
                assert!(winner_mcp.is_none(), "at most one caller may win set()");
                winner_mcp = Some(mcp_ptr);
            }
            Err(returned) => {
                rejected += 1;
                assert!(
                    Arc::ptr_eq(&returned.mcp, &mcp_ptr),
                    "losing caller must receive its own WorkflowEngines back"
                );
            }
        }
    }

    let winner_mcp = winner_mcp.expect("exactly one caller must win set()");
    assert_eq!(rejected, 3);
    let stored = slot.get().expect("slot must be initialized after race");
    assert!(Arc::ptr_eq(&stored.mcp, &winner_mcp));
}
