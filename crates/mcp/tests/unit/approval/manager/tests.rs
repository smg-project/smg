use super::*;

fn test_manager() -> ApprovalManager {
    let audit_log = Arc::new(AuditLog::new());
    let policy_engine = Arc::new(PolicyEngine::new(audit_log.clone()));
    ApprovalManager::new(policy_engine, audit_log)
}

/// The approval parameters of the request `req-1` for `tool_name` on
/// `server` (the elicitation `elicit-1`), with `message` for the user,
/// under `hints` and `tenant`.
fn approval_params<'a>(
    tool_name: &'a str,
    message: &'a str,
    hints: &'a ToolAnnotations,
    tenant: &'a TenantContext,
) -> ApprovalParams<'a> {
    ApprovalParams {
        request_id: "req-1",
        server_key: "server",
        elicitation_id: "elicit-1",
        tool_name,
        hints,
        message,
        tenant_ctx: tenant,
    }
}

#[tokio::test]
async fn test_policy_only_mode() {
    let manager = test_manager();
    let tenant = TenantContext::new("test");
    let hints = ToolAnnotations::new().with_read_only(true);

    let params = approval_params("read_tool", "Allow read?", &hints, &tenant);

    let outcome = manager
        .handle_approval(ApprovalMode::PolicyOnly, params)
        .await
        .unwrap();

    match outcome {
        ApprovalOutcome::Decided(decision) => assert!(decision.is_allowed()),
        ApprovalOutcome::Pending { .. } => panic!("Expected decided outcome"),
    }
}

#[tokio::test]
async fn test_interactive_mode_pending() {
    let manager = test_manager();
    let tenant = TenantContext::new("test");
    let hints = ToolAnnotations::new().with_destructive(true);

    let params = approval_params("delete_tool", "Allow delete?", &hints, &tenant);

    let outcome = manager
        .handle_approval(ApprovalMode::Interactive, params)
        .await
        .unwrap();

    match outcome {
        ApprovalOutcome::Pending {
            key,
            approval_request,
            ..
        } => {
            assert_eq!(key.request_id, "req-1");
            assert_eq!(approval_request.tool_name, "delete_tool");
            assert!(manager.has_pending(&key));
        }
        ApprovalOutcome::Decided(_) => panic!("Expected pending outcome"),
    }
}

#[tokio::test]
async fn test_interactive_resolve() {
    let manager = test_manager();
    let tenant = TenantContext::new("test");
    let hints = ToolAnnotations::new();

    let params = approval_params("tool", "Allow?", &hints, &tenant);

    let outcome = manager
        .handle_approval(ApprovalMode::Interactive, params)
        .await
        .unwrap();

    let rx = match outcome {
        ApprovalOutcome::Pending { rx, .. } => rx,
        ApprovalOutcome::Decided(_) => panic!("Expected pending"),
    };

    manager
        .resolve("req-1", "server", "elicit-1", true, None, &tenant)
        .await
        .unwrap();

    let decision = rx.await.unwrap();
    assert!(decision.is_approved());
    assert_eq!(manager.pending_count(), 0);
}

#[tokio::test]
async fn test_resolve_not_found() {
    let manager = test_manager();
    let tenant = TenantContext::new("test");

    let result = manager
        .resolve("nonexistent", "server", "elicit", true, None, &tenant)
        .await;
    assert!(result.is_err());
}

#[tokio::test]
async fn test_duplicate_pending() {
    let manager = test_manager();
    let tenant = TenantContext::new("test");
    let hints = ToolAnnotations::new();

    let params = approval_params("tool", "Allow?", &hints, &tenant);

    manager
        .handle_approval(ApprovalMode::Interactive, params)
        .await
        .unwrap();

    let params2 = approval_params("tool", "Allow?", &hints, &tenant);

    let result = manager
        .handle_approval(ApprovalMode::Interactive, params2)
        .await;
    assert_eq!(
        result.unwrap_err().to_string(),
        "Approval error: Approval already pending: elicit-1"
    );
}

#[test]
fn test_evict_expired() {
    let manager = test_manager().with_timeout(Duration::from_millis(1));
    manager.evict_expired();
    assert_eq!(manager.pending_count(), 0);
}

/// With pending approvals that nobody decides and none of them expired, an
/// eviction reads one head of the creation queue at either size, and every
/// approval stays.
#[tokio::test]
async fn eviction_reads_one_head_at_either_size() {
    let tenant = TenantContext::new("test");
    let hints = ToolAnnotations::new();
    for pending in [64_usize, 512] {
        let manager = test_manager();
        let mut held = Vec::with_capacity(pending);
        for i in 0..pending {
            let elicitation = format!("elicit-{i}");
            let mut params = approval_params("tool", "Allow?", &hints, &tenant);
            params.elicitation_id = &elicitation;
            held.push(
                manager
                    .handle_approval(ApprovalMode::Interactive, params)
                    .await
                    .unwrap(),
            );
        }
        assert_eq!(manager.evict_expired_heads(), 1, "{pending} pending");
        assert_eq!(manager.pending_count(), pending);
        assert_eq!(held.len(), pending);
    }
}

/// A decided approval at the head of the creation queue leaves it at the
/// next eviction, and an expired one leaves the pending map and the queue
/// there.
#[tokio::test]
async fn decided_and_expired_approvals_leave_the_queue() {
    let tenant = TenantContext::new("test");
    let hints = ToolAnnotations::new();
    for timeout in [DEFAULT_APPROVAL_TIMEOUT, Duration::ZERO] {
        let manager = test_manager().with_timeout(timeout);
        let mut held = Vec::with_capacity(64);
        for i in 0..64 {
            let elicitation = format!("elicit-{i}");
            let mut params = approval_params("tool", "Allow?", &hints, &tenant);
            params.elicitation_id = &elicitation;
            held.push(
                manager
                    .handle_approval(ApprovalMode::Interactive, params)
                    .await
                    .unwrap(),
            );
            if timeout != Duration::ZERO {
                manager
                    .resolve("req-1", "server", &elicitation, true, None, &tenant)
                    .await
                    .unwrap();
            }
        }
        manager.evict_expired();
        assert_eq!(manager.pending_count(), 0, "timeout {timeout:?}");
        assert_eq!(
            manager.creation_order.lock().len(),
            0,
            "timeout {timeout:?}"
        );
        assert_eq!(held.len(), 64);
    }
}

/// A decided approval leaves the creation queue only as its head: behind
/// one approval that nobody decides the decided ones keep their items and
/// an eviction reads that one head; once the head is decided, the next
/// eviction leaves none.
#[tokio::test]
async fn decided_approvals_wait_behind_an_undecided_head() {
    let tenant = TenantContext::new("test");
    let hints = ToolAnnotations::new();
    let manager = test_manager();
    let mut held = Vec::with_capacity(9);
    for i in 0..9 {
        let elicitation = format!("elicit-{i}");
        let mut params = approval_params("tool", "Allow?", &hints, &tenant);
        params.elicitation_id = &elicitation;
        held.push(
            manager
                .handle_approval(ApprovalMode::Interactive, params)
                .await
                .unwrap(),
        );
        // The first approval stays undecided: it is the head.
        if i > 0 {
            manager
                .resolve("req-1", "server", &elicitation, true, None, &tenant)
                .await
                .unwrap();
        }
    }
    assert_eq!(manager.evict_expired_heads(), 1);
    assert_eq!(manager.pending_count(), 1);
    assert_eq!(manager.creation_order.lock().len(), 9);

    manager
        .resolve("req-1", "server", "elicit-0", true, None, &tenant)
        .await
        .unwrap();
    assert_eq!(manager.evict_expired_heads(), 9);
    assert_eq!(manager.pending_count(), 0);
    assert_eq!(manager.creation_order.lock().len(), 0);
    assert_eq!(held.len(), 9);
}

/// A key that is decided and created again behind an undecided head holds
/// two items of the queue. Once the head and the older item are expired,
/// eviction takes them and leaves the later approval under that key
/// pending.
#[tokio::test]
async fn an_expired_item_of_an_older_approval_leaves_the_later_one_pending() {
    let tenant = TenantContext::new("test");
    let hints = ToolAnnotations::new();
    let manager = test_manager();
    let mut held = Vec::with_capacity(3);
    for elicitation in ["elicit-head", "elicit-again", "elicit-again"] {
        let mut params = approval_params("tool", "Allow?", &hints, &tenant);
        params.elicitation_id = elicitation;
        held.push(
            manager
                .handle_approval(ApprovalMode::Interactive, params)
                .await
                .unwrap(),
        );
        // The first approval under the second key is decided: its item
        // stays behind the undecided head.
        if held.len() == 2 {
            manager
                .resolve("req-1", "server", elicitation, true, None, &tenant)
                .await
                .unwrap();
        }
    }
    let head = ApprovalKey::new("req-1", "server", "elicit-head");
    let again = ApprovalKey::new("req-1", "server", "elicit-again");
    assert_eq!(manager.creation_order.lock().len(), 3);

    // The head and the older item are dated one timeout back: no wait.
    let expired = Instant::now() - DEFAULT_APPROVAL_TIMEOUT;
    manager.pending.get_mut(&head).unwrap().created_at = expired;
    for item in manager.creation_order.lock().iter_mut().take(2) {
        item.0 = expired;
    }

    assert_eq!(manager.evict_expired_heads(), 3);
    assert!(!manager.has_pending(&head));
    assert!(manager.has_pending(&again));
    assert_eq!(manager.creation_order.lock().len(), 1);
    assert_eq!(held.len(), 3);
}
