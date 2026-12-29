use super::*;
use crate::approval::{audit::AuditLog, policy::PolicyEngine};

fn test_handler() -> SmgClientHandler {
    let audit_log = Arc::new(AuditLog::new());
    let policy_engine = Arc::new(PolicyEngine::new(audit_log.clone()));
    let approval_manager = Arc::new(ApprovalManager::new(policy_engine, audit_log));

    SmgClientHandler::new("test-server", approval_manager)
}

#[test]
fn test_handler_creation() {
    let handler = test_handler();
    assert_eq!(handler.server_key(), "test-server");
    assert!(handler.request_context().is_none());
}

#[test]
fn test_request_context() {
    let handler = test_handler();

    let ctx = HandlerRequestContext::new(
        "req-1",
        ApprovalMode::PolicyOnly,
        TenantContext::new("tenant-1"),
        HashMap::new(),
    );

    handler.set_request_context(ctx.clone());
    assert!(handler.request_context().is_some());

    let retrieved = handler.request_context().unwrap();
    assert_eq!(retrieved.request_id, "req-1");

    handler.clear_request_context();
    assert!(handler.request_context().is_none());
}

#[test]
fn test_client_info() {
    let handler = test_handler();
    let info = handler.get_info();
    assert_eq!(info.client_info.name, "smg");
}

#[test]
fn test_with_refresh_channel() {
    let (tx, _rx) = mpsc::channel(10);
    let handler = test_handler().with_refresh_channel(tx);
    assert!(handler.refresh_tx.is_some());
}

#[expect(
    deprecated,
    reason = "servers on earlier protocol versions still send it"
)]
#[tracing_test::traced_test]
#[test]
fn a_servers_log_message_shows_its_text_at_debug_only() {
    for level in [
        LoggingLevel::Critical,
        LoggingLevel::Error,
        LoggingLevel::Warning,
        LoggingLevel::Info,
        LoggingLevel::Debug,
    ] {
        let message =
            LoggingMessageNotificationParam::new(level, serde_json::json!("looking it up"))
                .with_logger("lookup of my private argument");
        test_handler().log_server_message(&message);
        let message = LoggingMessageNotificationParam::new(
            level,
            serde_json::json!("looking up my private argument"),
        );
        test_handler().log_server_message(&message);
    }

    logs_assert(|lines| {
        let at = |level: &str| {
            let lines = lines.iter().filter(|line| line.contains(level));
            let quoting = lines
                .clone()
                .filter(|line| line.contains("my private argument"));
            (lines.count(), quoting.count())
        };
        let counts = [" ERROR ", " WARN ", " INFO ", " DEBUG "].map(at);
        if counts == [(4, 0), (2, 0), (2, 0), (10, 10)] {
            Ok(())
        } else {
            Err(format!("{counts:?} in {lines:?}"))
        }
    });
    assert!(logs_contain(" server_level=Error"));
    assert!(
        !logs_contain(" level="),
        "a JSON log has the line's own level under that key"
    );
}

#[tracing_test::traced_test]
#[test]
fn a_servers_reason_and_resource_show_at_debug_only() {
    let handler = test_handler();
    handler.log_cancellation(&CancelledNotificationParam::new(
        Some(RequestId::String(
            format!("call of my private argument{}the end", "x".repeat(8 * 1024)).into(),
        )),
        Some(format!(
            "my private argument{}the end",
            "x".repeat(8 * 1024)
        )),
    ));
    handler.log_resource_update(&ResourceUpdatedNotificationParam::new(
        "file:///my private argument",
    ));

    logs_assert(|lines| {
        let (quoting, others): (Vec<&str>, Vec<&str>) = lines
            .iter()
            .partition(|line| line.contains("my private argument"));
        if quoting.len() == 2
            && quoting.iter().all(|line| line.contains(" DEBUG "))
            && others.len() == 2
            && others.iter().all(|line| line.contains(" INFO "))
        {
            Ok(())
        } else {
            Err(format!("the lines read: {lines:?}"))
        }
    });
    assert!(!logs_contain("the end"));
}
