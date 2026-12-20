use crate::app_context::AppContext;

pub(super) async fn forget_cache_events(app_context: &AppContext, url: &str) {
    if let Some(monitor) = &app_context.kv_event_monitor {
        monitor.on_worker_removed(url).await;
    }
}
