//! Task locals carry request data to hooks and hook values to backends without
//! adding parameters to storage traits.

use std::collections::HashMap;

use serde_json::Value;

/// Before storage operations the gateway populates this context from sources such as HTTP
/// headers and middleware. Hooks read it through [`current_request_context`].
#[derive(Debug, Clone, Default)]
pub struct RequestContext {
    data: HashMap<String, String>,
}

impl RequestContext {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_data(data: HashMap<String, String>) -> Self {
        Self { data }
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.data.get(key).map(String::as_str)
    }

    pub fn set(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.data.insert(key.into(), value.into());
    }

    pub fn data(&self) -> &HashMap<String, String> {
        &self.data
    }
}

/// Hooks can supply values for schema-defined extra columns on writes.
/// On reads, `after` receives the values from `before`.
pub type ExtraColumns = HashMap<String, Value>;

tokio::task_local! {
    static REQUEST_CONTEXT: RequestContext;
    static HOOK_EXTRA_COLUMNS: ExtraColumns;
}

/// Scope the gateway's request context to `f` in this task.
pub async fn with_request_context<F, T>(ctx: RequestContext, f: F) -> T
where
    F: std::future::Future<Output = T>,
{
    REQUEST_CONTEXT.scope(ctx, f).await
}

/// Returns `None` outside a [`with_request_context`] scope.
pub fn current_request_context() -> Option<RequestContext> {
    REQUEST_CONTEXT.try_with(|ctx| ctx.clone()).ok()
}

/// Hook wrappers scope extra columns to the backend write in `f`.
pub async fn with_extra_columns<F, T>(extra: ExtraColumns, f: F) -> T
where
    F: std::future::Future<Output = T>,
{
    HOOK_EXTRA_COLUMNS.scope(extra, f).await
}

/// Backends read hook values here during INSERT. Returns `None` outside
/// a [`with_extra_columns`] scope.
pub fn current_extra_columns() -> Option<ExtraColumns> {
    HOOK_EXTRA_COLUMNS.try_with(|ec| ec.clone()).ok()
}

#[cfg(test)]
#[path = "../tests/unit/context/tests.rs"]
mod tests;
