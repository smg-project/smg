use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use dashmap::DashMap;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info};

const MIN_REAPER_INTERVAL: Duration = Duration::from_millis(1);
const MAX_REAPER_INTERVAL: Duration = Duration::from_secs(31_536_000);

/// The state of a realtime WebSocket session or WebRTC call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectionState {
    Pending,
    Connected,
    Disconnected,
}

/// A tracked realtime connection (WebSocket session or WebRTC call).
#[derive(Debug, Clone)]
pub struct ConnectionEntry {
    pub id: String,
    pub model: String,
    pub worker_url: String,
    pub state: ConnectionState,
    pub created_at: Instant,
    pub cancel_token: CancellationToken,
}

/// The realtime WebSocket sessions and WebRTC calls the gateway tracks, by id.
#[derive(Debug)]
pub struct RealtimeRegistry {
    sessions: ConnectionMap,
    calls: ConnectionMap,
}

#[derive(Debug)]
struct ConnectionMap(DashMap<String, ConnectionEntry>);

impl ConnectionMap {
    fn new() -> Self {
        Self(DashMap::new())
    }

    fn register(&self, id: String, model: String, worker_url: String) -> ConnectionEntry {
        let entry = ConnectionEntry {
            id: id.clone(),
            model,
            worker_url,
            state: ConnectionState::Pending,
            created_at: Instant::now(),
            cancel_token: CancellationToken::new(),
        };
        if let Some(old) = self.0.insert(id, entry.clone()) {
            old.cancel_token.cancel();
        }
        entry
    }

    fn set_state(&self, id: &str, state: ConnectionState) {
        if let Some(mut entry) = self.0.get_mut(id) {
            entry.state = state;
        }
    }

    fn get(&self, id: &str) -> Option<ConnectionEntry> {
        self.0.get(id).map(|e| e.clone())
    }

    fn remove(&self, id: &str) -> Option<ConnectionEntry> {
        self.0.remove(id).map(|(_, e)| {
            e.cancel_token.cancel();
            e
        })
    }

    fn reap_stale(&self, is_stale: impl Fn(ConnectionState, Duration) -> bool) -> usize {
        let now = Instant::now();
        let mut reaped = 0;
        self.0.retain(|_, entry| {
            if is_stale(entry.state, now.duration_since(entry.created_at)) {
                entry.cancel_token.cancel();
                reaped += 1;
                false
            } else {
                true
            }
        });
        reaped
    }

    fn len(&self) -> usize {
        self.0.len()
    }
}

impl RealtimeRegistry {
    pub fn new() -> Self {
        Self {
            sessions: ConnectionMap::new(),
            calls: ConnectionMap::new(),
        }
    }

    pub fn register_session(
        &self,
        session_id: String,
        model: String,
        worker_url: String,
    ) -> ConnectionEntry {
        self.sessions.register(session_id, model, worker_url)
    }

    pub fn set_session_state(&self, session_id: &str, state: ConnectionState) {
        self.sessions.set_state(session_id, state);
    }

    pub fn get_session(&self, session_id: &str) -> Option<ConnectionEntry> {
        self.sessions.get(session_id)
    }

    pub fn remove_session(&self, session_id: &str) -> Option<ConnectionEntry> {
        self.sessions.remove(session_id)
    }

    pub fn register_call(
        &self,
        call_id: String,
        model: String,
        worker_url: String,
    ) -> ConnectionEntry {
        self.calls.register(call_id, model, worker_url)
    }

    pub fn get_call(&self, call_id: &str) -> Option<ConnectionEntry> {
        self.calls.get(call_id)
    }

    pub fn set_call_state(&self, call_id: &str, state: ConnectionState) {
        self.calls.set_state(call_id, state);
    }

    pub fn remove_call(&self, call_id: &str) -> Option<ConnectionEntry> {
        self.calls.remove(call_id)
    }

    /// `pending_max_age` applies to `Pending` sessions and `max_age` to `Disconnected` ones;
    /// `Connected` sessions are never reaped.
    pub fn start_reaper(
        self: &Arc<Self>,
        max_age: Duration,
        pending_max_age: Duration,
        interval: Duration,
    ) -> CancellationToken {
        let interval = interval.clamp(MIN_REAPER_INTERVAL, MAX_REAPER_INTERVAL);
        let shutdown = CancellationToken::new();
        let token = shutdown.clone();
        let registry = Arc::clone(self);
        #[expect(
            clippy::disallowed_methods,
            reason = "reaper task cancelled via returned token"
        )]
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(interval);
            loop {
                tokio::select! {
                    _ = tick.tick() => {}
                    () = shutdown.cancelled() => {
                        info!("Realtime registry reaper shutting down");
                        return;
                    }
                }

                let is_stale = |state: ConnectionState, age: Duration| -> bool {
                    match state {
                        ConnectionState::Connected => false,
                        ConnectionState::Pending => age > pending_max_age,
                        ConnectionState::Disconnected => age > max_age,
                    }
                };

                let sessions_reaped = registry.sessions.reap_stale(is_stale);
                let calls_reaped = registry.calls.reap_stale(is_stale);

                if sessions_reaped > 0 || calls_reaped > 0 {
                    debug!(
                        sessions_reaped,
                        calls_reaped, "Realtime registry reaper cycle"
                    );
                }
            }
        });
        info!("Realtime registry reaper started (max_age={max_age:?}, interval={interval:?})");
        token
    }

    /// The number of tracked realtime WebSocket sessions.
    pub fn session_count(&self) -> usize {
        self.sessions.len()
    }

    pub fn call_count(&self) -> usize {
        self.calls.len()
    }
}

impl Default for RealtimeRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/realtime/registry/tests.rs"]
mod tests;
