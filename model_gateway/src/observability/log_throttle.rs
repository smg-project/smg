//! Use a static throttle per callsite for sustained conditions. Counters carry the volume,
//! while occasional log lines show that the condition persists.

use std::{
    collections::VecDeque,
    sync::{Mutex, PoisonError},
    time::{Duration, Instant},
};

/// Admit at most `limit` lines per fixed `window`. Each window starts on the first call
/// at or after the previous window ends. Each call takes the lock once.
pub struct LogThrottle {
    limit: u32,
    window: Duration,
    state: Mutex<State>,
}

struct State {
    window_start: Option<Instant>,
    admitted: u32,
    suppressed: u64,
}

impl State {
    const NEW: State = State {
        window_start: None,
        admitted: 0,
        suppressed: 0,
    };

    fn admit(&mut self, limit: u32, window: Duration, now: Instant) -> Option<Admitted> {
        let window_over = self
            .window_start
            .is_none_or(|start| now.saturating_duration_since(start) >= window);
        if window_over {
            self.window_start = Some(now);
            self.admitted = 0;
        }
        if self.admitted < limit {
            self.admitted += 1;
            let suppressed = std::mem::take(&mut self.suppressed);
            Some(Admitted { suppressed })
        } else {
            self.suppressed += 1;
            None
        }
    }
}

/// Report `suppressed` on this line. It counts calls suppressed since the last admission,
/// even across windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Admitted {
    pub suppressed: u64,
}

impl LogThrottle {
    pub const fn new(limit: u32, window: Duration) -> Self {
        Self {
            limit,
            window,
            state: Mutex::new(State::NEW),
        }
    }

    /// Admit a line now, or count it as suppressed.
    pub fn admit(&self) -> Option<Admitted> {
        self.admit_at(Instant::now())
    }

    pub fn admit_at(&self, now: Instant) -> Option<Admitted> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .admit(self.limit, self.window, now)
    }
}

/// Independent [`LogThrottle`] allowance and suppression count per key, such as a model ID.
/// Scan at most `max_keys.max(1)` entries under one lock. At capacity a new key evicts
/// the least recently used key and its state. A returning evicted key starts a fresh window.
pub struct KeyedLogThrottle {
    limit: u32,
    window: Duration,
    max_keys: usize,
    /// The keys in order of last use, the most recent at the back.
    state: Mutex<VecDeque<(String, State)>>,
}

impl KeyedLogThrottle {
    pub const fn new(limit: u32, window: Duration, max_keys: usize) -> Self {
        Self {
            limit,
            window,
            max_keys,
            state: Mutex::new(VecDeque::new()),
        }
    }

    /// Admit a line about `key` now, or count it as suppressed for `key`.
    pub fn admit(&self, key: &str) -> Option<Admitted> {
        self.admit_at(key, Instant::now())
    }

    pub fn admit_at(&self, key: &str, now: Instant) -> Option<Admitted> {
        let mut keys = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mut entry = match keys.iter().position(|(known, _)| known == key) {
            Some(index) => keys.remove(index),
            None => {
                if keys.len() >= self.max_keys.max(1) {
                    keys.pop_front();
                }
                None
            }
        }
        .unwrap_or_else(|| (key.to_owned(), State::NEW));
        let admitted = entry.1.admit(self.limit, self.window, now);
        keys.push_back(entry);
        admitted
    }
}

#[cfg(test)]
#[path = "../../tests/unit/observability/log_throttle/tests.rs"]
mod tests;
