use std::{
    sync::atomic::{AtomicU32, AtomicU64, Ordering},
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use tracing::info;

use crate::{
    identity::endpoint::Endpoint,
    metrics::writers::{Metrics, WorkerHandles},
    metrics_labels,
};

/// Circuit breaker configuration
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CircuitBreakerConfig {
    /// Number of consecutive failures to open the circuit
    pub failure_threshold: u32,
    /// Success threshold to close circuit from half-open
    pub success_threshold: u32,
    /// Duration to wait before attempting half-open
    pub timeout_duration: Duration,
    /// A closed circuit's failure later than this after the last one starts
    /// a new streak; zero is no window
    pub window_duration: Duration,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 5,
            success_threshold: 2,
            timeout_duration: Duration::from_secs(30),
            window_duration: Duration::from_secs(60),
        }
    }
}

/// Circuit breaker state constants for atomic storage
const STATE_CLOSED: u8 = 0;
const STATE_OPEN: u8 = 1;
const STATE_HALF_OPEN: u8 = 2;

/// The circuit's word, from its low bits: the state; the count the state
/// decides on, as wide as the thresholds it meets (the failure streak, which
/// an open circuit keeps counting, or a trial's successes); and a time in
/// milliseconds: when a closed circuit's streak last failed, or when an open
/// circuit opened. The time tells a gap of up to 12 days, and a longer one
/// reads as its remainder.
const STATE_BITS: u32 = 2;
const COUNT_BITS: u32 = 32;
const TIME_BITS: u32 = 30;
const COUNT_SHIFT: u32 = STATE_BITS;
const TIME_SHIFT: u32 = COUNT_SHIFT + COUNT_BITS;

/// The `bits` wide field of `word` that starts at bit `shift`.
fn field(word: u64, shift: u32, bits: u32) -> u32 {
    ((word >> shift) & ((1 << bits) - 1)) as u32
}

/// `now` as the word's time field holds it.
fn time_field(now: u64) -> u32 {
    field(now, 0, TIME_BITS)
}

/// The time from `then`, a time field, to `now`.
fn since(then: u32, now: u64) -> Duration {
    let elapsed = time_field(now).wrapping_sub(then);
    Duration::from_millis(time_field(elapsed.into()).into())
}

/// The circuit as its word holds it.
#[derive(Clone, Copy)]
struct Circuit {
    state: CircuitState,
    count: u32,
    time_ms: u32,
}

impl Circuit {
    fn from_word(word: u64) -> Self {
        Self {
            state: CircuitState::from_int(field(word, 0, STATE_BITS)),
            count: field(word, COUNT_SHIFT, COUNT_BITS),
            time_ms: field(word, TIME_SHIFT, TIME_BITS),
        }
    }

    fn to_word(self) -> u64 {
        u64::from(self.state.as_int())
            | (u64::from(self.count) << COUNT_SHIFT)
            | (u64::from(self.time_ms) << TIME_SHIFT)
    }

    /// A circuit opened at `now` on a streak of `failures`.
    fn opened(failures: u32, now: u64) -> Self {
        Self {
            state: CircuitState::Open,
            count: failures,
            time_ms: time_field(now),
        }
    }

    /// A closed circuit or a trial, started clean.
    fn started(state: CircuitState) -> Self {
        Self {
            state,
            count: 0,
            time_ms: 0,
        }
    }

    fn failures(self) -> u32 {
        if self.state == CircuitState::HalfOpen {
            0
        } else {
            self.count
        }
    }

    #[cfg(test)]
    fn trial_successes(self) -> u32 {
        if self.state == CircuitState::HalfOpen {
            self.count
        } else {
            0
        }
    }
}

/// Circuit breaker state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitState {
    /// Normal operation - requests are allowed
    Closed,
    /// Circuit is open - requests are rejected
    Open,
    /// Testing if service has recovered - limited requests allowed
    HalfOpen,
}

impl std::fmt::Display for CircuitState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CircuitState::Closed => write!(f, "Closed"),
            CircuitState::Open => write!(f, "Open"),
            CircuitState::HalfOpen => write!(f, "HalfOpen"),
        }
    }
}

impl CircuitState {
    pub fn as_str(self) -> &'static str {
        match self {
            CircuitState::Closed => "closed",
            CircuitState::Open => "open",
            CircuitState::HalfOpen => "half_open",
        }
    }

    pub fn as_int(self) -> u8 {
        match self {
            CircuitState::Closed => STATE_CLOSED,
            CircuitState::Open => STATE_OPEN,
            CircuitState::HalfOpen => STATE_HALF_OPEN,
        }
    }

    fn from_int(bits: u32) -> Self {
        match bits as u8 {
            STATE_CLOSED => CircuitState::Closed,
            STATE_OPEN => CircuitState::Open,
            STATE_HALF_OPEN => CircuitState::HalfOpen,
            _ => CircuitState::Closed, // Default to closed for safety
        }
    }
}

/// Get current time as milliseconds since an arbitrary epoch.
/// Uses Instant for monotonic time, converting to ms for atomic storage.
#[inline]
fn now_ms() -> u64 {
    // Use a static reference point for consistent timing
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(Instant::now);
    start.elapsed().as_millis() as u64
}

/// Circuit breaker implementation using lock-free atomics for hot paths.
///
/// This implementation avoids RwLock contention by using atomic operations
/// for state checks (the most common operation). Every record and every
/// transition is one compare-and-swap of one word, which is still lock-free.
/// The one mutex serializes the state gauge writes a transition makes, so the
/// gauge cannot end up behind the state; the check and record paths never
/// take it.
#[derive(Debug)]
pub struct CircuitBreaker {
    /// The circuit's state and the counts it decides on, in one word
    /// (`Circuit`), so that a record never decides on a count read apart from
    /// the state it belongs to.
    word: AtomicU64,
    /// Successes since the last failure or move, for the gauge: no decision
    /// reads it.
    successes_in_a_row: AtomicU32,
    total_failures: AtomicU64,
    total_successes: AtomicU64,
    /// Last failure time in milliseconds (from now_ms())
    last_failure_time_ms: AtomicU64,
    /// Last state change time in milliseconds (from now_ms())
    last_state_change_ms: AtomicU64,
    config: CircuitBreakerConfig,
    /// The handles of the series it writes; they carry its metric label.
    metrics: WorkerHandles,
    /// Serializes the state gauge writes (see `publish_state_gauge`).
    gauge_lock: Mutex<()>,
}

impl CircuitBreaker {
    /// Create a new circuit breaker with default configuration
    pub fn new() -> Self {
        Self::with_config_and_label(CircuitBreakerConfig::default(), String::new())
    }

    /// Create a new circuit breaker with custom configuration and metric
    /// label.
    ///
    /// Construction writes no series. A worker's breaker publishes where the
    /// worker enters a registry: [`Self::publish_zero_counters`], then
    /// [`Self::publish_metrics`].
    pub fn with_config_and_label(config: CircuitBreakerConfig, metric_label: String) -> Self {
        Self {
            word: AtomicU64::new(0),
            successes_in_a_row: AtomicU32::new(0),
            total_failures: AtomicU64::new(0),
            total_successes: AtomicU64::new(0),
            last_failure_time_ms: AtomicU64::new(0),
            last_state_change_ms: AtomicU64::new(now_ms()),
            config,
            metrics: WorkerHandles::new(metric_label),
            gauge_lock: Mutex::new(()),
        }
    }

    /// Get the metric label
    pub fn metric_label(&self) -> &str {
        self.metrics.url()
    }

    /// Get the configuration used to create this circuit breaker.
    pub fn config(&self) -> &CircuitBreakerConfig {
        &self.config
    }

    /// Check if a request can be executed (lock-free hot path)
    #[inline]
    pub fn can_execute(&self) -> bool {
        let state = self.state();
        match state {
            CircuitState::Closed => true,
            CircuitState::Open => false,
            CircuitState::HalfOpen => true,
        }
    }

    /// Get the current state (lock-free)
    #[inline]
    pub fn state(&self) -> CircuitState {
        self.check_and_update_state_returning()
    }

    /// The state as stored, without the timeout check [`Self::state`] runs:
    /// for a reader that must not move the breaker (a comparison around a
    /// record, a gauge of the state as it is). An open breaker past its
    /// timeout still reads open here; the routing decision's read moves it.
    #[inline]
    pub fn peek_state(&self) -> CircuitState {
        self.circuit().state
    }

    fn circuit(&self) -> Circuit {
        Circuit::from_word(self.word.load(Ordering::Acquire))
    }

    /// Check and update state, returning the current state (lock-free)
    #[inline]
    fn check_and_update_state_returning(&self) -> CircuitState {
        let seen = self.word.load(Ordering::Acquire);
        match Circuit::from_word(seen).state {
            CircuitState::Open => {
                let (read, moved) = self.put_on_trial_at_timeout(seen);
                moved.unwrap_or(read).state
            }
            state => state,
        }
    }

    /// Record the outcome of a request
    pub fn record_outcome(&self, success: bool) {
        if success {
            self.record_success();
        } else {
            self.record_failure();
        }
        self.publish_outcome(success);
    }

    /// Record a successful request
    pub fn record_success(&self) {
        self.total_successes.fetch_add(1, Ordering::Relaxed);
        // Before the record: a trial it closes zeroes the run behind it.
        self.successes_in_a_row.fetch_add(1, Ordering::Relaxed);
        let (read, _) = self.update(self.word.load(Ordering::Acquire), None, |circuit| {
            Some(self.after_success(circuit))
        });
        if read.state == CircuitState::Open {
            tracing::warn!(
                worker_url = %Endpoint::redacted_str(self.metric_label()),
                "Success recorded while circuit is open"
            );
        }
    }

    /// The circuit a success leaves: no failure streak, and a trial one
    /// success nearer its close, closed at its threshold.
    fn after_success(&self, circuit: Circuit) -> Circuit {
        match circuit.state {
            CircuitState::HalfOpen => {
                let successes = circuit.count.saturating_add(1);
                if successes >= self.config.success_threshold {
                    Circuit::started(CircuitState::Closed)
                } else {
                    Circuit {
                        count: successes,
                        ..circuit
                    }
                }
            }
            CircuitState::Closed => Circuit::started(CircuitState::Closed),
            // The opening time stays: the timeout runs from it.
            CircuitState::Open => Circuit {
                count: 0,
                ..circuit
            },
        }
    }

    /// Record a failed request
    pub fn record_failure(&self) {
        self.total_failures.fetch_add(1, Ordering::Relaxed);
        self.successes_in_a_row.store(0, Ordering::Relaxed);
        let mut now = 0;
        self.update(self.word.load(Ordering::Acquire), None, |circuit| {
            now = now_ms();
            Some(self.after_failure(circuit, now))
        });
        // The later time stays: a recorder that was delayed does not rewind it.
        self.last_failure_time_ms.fetch_max(now, Ordering::AcqRel);
    }

    /// The circuit a failure at `now` leaves: counted into the streak, which a
    /// closed circuit starts anew after a gap longer than the window. A trial
    /// opens at once, a closed circuit at the threshold.
    fn after_failure(&self, circuit: Circuit, now: u64) -> Circuit {
        let failures = if circuit.state == CircuitState::Closed
            && !self.config.window_duration.is_zero()
            && since(circuit.time_ms, now) > self.config.window_duration
        {
            1
        } else {
            circuit.failures().saturating_add(1)
        };
        match circuit.state {
            CircuitState::Closed if failures < self.config.failure_threshold => Circuit {
                count: failures,
                time_ms: time_field(now),
                ..circuit
            },
            CircuitState::Closed | CircuitState::HalfOpen => Circuit::opened(failures, now),
            // The opening time stays: the timeout runs from it.
            CircuitState::Open => Circuit {
                count: failures,
                ..circuit
            },
        }
    }

    /// Record the outcome of a request where the circuit stands closed, and
    /// nowhere else: the record of a caller whose word must move no circuit
    /// that is open or on trial. Returns whether the circuit stood closed
    /// where the call read it; `false` records nothing.
    ///
    /// A failure counts into the closed circuit's streak as
    /// [`Self::record_failure`] counts one, and opens the circuit at the
    /// threshold. Where another thread moved the circuit behind the call's
    /// read, the call reads again, and a circuit no longer closed takes
    /// nothing from it: a circuit on trial is never reopened here. A success
    /// forgets the streak. Neither outcome writes the successes in a row.
    ///
    /// The state is read as it is stored ([`Self::peek_state`]): the
    /// timeout's move to a trial stays a routing decision's read.
    pub fn record_outcome_while_closed(&self, success: bool) -> bool {
        let mut now = 0;
        let (_, recorded) = self.update(self.word.load(Ordering::Acquire), None, |circuit| {
            (circuit.state == CircuitState::Closed).then(|| {
                if success {
                    Circuit::started(CircuitState::Closed)
                } else {
                    now = now_ms();
                    self.after_failure(circuit, now)
                }
            })
        });
        if recorded.is_none() {
            return false;
        }
        if success {
            self.total_successes.fetch_add(1, Ordering::Relaxed);
        } else {
            self.total_failures.fetch_add(1, Ordering::Relaxed);
            self.last_failure_time_ms.fetch_max(now, Ordering::AcqRel);
        }
        self.publish_outcome(success);
        true
    }

    /// Move to `new_state` from whatever state the circuit is in: a reset.
    /// A move onto the same state leaves no trace.
    fn transition_to(&self, new_state: CircuitState) {
        self.update(self.word.load(Ordering::Acquire), None, |circuit| {
            Some(match new_state {
                CircuitState::Open => Circuit::opened(circuit.failures(), now_ms()),
                state => Circuit::started(state),
            })
        });
    }

    /// Write the circuit `step` makes of the one the word holds, by one
    /// compare-exchange from the word `seen` on: a round whose word another
    /// write replaced writes nothing and runs `step` again on the word that
    /// replaced it, so every record and every move decides on the circuit it
    /// writes over. `None` from `step` writes nothing. A move takes its
    /// bookkeeping here. Returns the circuit the last round read and the one
    /// it wrote.
    fn update(
        &self,
        mut seen: u64,
        cause: Option<&'static str>,
        mut step: impl FnMut(Circuit) -> Option<Circuit>,
    ) -> (Circuit, Option<Circuit>) {
        loop {
            let read = Circuit::from_word(seen);
            let Some(next) = step(read) else {
                return (read, None);
            };
            match self.word.compare_exchange_weak(
                seen,
                next.to_word(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if next.state != read.state {
                        self.entered(read.state, next.state, cause);
                    }
                    return (read, Some(next));
                }
                Err(replaced) => seen = replaced,
            }
        }
    }

    /// The bookkeeping of a state the circuit has just entered, whichever
    /// path moved it: the change's timestamp, the transition log line (with
    /// a `cause` field only when something other than the counters moved the
    /// circuit), the transition counter, and the gauges.
    fn entered(&self, from: CircuitState, to: CircuitState, cause: Option<&'static str>) {
        self.last_state_change_ms.store(now_ms(), Ordering::Release);
        self.successes_in_a_row.store(0, Ordering::Relaxed);

        let (from, to) = (from.as_str(), to.as_str());
        // An absent `cause` records no field: the line reads as before.
        info!(
            worker_url = %Endpoint::redacted_str(self.metric_label()),
            from,
            to,
            cause,
            "Circuit breaker state transition: {from} -> {to}"
        );
        Metrics::record_worker_cb_transition(self.metric_label(), from, to);
        self.publish_state_gauge();
        self.publish_gauge_metrics();
    }

    /// Get the number of consecutive failures
    pub fn consecutive_failures(&self) -> u32 {
        self.circuit().failures()
    }

    /// Get the number of consecutive successes
    pub fn consecutive_successes(&self) -> u32 {
        self.successes_in_a_row.load(Ordering::Relaxed)
    }

    /// Get total failures
    pub fn total_failures(&self) -> u64 {
        self.total_failures.load(Ordering::Relaxed)
    }

    /// Get total successes
    pub fn total_successes(&self) -> u64 {
        self.total_successes.load(Ordering::Relaxed)
    }

    /// Get time since last failure
    pub fn time_since_last_failure(&self) -> Option<Duration> {
        let last_ms = self.last_failure_time_ms.load(Ordering::Acquire);
        if last_ms == 0 {
            None
        } else {
            let elapsed_ms = now_ms().saturating_sub(last_ms);
            Some(Duration::from_millis(elapsed_ms))
        }
    }

    /// Get time since last state change
    pub fn time_since_last_state_change(&self) -> Duration {
        let last_ms = self.last_state_change_ms.load(Ordering::Acquire);
        let elapsed_ms = now_ms().saturating_sub(last_ms);
        Duration::from_millis(elapsed_ms)
    }

    /// Reset the circuit breaker to closed state. A circuit that is closed
    /// already makes no transition, so the counters are zeroed and the gauges
    /// published here as well. No failure counted before it opens the circuit.
    pub fn reset(&self) {
        self.transition_to(CircuitState::Closed);
        self.publish_gauge_metrics();
    }

    /// Put an open circuit on trial now instead of at its timeout, because
    /// the worker's health has returned: the failures that opened it belong
    /// to an outage the probes have seen end. The trial is the one the
    /// timeout would have started (`Self::put_on_trial_at_timeout`):
    /// requests flow again, `success_threshold` successes close the circuit
    /// and one failure reopens it for a full timeout. A circuit that is not
    /// open is left alone. Returns whether the circuit moved.
    pub fn try_half_open(&self) -> bool {
        self.update(
            self.word.load(Ordering::Acquire),
            Some("health returned"),
            |circuit| {
                (circuit.state == CircuitState::Open)
                    .then(|| Circuit::started(CircuitState::HalfOpen))
            },
        )
        .1
        .is_some()
    }

    /// Forget the failure streak a closed circuit has banked: the worker's
    /// health returned, so those failures belong to an outage that is over,
    /// and the first failure after the return must not open the circuit on
    /// their account. A circuit that is open or on trial is left alone.
    pub fn clear_failure_streak(&self) {
        let seen = self.word.load(Ordering::Acquire);
        let (_, cleared) = self.update(seen, None, |circuit| {
            (circuit.state == CircuitState::Closed).then(|| Circuit::started(CircuitState::Closed))
        });
        if cleared.is_some() {
            self.publish_gauge_metrics();
        }
    }

    /// The open -> half_open move by the timeout, measured from the opening
    /// each round's word holds: a circuit opened again since `seen` keeps its
    /// full timeout. Returns the circuit the last round read and the trial it
    /// started.
    fn put_on_trial_at_timeout(&self, seen: u64) -> (Circuit, Option<Circuit>) {
        self.update(seen, Some("timeout"), |circuit| {
            (circuit.state == CircuitState::Open
                && since(circuit.time_ms, now_ms()) >= self.config.timeout_duration)
                .then(|| Circuit::started(CircuitState::HalfOpen))
        })
    }

    /// Get circuit breaker statistics
    pub fn stats(&self) -> CircuitBreakerStats {
        CircuitBreakerStats {
            state: self.state(),
            consecutive_failures: self.consecutive_failures(),
            consecutive_successes: self.consecutive_successes(),
            total_failures: self.total_failures(),
            total_successes: self.total_successes(),
            time_since_last_failure: self.time_since_last_failure(),
            time_since_last_state_change: self.time_since_last_state_change(),
        }
    }

    /// Publish at zero every counter this breaker can move: each transition
    /// its state machine can make, and the health readmissions. The families
    /// are then on the first scrape, and `increase()` sees the first trip. A
    /// counter that has moved keeps its count.
    pub fn publish_zero_counters(&self) {
        for (from, to) in [
            (CircuitState::Closed, CircuitState::Open),
            (CircuitState::Open, CircuitState::HalfOpen),
            (CircuitState::Open, CircuitState::Closed),
            (CircuitState::HalfOpen, CircuitState::Closed),
            (CircuitState::HalfOpen, CircuitState::Open),
        ] {
            Metrics::init_worker_cb_transition(self.metric_label(), from.as_str(), to.as_str());
        }
        Metrics::init_worker_cb_health_readmissions(self.metric_label());
    }

    /// Publish this breaker's state and counts to the per-worker gauges.
    ///
    /// Construction writes none of them, and neither does the adoption of a
    /// live breaker by a replacement: the worker that holds the breaker
    /// calls this where it enters a registry.
    pub fn publish_metrics(&self) {
        self.publish_state_gauge();
        self.publish_gauge_metrics();
    }

    /// Write the state gauge from a fresh read of the state. The writes are
    /// serialized so the last one always carries the latest state: two
    /// transitions in quick succession, or a transition racing
    /// [`Self::publish_metrics`], could otherwise land the older value last.
    fn publish_state_gauge(&self) {
        let _guard = self.gauge_lock.lock();
        let state = self.circuit().state;
        Metrics::set_worker_cb_state(self.metric_label(), state.as_int());
    }

    fn publish_gauge_metrics(&self) {
        Metrics::set_worker_cb_consecutive_failures(&self.metrics, self.consecutive_failures());
        Metrics::set_worker_cb_consecutive_successes(&self.metrics, self.consecutive_successes());
    }

    /// The metrics of a recorded outcome: the outcome and the two counts
    /// it left, written together.
    fn publish_outcome(&self, success: bool) {
        let outcome = if success {
            metrics_labels::CB_SUCCESS
        } else {
            metrics_labels::CB_FAILURE
        };
        Metrics::record_worker_cb_outcome_and_counts(
            &self.metrics,
            outcome,
            self.consecutive_failures(),
            self.consecutive_successes(),
        );
    }
}

impl Clone for CircuitBreaker {
    fn clone(&self) -> Self {
        Self {
            word: AtomicU64::new(self.word.load(Ordering::Acquire)),
            successes_in_a_row: AtomicU32::new(self.successes_in_a_row.load(Ordering::Relaxed)),
            total_failures: AtomicU64::new(self.total_failures.load(Ordering::Relaxed)),
            total_successes: AtomicU64::new(self.total_successes.load(Ordering::Relaxed)),
            last_failure_time_ms: AtomicU64::new(self.last_failure_time_ms.load(Ordering::Acquire)),
            last_state_change_ms: AtomicU64::new(self.last_state_change_ms.load(Ordering::Acquire)),
            config: self.config.clone(),
            metrics: WorkerHandles::new(self.metric_label()),
            gauge_lock: Mutex::new(()),
        }
    }
}

impl Default for CircuitBreaker {
    fn default() -> Self {
        Self::new()
    }
}

/// Circuit breaker statistics
#[derive(Debug, Clone)]
pub struct CircuitBreakerStats {
    pub state: CircuitState,
    pub consecutive_failures: u32,
    pub consecutive_successes: u32,
    pub total_failures: u64,
    pub total_successes: u64,
    pub time_since_last_failure: Option<Duration>,
    pub time_since_last_state_change: Duration,
}

#[cfg(test)]
mod tests {
    use std::thread;

    use tracing_test::traced_test;

    use super::*;

    /// Every transition line names the worker and carries both states as
    /// fields, so a transition in a fleet's log can be attributed to its
    /// worker without a scrape of `smg_worker_cb_transitions_total`.
    #[traced_test]
    #[test]
    fn transition_logs_name_the_worker_and_both_states() {
        let worker_url = "grpc://[fd00::1]:50051";
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, worker_url.to_string());

        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        cb.record_success();
        assert_eq!(cb.state(), CircuitState::Closed);
        cb.transition_to(CircuitState::Open);
        cb.record_success();

        for (from, to) in [
            ("closed", "open"),
            ("open", "half_open"),
            ("half_open", "closed"),
        ] {
            assert!(
                logs_contain(&format!("Circuit breaker state transition: {from} -> {to}")),
                "{from} -> {to} not logged"
            );
            // String fields render quoted in the text format.
            assert!(logs_contain(&format!(r#"from="{from}" to="{to}""#)));
        }
        assert!(logs_contain("Success recorded while circuit is open"));
        logs_assert(|lines: &[&str]| {
            let breaker_lines: Vec<&&str> = lines
                .iter()
                .filter(|line| line.contains("Circuit breaker") || line.contains("circuit is open"))
                .collect();
            if breaker_lines.len() != 5 {
                return Err(format!("expected 5 breaker lines, got {breaker_lines:?}"));
            }
            match breaker_lines
                .iter()
                .find(|line| !line.contains(&format!("worker_url={worker_url}")))
            {
                Some(line) => Err(format!("breaker line without the worker: {line}")),
                None => Ok(()),
            }
        });
        // The cause is a field of the line only when something other than
        // the counters moved the circuit: the timeout's trial carries it, a
        // trip by the counters does not.
        logs_assert(|lines: &[&str]| {
            let line_of = |from: &str, to: &str| {
                lines
                    .iter()
                    .find(|line| line.contains(&format!(r#"from="{from}" to="{to}""#)))
                    .copied()
                    .ok_or_else(|| format!("no {from} -> {to} line"))
            };
            let trial = line_of("open", "half_open")?;
            if !trial.contains(r#"cause="timeout""#) {
                return Err(format!("the trial's line names no cause: {trial}"));
            }
            let trip = line_of("closed", "open")?;
            if trip.contains("cause=") {
                return Err(format!("a trip by the counters names a cause: {trip}"));
            }
            Ok(())
        });
    }

    #[test]
    fn test_circuit_breaker_initial_state() {
        let cb = CircuitBreaker::new();
        assert_eq!(cb.state(), CircuitState::Closed);
        assert!(cb.can_execute());
        assert_eq!(cb.consecutive_failures(), 0);
        assert_eq!(cb.consecutive_successes(), 0);
    }

    #[test]
    fn test_circuit_opens_on_threshold() {
        let config = CircuitBreakerConfig {
            failure_threshold: 3,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());

        assert_eq!(cb.state(), CircuitState::Closed);
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Closed);
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Closed);
        cb.record_failure();

        assert_eq!(cb.state(), CircuitState::Open);
        assert!(!cb.can_execute());
        assert_eq!(cb.consecutive_failures(), 3);
    }

    #[test]
    fn test_circuit_half_open_after_timeout() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::from_millis(100),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());

        cb.record_failure();
        // As stored: `state()` moves an open circuit past its timeout to
        // half-open, and a slow host can be past it here.
        assert_eq!(cb.peek_state(), CircuitState::Open);

        thread::sleep(Duration::from_millis(150));

        assert_eq!(cb.state(), CircuitState::HalfOpen);
        assert!(cb.can_execute());
    }

    #[test]
    fn test_circuit_closes_on_success_threshold() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 2,
            timeout_duration: Duration::from_millis(50),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());

        cb.record_failure();
        // As stored: `state()` moves an open circuit past its timeout to
        // half-open, and a slow host can be past it here.
        assert_eq!(cb.peek_state(), CircuitState::Open);

        thread::sleep(Duration::from_millis(100));
        assert_eq!(cb.state(), CircuitState::HalfOpen);

        cb.record_success();
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        cb.record_success();

        assert_eq!(cb.state(), CircuitState::Closed);
        assert!(cb.can_execute());
    }

    #[test]
    fn test_circuit_reopens_on_half_open_failure() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::from_millis(50),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());

        cb.record_failure();
        // As stored: `state()` moves an open circuit past its timeout to
        // half-open, and a slow host can be past it here.
        assert_eq!(cb.peek_state(), CircuitState::Open);

        thread::sleep(Duration::from_millis(100));
        assert_eq!(cb.state(), CircuitState::HalfOpen);

        cb.record_failure();

        assert_eq!(cb.peek_state(), CircuitState::Open);
    }

    #[test]
    fn test_success_resets_failure_count() {
        let config = CircuitBreakerConfig {
            failure_threshold: 3,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());

        cb.record_failure();
        cb.record_failure();
        assert_eq!(cb.consecutive_failures(), 2);

        cb.record_success();
        assert_eq!(cb.consecutive_failures(), 0);
        assert_eq!(cb.consecutive_successes(), 1);

        cb.record_failure();
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Closed);
    }

    #[test]
    fn test_manual_reset() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());

        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);

        cb.reset();
        assert_eq!(cb.state(), CircuitState::Closed);
        assert_eq!(cb.consecutive_failures(), 0);
        assert_eq!(cb.consecutive_successes(), 0);
    }

    /// The worker's health returned long before the timeout: the open
    /// circuit goes on trial at once, under the half-open rules.
    #[test]
    fn try_half_open_puts_an_open_circuit_on_trial() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 2,
            timeout_duration: Duration::from_secs(3600),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());

        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);
        assert!(!cb.can_execute());

        assert!(cb.try_half_open());
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        assert!(cb.can_execute());
        assert_eq!(cb.consecutive_failures(), 0);
        assert_eq!(cb.consecutive_successes(), 0);

        // One failure during the trial reopens the circuit for a full
        // timeout, which no request shortens.
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);
        assert!(!cb.can_execute());

        // The next trial closes on the success threshold like any other.
        assert!(cb.try_half_open());
        cb.record_success();
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        cb.record_success();
        assert_eq!(cb.state(), CircuitState::Closed);
        assert!(cb.can_execute());
    }

    /// A failed trial reopens the circuit with a timestamp of its own: the
    /// timeout that follows runs from the reopen, not from the trip or the
    /// trial before it.
    #[test]
    fn a_failed_trial_reopens_the_circuit_with_its_own_timestamp() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::from_secs(3600),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());

        cb.record_failure();
        assert!(cb.try_half_open());
        let trial_started_ms = cb.last_state_change_ms.load(Ordering::Acquire);

        // A lower bound: the millisecond clock has moved on by the failure,
        // however slow the host.
        thread::sleep(Duration::from_millis(5));
        cb.record_failure();

        assert_eq!(cb.peek_state(), CircuitState::Open);
        assert!(cb.last_state_change_ms.load(Ordering::Acquire) > trial_started_ms);
    }

    /// Only an open circuit has a trial to start.
    #[test]
    fn try_half_open_leaves_a_circuit_that_is_not_open_alone() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::from_millis(50),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());

        assert!(!cb.try_half_open());
        assert_eq!(cb.state(), CircuitState::Closed);

        cb.record_failure();
        thread::sleep(Duration::from_millis(100));
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        assert!(!cb.try_half_open());
        assert_eq!(cb.state(), CircuitState::HalfOpen);
    }

    #[test]
    fn a_failure_later_than_the_window_starts_a_new_streak() {
        let config = CircuitBreakerConfig {
            failure_threshold: 2,
            window_duration: Duration::from_millis(100),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config.clone(), String::new());
        cb.record_failure();
        thread::sleep(Duration::from_millis(150));
        cb.record_failure();
        assert_eq!(
            cb.state(),
            CircuitState::Closed,
            "a failure outside the window opened the circuit"
        );
        assert_eq!(cb.consecutive_failures(), 1);

        // An open circuit keeps its streak past the window.
        cb.transition_to(CircuitState::Open);
        thread::sleep(Duration::from_millis(150));
        cb.record_failure();
        assert_eq!(cb.consecutive_failures(), 2);

        // A window of zero is no window.
        let config = CircuitBreakerConfig {
            window_duration: Duration::ZERO,
            ..config
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());
        cb.record_failure();
        thread::sleep(Duration::from_millis(5));
        cb.record_failure();
        assert_eq!(cb.consecutive_failures(), 2);
    }

    /// The worker's health returned while its circuit was still closed: the
    /// failures the outage banked are forgotten, so the first failure after
    /// the return does not open the circuit on their account.
    #[test]
    fn clear_failure_streak_forgets_a_closed_circuits_banked_failures() {
        let config = CircuitBreakerConfig {
            failure_threshold: 3,
            timeout_duration: Duration::from_secs(3600),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());
        cb.record_failure();
        cb.record_failure();
        assert_eq!(cb.consecutive_failures(), 2);

        cb.clear_failure_streak();
        assert_eq!(cb.consecutive_failures(), 0);
        cb.record_failure();
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Closed);
        cb.record_failure();
        assert_eq!(cb.state(), CircuitState::Open);

        // An open circuit keeps its count: the streak that opened it is the
        // record of why, and a trial clears it on its own.
        cb.clear_failure_streak();
        assert_eq!(cb.state(), CircuitState::Open);
        assert_eq!(cb.consecutive_failures(), 3);
    }

    #[test]
    fn test_stats() {
        let config = CircuitBreakerConfig {
            failure_threshold: 2,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());

        cb.record_success();
        cb.record_failure();
        cb.record_failure();

        let stats = cb.stats();
        assert_eq!(stats.state, CircuitState::Open);
        assert_eq!(stats.consecutive_failures, 2);
        assert_eq!(stats.consecutive_successes, 0);
        assert_eq!(stats.total_failures, 2);
        assert_eq!(stats.total_successes, 1);
    }

    #[test]
    fn test_clone() {
        let cb1 = CircuitBreaker::new();
        cb1.record_failure();

        let cb2 = cb1.clone();
        assert_eq!(cb2.consecutive_failures(), 1);

        cb1.record_failure();
        assert_eq!(cb1.consecutive_failures(), 2);
        assert_eq!(cb2.consecutive_failures(), 1); // cb2 is unchanged
    }

    #[test]
    fn test_thread_safety() {
        use std::sync::Arc;

        let cb = Arc::new(CircuitBreaker::new());
        let mut handles = vec![];

        for _ in 0..10 {
            let cb_clone = Arc::clone(&cb);
            let handle = thread::spawn(move || {
                for _ in 0..100 {
                    cb_clone.record_failure();
                }
            });
            handles.push(handle);
        }

        for handle in handles {
            handle.join().unwrap();
        }

        assert_eq!(cb.total_failures(), 1000);
    }

    /// A trip, a trial and a close each leave a fresh state-change timestamp
    /// and the counters the entered state starts with.
    #[test]
    fn each_move_leaves_the_bookkeeping_of_the_state_it_entered() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::from_secs(3600),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, "worker".to_string());
        // A lower bound: the millisecond clock has moved on by the next state
        // change, however slow the host.
        let tick = Duration::from_millis(5);

        cb.record_success();
        let built_ms = cb.last_state_change_ms.load(Ordering::Acquire);
        thread::sleep(tick);
        cb.record_failure(); // a trip: closed -> open keeps the failure streak
        assert_eq!(cb.state(), CircuitState::Open);
        assert_eq!(
            (cb.consecutive_failures(), cb.consecutive_successes()),
            (1, 0)
        );
        let opened_ms = cb.last_state_change_ms.load(Ordering::Acquire);
        assert!(opened_ms > built_ms);

        thread::sleep(tick);
        assert!(cb.time_since_last_state_change() >= tick);
        assert!(cb.try_half_open()); // a trial: open -> half_open starts clean
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        assert_eq!(
            (cb.consecutive_failures(), cb.consecutive_successes()),
            (0, 0)
        );
        let trial_ms = cb.last_state_change_ms.load(Ordering::Acquire);
        assert!(trial_ms > opened_ms);

        thread::sleep(tick);
        cb.record_success(); // a close: half_open -> closed starts clean
        assert_eq!(cb.state(), CircuitState::Closed);
        assert_eq!(
            (cb.consecutive_failures(), cb.consecutive_successes()),
            (0, 0)
        );
        assert!(cb.last_state_change_ms.load(Ordering::Acquire) > trial_ms);
    }

    /// A record held to a closed circuit counts there as the circuit's own
    /// record does: failures in a row open it at the threshold, and a
    /// success forgets the streak. An open circuit takes nothing of it.
    #[test]
    fn a_record_while_closed_counts_on_a_closed_circuit_alone() {
        let config = CircuitBreakerConfig {
            failure_threshold: 3,
            timeout_duration: Duration::from_secs(3600),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());

        assert!(cb.record_outcome_while_closed(false));
        assert!(cb.record_outcome_while_closed(false));
        assert_eq!(cb.consecutive_failures(), 2);
        assert!(cb.record_outcome_while_closed(true));
        assert_eq!((cb.consecutive_failures(), cb.total_successes()), (0, 1));

        (0..3).for_each(|_| assert!(cb.record_outcome_while_closed(false)));
        assert_eq!(cb.peek_state(), CircuitState::Open, "three in a row");
        assert_eq!(cb.total_failures(), 5);

        assert!(!cb.record_outcome_while_closed(false));
        assert!(!cb.record_outcome_while_closed(true));
        assert_eq!(cb.peek_state(), CircuitState::Open);
        assert_eq!(
            (cb.total_failures(), cb.total_successes()),
            (5, 1),
            "an open circuit takes nothing"
        );
    }

    /// A circuit on trial takes nothing of a record held to a closed
    /// circuit: a failure does not reopen it, and a success counts toward
    /// no close. The trial's own successes then close it.
    #[test]
    fn a_record_while_closed_moves_no_circuit_on_trial() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 2,
            timeout_duration: Duration::from_secs(3600),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());
        cb.record_failure();
        assert!(cb.try_half_open());
        cb.record_success();

        assert!(!cb.record_outcome_while_closed(false));
        assert!(!cb.record_outcome_while_closed(true));
        assert_eq!(cb.peek_state(), CircuitState::HalfOpen);
        assert_eq!(cb.consecutive_successes(), 1, "the trial's count stands");

        cb.record_success();
        assert_eq!(
            cb.peek_state(),
            CircuitState::Closed,
            "the trial's second success closes it"
        );
    }

    /// A record held to a closed circuit reads the state as it is stored:
    /// an open circuit past its timeout stays open behind it, and a routing
    /// decision's read then puts that circuit on trial.
    #[test]
    fn a_record_while_closed_puts_no_open_circuit_on_trial() {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::ZERO,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, String::new());
        cb.record_failure();

        assert!(!cb.record_outcome_while_closed(true));
        assert!(!cb.record_outcome_while_closed(false));
        assert_eq!(
            cb.peek_state(),
            CircuitState::Open,
            "its timeout ran out, and no record moved it"
        );
        assert_eq!(cb.state(), CircuitState::HalfOpen);
    }

    /// A record held to a closed circuit never reopens a trial, however it
    /// races the thread that moves the circuit. One thread keeps recording
    /// failures held to a closed circuit. The other opens the circuit, puts
    /// it on trial and reads it there: the trial stands until that thread
    /// closes it.
    #[test]
    fn a_record_while_closed_never_reopens_a_trial_it_races() {
        use std::sync::{atomic::AtomicBool, Arc};

        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::from_secs(3600),
            ..Default::default()
        };
        let cb = Arc::new(CircuitBreaker::with_config_and_label(config, String::new()));
        let done = Arc::new(AtomicBool::new(false));
        let racer = {
            let (cb, done) = (Arc::clone(&cb), Arc::clone(&done));
            thread::spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    cb.record_outcome_while_closed(false);
                }
            })
        };
        for _ in 0..2_000 {
            // Opened by this thread's failure or by the racer's.
            cb.record_failure();
            assert!(cb.try_half_open());
            for _ in 0..50 {
                assert_eq!(cb.peek_state(), CircuitState::HalfOpen, "the trial stands");
            }
            cb.record_success();
        }
        done.store(true, Ordering::Relaxed);
        racer.join().unwrap();
    }

    fn breaker(failure_threshold: u32, success_threshold: u32) -> CircuitBreaker {
        let config = CircuitBreakerConfig {
            failure_threshold,
            success_threshold,
            timeout_duration: Duration::from_secs(3600),
            ..Default::default()
        };
        CircuitBreaker::with_config_and_label(config, String::new())
    }

    /// A record whose first round reads the word before the moves of `between`
    /// and tries to write it after them.
    enum Stale {
        Failure,
        Success,
        /// A failure held to a closed circuit (`record_outcome_while_closed`).
        ClosedFailure,
        /// A routing read that finds the circuit open past its timeout.
        Timeout,
        ClearStreak,
    }

    struct Row {
        name: &'static str,
        thresholds: (u32, u32),
        before: fn(&CircuitBreaker),
        stale: Stale,
        between: fn(&CircuitBreaker),
        state: CircuitState,
        failures: u32,
        successes: u32,
    }

    fn fail(cb: &CircuitBreaker, times: usize) {
        for _ in 0..times {
            cb.record_failure();
        }
    }

    fn put_on_trial(cb: &CircuitBreaker) {
        assert!(cb.try_half_open());
    }

    /// A round whose word was replaced writes nothing and decides again on the
    /// word that replaced it: each row ends as the record made after the moves.
    #[test]
    fn a_record_that_read_the_circuit_before_it_moved_decides_on_what_it_moved_to() {
        let rows = [
            Row {
                name: "a failure read before a reset",
                thresholds: (3, 2),
                before: |cb| fail(cb, 2),
                stale: Stale::Failure,
                between: |cb| cb.reset(),
                state: CircuitState::Closed,
                failures: 1,
                successes: 0,
            },
            Row {
                name: "a failure at a threshold of one read before a reset",
                thresholds: (1, 1),
                before: |_| {},
                stale: Stale::Failure,
                between: |cb| cb.reset(),
                state: CircuitState::Open,
                failures: 1,
                successes: 0,
            },
            Row {
                name: "a closed-only failure read before a reset and a fresh failure",
                thresholds: (2, 1),
                before: |_| {},
                stale: Stale::ClosedFailure,
                between: |cb| {
                    cb.reset();
                    fail(cb, 1);
                },
                state: CircuitState::Open,
                failures: 2,
                successes: 0,
            },
            Row {
                name: "a closed-only failure read before a trip and a trial",
                thresholds: (1, 1),
                before: |_| {},
                stale: Stale::ClosedFailure,
                between: |cb| {
                    fail(cb, 1);
                    put_on_trial(cb);
                },
                state: CircuitState::HalfOpen,
                failures: 0,
                successes: 0,
            },
            Row {
                name: "a trial's failure read before a reset",
                thresholds: (2, 2),
                before: |cb| {
                    fail(cb, 2);
                    put_on_trial(cb);
                },
                stale: Stale::Failure,
                between: |cb| cb.reset(),
                state: CircuitState::Closed,
                failures: 1,
                successes: 0,
            },
            Row {
                name: "a failure read before a trip, a trial and a close",
                thresholds: (2, 1),
                before: |cb| fail(cb, 1),
                stale: Stale::Failure,
                between: |cb| {
                    fail(cb, 1);
                    put_on_trial(cb);
                    cb.record_success();
                },
                state: CircuitState::Closed,
                failures: 1,
                successes: 0,
            },
            Row {
                name: "a failure read before a success",
                thresholds: (1, 1),
                before: |_| {},
                stale: Stale::Failure,
                between: |cb| cb.record_success(),
                state: CircuitState::Open,
                failures: 1,
                successes: 0,
            },
            Row {
                name: "a trial's failure read before a reopen and a new trial",
                thresholds: (1, 1),
                before: |cb| {
                    fail(cb, 1);
                    put_on_trial(cb);
                },
                stale: Stale::Failure,
                between: |cb| {
                    fail(cb, 1);
                    put_on_trial(cb);
                },
                state: CircuitState::Open,
                failures: 1,
                successes: 0,
            },
            Row {
                name: "a success read before a trip and a trial",
                thresholds: (1, 1),
                before: |_| {},
                stale: Stale::Success,
                between: |cb| {
                    fail(cb, 1);
                    put_on_trial(cb);
                },
                state: CircuitState::Closed,
                failures: 0,
                successes: 0,
            },
            Row {
                name: "a trial's success read before a reset and a trip",
                thresholds: (2, 2),
                before: |cb| {
                    fail(cb, 2);
                    put_on_trial(cb);
                    cb.record_success();
                },
                stale: Stale::Success,
                between: |cb| {
                    cb.reset();
                    fail(cb, 2);
                },
                state: CircuitState::Open,
                failures: 0,
                successes: 0,
            },
            Row {
                name: "a trial's success read before a reset, a trip and a new trial",
                thresholds: (2, 2),
                before: |cb| {
                    fail(cb, 2);
                    put_on_trial(cb);
                    cb.record_success();
                },
                stale: Stale::Success,
                between: |cb| {
                    cb.reset();
                    fail(cb, 2);
                    put_on_trial(cb);
                },
                state: CircuitState::HalfOpen,
                failures: 0,
                successes: 1,
            },
            Row {
                name: "a timeout read past its opening before a trial that failed",
                thresholds: (1, 1),
                before: |cb| {
                    fail(cb, 1);
                    let opened_past_timeout = Circuit::opened(1, now_ms().wrapping_sub(3_600_001));
                    cb.word
                        .store(opened_past_timeout.to_word(), Ordering::Release);
                },
                stale: Stale::Timeout,
                between: |cb| {
                    put_on_trial(cb);
                    fail(cb, 1);
                },
                state: CircuitState::Open,
                failures: 1,
                successes: 0,
            },
            Row {
                name: "a clear read before a reset and a fresh failure",
                thresholds: (2, 1),
                before: |cb| fail(cb, 1),
                stale: Stale::ClearStreak,
                between: |cb| {
                    cb.reset();
                    fail(cb, 1);
                },
                state: CircuitState::Closed,
                failures: 0,
                successes: 0,
            },
        ];
        for row in rows {
            let cb = breaker(row.thresholds.0, row.thresholds.1);
            (row.before)(&cb);
            let seen = cb.word.load(Ordering::Acquire);
            (row.between)(&cb);
            match row.stale {
                Stale::Failure => cb.update(seen, None, |circuit| {
                    Some(cb.after_failure(circuit, now_ms()))
                }),
                Stale::Success => cb.update(seen, None, |circuit| Some(cb.after_success(circuit))),
                Stale::ClosedFailure => cb.update(seen, None, |circuit| {
                    (circuit.state == CircuitState::Closed)
                        .then(|| cb.after_failure(circuit, now_ms()))
                }),
                Stale::Timeout => cb.put_on_trial_at_timeout(seen),
                Stale::ClearStreak => cb.update(seen, None, |circuit| {
                    (circuit.state == CircuitState::Closed)
                        .then(|| Circuit::started(CircuitState::Closed))
                }),
            };
            let circuit = cb.circuit();
            assert_eq!(
                (circuit.state, circuit.failures(), circuit.trial_successes()),
                (row.state, row.failures, row.successes),
                "{}",
                row.name
            );
        }
    }

    #[test]
    fn every_threshold_a_u32_holds_opens_and_closes_at_its_count() {
        let cb = breaker(65_536, 256);
        fail(&cb, 65_535);
        assert_eq!(cb.peek_state(), CircuitState::Closed);
        fail(&cb, 1);
        assert_eq!(cb.peek_state(), CircuitState::Open);
        put_on_trial(&cb);
        for _ in 0..255 {
            cb.record_success();
        }
        assert_eq!(cb.peek_state(), CircuitState::HalfOpen);
        cb.record_success();
        assert_eq!(cb.peek_state(), CircuitState::Closed);
        for _ in 0..300 {
            cb.record_success();
        }
        assert_eq!(cb.consecutive_successes(), 300);
    }
}
