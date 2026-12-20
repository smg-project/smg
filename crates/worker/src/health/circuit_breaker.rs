use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use tracing::info;

use crate::{
    identity::endpoint::Endpoint,
    metrics::writers::{Metrics, WorkerHandles},
    metrics_labels,
    settings::{
        DEFAULT_CB_FAILURE_THRESHOLD, DEFAULT_CB_SUCCESS_THRESHOLD,
        DEFAULT_CB_TIMEOUT_DURATION_SECS, DEFAULT_CB_WINDOW_DURATION_SECS,
    },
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

impl CircuitBreakerConfig {
    /// Default circuit breaker settings shared by the gateway and Grand Central.
    pub const DEFAULT: Self = Self {
        failure_threshold: DEFAULT_CB_FAILURE_THRESHOLD,
        success_threshold: DEFAULT_CB_SUCCESS_THRESHOLD,
        timeout_duration: Duration::from_secs(DEFAULT_CB_TIMEOUT_DURATION_SECS),
        window_duration: Duration::from_secs(DEFAULT_CB_WINDOW_DURATION_SECS),
    };
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Circuit breaker state constants for atomic storage
const STATE_CLOSED: u8 = 0;
const STATE_OPEN: u8 = 1;
const STATE_HALF_OPEN: u8 = 2;

/// The low bits of the routing word that hold the state; the bits above
/// hold when the state was entered (`Circuit::routing_word`).
const STATE_BITS: u32 = 2;

/// The time from `since_ms` to `now`, both in milliseconds of `now_ms`.
fn elapsed(since_ms: u64, now: u64) -> Duration {
    Duration::from_millis(now.saturating_sub(since_ms))
}

/// The circuit: its state, the counts it decides on and their times in
/// milliseconds of `now_ms`.
#[derive(Debug, Clone, Copy)]
struct Circuit {
    state: CircuitState,
    /// The failure streak: a closed circuit's, which an open one keeps
    /// counting and a trial starts at zero.
    failures: u32,
    trial_successes: u32,
    /// Successes since the last failure or move, for the gauge.
    successes_in_a_row: u32,
    /// The last failure recorded; 0 before any.
    last_failure_ms: u64,
    /// When the state was entered: an open circuit's timeout runs from it.
    entered_ms: u64,
}

impl Circuit {
    fn new(now: u64) -> Self {
        Self {
            state: CircuitState::Closed,
            failures: 0,
            trial_successes: 0,
            successes_in_a_row: 0,
            last_failure_ms: 0,
            entered_ms: now,
        }
    }

    /// Enter `state` at `now` with its counts started clean; an open circuit
    /// keeps the failure streak that opened it.
    fn enter(&mut self, state: CircuitState, now: u64) {
        if state != CircuitState::Open {
            self.failures = 0;
        }
        self.state = state;
        self.trial_successes = 0;
        self.successes_in_a_row = 0;
        self.entered_ms = now;
    }

    /// A success: no failure streak, and a trial one success nearer its
    /// close, closed at `threshold`.
    fn succeed(&mut self, threshold: u32) {
        self.failures = 0;
        if self.state == CircuitState::HalfOpen {
            self.trial_successes = self.trial_successes.saturating_add(1);
            if self.trial_successes >= threshold {
                self.enter(CircuitState::Closed, now_ms());
            }
        }
    }

    /// A failure at `now`: counted into the streak, which a closed circuit
    /// starts anew after a gap longer than the window. A trial opens at
    /// once, a closed circuit at the threshold.
    fn fail(&mut self, config: &CircuitBreakerConfig, now: u64) {
        let streak_ended = self.state == CircuitState::Closed
            && !config.window_duration.is_zero()
            && elapsed(self.last_failure_ms, now) > config.window_duration;
        let failures = if streak_ended {
            1
        } else {
            self.failures.saturating_add(1)
        };
        self.last_failure_ms = now;
        let opens = match self.state {
            CircuitState::Closed => failures >= config.failure_threshold,
            CircuitState::HalfOpen => true,
            CircuitState::Open => false,
        };
        if opens {
            self.enter(CircuitState::Open, now);
        }
        self.failures = failures;
    }

    /// Whether the circuit is open and `timeout` has passed at `now` since
    /// it opened.
    fn timed_out(&self, timeout: Duration, now: u64) -> bool {
        self.state == CircuitState::Open && elapsed(self.entered_ms, now) >= timeout
    }

    fn routing_word(&self) -> u64 {
        (self.entered_ms << STATE_BITS) | u64::from(self.state.as_int())
    }
}

/// The state and its entry time a routing word holds.
fn from_routing_word(word: u64) -> (CircuitState, u64) {
    (
        CircuitState::from_int((word & ((1 << STATE_BITS) - 1)) as u32),
        word >> STATE_BITS,
    )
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

/// Circuit breaker whose routing read takes no lock.
///
/// Every record and every move reads the circuit and the clock and writes
/// the circuit under one lock (`Self::change`), so none decides on a circuit
/// or a time another write has replaced. The routing read loads the state
/// the last move published, and takes the lock only to move an open circuit
/// whose timeout has passed. A second mutex serializes the state gauge
/// writes a move makes, so the gauge cannot end up behind the state.
#[derive(Debug)]
pub struct CircuitBreaker {
    circuit: Mutex<Circuit>,
    /// The state and when it was entered, as the last move left them.
    routing: AtomicU64,
    total_failures: AtomicU64,
    total_successes: AtomicU64,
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
        let circuit = Circuit::new(now_ms());
        Self {
            circuit: Mutex::new(circuit),
            routing: AtomicU64::new(circuit.routing_word()),
            total_failures: AtomicU64::new(0),
            total_successes: AtomicU64::new(0),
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

    /// Check if a request can be executed. Lock-free unless an open
    /// circuit's timeout has passed: that move takes the lock.
    #[inline]
    pub fn can_execute(&self) -> bool {
        let state = self.state();
        match state {
            CircuitState::Closed => true,
            CircuitState::Open => false,
            CircuitState::HalfOpen => true,
        }
    }

    /// Get the current state. Lock-free unless an open circuit's timeout has
    /// passed: that move takes the lock.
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
        from_routing_word(self.routing.load(Ordering::Acquire)).0
    }

    /// Check and update state, returning the current state. Lock-free unless
    /// an open circuit's timeout has passed: that move takes the lock.
    #[inline]
    fn check_and_update_state_returning(&self) -> CircuitState {
        let (state, entered_ms) = from_routing_word(self.routing.load(Ordering::Acquire));
        if state == CircuitState::Open
            && elapsed(entered_ms, now_ms()) >= self.config.timeout_duration
        {
            return self.put_on_trial_at_timeout();
        }
        state
    }

    /// What is left of an open circuit's timeout, by one load that moves
    /// nothing: `None` if the circuit is not open or its timeout has passed.
    pub fn open_window_left(&self) -> Option<Duration> {
        let (state, entered_ms) = from_routing_word(self.routing.load(Ordering::Acquire));
        if state != CircuitState::Open {
            return None;
        }
        let timeout = self.config.timeout_duration;
        timeout
            .checked_sub(elapsed(entered_ms, now_ms()))
            .filter(|left| !left.is_zero())
    }

    /// Record the outcome of a request
    pub fn record_outcome(&self, success: bool) {
        if success {
            self.record_success();
        } else {
            self.record_failure();
        }
        self.publish_counts(Some(success));
    }

    /// Record a successful request
    pub fn record_success(&self) {
        self.total_successes.fetch_add(1, Ordering::Relaxed);
        let (read, _) = self.change(None, |circuit| {
            // Before the record: a trial it closes zeroes the run behind it.
            circuit.successes_in_a_row = circuit.successes_in_a_row.saturating_add(1);
            circuit.succeed(self.config.success_threshold);
        });
        if read.state == CircuitState::Open {
            tracing::warn!(
                worker_url = %Endpoint::redacted_str(self.metric_label()),
                "Success recorded while circuit is open"
            );
        }
    }

    /// Record a failed request
    pub fn record_failure(&self) {
        self.total_failures.fetch_add(1, Ordering::Relaxed);
        self.change(None, |circuit| {
            circuit.successes_in_a_row = 0;
            circuit.fail(&self.config, now_ms());
        });
    }

    /// Record the outcome of a request where the circuit stands closed, and
    /// nowhere else: the record of a caller whose word must move no circuit
    /// that is open or on trial. Returns whether the circuit stood closed
    /// where the call read it; `false` records nothing.
    ///
    /// A failure counts into the closed circuit's streak as
    /// [`Self::record_failure`] counts one, and opens the circuit at the
    /// threshold. The call decides on the circuit as the last move left it,
    /// and a circuit no longer closed takes nothing from it: a circuit on
    /// trial is never reopened here. A success forgets the streak. Neither
    /// outcome writes the successes in a row.
    ///
    /// The state is read as it is stored ([`Self::peek_state`]): the
    /// timeout's move to a trial stays a routing decision's read.
    pub fn record_outcome_while_closed(&self, success: bool) -> bool {
        let (read, _) = self.change(None, |circuit| match circuit.state {
            CircuitState::Closed if success => circuit.failures = 0,
            CircuitState::Closed => circuit.fail(&self.config, now_ms()),
            CircuitState::Open | CircuitState::HalfOpen => {}
        });
        if read.state != CircuitState::Closed {
            return false;
        }
        if success {
            self.total_successes.fetch_add(1, Ordering::Relaxed);
        } else {
            self.total_failures.fetch_add(1, Ordering::Relaxed);
        }
        self.publish_counts(Some(success));
        true
    }

    /// Run `step` on the circuit under its lock, and give a move it makes
    /// its bookkeeping: the published state, then the log and the metrics
    /// outside the lock. Returns the circuit before and after the step.
    fn change(
        &self,
        cause: Option<&'static str>,
        step: impl FnOnce(&mut Circuit),
    ) -> (Circuit, Circuit) {
        let (read, left) = {
            let mut circuit = self.circuit.lock();
            let read = *circuit;
            step(&mut circuit);
            if circuit.state != read.state {
                self.routing
                    .store(circuit.routing_word(), Ordering::Release);
            }
            (read, *circuit)
        };
        if left.state != read.state {
            self.entered(read.state, left.state, cause);
        }
        (read, left)
    }

    /// The log line and the metrics of a state the circuit has just
    /// entered, whichever path moved it: the transition log line (with a
    /// `cause` field only when something other than the counters moved the
    /// circuit), the transition counter, and the gauges.
    fn entered(&self, from: CircuitState, to: CircuitState, cause: Option<&'static str>) {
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
        self.publish_counts(None);
    }

    /// Get the number of consecutive failures
    pub fn consecutive_failures(&self) -> u32 {
        self.circuit.lock().failures
    }

    /// Get the number of consecutive successes
    pub fn consecutive_successes(&self) -> u32 {
        self.circuit.lock().successes_in_a_row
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
        let last_ms = self.circuit.lock().last_failure_ms;
        (last_ms != 0).then(|| elapsed(last_ms, now_ms()))
    }

    /// Get time since last state change
    pub fn time_since_last_state_change(&self) -> Duration {
        let (_, entered_ms) = from_routing_word(self.routing.load(Ordering::Acquire));
        elapsed(entered_ms, now_ms())
    }

    /// Reset the circuit breaker to closed state. A circuit that is closed
    /// already makes no transition, so its counts are zeroed and the gauges
    /// published here as well. No failure counted before it opens the circuit.
    pub fn reset(&self) {
        self.change(None, |circuit| {
            if circuit.state == CircuitState::Closed {
                circuit.failures = 0;
                circuit.successes_in_a_row = 0;
            } else {
                circuit.enter(CircuitState::Closed, now_ms());
            }
        });
        self.publish_counts(None);
    }

    /// Put an open circuit on trial now instead of at its timeout, because
    /// the worker's health has returned: the failures that opened it belong
    /// to an outage the probes have seen end. The trial is the one the
    /// timeout would have started (`Self::put_on_trial_at_timeout`):
    /// requests flow again, `success_threshold` successes close the circuit
    /// and one failure reopens it for a full timeout. A circuit that is not
    /// open is left alone. Returns whether the circuit moved.
    pub fn try_half_open(&self) -> bool {
        let (read, _) = self.change(Some("health returned"), |circuit| {
            if circuit.state == CircuitState::Open {
                circuit.enter(CircuitState::HalfOpen, now_ms());
            }
        });
        read.state == CircuitState::Open
    }

    /// Forget the failure streak a closed circuit has banked: the worker's
    /// health returned, so those failures belong to an outage that is over,
    /// and the first failure after the return must not open the circuit on
    /// their account. A circuit that is open or on trial is left alone.
    pub fn clear_failure_streak(&self) {
        let (read, _) = self.change(None, |circuit| {
            if circuit.state == CircuitState::Closed {
                circuit.failures = 0;
            }
        });
        if read.state == CircuitState::Closed {
            self.publish_counts(None);
        }
    }

    /// The open -> half_open move by the timeout, decided again under the
    /// lock: a circuit opened again since the routing read keeps its full
    /// timeout. Returns the state it leaves.
    fn put_on_trial_at_timeout(&self) -> CircuitState {
        let timeout = self.config.timeout_duration;
        let (_, left) = self.change(Some("timeout"), |circuit| {
            let now = now_ms();
            if circuit.timed_out(timeout, now) {
                circuit.enter(CircuitState::HalfOpen, now);
            }
        });
        left.state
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
        self.publish_counts(None);
    }

    /// Write the state gauge from a fresh read of the state. The writes are
    /// serialized so the last one always carries the latest state: two
    /// transitions in quick succession, or a transition racing
    /// [`Self::publish_metrics`], could otherwise land the older value last.
    fn publish_state_gauge(&self) {
        let _guard = self.gauge_lock.lock();
        Metrics::set_worker_cb_state(self.metric_label(), self.peek_state().as_int());
    }

    /// Write the count gauges, with a record's outcome `Some(success)`, from
    /// the circuit under its lock: the last write carries the counts of the
    /// circuit's last change, whatever lands between a record and its write.
    fn publish_counts(&self, outcome: Option<bool>) {
        let circuit = self.circuit.lock();
        let Some(success) = outcome else {
            Metrics::set_worker_cb_consecutive_failures(&self.metrics, circuit.failures);
            Metrics::set_worker_cb_consecutive_successes(&self.metrics, circuit.successes_in_a_row);
            return;
        };
        let outcome = if success {
            metrics_labels::CB_SUCCESS
        } else {
            metrics_labels::CB_FAILURE
        };
        Metrics::record_worker_cb_outcome_and_counts(
            &self.metrics,
            outcome,
            circuit.failures,
            circuit.successes_in_a_row,
        );
    }
}

impl Clone for CircuitBreaker {
    fn clone(&self) -> Self {
        let circuit = *self.circuit.lock();
        Self {
            circuit: Mutex::new(circuit),
            routing: AtomicU64::new(circuit.routing_word()),
            total_failures: AtomicU64::new(self.total_failures.load(Ordering::Relaxed)),
            total_successes: AtomicU64::new(self.total_successes.load(Ordering::Relaxed)),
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
        open_by_hand(&cb);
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

        assert_eq!(cb.open_window_left(), None, "the window has run out");
        assert_eq!(cb.peek_state(), CircuitState::Open, "still open as stored");
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        assert!(cb.can_execute());
    }

    /// An open circuit has a window left exactly while the routing read
    /// keeps it open, and reading the window moves nothing.
    #[test]
    fn the_open_window_left_agrees_with_the_routing_read_and_moves_nothing() {
        let opened = |timeout_duration| {
            let config = CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration,
                ..Default::default()
            };
            let cb = CircuitBreaker::with_config_and_label(config, String::new());
            assert_eq!(cb.open_window_left(), None, "a closed circuit");
            cb.record_failure();
            cb
        };
        let hour = Duration::from_secs(3600);
        let cb = opened(hour);
        let left = cb.open_window_left().expect("an open circuit's window");
        assert!(left <= hour && left > hour / 2, "{left:?}");
        assert_eq!(cb.state(), CircuitState::Open, "the routing read");

        // Past its timeout: no window, and open as stored until a routing read.
        let cb = opened(Duration::ZERO);
        assert_eq!(cb.open_window_left(), None);
        assert_eq!(cb.peek_state(), CircuitState::Open);
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        assert_eq!(cb.open_window_left(), None, "a circuit on trial");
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

    /// A reset of a circuit that is closed already zeroes both counts too.
    #[test]
    fn a_reset_of_a_closed_circuit_zeroes_its_counts() {
        let cb = CircuitBreaker::new();
        cb.record_outcome(false);
        cb.record_outcome(true);
        cb.reset();
        assert_eq!(
            (cb.consecutive_failures(), cb.consecutive_successes()),
            (0, 0)
        );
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
        let trial_started_ms = cb.circuit.lock().entered_ms;

        // A lower bound: the millisecond clock has moved on by the failure,
        // however slow the host.
        thread::sleep(Duration::from_millis(5));
        cb.record_failure();

        assert_eq!(cb.peek_state(), CircuitState::Open);
        assert!(cb.circuit.lock().entered_ms > trial_started_ms);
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
        open_by_hand(&cb);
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
        let built_ms = cb.circuit.lock().entered_ms;
        thread::sleep(tick);
        cb.record_failure(); // a trip: closed -> open keeps the failure streak
        assert_eq!(cb.state(), CircuitState::Open);
        assert_eq!(
            (cb.consecutive_failures(), cb.consecutive_successes()),
            (1, 0)
        );
        let opened_ms = cb.circuit.lock().entered_ms;
        assert!(opened_ms > built_ms);

        thread::sleep(tick);
        assert!(cb.time_since_last_state_change() >= tick);
        assert!(cb.try_half_open()); // a trial: open -> half_open starts clean
        assert_eq!(cb.state(), CircuitState::HalfOpen);
        assert_eq!(
            (cb.consecutive_failures(), cb.consecutive_successes()),
            (0, 0)
        );
        let trial_ms = cb.circuit.lock().entered_ms;
        assert!(trial_ms > opened_ms);

        thread::sleep(tick);
        cb.record_success(); // a close: half_open -> closed starts clean
        assert_eq!(cb.state(), CircuitState::Closed);
        assert_eq!(
            (cb.consecutive_failures(), cb.consecutive_successes()),
            (0, 0)
        );
        assert!(cb.circuit.lock().entered_ms > trial_ms);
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

    /// A record that began before the moves of `between` and lands after them.
    enum Record {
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
        record: Record,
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

    /// Open a closed circuit with no failure, keeping its streak.
    fn open_by_hand(cb: &CircuitBreaker) {
        cb.change(None, |circuit| circuit.enter(CircuitState::Open, now_ms()));
    }

    /// A record decides under the breaker's lock on the circuit the moves
    /// before it left: each row ends as the record made after the moves.
    #[test]
    fn a_record_that_read_the_circuit_before_it_moved_decides_on_what_it_moved_to() {
        let rows = [
            Row {
                name: "a failure read before a reset",
                thresholds: (3, 2),
                before: |cb| fail(cb, 2),
                record: Record::Failure,
                between: |cb| cb.reset(),
                state: CircuitState::Closed,
                failures: 1,
                successes: 0,
            },
            Row {
                name: "a failure at a threshold of one read before a reset",
                thresholds: (1, 1),
                before: |_| {},
                record: Record::Failure,
                between: |cb| cb.reset(),
                state: CircuitState::Open,
                failures: 1,
                successes: 0,
            },
            Row {
                name: "a failure at a threshold of one read on an open circuit before a reset",
                thresholds: (1, 1),
                before: |cb| fail(cb, 1),
                record: Record::Failure,
                between: |cb| cb.reset(),
                state: CircuitState::Open,
                failures: 1,
                successes: 0,
            },
            Row {
                name: "a closed-only failure read before a reset and a fresh failure",
                thresholds: (2, 1),
                before: |_| {},
                record: Record::ClosedFailure,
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
                record: Record::ClosedFailure,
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
                record: Record::Failure,
                between: |cb| cb.reset(),
                state: CircuitState::Closed,
                failures: 1,
                successes: 0,
            },
            Row {
                name: "a failure read before a trip, a trial and a close",
                thresholds: (2, 1),
                before: |cb| fail(cb, 1),
                record: Record::Failure,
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
                record: Record::Failure,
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
                record: Record::Failure,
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
                record: Record::Success,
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
                record: Record::Success,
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
                record: Record::Success,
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
                before: |cb| fail(cb, 1),
                record: Record::Timeout,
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
                record: Record::ClearStreak,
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
            (row.between)(&cb);
            match row.record {
                Record::Failure => cb.record_failure(),
                Record::Success => cb.record_success(),
                Record::ClosedFailure => {
                    cb.record_outcome_while_closed(false);
                }
                Record::Timeout => {
                    // A routing read that loaded the first opening past its
                    // timeout, deciding under the lock after the reopen.
                    cb.put_on_trial_at_timeout();
                }
                Record::ClearStreak => cb.clear_failure_streak(),
            }
            let circuit = *cb.circuit.lock();
            assert_eq!(
                (circuit.state, circuit.failures, circuit.trial_successes),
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

    /// The window and the timeout are measured on full-width times: a gap
    /// longer than 2^30 ms reads as itself.
    #[test]
    fn a_gap_of_any_length_reads_as_itself() {
        let config = CircuitBreakerConfig {
            failure_threshold: 2,
            timeout_duration: Duration::from_millis(1 << 30),
            window_duration: Duration::from_secs(60),
            ..Default::default()
        };
        let gap = (1 << 30) + 176;
        let mut circuit = Circuit::new(0);
        circuit.fail(&config, 1);
        circuit.fail(&config, 1 + gap);
        assert_eq!((circuit.state, circuit.failures), (CircuitState::Closed, 1));
        circuit.fail(&config, 2 + gap);
        assert_eq!(circuit.state, CircuitState::Open);
        let opened = 2 + gap;
        let timeout = config.timeout_duration;
        assert!(!circuit.timed_out(timeout, opened + (1 << 30) - 1));
        assert!(circuit.timed_out(timeout, opened + (1 << 30)));
        assert!(circuit.timed_out(timeout, opened + (1 << 31) + 5));
    }

    /// A record's count gauges carry the circuit as it is when they are
    /// written, also when a change lands between the record and the write.
    #[test]
    fn a_records_count_gauges_carry_the_circuit_as_it_is_when_written() {
        use crate::test_support::render_with_recorder;

        struct GaugeRow {
            name: &'static str,
            failure_threshold: u32,
            success: bool,
            between: fn(&CircuitBreaker),
            failures: u32,
            successes: u32,
        }
        let rows = [
            GaugeRow {
                name: "a failure at a threshold of one, then a reset",
                failure_threshold: 1,
                success: false,
                between: |cb| cb.reset(),
                failures: 0,
                successes: 0,
            },
            GaugeRow {
                name: "a success, then a reset",
                failure_threshold: 5,
                success: true,
                between: |cb| cb.reset(),
                failures: 0,
                successes: 0,
            },
            GaugeRow {
                name: "a success, then a failure",
                failure_threshold: 5,
                success: true,
                between: |cb| fail(cb, 1),
                failures: 1,
                successes: 0,
            },
        ];
        for row in rows {
            let rendered = render_with_recorder(|| {
                let config = CircuitBreakerConfig {
                    failure_threshold: row.failure_threshold,
                    ..Default::default()
                };
                let cb = CircuitBreaker::with_config_and_label(config, "http://w1".to_string());
                // `record_outcome` split where a change can land.
                if row.success {
                    cb.record_success();
                } else {
                    cb.record_failure();
                }
                (row.between)(&cb);
                cb.publish_counts(Some(row.success));
            });
            for (gauge, value) in [
                ("smg_worker_cb_consecutive_failures", row.failures),
                ("smg_worker_cb_consecutive_successes", row.successes),
            ] {
                let series = format!("{gauge}{{worker=\"http://w1\"}} {value}");
                assert!(
                    rendered.lines().any(|line| line == series),
                    "{}: {series} missing",
                    row.name
                );
            }
        }
    }
}
