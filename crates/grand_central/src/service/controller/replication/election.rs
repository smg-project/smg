//! Readiness, the state gauge and the `Leader` call check the [`Fence`] at the instant they answer:
//! a role sent by message can be stale. Close the fence before attempting release so two fences
//! cannot be open for one lease.

use std::{
    fmt, io,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        mpsc, Arc, Weak,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use tokio::sync::{
    oneshot::{self, error::TryRecvError},
    watch,
};
use tracing::{debug, info, warn};

#[cfg(feature = "kubernetes")]
use crate::service::elector::KubernetesLease;
use crate::{
    service::{
        elector::{
            term_said, ElectError, ElectionSettings, Elector, Fence, FileLease, Pace, Take,
            TickOutcome, TERMS_FROM, TERM_CEILING,
        },
        replication::{Log, NotLeading},
    },
    store::MemoryStore,
    tracking::lease::LeaseId,
};

/// After this many failed attempts at shutdown, let the lease expire.
const RELEASE_ATTEMPTS: u32 = 3;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum LeasePlace {
    #[default]
    Process,
    File(PathBuf),
    #[cfg(feature = "kubernetes")]
    Kubernetes {
        namespace: Option<String>,
        name: String,
    },
}

impl LeasePlace {
    pub(in crate::service::controller) fn is_shared(&self) -> bool {
        !matches!(self, Self::Process)
    }
}

impl fmt::Display for LeasePlace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Process => f.write_str("this process (one replica)"),
            Self::File(path) => write!(f, "file {}", path.display()),
            #[cfg(feature = "kubernetes")]
            Self::Kubernetes { namespace, name } => match namespace {
                Some(namespace) => write!(f, "Lease {namespace}/{name}"),
                None => write!(f, "Lease {name}"),
            },
        }
    }
}

/// How a replica elects its leader; the default is a lone replica that elects itself
/// ([`LeasePlace::Process`]).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct ElectionConfig {
    pub lease: LeasePlace,
    pub settings: ElectionSettings,
    pub advertise: Option<String>,
    /// Highest term saved before a restore or a switch to one controller. The binary reads
    /// `SMG_GRAND_CENTRAL_LAST_SHARED_TERM`. A lone controller's clock must pass this term.
    pub last_shared_term: Option<u64>,
}

pub(crate) fn identity(controller_id: &str, address: Option<&str>) -> String {
    match address {
        Some(address) => format!("{controller_id}@{address}"),
        None => controller_id.to_owned(),
    }
}

fn split_identity(identity: &str) -> (&str, &str) {
    identity.split_once('@').unwrap_or((identity, ""))
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LeaseError {
    #[error("the lease file's directory {}: {source}", .directory.display())]
    Directory {
        directory: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the lease file's directory {} is not a directory", .0.display())]
    NotADirectory(PathBuf),
    #[error("the Lease's client: {0}")]
    Client(String),
    #[error(transparent)]
    Elector(#[from] ElectError),
    #[error("the wall clock reads before {TERMS_FROM_DATE}, the date controller terms count from")]
    ClockBeforeTerms,
    #[error(
        "the wall clock gives start term {0}, past the last term a lease id holds ({last}): this build cannot start",
        last = TERM_CEILING - 1
    )]
    ClockPastLastTerm(u64),
    #[error(
        "the last shared term must be at most {last} to leave a 31-bit successor",
        last = TERM_CEILING - 2
    )]
    InvalidSharedTerm,
    #[error("the clock term {term} must pass the last shared term {last} before starting alone")]
    ClockBehindLease { term: u64, last: u64 },
}

const TERMS_FROM_DATE: &str = "2026-01-01T00:00:00Z";

fn start_term(at: SystemTime, election: &ElectionConfig) -> Result<u64, LeaseError> {
    let term = at
        .duration_since(UNIX_EPOCH + TERMS_FROM)
        .map_err(|_| LeaseError::ClockBeforeTerms)?
        .as_secs();
    if term >= TERM_CEILING {
        return Err(LeaseError::ClockPastLastTerm(term));
    }
    if let Some(last) = election.last_shared_term {
        term_said(Some(last)).map_err(|_| LeaseError::InvalidSharedTerm)?;
        if election.lease.is_shared() {
            return Ok(term.max(last + 1));
        }
        if term <= last {
            return Err(LeaseError::ClockBehindLease { term, last });
        }
    }
    Ok(term)
}

/// Open the lease before listeners serve so a missing backend can prevent startup.
pub(crate) async fn elector(
    election: &ElectionConfig,
    identity: String,
) -> Result<Elector, LeaseError> {
    let mut elector = opened(election, identity).await?;
    let start = start_term(SystemTime::now(), election)?;
    elector.starts_at(start, SystemTime::now)?;
    Ok(elector)
}

async fn opened(election: &ElectionConfig, identity: String) -> Result<Elector, LeaseError> {
    match &election.lease {
        LeasePlace::Process => Ok(Elector::alone(identity, election.settings)?),
        LeasePlace::File(path) => {
            let directory = match path.parent() {
                Some(directory) if !directory.as_os_str().is_empty() => directory,
                _ => Path::new("."),
            };
            let metadata =
                tokio::fs::metadata(directory)
                    .await
                    .map_err(|source| LeaseError::Directory {
                        directory: directory.to_owned(),
                        source,
                    })?;
            if !metadata.is_dir() {
                return Err(LeaseError::NotADirectory(directory.to_owned()));
            }
            Ok(Elector::on_file(
                FileLease::new(path),
                identity,
                election.settings,
            )?)
        }
        #[cfg(feature = "kubernetes")]
        LeasePlace::Kubernetes { namespace, name } => {
            let inferred = kube::Config::infer()
                .await
                .map_err(|error| LeaseError::Client(error.to_string()))?;
            let backend = kubernetes_lease(
                inferred,
                namespace.as_deref(),
                name,
                election.settings.renew_deadline,
            )?;
            Ok(Elector::new(
                Box::new(backend),
                identity,
                election.settings,
            )?)
        }
    }
}

#[cfg(feature = "kubernetes")]
fn kubernetes_lease(
    inferred: kube::Config,
    namespace: Option<&str>,
    name: &str,
    deadline: Duration,
) -> Result<KubernetesLease, LeaseError> {
    let namespace = namespace.map_or_else(|| inferred.default_namespace.clone(), str::to_owned);
    let client = kube::Client::try_from(lease_config(inferred, deadline))
        .map_err(|error| LeaseError::Client(error.to_string()))?;
    Ok(KubernetesLease::new(
        client,
        &namespace,
        name,
        tokio::runtime::Handle::current(),
    ))
}

/// Limit each timeout to the renew deadline so a stalled call cannot outlive the fence; client
/// retries on 429, 503 or 504 could exceed that bound.
#[cfg(feature = "kubernetes")]
fn lease_config(mut inferred: kube::Config, deadline: Duration) -> kube::Config {
    inferred.connect_timeout = Some(deadline);
    inferred.read_timeout = Some(deadline);
    inferred.write_timeout = Some(deadline);
    inferred.default_retry = false;
    inferred
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ElectionObservation {
    /// Holder [`identity`], empty on a free lease, a failed step, `Waiting` or a record below
    /// `term`. Never pair a holder with a term no lease write stored for it.
    pub(crate) holder: String,
    pub(crate) term: u64,
    pub(crate) looked: bool,
    pub(crate) takeovers: [u64; 2],
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum FailedStep {
    Renew,
    RenewLate,
    Take,
}

impl FailedStep {
    /// The `kind` label of each step, in the order of [`StepFailures::read`].
    pub(crate) const KINDS: [&str; 3] = ["renew", "renew_late", "take"];
}

#[derive(Debug, Default)]
pub(crate) struct StepFailures([AtomicU64; FailedStep::KINDS.len()]);

impl StepFailures {
    fn count(&self, step: FailedStep) {
        self.0[step as usize].fetch_add(1, Relaxed);
    }

    pub(crate) fn read(&self) -> [u64; FailedStep::KINDS.len()] {
        self.0.each_ref().map(|count| count.load(Relaxed))
    }
}

pub(crate) struct Leader {
    pub(crate) controller_id: String,
    pub(crate) address: String,
    pub(crate) term: u64,
    pub(crate) is_leader: bool,
}

pub(crate) enum NotLed {
    Elsewhere {
        holder: String,
    },
    /// The fence shows a term the store's log does not lead.
    Store(NotLeading),
}

#[derive(Clone, Debug)]
pub(crate) struct Leadership {
    controller_id: String,
    address: String,
    identity: String,
    fence: Arc<Fence>,
    standing: watch::Receiver<ElectionObservation>,
    log: Arc<Log>,
}

impl Leadership {
    pub(crate) fn new(
        controller_id: String,
        address: String,
        elector: &Elector,
        standing: watch::Receiver<ElectionObservation>,
        log: Arc<Log>,
    ) -> Self {
        Self {
            controller_id,
            address,
            identity: elector.identity().to_owned(),
            fence: elector.fence(),
            standing,
            log,
        }
    }

    pub(crate) fn leading(&self, now: Instant) -> Option<u64> {
        self.fence.leader_term(now)
    }

    /// End the borrow of `standing` before reading the fence.
    pub(crate) fn known_term(&self) -> u64 {
        let seen = self.standing.borrow().term;
        self.highest(seen)
    }

    fn highest(&self, seen: u64) -> u64 {
        seen.max(self.fence.term())
    }

    pub(crate) fn leader(&self, now: Instant) -> Leader {
        match self.leading(now) {
            Some(term) => Leader {
                controller_id: self.controller_id.clone(),
                address: self.address.clone(),
                term,
                is_leader: true,
            },
            None => self.leader_elsewhere(),
        }
    }

    pub(crate) fn leader_elsewhere(&self) -> Leader {
        let standing = self.standing.borrow();
        let term = self.highest(standing.term);
        let (controller_id, address) = if standing.holder.is_empty()
            || standing.holder == self.identity
            || term > standing.term
        {
            (String::new(), String::new())
        } else {
            let (id, address) = split_identity(&standing.holder);
            (id.to_owned(), address.to_owned())
        };
        Leader {
            controller_id,
            address,
            term,
            is_leader: false,
        }
    }

    pub(crate) fn led(&self, now: Instant) -> Result<u64, NotLed> {
        match self.leading(now) {
            Some(term) => match self.log.leads(term) {
                Ok(()) => Ok(term),
                Err(refused) => Err(NotLed::Store(refused)),
            },
            None => Err(NotLed::Elsewhere {
                holder: self.leader(now).address,
            }),
        }
    }

    pub(crate) fn steps(&self) -> watch::Receiver<ElectionObservation> {
        self.standing.clone()
    }

    pub(crate) fn identity(&self) -> &str {
        &self.identity
    }

    pub(crate) fn fence(&self) -> Arc<Fence> {
        Arc::clone(&self.fence)
    }
}

enum Word {
    Stop,
    StepDown(Option<u64>),
    HandOver(u64, Option<oneshot::Sender<()>>),
    Named(bool, u64, Take),
}

/// Only this handle keeps the channel open between sends. Dropping it lets the loop exit
/// without a stop even if the service still holds a notifier.
pub(crate) struct Running {
    words: Arc<mpsc::Sender<Word>>,
    floor_clock: Option<Pace>,
    end: Option<oneshot::Receiver<()>>,
    failures: Arc<StepFailures>,
}

impl Running {
    pub(crate) fn stop(&self) {
        let _ = self.words.send(Word::Stop);
    }

    pub(crate) fn door(&self) -> ElectionNotifier {
        ElectionNotifier {
            words: Arc::downgrade(&self.words),
            floor_clock: self.floor_clock.clone(),
        }
    }

    pub(crate) fn failed_steps(&self) -> Arc<StepFailures> {
        Arc::clone(&self.failures)
    }

    pub(crate) async fn ended(&mut self) {
        if let Some(end) = self.end.as_mut() {
            // If cleanup itself panics, dropping the sender also signals the end.
            let _ = end.await;
            self.end = None;
        }
    }
}

#[derive(Clone)]
pub(crate) struct ElectionNotifier {
    words: Weak<mpsc::Sender<Word>>,
    floor_clock: Option<Pace>,
}

impl ElectionNotifier {
    /// On a lone controller or Kubernetes, return a retry time without asking the leader to leave
    /// if the floor's successor is ahead of the clock: with no second term record, losing the lease
    /// could let a take reuse a term.
    pub(crate) fn saw(&self, above: u64) -> Result<FloorDelivery, ElectError> {
        term_said(Some(above))?;
        let retry_second = above + 1;
        if self
            .floor_clock
            .as_ref()
            .is_some_and(|clock| clock.until(retry_second).is_some())
        {
            return Ok(FloorDelivery::Ahead { retry_second });
        }
        let sent = self
            .words
            .upgrade()
            .is_some_and(|words| words.send(Word::StepDown(Some(above))).is_ok());
        Ok(if sent {
            FloorDelivery::Sent
        } else {
            FloorDelivery::Stopped
        })
    }

    pub(crate) fn hand_over(&self, under: u64) {
        if let Some(words) = self.words.upgrade() {
            let _ = words.send(Word::HandOver(under, None));
        }
    }

    pub(crate) fn hand_over_told(&self, under: u64, left: oneshot::Sender<()>) {
        if let Some(words) = self.words.upgrade() {
            let _ = words.send(Word::HandOver(under, Some(left)));
        }
    }

    pub(crate) fn named(&self, own: bool, under: u64, take: Take) {
        if let Some(words) = self.words.upgrade() {
            let _ = words.send(Word::Named(own, under, take));
        }
    }
}

#[derive(Debug)]
pub(crate) enum FloorDelivery {
    Sent,
    Ahead { retry_second: u64 },
    Stopped,
}

#[cfg(test)]
pub(crate) fn start(
    elector: Elector,
    store: Arc<MemoryStore>,
    standing: watch::Sender<ElectionObservation>,
) -> io::Result<Running> {
    start_logged(elector, store, None, standing)
}

pub(crate) fn start_logged(
    mut elector: Elector,
    store: Arc<MemoryStore>,
    log: Option<Arc<Log>>,
    standing: watch::Sender<ElectionObservation>,
) -> io::Result<Running> {
    let (words, heard) = mpsc::channel();
    let (end, ended) = oneshot::channel();
    let floor_clock = elector.begin_serving().map_err(io::Error::other)?;
    let failures = Arc::new(StepFailures::default());
    let counted = Arc::clone(&failures);
    thread::Builder::new()
        .name("election".to_owned())
        .spawn(move || {
            let result = catch_unwind(AssertUnwindSafe(|| {
                run_loop(
                    &mut elector,
                    &store,
                    log.as_deref(),
                    &standing,
                    &heard,
                    &counted,
                )
            }));
            // Cleanup after unwind is safe. Release closes the fence before I/O, a stale
            // held record only fails the compare-and-swap, and the elector's locks do not poison.
            give_up(&mut elector, &counted);
            let term = elector.fence().term();
            if term > 0 {
                lead_left(&store, term);
            }
            let failure = match result {
                Ok(seen) => {
                    publish_end(&elector, &standing, seen);
                    None
                }
                Err(failure) => Some(failure),
            };
            let _ = end.send(());
            if let Some(failure) = failure {
                resume_unwind(failure);
            }
        })?;
    Ok(Running {
        words: Arc::new(words),
        floor_clock,
        end: Some(ended),
        failures,
    })
}

#[derive(Default)]
struct LeaseCleanup {
    cleared_through: u64,
    pending: Option<oneshot::Receiver<bool>>,
}

impl LeaseCleanup {
    fn ready(&mut self, elector: &Elector, store: &Arc<MemoryStore>) -> bool {
        if elector.is_holder() || store.led() <= self.cleared_through {
            return true;
        }
        if elector.is_alone() {
            return store.restores_idle();
        }
        if let Some(pending) = &mut self.pending {
            match pending.try_recv() {
                Err(TryRecvError::Empty) => return false,
                Ok(true) => {
                    self.cleared_through = store.led();
                    self.pending = None;
                    return true;
                }
                Ok(false) => {}
                Err(TryRecvError::Closed) => {
                    warn!("request lease cleanup stopped before it finished");
                }
            }
        }
        let store = Arc::clone(store);
        let (done, result) = oneshot::channel();
        let started = thread::Builder::new()
            .name("release-request-leases".to_owned())
            .spawn(move || {
                let cleared = store.finish_term(|| done.is_closed());
                let _ = done.send(cleared);
            });
        match started {
            Ok(_) => self.pending = Some(result),
            Err(error) => {
                self.pending = None;
                warn!(%error, "could not start request lease cleanup");
            }
        }
        false
    }
}

fn run_loop(
    elector: &mut Elector,
    store: &Arc<MemoryStore>,
    log: Option<&Log>,
    standing: &watch::Sender<ElectionObservation>,
    words: &mpsc::Receiver<Word>,
    failures: &StepFailures,
) -> ElectionObservation {
    let period = elector.settings().renew_period;
    let deadline = elector.settings().renew_deadline;
    let mut cleanup = LeaseCleanup::default();
    let mut seen = ElectionObservation::default();
    let mut following = String::new();
    let mut streak = Streak::default();
    let mut leading = false;
    let mut failing = false;
    let mut fallen = false;
    let mut stamped: Option<Instant> = None;
    let mut late = false;
    loop {
        let ready = cleanup.ready(elector, store);
        // Schedule renewals from the step's start to preserve the fence margin.
        let began = Instant::now();
        let held = elector.is_holder();
        let ticked = elector.tick_with_readiness(began, ready, |term, take, synced| {
            let started = taken(store, term, synced);
            if started {
                if let Some(log) = log {
                    log.note_take(term, None, take.clone());
                }
            }
            started
        });
        // Before naming a holder, count our own term and every record read, even
        // if the step later failed. A restored file or replaced Lease can lose history.
        seen.term = seen.term.max(elector.highest_term());
        let mut again = false;
        match ticked {
            Ok(tick) => {
                failing = false;
                seen.looked |= elector.clock_wait().is_none();
                match &tick {
                    TickOutcome::Acquired { .. } => {
                        stamped = Some(began);
                        late = false;
                        if let Some(synced) = elector.took_over() {
                            seen.takeovers[usize::from(synced)] += 1;
                        }
                    }
                    TickOutcome::Renewed { .. } => {
                        let since = stamped.map(|last| last.elapsed());
                        let closed = since.is_some_and(|since| since > deadline);
                        if closed {
                            failures.count(FailedStep::RenewLate);
                        }
                        if closed && !late {
                            warn!(
                                identity = elector.identity(),
                                since_last_renewal = ?since.unwrap_or_default(),
                                "a renewal landed on a fence that had closed; nobody leads from the renew deadline until a renewal under the deadline lands"
                            );
                        }
                        late = closed;
                        stamped = Some(began);
                    }
                    TickOutcome::Lost { term, .. } => {
                        stamped = None;
                        late = false;
                        lead_left(store, *term);
                    }
                    _ => {
                        stamped = None;
                        late = false;
                        if held && !elector.is_holder() {
                            let term = elector.fence().term();
                            if term > 0 {
                                lead_left(store, term);
                            }
                        }
                    }
                }
                // Loss to an empty holder can mean release or erasure.
                // Leave the distinction to the next step.
                let nobody = match &tick {
                    TickOutcome::Gone { .. } => true,
                    TickOutcome::Lost { holder, .. } => holder.is_empty(),
                    TickOutcome::Waiting { .. } => true,
                    _ => false,
                };
                let named = if nobody { None } else { elector.observed() };
                match named {
                    Some(record) if record.term < seen.term => {
                        if !fallen {
                            warn!(
                                identity = elector.identity(),
                                term = record.term,
                                highest = seen.term,
                                "the lease's term is under the highest this replica saw or was told; nobody is named until it is back"
                            );
                        }
                        fallen = true;
                        seen.holder.clear();
                    }
                    Some(record) => {
                        fallen = false;
                        seen.holder.clone_from(&record.holder);
                    }
                    None => seen.holder.clear(),
                }
                let followed = report(
                    elector,
                    &tick,
                    store,
                    &mut following,
                    &mut streak,
                    &mut leading,
                );
                if let (Some(followed), TickOutcome::Acquired { term }) = (followed, &tick) {
                    // If a higher term fits, leave before publishing so the standing never names
                    // this take as leader; at equality pass no term, as a holder told its own term
                    // stays.
                    let above = (followed > *term).then_some(followed);
                    // Even at equality, keep the lease with a closed fence if no successor fits.
                    let left = match term_said(Some(followed)) {
                        Ok(()) => leaves(elector, store, above, &mut leading, &mut seen, failures),
                        Err(_) => None,
                    };
                    match left {
                        Some(left) => again = left.alone,
                        None => warn!(
                            identity = elector.identity(),
                            term,
                            followed,
                            "the election refused the term the log followed: this replica keeps the lease and leads nothing until a later take"
                        ),
                    }
                }
            }
            Err(error) => {
                failures.count(if held {
                    FailedStep::Renew
                } else {
                    FailedStep::Take
                });
                if !failing {
                    warn!(
                        identity = elector.identity(),
                        %error,
                        "an election step failed; the fence closes at the renew deadline unless a later step lands"
                    );
                }
                failing = true;
                seen.holder.clear();
            }
        }
        standing.send_replace(seen.clone());
        let mut next = if again {
            began
        } else if !ready && elector.is_alone() {
            began + Duration::from_millis(1)
        } else if let Some((_, left)) = elector.clock_wait() {
            began + period.min(left)
        } else {
            began + period
        };
        let mut named = false;
        let stop = loop {
            let wait = next.saturating_duration_since(Instant::now());
            let (above, told) = match words.recv_timeout(wait) {
                Err(mpsc::RecvTimeoutError::Timeout) => break false,
                Ok(Word::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => break true,
                Ok(Word::StepDown(above)) => (above, None),
                Ok(Word::HandOver(under, told)) if holds_under(elector, under) => {
                    (None, told.filter(|_| elector.names_a_successor()))
                }
                Ok(Word::HandOver(under, _)) => {
                    debug!(
                        identity = elector.identity(),
                        under,
                        "a planned hand-over of a term this replica no longer holds the lease under is dropped"
                    );
                    continue;
                }
                Ok(Word::Named(..)) if elector.is_holder() || named => continue,
                Ok(Word::Named(true, under, take)) => {
                    elector.named_successor_under(under, &take);
                    info!(
                        identity = elector.identity(),
                        under,
                        "the leader that left named this replica its successor; its step follows at once"
                    );
                    named = true;
                    next = began;
                    continue;
                }
                Ok(Word::Named(false, under, take)) => {
                    elector.named_under(under, &take);
                    info!(
                        identity = elector.identity(),
                        "the leader that left named another replica its successor; this replica's next step waits one renew period"
                    );
                    named = true;
                    next = Instant::now() + period;
                    continue;
                }
            };
            let Some(left) = leaves(elector, store, above, &mut leading, &mut seen, failures)
            else {
                continue;
            };
            if left.moved {
                standing.send_replace(seen.clone());
            }
            if let Some(told) = told {
                let _ = told.send(());
            }
            if left.alone {
                next = began;
            }
        };
        if stop {
            break;
        }
    }
    seen
}

fn publish_end(
    elector: &Elector,
    standing: &watch::Sender<ElectionObservation>,
    mut seen: ElectionObservation,
) {
    seen.holder.clear();
    // Release may have reread the lease and raised the highest known term.
    seen.term = seen.term.max(elector.highest_term());
    standing.send_replace(seen);
}

#[derive(Clone, Copy, Default, Eq, PartialEq)]
enum Streak {
    #[default]
    None,
    Gone,
    Waiting,
    Clock(u64),
    Unsynced,
}

/// Call [`MemoryStore::lead_taken`] and let go of the engine's tickets before raising the term, so
/// no ticket asked under the new term is let go; raise the term before stamping the fence so the
/// log rejects the old leader's snapshots and events. Returns false if the log already followed
/// this term or higher.
pub(crate) fn taken(store: &MemoryStore, term: u64, synced: bool) -> bool {
    store.lead_taken(term, synced);
    store.with_snapshot(|world| world.front().lead_taken(term << LeaseId::MINTED_UNDER));
    store.set_term(term);
    store.followed().is_none()
}

fn lead_left(store: &MemoryStore, term: u64) {
    store.with_snapshot(|world| world.front().lead_left(term));
}

fn report(
    elector: &Elector,
    tick: &TickOutcome,
    store: &MemoryStore,
    following: &mut String,
    streak: &mut Streak,
    leading: &mut bool,
) -> Option<u64> {
    let clock_wait = elector.clock_wait();
    let retaking = matches!(tick, TickOutcome::Waiting { term } if *term != 0);
    let now = match clock_wait {
        Some((term, _)) if *streak == Streak::Clock(term) => *streak,
        Some((next_term, wait)) if retaking || wait > Duration::from_secs(1) => {
            warn!(
                identity = elector.identity(),
                next_term,
                ?wait,
                "waiting for the clock before leading"
            );
            Streak::Clock(next_term)
        }
        Some(_) => Streak::None,
        None => match tick {
            TickOutcome::Gone { .. } if elector.waits_out_of_sync() => Streak::Unsynced,
            TickOutcome::Gone { .. } => Streak::Gone,
            TickOutcome::Waiting { .. } => Streak::Waiting,
            _ => Streak::None,
        },
    };
    let was = std::mem::replace(streak, now);
    let mut followed = None;
    match tick {
        TickOutcome::Acquired { term } => {
            following.clear();
            followed = store.followed();
            if let Some(followed) = followed {
                warn!(
                    identity = elector.identity(),
                    term,
                    followed,
                    "the take started no term in the log: the log followed a term at or above it, so another replica led that term"
                );
            }
        }
        TickOutcome::Lost { term, holder } => {
            warn!(
                identity = elector.identity(),
                term,
                holder = holder.as_str(),
                "the lease moved; the fence is closed"
            );
        }
        TickOutcome::Following { holder, term } => {
            if following != holder {
                following.clone_from(holder);
                info!(
                    identity = elector.identity(),
                    holder = holder.as_str(),
                    term,
                    "following"
                );
            }
        }
        TickOutcome::Gone { term } => {
            following.clear();
            if *streak == Streak::Unsynced {
                if was != Streak::Unsynced {
                    info!(
                        identity = elector.identity(),
                        term,
                        "the lease is released and this replica is not synced with its leader; it takes the lease two renew periods later than a synced standby would, unless one takes it first"
                    );
                }
            } else if was != Streak::Gone {
                warn!(
                    identity = elector.identity(),
                    term,
                    "the lease's record is gone or names no holder; nobody is named and it is taken after that record's duration"
                );
            }
        }
        TickOutcome::Waiting { term } => {
            following.clear();
            if now == Streak::Waiting && now != was {
                info!(
                    identity = elector.identity(),
                    term, "the lease stands free and this replica waits its turn"
                );
            }
        }
        TickOutcome::Renewed { .. } | TickOutcome::Raced => {
            debug!(identity = elector.identity(), ?tick, "election step");
        }
    }
    match tick {
        // Renewals cannot open a lead for a term the log did not start.
        TickOutcome::Acquired { .. } if followed.is_some() => {}
        TickOutcome::Acquired { term } | TickOutcome::Renewed { term } => {
            if !*leading {
                let at = Instant::now();
                *leading = elector.fence().leader_term(at).is_some();
                if *leading {
                    // Start the unproven list's time limit only at the first opening,
                    // when this replica can first write a row.
                    store.lead_opened(at);
                    info!(
                        identity = elector.identity(),
                        term,
                        took_unsynced = elector.took_unsynced(),
                        "leading"
                    );
                } else if matches!(tick, TickOutcome::Acquired { .. }) && elector.waits_to_lead() {
                    info!(
                        identity = elector.identity(),
                        term,
                        "took a lease with no holder to wait for; leading one renew deadline after the take"
                    );
                } else if matches!(tick, TickOutcome::Acquired { .. }) {
                    warn!(
                        identity = elector.identity(),
                        term,
                        "took the lease by a write that returned past the renew deadline; nobody leads until a renewal under the deadline lands"
                    );
                }
            }
        }
        _ => *leading = false,
    }
    followed
}

#[derive(Clone, Copy)]
struct Left {
    moved: bool,
    alone: bool,
}

fn leaves(
    elector: &mut Elector,
    store: &MemoryStore,
    above: Option<u64>,
    leading: &mut bool,
    seen: &mut ElectionObservation,
    failures: &StepFailures,
) -> Option<Left> {
    let was_holder = elector.is_holder();
    let left = step_down(elector, above, failures)?;
    let lost = was_holder && !elector.is_holder();
    if left || lost {
        *leading = false;
        lead_left(store, elector.fence().term());
    }
    let highest = elector.highest_term();
    let moved = left || lost || highest > seen.term;
    if moved {
        seen.holder.clear();
        seen.term = seen.term.max(highest);
    }
    Some(Left {
        moved,
        alone: left && elector.is_alone(),
    })
}

fn holds_under(elector: &Elector, under: u64) -> bool {
    elector.is_holder() && elector.fence().term() == under
}

/// `Some(false)` means no leave; `Some(true)` includes a holder's failed release. A term with no
/// successor yields `None` uncounted.
fn step_down(elector: &mut Elector, above: Option<u64>, failures: &StepFailures) -> Option<bool> {
    if let Err(error) = term_said(above) {
        warn!(
            identity = elector.identity(),
            above,
            %error,
            "a word to leave said a term that leaves none to take; the word is refused"
        );
        return None;
    }
    match elector.step_down(above, Instant::now()) {
        Ok(true) => {
            if elector.is_alone() {
                info!(
                    identity = elector.identity(),
                    above,
                    "stepped down; the lease is released and this replica, alone over its lease, tries again at its next step"
                );
            } else {
                info!(
                    identity = elector.identity(),
                    above,
                    "stepped down; the lease is released and this replica takes nothing for one lease duration"
                );
            }
            Some(true)
        }
        Ok(false) => Some(false),
        Err(error) if elector.is_holder() => {
            failures.count(FailedStep::Renew);
            warn!(
                identity = elector.identity(),
                above,
                %error,
                "stepped down; the release failed and is tried again at the next step"
            );
            Some(true)
        }
        Err(error) => {
            failures.count(FailedStep::Take);
            warn!(
                identity = elector.identity(),
                above,
                %error,
                "a term said over a released lease was counted and not written; a take below it is left again at its gateway's word"
            );
            Some(false)
        }
    }
}

fn give_up(elector: &mut Elector, failures: &StepFailures) {
    let period = elector.settings().renew_period;
    // The lease may have moved since the last step. A previous release may also have
    // landed despite a lost reply, allowing another candidate to take the lease.
    let held = elector.is_holder().then(|| elector.fence().term());
    for attempt in 1..=RELEASE_ATTEMPTS {
        let began = Instant::now();
        match elector.release() {
            Ok(true) => {
                info!(identity = elector.identity(), "the lease is released");
                return;
            }
            Ok(false) => {
                if let Some(term) = held {
                    warn!(
                        identity = elector.identity(),
                        term, "the lease moved; the fence is closed"
                    );
                }
                return;
            }
            Err(error) => {
                failures.count(FailedStep::Renew);
                warn!(identity = elector.identity(), attempt, %error, "the release failed");
            }
        }
        if attempt < RELEASE_ATTEMPTS {
            thread::sleep(period.saturating_sub(began.elapsed()));
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/service/controller/replication/election/tests/mod.rs"]
pub(in crate::service::controller) mod tests;
