//! On a replica, one number must never identify two documents. Keep store entry outside [`holding`]
//! because a panic there may leave a partial write.

#[cfg(feature = "controller")]
use std::collections::VecDeque;
use std::{
    any::Any,
    fmt,
    fs::File,
    panic::{self, AssertUnwindSafe},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::SystemTime,
};

use parking_lot::Mutex;
#[cfg(feature = "controller")]
use parking_lot::MutexGuard;
use tracing::{info, warn};

#[cfg(any(test, feature = "controller"))]
use super::spec_store::StoreRefused;
use super::{
    answers::OnFile,
    audit,
    spec_store::{Persisted, SpecStore},
    ApplyCounts, ApplyOutcome, Document, DryRun, EnforceOutcome, EnforceRefused, Format, NeedsRow,
    NotHeld, SpecRejected, Status,
};
#[cfg(feature = "controller")]
use super::{over_bound, Stored};
#[cfg(feature = "controller")]
use crate::{document::spec::Needs, store::Position};
use crate::{
    document::spec::{AppliedSpec, Digest, PolicySpec, SpecError},
    engine::{framework, framework::Engine},
    stages::registry::StageRegistry,
    store::{MemoryStore, StaleGeneration},
};

#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(feature = "controller"),
    expect(
        dead_code,
        reason = "Hosts without a spec store do not read its retained documents."
    )
)]
struct Retained {
    persisted: Persisted,
    /// None where this build does not read its document.
    digest: Option<Digest>,
    applied: SystemTime,
    audit: bool,
}

#[cfg(any(test, feature = "controller"))]
enum Unrestored {
    Refused(SpecRejected),
    /// An unreadable file or a refused generation number stops the bind without fallback.
    Halts(SpecRejected),
}

#[cfg(any(test, feature = "controller"))]
impl From<StaleGeneration> for Unrestored {
    fn from(stale: StaleGeneration) -> Self {
        Self::Halts(stale.into())
    }
}

pub(crate) struct Held {
    pub(crate) generation: u64,
    pub(crate) digest: Digest,
    pub(crate) document: Vec<u8>,
    pub(crate) format: Format,
    pub(crate) applied: SystemTime,
    pub(crate) audit: Option<audit::Base>,
}

pub(crate) fn needs_rows(engine: &Engine) -> Vec<NeedsRow> {
    engine
        .needs_rows()
        .into_iter()
        .map(|(model, phase, needs)| NeedsRow {
            model: model.to_owned(),
            phase,
            needs,
        })
        .collect()
}

/// `expected` is the standing digest the caller read. An empty string disables the guard.
fn guard(spec: &AppliedSpec, expected: &str) -> Result<(u64, Option<Digest>), EnforceRefused> {
    let (standing, digest) = (spec.generation(), spec.digest());
    if !expected.is_empty() && digest.is_none_or(|digest| digest.to_string() != expected) {
        return Err(EnforceRefused::Guarded(standing, digest));
    }
    Ok((standing, digest))
}

pub(crate) struct Checked {
    pub(crate) digest: Digest,
    /// The document's generation claim, or zero for an absent or ignored line.
    pub(crate) line: u64,
    /// `None` for an unchanged document, even in another format.
    pub(crate) next: Option<AppliedSpec>,
    pub(crate) audit: Option<audit::Base>,
}

pub(crate) type Validate =
    fn(&PolicySpec, Digest, &StageRegistry, &[&str]) -> Result<AppliedSpec, SpecError>;

#[cfg(feature = "controller")]
pub(crate) type Entered = Box<dyn Fn(&MemoryStore) + Send + Sync>;

#[cfg(feature = "controller")]
type Commit<'a> = &'a mut dyn FnMut() -> Result<bool, StaleGeneration>;
#[cfg(feature = "controller")]
pub(crate) type Preparing =
    Box<dyn Fn(Needs, Commit<'_>) -> Result<bool, StaleGeneration> + Send + Sync>;

/// Under `Claim` and `Next` a missing or zero `generation` requests the next number; other lines
/// ignore it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Line {
    Claim,
    Next,
    Rollback,
    /// Use the host engine's next number because controller numbering restarts with its process.
    #[cfg_attr(
        not(feature = "follower"),
        expect(
            dead_code,
            reason = "Only a host under a controller reads a pushed document."
        )
    )]
    Pushed,
    /// Use the generation from the filename or leader's event. A higher record advances the
    /// number even when the digest matches, so later writes stay above it.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(
            dead_code,
            reason = "Only a spec store's start and a standby read a record."
        )
    )]
    Record(u64),
    /// A read-back digest different from the writer's is a fault.
    Audit(Digest),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Purpose {
    Run,
    Read,
}

const UNLIKE_COMPOSED: &str =
    "an audit's document does not read back as the document that was composed";

fn digested(document: &[u8], format: Format) -> Result<(PolicySpec, Digest), SpecRejected> {
    let spec = format.read(document)?;
    let digest = spec.digest()?;
    Ok((spec, digest))
}

fn check(
    validator: (Validate, &StageRegistry, &[&str]),
    standing: (u64, Option<Digest>),
    document: &[u8],
    format: Format,
    rule: Line,
) -> Result<Checked, SpecRejected> {
    check_keeping(
        validator,
        standing,
        standing.0,
        document,
        format,
        rule,
        Purpose::Run,
    )
    .map(|(checked, _)| checked)
}

/// `taken` is the highest number unavailable for a new generation.
fn check_keeping(
    (validate, catalog, denied_headers): (Validate, &StageRegistry, &[&str]),
    (standing, standing_digest): (u64, Option<Digest>),
    taken: u64,
    document: &[u8],
    format: Format,
    rule: Line,
    purpose: Purpose,
) -> Result<(Checked, PolicySpec), SpecRejected> {
    let (mut spec, digest) = digested(document, format)?;
    // Delay the exhaustion check for an implicit number until a run needs it.
    let next = next_number(taken).ok();
    let minted = next.unwrap_or(taken);
    let line = match rule {
        Line::Record(number) => {
            spec.generation = number;
            0
        }
        Line::Rollback | Line::Pushed => {
            spec.generation = minted;
            0
        }
        Line::Audit(composed) => {
            if digest != composed {
                return Err(SpecRejected::Faulted(UNLIKE_COMPOSED.to_owned()));
            }
            spec.generation = minted;
            0
        }
        Line::Claim | Line::Next => {
            spec.writes_no_audit_profile()?;
            if spec.generation == 0 {
                spec.generation = minted;
                0
            } else {
                spec.generation
            }
        }
    };
    // Validate before testing for no change. The digest omits fields such as `kind`.
    let validated = validate(&spec, digest, catalog, denied_headers)?;
    let audit = audit::based(&spec)?;
    if rule == Line::Next && line != 0 && line != standing && Some(line) != next {
        next_number(taken)?;
        return Err(SpecRejected::NotTheNext {
            offered: line,
            standing,
            next: minted,
        });
    }
    let recorded_above = matches!(rule, Line::Record(number) if number > standing);
    if !recorded_above && (line == 0 || line == standing) {
        if standing_digest == Some(digest) {
            let again = Checked {
                digest,
                line,
                next: None,
                audit,
            };
            return Ok((again, spec));
        }
        if let (true, Some(standing_digest)) = (line != 0, standing_digest) {
            return Err(SpecRejected::ChangedUnderItsLine {
                generation: standing,
                offered: digest,
                standing: standing_digest,
            });
        }
    }
    if line == 0 && !matches!(rule, Line::Record(_)) && purpose == Purpose::Run {
        next_number(taken)?;
    }
    let checked = Checked {
        digest,
        line,
        next: Some(validated),
        audit,
    };
    Ok((checked, spec))
}

fn next_number(taken: u64) -> Result<u64, SpecRejected> {
    taken
        .checked_add(1)
        .ok_or(SpecRejected::NoNumberLeft { taken })
}

/// Keep dry runs and pre-persistence checks in sync with the store's entry rule.
pub(crate) fn above(standing: u64, offered: u64) -> Result<(), StaleGeneration> {
    if offered <= standing {
        return Err(StaleGeneration { standing, offered });
    }
    Ok(())
}

fn fault_text(fault: &(dyn Any + Send)) -> String {
    fault
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| fault.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic with no message".to_owned())
}

pub(super) fn holding<T>(
    pass: impl FnOnce() -> Result<T, SpecRejected>,
) -> Result<T, SpecRejected> {
    panic::catch_unwind(AssertUnwindSafe(pass)).unwrap_or_else(|fault| {
        // Read the message first. `release` catches panics from the payload's destructor.
        let told = fault_text(fault.as_ref());
        framework::release(fault);
        Err(SpecRejected::Faulted(told))
    })
}

fn dry_run_with(
    standing: &AppliedSpec,
    expected: &str,
    pass: impl FnOnce((u64, Option<Digest>)) -> Result<Checked, SpecRejected>,
) -> Result<DryRun, EnforceRefused> {
    let stands = guard(standing, expected)?;
    let mut needs = None;
    let would_run = pass(stands).and_then(|Checked { digest, next, .. }| {
        let before = needs_rows(standing.engine());
        let Some(next) = next else {
            needs = Some((before.clone(), before));
            return Ok((stands.0, digest));
        };
        let offered = next.generation();
        above(stands.0, offered)?;
        needs = Some((before, needs_rows(next.engine())));
        Ok((offered, digest))
    });
    Ok(DryRun {
        standing: stands,
        would_run,
        needs,
    })
}

/// Predicts an apply of `document` against the host's running spec `standing`, as
/// [`DocumentManager::dry_run`] does, with no spec store.
pub fn dry_run_against(
    standing: &AppliedSpec,
    stages: &StageRegistry,
    denied_headers: &[&str],
    expected: &str,
    document: &[u8],
    format: Format,
) -> Result<DryRun, EnforceRefused> {
    let validator: (Validate, &StageRegistry, &[&str]) =
        (AppliedSpec::validate_digested, stages, denied_headers);
    dry_run_with(standing, expected, |stands| {
        holding(|| check(validator, stands, document, format, Line::Claim))
    })
}

/// Even a matching digest needs a new generation if `share: auto` assumed a lone host and `stages`
/// now states a host count.
#[cfg(feature = "follower")]
pub(crate) fn pushed_against(
    standing: &AppliedSpec,
    stages: &StageRegistry,
    denied_headers: &[&str],
    document: &[u8],
    format: Format,
) -> Result<(Option<AppliedSpec>, PolicySpec), SpecRejected> {
    let validator: (Validate, &StageRegistry, &[&str]) =
        (AppliedSpec::validate_digested, stages, denied_headers);
    let admitted = standing.engine().admitted();
    let alone = stages.states_hosts() && admitted.is_some_and(|admitted| admitted.alone());
    let stands = (standing.generation(), standing.digest().filter(|_| !alone));
    let (checked, read) = holding(|| {
        check_keeping(
            validator,
            stands,
            stands.0,
            document,
            format,
            Line::Pushed,
            Purpose::Run,
        )
    })?;
    Ok((checked.next, read))
}

fn publish_local(store: &MemoryStore, spec: AppliedSpec) -> Result<bool, StaleGeneration> {
    store.apply(spec).map(|()| true)
}

fn no_spec_store() -> SpecRejected {
    SpecRejected::Unpersisted("no spec store is bound".to_owned())
}

/// Generation, digest and host requirements. `None` means the document was unchanged.
type Written = (u64, Digest, Option<Vec<NeedsRow>>);

#[cfg(feature = "controller")]
const SEEN_DIGESTS_MAX: usize = 64;

/// Manages one policy source and, for a spec store, owns its directory and rollback history.
pub struct DocumentManager {
    store: Arc<MemoryStore>,
    catalog: Arc<StageRegistry>,
    denied_headers: Vec<String>,
    validate: Validate,
    #[cfg(feature = "controller")]
    preparing: Option<Preparing>,
    #[cfg(feature = "controller")]
    entered: Option<Entered>,
    /// Serializes writers from the standing read through validation, file writes and entry.
    /// Document readers never take this lock.
    applying: Mutex<Option<SpecStore>>,
    /// Held through a bind so a dry run reads the standing generation and source rule together.
    binding: Mutex<()>,
    dir: OnceLock<Arc<File>>,
    /// Ascending by generation; writers hold `applying` at bind and on writes.
    on_file: Mutex<Vec<Retained>>,
    /// Locked across store entry and the swap so readers see matching numbers and bytes
    /// without waiting for validation. Initially `None`.
    held: Mutex<Option<Held>>,
    #[cfg(feature = "controller")]
    seen: Mutex<VecDeque<Digest>>,
    /// Highest number on file at bind, including refusals. Zero without a spec store.
    highest_at_bind: AtomicU64,
    #[cfg(any(test, feature = "controller"))]
    refused_at_bind: OnceLock<Vec<u64>>,
    applied: AtomicU64,
    rejected: AtomicU64,
}

impl DocumentManager {
    pub fn new(
        store: Arc<MemoryStore>,
        catalog: Arc<StageRegistry>,
        denied_headers: Vec<String>,
    ) -> Self {
        Self::validating(
            store,
            catalog,
            denied_headers,
            AppliedSpec::validate_digested,
        )
    }

    pub(crate) fn validating(
        store: Arc<MemoryStore>,
        catalog: Arc<StageRegistry>,
        denied_headers: Vec<String>,
        validate: Validate,
    ) -> Self {
        Self {
            store,
            catalog,
            denied_headers,
            validate,
            #[cfg(feature = "controller")]
            preparing: None,
            #[cfg(feature = "controller")]
            entered: None,
            applying: Mutex::new(None),
            binding: Mutex::new(()),
            dir: OnceLock::new(),
            on_file: Mutex::new(Vec::new()),
            held: Mutex::new(None),
            #[cfg(feature = "controller")]
            seen: Mutex::new(VecDeque::new()),
            highest_at_bind: AtomicU64::new(0),
            #[cfg(any(test, feature = "controller"))]
            refused_at_bind: OnceLock::new(),
            applied: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
        }
    }

    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) fn preparing(mut self, preparing: Preparing) -> Self {
        self.preparing = Some(preparing);
        self
    }

    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) fn telling(mut self, entered: Entered) -> Self {
        self.entered = Some(entered);
        self
    }

    /// Apply a source document at startup or reload unless a spec store is bound.
    pub fn apply(&self, document: Vec<u8>, format: Format) -> Result<ApplyOutcome, SpecRejected> {
        self.apply_where(document, format, |_| None, publish_local)
    }

    /// Neither callback may reenter this manager; even reads such as `status` and `document` can
    /// deadlock on locks held during publication.
    pub fn apply_where(
        &self,
        document: Vec<u8>,
        format: Format,
        unread: impl Fn(u64) -> Option<ApplyOutcome>,
        publish: impl FnOnce(&MemoryStore, AppliedSpec) -> Result<bool, StaleGeneration>,
    ) -> Result<ApplyOutcome, SpecRejected> {
        self.apply_notifying(document, format, unread, publish, |_| {}, |_, _| {})
            .map_err(|rejected| self.reject(rejected))
    }

    pub(crate) fn apply_notifying(
        &self,
        document: Vec<u8>,
        format: Format,
        unread: impl Fn(u64) -> Option<ApplyOutcome>,
        publish: impl FnOnce(&MemoryStore, AppliedSpec) -> Result<bool, StaleGeneration>,
        on_pass: impl FnOnce(Result<&Checked, &SpecRejected>),
        on_standing: impl FnOnce(u64, Digest),
    ) -> Result<ApplyOutcome, SpecRejected> {
        let applying = self.applying.lock();
        if applying.is_some() {
            return Err(SpecRejected::SecondSource);
        }
        let standing = self.standing();
        if let Some(outcome) = unread(standing.0) {
            return Ok(outcome);
        }
        let checked = self.pass(standing, &document, format, Line::Claim);
        on_pass(checked.as_ref());
        let Checked {
            digest,
            next,
            audit,
            ..
        } = checked?;
        let (standing, _) = standing;
        if let Some(outcome) = unread(standing) {
            return Ok(outcome);
        }
        let hold = |generation| Held {
            generation,
            digest,
            document,
            format,
            applied: SystemTime::now(),
            audit,
        };
        let Some(next) = next else {
            // Keep the bytes for reads if the store already runs a document we lack.
            let mut held = self.held.lock();
            if held.as_ref().is_none_or(|held| held.generation != standing) {
                *held = Some(hold(standing));
            }
            on_standing(standing, digest);
            return Ok(ApplyOutcome::Unchanged(standing));
        };
        let generation = next.generation();
        if !self.enter(next, hold(generation), publish, on_standing)? {
            return Ok(ApplyOutcome::Waits(standing));
        }
        drop(applying);
        Ok(ApplyOutcome::Generation(generation))
    }

    /// Callers hold `applying` for all entries; a hook panic leaves the generation in force,
    /// counted and logged.
    fn enter(
        &self,
        next: AppliedSpec,
        kept: Held,
        publish: impl FnOnce(&MemoryStore, AppliedSpec) -> Result<bool, StaleGeneration>,
        on_standing: impl FnOnce(u64, Digest),
    ) -> Result<bool, StaleGeneration> {
        let (generation, digest, format) = (kept.generation, kept.digest, kept.format);
        let bytes = kept.document.len();
        #[cfg(feature = "controller")]
        let (standing, previous) = self.standing();
        #[cfg(feature = "controller")]
        let needs = next.needs();
        let mut run = Some(|| {
            let mut held = self.held.lock();
            if !publish(&self.store, next)? {
                return Ok(false);
            }
            *held = Some(kept);
            on_standing(generation, digest);
            Ok(true)
        });
        let mut commit = || run.take().map_or(Ok(false), |run| run());
        #[cfg(feature = "controller")]
        let published = match &self.preparing {
            Some(preparing) if generation > standing => preparing(needs, &mut commit)?,
            _ => commit()?,
        };
        #[cfg(not(feature = "controller"))]
        let published = commit()?;
        if !published {
            return Ok(false);
        }
        #[cfg(feature = "controller")]
        {
            if let Some(previous) = previous {
                self.record_digest(previous);
            }
            self.record_digest(digest);
        }
        self.applied.fetch_add(1, Ordering::Relaxed);
        info!(
            generation,
            %digest,
            format = format.as_str(),
            bytes,
            "policy spec applied"
        );
        #[cfg(feature = "controller")]
        if let Some(entered) = &self.entered {
            entered(&self.store);
        }
        Ok(true)
    }

    pub(crate) fn pass(
        &self,
        standing: (u64, Option<Digest>),
        document: &[u8],
        format: Format,
        rule: Line,
    ) -> Result<Checked, SpecRejected> {
        self.pass_keeping(standing, document, format, rule, Purpose::Run)
            .map(|(checked, _)| checked)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn look(
        &self,
        standing: (u64, Option<Digest>),
        document: &[u8],
        format: Format,
        rule: Line,
    ) -> Result<Checked, SpecRejected> {
        self.pass_keeping(standing, document, format, rule, Purpose::Read)
            .map(|(checked, _)| checked)
    }

    fn pass_keeping(
        &self,
        standing: (u64, Option<Digest>),
        document: &[u8],
        format: Format,
        rule: Line,
        purpose: Purpose,
    ) -> Result<(Checked, PolicySpec), SpecRejected> {
        let denied_headers: Vec<_> = self.denied_headers.iter().map(String::as_str).collect();
        let validator = (
            self.validate,
            self.catalog.as_ref(),
            denied_headers.as_slice(),
        );
        let taken = self.taken(standing.0);
        holding(|| check_keeping(validator, standing, taken, document, format, rule, purpose))
    }

    /// New writes must skip even the numbers refused at bind.
    fn taken(&self, standing: u64) -> u64 {
        standing.max(self.highest_at_bind.load(Ordering::Relaxed))
    }

    #[cfg(feature = "controller")]
    pub(crate) fn admit_deferred(
        &self,
        admit: impl FnOnce((u64, Option<Digest>)) -> Result<(), SpecRejected>,
    ) -> Result<(), SpecRejected> {
        let applying = self.applying.lock();
        if applying.is_some() {
            return Err(SpecRejected::SecondSource);
        }
        admit(self.standing())?;
        drop(applying);
        Ok(())
    }

    /// Acquire the [`FollowerTurn`] before checking the event.
    #[cfg(feature = "controller")]
    pub(crate) fn follower_turn(&self) -> FollowerTurn<'_> {
        FollowerTurn {
            door: self,
            applying: self.applying.lock(),
            restored: None,
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn catalog(&self) -> &StageRegistry {
        &self.catalog
    }

    #[cfg(feature = "controller")]
    fn record_digest(&self, digest: Digest) {
        let mut seen = self.seen.lock();
        if let Some(pos) = seen.iter().position(|&existing| existing == digest) {
            seen.remove(pos);
        } else if seen.len() == SEEN_DIGESTS_MAX {
            seen.pop_front();
        }
        seen.push_back(digest);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn seen_digests(&self) -> Vec<Digest> {
        self.seen.lock().iter().copied().collect()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn holds(&self) -> bool {
        self.held.lock().is_some()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn held_under(&self, generation: u64) -> Option<Document> {
        let held = self.held.lock();
        held.as_ref()
            .filter(|held| held.generation == generation)
            .map(Held::document)
    }

    /// Compare the exact bytes and format for this generation. A matching digest is insufficient.
    #[cfg(feature = "controller")]
    pub(crate) fn holds_bytes(&self, generation: u64, format: Format, document: &[u8]) -> bool {
        self.held.lock().as_ref().is_some_and(|held| {
            held.generation == generation && held.format == format && held.document == document
        })
    }

    #[cfg(feature = "controller")]
    pub(crate) fn observing(&self, observe: impl FnOnce(u64, Option<Digest>, Option<audit::Base>)) {
        let entry = self.held.lock();
        let (number, digest) = self.standing();
        let stands = entry.as_ref().filter(|held| held.generation == number);
        observe(number, digest, stands.and_then(|held| held.audit));
    }

    #[cfg(feature = "controller")]
    pub(crate) fn guarded(&self, expected: &str) -> Result<(u64, Option<Digest>), EnforceRefused> {
        guard(self.store.snapshot().spec(), expected)
    }

    /// Nothing is applied, held, counted or reserved; an intervening apply can take the number.
    pub fn dry_run(
        &self,
        expected: &str,
        document: &[u8],
        format: Format,
    ) -> Result<DryRun, EnforceRefused> {
        let (world, rule) = {
            let _one_side = self.binding.lock();
            (self.store.snapshot(), self.line())
        };
        dry_run_with(world.spec(), expected, |standing| {
            self.pass(standing, document, format, rule)
        })
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn bind_store(
        &self,
        dir: SpecStore,
        deferred: impl FnOnce() -> bool,
    ) -> Result<(), StoreRefused> {
        let mut applying = self.applying.lock();
        if applying.is_some() || self.held.lock().is_some() || deferred() {
            return Err(StoreRefused::SecondSource);
        }
        let _one_side = self.binding.lock();
        let mut refused = Vec::new();
        let mut refused_numbers = Vec::new();
        let mut restored = None;
        for persisted in dir.newest_first() {
            let generation = persisted.generation;
            match self.restore(&dir, persisted) {
                Ok(retained) => {
                    restored = Some(retained);
                    break;
                }
                Err(Unrestored::Refused(source)) => {
                    refused_numbers.push(generation);
                    refused.push(StoreRefused::Rejected { generation, source });
                }
                Err(Unrestored::Halts(source)) => {
                    return Err(StoreRefused::Rejected { generation, source });
                }
            }
        }
        if restored.is_none() && !refused.is_empty() {
            return Err(refused.swap_remove(0));
        }
        for refusal in &refused {
            self.count_rejected(refusal);
        }
        let refused_above = restored.map_or(u64::MAX, |restored| restored.persisted.generation);
        let oldest_first = dir.newest_first().rev();
        let mut on_file = Vec::with_capacity(oldest_first.len());
        for persisted in oldest_first {
            let listed = match restored.filter(|restored| restored.persisted == persisted) {
                Some(restored) => Ok(restored),
                None => Self::told(&dir, persisted).or_else(|rejected| {
                    if persisted.generation > refused_above {
                        Self::told_unread(&dir, persisted)
                    } else {
                        Err(rejected)
                    }
                }),
            };
            match listed {
                Ok(retained) => on_file.push(retained),
                Err(rejected) => warn!(
                    generation = persisted.generation,
                    error = %rejected,
                    "a generation on file is no document of this build: the read call does not answer it"
                ),
            }
        }
        #[cfg(feature = "controller")]
        for digest in on_file.iter().filter_map(|retained| retained.digest) {
            self.record_digest(digest);
        }
        *self.on_file.lock() = on_file;
        let highest = dir.newest_first().next().map_or(0, |file| file.generation);
        self.highest_at_bind.store(highest, Ordering::Relaxed);
        let _ = self.refused_at_bind.set(refused_numbers);
        // Set once: a second bind is refused above, under the door's lock.
        let _ = self.dir.set(dir.root());
        *applying = Some(dir);
        Ok(())
    }

    #[cfg(any(test, feature = "controller"))]
    fn restore(&self, dir: &SpecStore, persisted: Persisted) -> Result<Retained, Unrestored> {
        let Persisted { generation, format } = persisted;
        let unreadable =
            |error: std::io::Error| Unrestored::Halts(SpecRejected::Unreadable(error.to_string()));
        let document = dir.read(persisted).map_err(unreadable)?;
        let applied = dir.written(persisted).map_err(unreadable)?;
        let rule = Line::Record(generation);
        let Checked {
            digest,
            next,
            audit,
            ..
        } = self
            .pass(self.standing(), &document, format, rule)
            .map_err(Unrestored::Refused)?;
        let kept = Held {
            generation,
            digest,
            document,
            format,
            applied,
            audit,
        };
        match next {
            Some(next) => drop(self.enter(next, kept, publish_local, |_, _| {})?),
            None => {
                let standing = self.generation();
                if standing != generation {
                    let stale = StaleGeneration {
                        standing,
                        offered: generation,
                    };
                    return Err(stale.into());
                }
                *self.held.lock() = Some(kept);
            }
        }
        Ok(Retained {
            persisted,
            digest: Some(digest),
            applied,
            audit: audit.is_some(),
        })
    }

    #[cfg(any(test, feature = "controller"))]
    fn told_unread(dir: &SpecStore, persisted: Persisted) -> Result<Retained, SpecRejected> {
        let applied = dir
            .written(persisted)
            .map_err(|error| SpecRejected::Unreadable(error.to_string()))?;
        Ok(Retained {
            persisted,
            digest: None,
            applied,
            audit: false,
        })
    }

    #[cfg(any(test, feature = "controller"))]
    fn told(dir: &SpecStore, persisted: Persisted) -> Result<Retained, SpecRejected> {
        let unreadable = |error: std::io::Error| SpecRejected::Unreadable(error.to_string());
        let document = dir.read(persisted).map_err(unreadable)?;
        let (read, digest) = holding(|| digested(&document, persisted.format))?;
        let applied = dir.written(persisted).map_err(unreadable)?;
        Ok(Retained {
            persisted,
            digest: Some(digest),
            applied,
            audit: audit::marked(&read),
        })
    }

    /// Under one apply lock, check `expected` against the standing digest unless empty, then
    /// validate, persist and only then publish.
    pub fn enforce(
        &self,
        expected: &str,
        document: Vec<u8>,
        format: Format,
    ) -> Result<EnforceOutcome, EnforceRefused> {
        let mut applying = self.applying.lock();
        let world = self.store.snapshot();
        let standing = guard(world.spec(), expected)?;
        let before = needs_rows(world.spec().engine());
        let written = match applying.as_mut() {
            Some(dir) => self.write(dir, standing, document, format, Line::Next),
            None => Err(no_spec_store()),
        };
        drop(applying);
        Ok(self.enforced(standing, before, written))
    }

    /// Writes the standing document with the candidate's differing profiles as shadows under
    /// `audit/`, with [`Self::enforce`]'s guard and write order; the candidate serves no requests.
    pub fn audit(
        &self,
        expected: &str,
        document: Vec<u8>,
        format: Format,
    ) -> Result<EnforceOutcome, EnforceRefused> {
        let mut applying = self.applying.lock();
        let world = self.store.snapshot();
        let standing = guard(world.spec(), expected)?;
        let before = needs_rows(world.spec().engine());
        let Some(dir) = applying.as_mut() else {
            drop(applying);
            return Ok(self.enforced(standing, before, Err(no_spec_store())));
        };
        let stands = self.stood_under(standing.0)?;
        let written = self
            .composing(standing, &stands, &document, format)
            .and_then(|(composed, digest)| {
                let rule = Line::Audit(digest);
                self.write(dir, standing, composed, Format::Yaml, rule)
            });
        drop(applying);
        Ok(self.enforced(standing, before, written))
    }

    /// Either `leads` denial returns `None` without entry or count.
    #[cfg(feature = "controller")]
    pub(crate) fn audit_unwritten(
        &self,
        expected: &str,
        document: &[u8],
        format: Format,
        leads: impl Fn() -> bool,
        on_standing: impl FnOnce(u64, Digest, Option<audit::Base>),
    ) -> Result<Option<EnforceOutcome>, EnforceRefused> {
        let applying = self.applying.lock();
        if !leads() {
            return Ok(None);
        }
        let world = self.store.snapshot();
        let standing = guard(world.spec(), expected)?;
        let before = needs_rows(world.spec().engine());
        let entered = if applying.is_some() {
            Err(SpecRejected::SecondSource)
        } else {
            let stands = self.stood_under(standing.0)?;
            self.composing(standing, &stands, document, format)
                .and_then(|(composed, digest)| {
                    self.unwritten(standing, composed, digest, &leads, on_standing)
                })
        };
        drop(applying);
        let entered = entered.transpose();
        Ok(entered.map(|entered| self.enforced(standing, before, entered)))
    }

    fn stood_under(&self, standing: u64) -> Result<(Vec<u8>, Format), EnforceRefused> {
        let stands = {
            let held = self.held.lock();
            let held = held.as_ref().filter(|held| held.generation == standing);
            held.map(|held| (held.document.clone(), held.format))
        };
        stands.ok_or_else(|| EnforceRefused::NotHeld(self.not_held(standing)))
    }

    fn composing(
        &self,
        standing: (u64, Option<Digest>),
        stands: &(Vec<u8>, Format),
        document: &[u8],
        format: Format,
    ) -> Result<(Vec<u8>, Digest), SpecRejected> {
        let unguarded = (standing.0, None);
        let (checked, audited) =
            self.pass_keeping(unguarded, document, format, Line::Next, Purpose::Read)?;
        let (text, digest) = holding(|| {
            let (bytes, form) = stands;
            let stands = form.read(bytes)?;
            let composed = audit::composed(&stands, &audited)?;
            // At exhaustion the composed pass can still accept an unchanged document.
            let line = next_number(self.taken(standing.0)).unwrap_or(standing.0);
            audit::written(composed, line)
        })?;
        match standing.1 {
            Some(stood) if checked.line == standing.0 && stood != digest => {
                Err(SpecRejected::ChangedUnderItsLine {
                    generation: standing.0,
                    offered: digest,
                    standing: stood,
                })
            }
            _ => Ok((text, digest)),
        }
    }

    /// Read `wanted` from the bound spec store and write it as in [`Self::enforce`], without a
    /// digest guard.
    pub fn roll_back(&self, wanted: u64) -> Result<EnforceOutcome, EnforceRefused> {
        let mut applying = self.applying.lock();
        let Some(dir) = applying.as_mut() else {
            let standing = self.standing();
            drop(applying);
            return Ok(self.enforced(standing, Vec::new(), Err(no_spec_store())));
        };
        let Some(persisted) = dir.find_generation(wanted) else {
            return Err(EnforceRefused::NotHeld(self.not_held(wanted)));
        };
        let world = self.store.snapshot();
        let standing = (world.spec().generation(), world.spec().digest());
        let before = needs_rows(world.spec().engine());
        let rule = Line::Rollback;
        let written = dir
            .read(persisted)
            .map_err(|error| SpecRejected::Unreadable(error.to_string()))
            .and_then(|document| self.write(dir, standing, document, persisted.format, rule));
        drop(applying);
        Ok(self.enforced(standing, before, written))
    }

    fn enforced(
        &self,
        standing: (u64, Option<Digest>),
        before: Vec<NeedsRow>,
        written: Result<Written, SpecRejected>,
    ) -> EnforceOutcome {
        match written {
            Ok((generation, digest, after)) => EnforceOutcome {
                standing,
                ran: Ok((generation, digest)),
                needs: Some(match after {
                    Some(after) => (before, after),
                    None => (before.clone(), before),
                }),
            },
            Err(rejected) => EnforceOutcome {
                standing,
                ran: Err(self.reject(rejected)),
                needs: None,
            },
        }
    }

    #[cfg(feature = "controller")]
    fn unwritten(
        &self,
        standing: (u64, Option<Digest>),
        document: Vec<u8>,
        composed: Digest,
        leads: impl FnOnce() -> bool,
        on_standing: impl FnOnce(u64, Digest, Option<audit::Base>),
    ) -> Result<Option<Written>, SpecRejected> {
        let format = Format::Yaml;
        let Checked {
            digest,
            next,
            audit,
            ..
        } = self.pass(standing, &document, format, Line::Audit(composed))?;
        let Some(next) = next else {
            return Ok(Some((standing.0, digest, None)));
        };
        let generation = next.generation();
        above(standing.0, generation)?;
        let after = needs_rows(next.engine());
        let kept = Held {
            generation,
            digest,
            document,
            format,
            applied: SystemTime::now(),
            audit,
        };
        let publish = |store: &MemoryStore, spec| store.apply_admitted(spec, leads);
        let entered = self.enter(next, kept, publish, |generation, digest| {
            on_standing(generation, digest, audit);
        })?;
        Ok(entered.then_some((generation, digest, Some(after))))
    }

    /// Caller holds `applying` through validation, persistence, publication and listing.
    fn write(
        &self,
        dir: &mut SpecStore,
        standing: (u64, Option<Digest>),
        document: Vec<u8>,
        format: Format,
        rule: Line,
    ) -> Result<Written, SpecRejected> {
        let Checked {
            digest,
            next,
            audit,
            ..
        } = self.pass(standing, &document, format, rule)?;
        let Some(next) = next else {
            return Ok((standing.0, digest, None));
        };
        let generation = next.generation();
        above(standing.0, generation)?;
        let after = needs_rows(next.engine());
        let persisted = Persisted { generation, format };
        dir.persist(persisted, &document)
            .map_err(|error| SpecRejected::Unpersisted(error.to_string()))?;
        // The file's own time: a start lists the generation under it too.
        let applied = dir.written(persisted).unwrap_or_else(|_| SystemTime::now());
        let kept = Held {
            generation,
            digest,
            document,
            format,
            applied,
            audit,
        };
        if let Err(stale) = self.enter(next, kept, publish_local, |_, _| {}) {
            // Try removal before unlocking because a restart may run a leftover file.
            return Err(match dir.forget() {
                Ok(()) => stale.into(),
                Err(left) => SpecRejected::Unpersisted(format!("{stale}; {left}")),
            });
        }
        for (pruned, removed) in dir.prune() {
            if let Err(error) = removed {
                warn!(generation = pruned, %error, "a generation past the retained ones stays on file");
            }
        }
        let mut on_file = self.on_file.lock();
        on_file.push(Retained {
            persisted,
            digest: Some(digest),
            applied,
            audit: audit.is_some(),
        });
        on_file.retain(|retained| dir.retains(retained.persisted));
        drop(on_file);
        Ok((generation, digest, Some(after)))
    }

    /// The number and the digest the store runs, from one load.
    pub fn standing(&self) -> (u64, Option<Digest>) {
        let world = self.store.snapshot();
        (world.spec().generation(), world.spec().digest())
    }

    pub(crate) fn reject(&self, rejected: SpecRejected) -> SpecRejected {
        self.count_rejected(&rejected);
        rejected
    }

    fn count_rejected(&self, rejected: &dyn fmt::Display) {
        self.rejected.fetch_add(1, Ordering::Relaxed);
        warn!(
            generation = self.generation(),
            error = %rejected,
            "policy spec rejected: the running generation stays"
        );
    }

    pub fn apply_counts(&self) -> ApplyCounts {
        ApplyCounts {
            applied: self.applied.load(Ordering::Relaxed),
            rejected: self.rejected.load(Ordering::Relaxed),
        }
    }

    /// Whether a spec store is bound, which [`Self::enforce`] and [`Self::roll_back`] need.
    pub fn writable(&self) -> bool {
        self.dir.get().is_some()
    }

    /// Hold `held` across the list read: publication swaps the document before listing its file,
    /// so an in-flight generation cannot appear as retained.
    pub fn status(&self) -> Option<Status> {
        let held = self.held.lock();
        let writable = self.writable();
        if !writable && held.is_none() {
            return None;
        }
        let (generation, digest) = self.standing();
        let stands = held.as_ref().filter(|held| held.generation == generation);
        let applied = stands.map(|held| held.applied);
        let audit = stands.is_some_and(|held| held.audit.is_some());
        let retained = self
            .on_file
            .lock()
            .iter()
            .map(|retained| retained.persisted.generation)
            .filter(|number| *number != generation)
            .collect();
        Some(Status {
            generation,
            digest,
            applied,
            retained,
            writable,
            audit,
        })
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn refused_above_standing(&self) -> u64 {
        let standing = self.generation();
        let refused = self.refused_at_bind.get().map_or(0, |refused| {
            refused.iter().filter(|&&number| number > standing).count()
        });
        u64::try_from(refused).unwrap_or(u64::MAX)
    }

    fn listed(&self) -> Option<OnFile> {
        self.writable().then(|| {
            let on_file = self.on_file.lock();
            let number = |retained: Option<&Retained>| {
                retained.map_or(0, |retained| retained.persisted.generation)
            };
            OnFile {
                count: on_file.len(),
                span: (number(on_file.first()), number(on_file.last())),
            }
        })
    }

    pub(crate) fn not_held(&self, asked: u64) -> NotHeld {
        let held = self.held.lock().as_ref().map(|held| held.generation);
        NotHeld {
            asked,
            held,
            standing: self.generation(),
            on_file: self.listed(),
        }
    }

    fn line(&self) -> Line {
        if self.writable() {
            Line::Next
        } else {
            Line::Claim
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        self.store.snapshot().spec().generation()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn led(&self) -> u64 {
        self.store.led()
    }

    /// Return the original bytes and metadata only for the standing generation (`0` selects it).
    pub fn document(&self, wanted: u64) -> Result<Document, NotHeld> {
        let held = self.held.lock();
        let standing = self.generation();
        let asked = if wanted == 0 { standing } else { wanted };
        match held.as_ref() {
            Some(held) if held.generation == asked && asked == standing => Ok(held.document()),
            other => Err(NotHeld {
                asked,
                held: other.map(|held| held.generation),
                standing,
                on_file: self.listed(),
            }),
        }
    }

    /// `read_at` reads at most one extra byte to detect overflow.
    #[cfg(feature = "controller")]
    pub(crate) fn retained(
        &self,
        generation: u64,
    ) -> Option<impl FnOnce() -> std::io::Result<Stored> + use<>> {
        let retained = self
            .on_file
            .lock()
            .iter()
            .copied()
            .find(|retained| retained.persisted.generation == generation)?;
        let dir = Arc::clone(self.dir.get()?);
        Some(move || {
            let document = super::spec_store::read_at(&dir, retained.persisted)?;
            let format = retained.persisted.format;
            let Some(digest) = retained.digest else {
                if over_bound(&document).is_some() {
                    let over = "the document is over the size bound, and none of it is read";
                    return Err(std::io::Error::other(over));
                }
                return Ok(Stored::Unread {
                    generation,
                    document,
                    format,
                    applied: retained.applied,
                });
            };
            Ok(Stored::Read(Document {
                generation,
                digest,
                document,
                format,
                applied: retained.applied,
                audit: retained.audit,
            }))
        })
    }
}

#[cfg(feature = "controller")]
#[must_use = "the apply lock is let go when the turn drops"]
pub(crate) struct FollowerTurn<'a> {
    door: &'a DocumentManager,
    applying: MutexGuard<'a, Option<SpecStore>>,
    restored: Option<bool>,
}

#[cfg(feature = "controller")]
impl FollowerTurn<'_> {
    pub(crate) fn beside_spec_store(&self) -> bool {
        self.applying.is_some()
    }

    /// Pass `None` on restore because the whole snapshot shares one position.
    pub(crate) fn enter(
        self,
        at: Option<Position>,
        next: AppliedSpec,
        kept: Held,
        on_standing: impl FnOnce(u64, Digest),
    ) -> Result<(), StaleGeneration> {
        let publish = |store: &MemoryStore, spec| {
            match at {
                Some(at) => store.follow_generation(at, spec),
                None => store.apply(spec),
            }
            .map(|()| true)
        };
        self.door.enter(next, kept, publish, on_standing).map(drop)
    }

    pub(crate) fn commit_restored(
        &mut self,
        next: AppliedSpec,
        kept: Held,
        on_standing: impl FnOnce(u64, Digest),
    ) -> Result<(), StaleGeneration> {
        let (generation, digest, format) = (kept.generation, kept.digest, kept.format);
        let (bytes, previous, needs_ring) = (
            kept.document.len(),
            self.door.standing().1,
            next.needs().ring,
        );
        let mut held = self.door.held.lock();
        self.door.store.apply_restored(next)?;
        *held = Some(kept);
        on_standing(generation, digest);
        drop(held);
        if let Some(previous) = previous {
            self.door.record_digest(previous);
        }
        self.door.record_digest(digest);
        self.door.applied.fetch_add(1, Ordering::Relaxed);
        info!(generation, %digest, format = format.as_str(), bytes, "policy spec applied");
        self.restored = Some(needs_ring);
        Ok(())
    }

    pub(crate) fn finish_restored(self) -> Option<bool> {
        let needs_ring = self.restored?;
        if let Some(entered) = &self.door.entered {
            entered(&self.door.store);
        }
        Some(needs_ring)
    }

    pub(crate) fn place(self, at: Position, number: u64) {
        self.door.store.follow_generation_place(at, number);
    }
}

impl Held {
    pub(crate) fn document(&self) -> Document {
        Document {
            generation: self.generation,
            digest: self.digest,
            document: self.document.clone(),
            format: self.format,
            applied: self.applied,
            audit: self.audit.is_some(),
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/document/operator/document_manager/tests/mod.rs"]
mod tests;
