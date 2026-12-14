//! The applying writer assigns generation numbers, one apply at a time. On a replica,
//! one number must never identify two documents. See [`Line`] for each source's rules.
//!
//! [`StoreSnapshot::spec`](crate::store::StoreSnapshot::spec) supplies the standing number
//! and digest. [`DocumentManager`] holds the source's original bytes, format and apply time
//! for that generation alone. A bound spec store also keeps the last `RETAINED` generations
//! on file for reads and rollback.
//!
//! [`holding`] catches panics during parsing, digest calculation, validation and engine build.
//! Keep store entry outside it because a panic there may leave a partial write.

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
use crate::store::Position;
use crate::{
    document::spec::{AppliedSpec, Digest, PolicySpec, SpecError},
    engine::{framework, framework::Engine},
    stages::registry::StageRegistry,
    store::{MemoryStore, StaleGeneration},
};

/// Metadata for reads and rollback of a generation on file.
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
    /// When its file was written.
    applied: SystemTime,
    /// Whether its document is an audit's ([`audit::marked`]).
    audit: bool,
}

#[cfg(any(test, feature = "controller"))]
enum Unrestored {
    /// Try the next older generation if the document fails its checks.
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

/// The standing generation's document as its source wrote it.
pub(crate) struct Held {
    pub(crate) generation: u64,
    pub(crate) digest: Digest,
    pub(crate) document: Vec<u8>,
    pub(crate) format: Format,
    pub(crate) applied: SystemTime,
    /// Base digests for an audit, as in [`Checked::audit`].
    pub(crate) audit: Option<audit::Base>,
}

/// What a host must feed under `engine`, in the engine's order.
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
    /// Base digests for documents bearing the audit mark ([`audit::based`]), otherwise `None`.
    pub(crate) audit: Option<audit::Base>,
}

/// Validate against the host's allowed stages and denied header names.
pub(crate) type Validate =
    fn(&PolicySpec, Digest, &StageRegistry, &[&str]) -> Result<AppliedSpec, SpecError>;

/// Optional host callback after entry into the supplied store. See [`DocumentManager::enter`].
#[cfg(feature = "controller")]
pub(crate) type Entered = Box<dyn Fn(&MemoryStore) + Send + Sync>;

/// `Claim` and `Next` reject operator profiles under `audit/` by name. A missing or zero
/// `generation` requests the next number. Other sources ignore the line.
/// After validation, a matching standing digest with no claim or the standing number means
/// no change, except for a higher `Record` or the host count case in `pushed_against`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Line {
    /// A source may claim any higher number, checked at store entry.
    Claim,
    /// An operator may claim the next number, or the standing one for the same document.
    Next,
    /// Reapply retained bytes under the next number.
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
    /// Use the next number for a composition with reserved names. A read-back digest different
    /// from the writer's is a fault.
    Audit(Digest),
}

/// Only `Run` rejects a changed spec when it needs an implicit generation number and none is left.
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

/// Check without taking locks, applying or retaining the document.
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

/// Return the parsed spec with its assigned number for callers that pass it on.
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

/// Turn a panic in a document pass or a host's file-watch check into a refusal.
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

/// Check the guard and the proposed generation against the same standing spec.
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

/// Like [`DocumentManager::dry_run`] without a spec store. Supply the host's running spec,
/// the stages used to validate it and the header names hidden from the document.
/// A panic during the pass is a rejection.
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

/// Check a controller push for a host as in [`dry_run_against`], using [`Line::Pushed`].
/// Return the numbered spec and `None` in place of a new generation for an unchanged document.
/// A panic in the pass is a rejection. Nothing is applied, held or counted.
///
/// Even a matching digest needs a new generation if `share: auto` assumed a lone host and
/// `stages` now states a host count ([`StageRegistry::stating_hosts`]). This lets a host
/// that started with its controller's document follow the count on the first push.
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

/// Manages one policy source and, for a spec store, owns its directory and rollback history.
/// Each [`SpecRejected`] from an apply or write counts and logs once. [`EnforceRefused`]
/// means the call gave no verdict.
pub struct DocumentManager {
    store: Arc<MemoryStore>,
    /// Stages and plugins supplied by the host at bind time.
    catalog: Arc<StageRegistry>,
    denied_headers: Vec<String>,
    validate: Validate,
    #[cfg(feature = "controller")]
    entered: Option<Entered>,
    /// Serializes writers from the standing read through validation, file writes and entry.
    /// Document readers never take this lock.
    applying: Mutex<Option<SpecStore>>,
    /// Held from before restoration through directory setup. Dry runs take it to read the
    /// standing generation and source rule together. Applies and document reads skip it.
    binding: Mutex<()>,
    /// Retained file I/O uses this open directory without holding a manager lock.
    dir: OnceLock<Arc<File>>,
    /// Ascending by generation. Writers hold `applying` at bind and on writes.
    /// A retained read copies one entry before file I/O.
    on_file: Mutex<Vec<Retained>>,
    /// Locked across store entry and the swap so readers see matching numbers and bytes
    /// without waiting for validation. Initially `None`.
    held: Mutex<Option<Held>>,
    /// Highest number on file at bind, including refusals. Zero without a spec store.
    highest_at_bind: AtomicU64,
    /// The generations above the one a spec store's bind ran that it refused.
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
            entered: None,
            applying: Mutex::new(None),
            binding: Mutex::new(()),
            dir: OnceLock::new(),
            on_file: Mutex::new(Vec::new()),
            held: Mutex::new(None),
            highest_at_bind: AtomicU64::new(0),
            #[cfg(any(test, feature = "controller"))]
            refused_at_bind: OnceLock::new(),
            applied: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
        }
    }

    /// Supply the optional host hook at construction. See [`Self::enter`] for call order.
    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) fn telling(mut self, entered: Entered) -> Self {
        self.entered = Some(entered);
        self
    }

    /// Apply a source document at startup or reload unless a spec store is bound. Use
    /// [`Self::enforce`] for operator writes. Without a generation claim, a changed document
    /// takes the standing number plus one. An explicit claim may skip numbers.
    /// After validation, the same digest with no claim or the standing number skips publication
    /// and counting. A different digest under the standing number is rejected.
    pub fn apply(&self, document: Vec<u8>, format: Format) -> Result<ApplyOutcome, SpecRejected> {
        self.apply_where(document, format, |_| None, publish_local)
    }

    /// Like [`Self::apply`], with admission callbacks under the apply lock. `unread` may return
    /// an outcome based on the standing number before validation or after a successful pass.
    /// Only a new generation reaches `publish`, under the document lock. It may run the store
    /// entry or return `false` to defer without changing the store or manager.
    ///
    /// Neither callback may reenter this manager. Even reads such as `status` and `document`
    /// can deadlock on locks held during publication.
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

    /// Under the apply lock, report the pass or its refusal before any second admission check.
    /// Under the document lock, report the standing number and digest after publication or on
    /// reapplying the standing document.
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

    /// Every generation this manager publishes enters here while the caller holds `applying`.
    /// Report success under `held`, then count and log once. Next, run the optional hook once per
    /// generation outside `held` but under `applying` for entry order. Failed or deferred entries
    /// skip the hook. A hook panic leaves the generation in force, counted and logged.
    fn enter(
        &self,
        next: AppliedSpec,
        kept: Held,
        publish: impl FnOnce(&MemoryStore, AppliedSpec) -> Result<bool, StaleGeneration>,
        on_standing: impl FnOnce(u64, Digest),
    ) -> Result<bool, StaleGeneration> {
        let (generation, digest, format) = (kept.generation, kept.digest, kept.format);
        let bytes = kept.document.len();
        {
            let mut held = self.held.lock();
            if !publish(&self.store, next)? {
                return Ok(false);
            }
            *held = Some(kept);
            on_standing(generation, digest);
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

    /// Check against `standing` with panics contained by [`holding`].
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

    /// [`Self::pass`] of a document read for its digest and line alone.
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

    /// Check a deferred source under the apply lock without applying it, as at shared-lease
    /// startup. A bound spec store excludes it. If admitted with no standing generation,
    /// the store remains unbound and the controller makes no decision.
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
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn catalog(&self) -> &StageRegistry {
        &self.catalog
    }

    /// A source or a followed leader can supply the held document.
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

    /// Run `observe` under the publication lock to order the source's record with every entry.
    /// Supply the standing generation and digest, with a base only for a held, standing audit.
    #[cfg(feature = "controller")]
    pub(crate) fn observing(&self, observe: impl FnOnce(u64, Option<Digest>, Option<audit::Base>)) {
        let entry = self.held.lock();
        let (number, digest) = self.standing();
        let stands = entry.as_ref().filter(|held| held.generation == number);
        observe(number, digest, stands.and_then(|held| held.audit));
    }

    /// Check [`guard`] against one snapshot.
    #[cfg(feature = "controller")]
    pub(crate) fn guarded(&self, expected: &str) -> Result<(u64, Option<Digest>), EnforceRefused> {
        guard(self.store.snapshot().spec(), expected)
    }

    /// Predict an apply from one snapshot, with the source rule from the same side of a bind.
    /// `expected` guards the standing digest unless empty. Use the generation rules of
    /// [`Self::enforce`] with a spec store and [`Self::apply`] otherwise.
    /// Nothing is applied, held, counted or reserved. An intervening apply can take the number.
    /// Hosts can serialize dry runs to budget one validation alongside the source's apply.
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

    /// Bind a spec store at startup only if no store is bound and no source has applied or
    /// deferred a document. A successful bind enables writes, even for an empty directory.
    /// Restore the newest runnable generation by filename. Follow [`Unrestored`] for fallback.
    /// If all files in a nonempty store fail their document checks, report the newest refusal.
    ///
    /// Count and log each refusal above the restored generation once. These files remain on disk
    /// and reserve their numbers. Try to list their bytes even if this build cannot parse them.
    /// Older files this build cannot read stay on disk but are omitted from the read list.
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
        let kept = dir.kept();
        let mut refused = Vec::new();
        let mut refused_numbers = Vec::new();
        let mut restored = None;
        for &persisted in kept.iter().rev() {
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
        let mut on_file = Vec::with_capacity(kept.len());
        for &persisted in kept {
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
        *self.on_file.lock() = on_file;
        let highest = kept.last().map_or(0, |persisted| persisted.generation);
        self.highest_at_bind.store(highest, Ordering::Relaxed);
        let _ = self.refused_at_bind.set(refused_numbers);
        // Set once: a second bind is refused above, under the door's lock.
        let _ = self.dir.set(dir.root());
        *applying = Some(dir);
        Ok(())
    }

    /// Use the file's number and write time ([`Line::Record`]). Keep its bytes even if that
    /// generation already runs the same document. A higher standing number halts restoration
    /// of an otherwise valid document.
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

    /// For readable files, compute the digest and check for the audit mark without full validation.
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
    /// validate, persist and only then publish. After the guard passes, a missing spec store,
    /// invalid document or failed write counts as a rejection.
    /// Omit `generation` or claim the next number above both the standing number and all files
    /// at bind, including refusals. The standing number is valid only for the same document.
    /// An unchanged result as in [`Self::apply`] also skips persistence.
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

    /// Use [`Self::enforce`]'s guard, spec store, write order and rejection counts. Once the
    /// guard passes and a store is bound, a missing standing document gives
    /// [`EnforceRefused::NotHeld`]. The candidate must validate alone and fit beside the standing
    /// document ([`SpecRejected::Audit`]). It serves no requests. Differing profiles run as shadows
    /// under `audit/` plus their names at matching bindings, replacing any prior audit.
    ///
    /// The result uses the composition's digest. Reads return its YAML without the original
    /// comments or layout. Reads and status recognize the audit until replaced, even after a
    /// restart or rollback to it. A changed composition must validate and persist before entry
    /// under the next number. An unchanged composition is a no-op whether the candidate omits
    /// the line or claims the standing or next number.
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

    /// Use [`Self::audit`]'s guard, checks, composition and rejection counts for a file source.
    /// A bound spec store rejects this as a second source. A new audit lives only in memory.
    /// The next applied file replaces it and a restart reads the file without the audit.
    ///
    /// Check leadership with `leads` before the guard and, if publishing, once more under the
    /// store locks in [`MemoryStore::apply_admitted`]. An initial denial skips the read.
    /// Either denial returns `None` without entry or count. After entry, `on_standing` receives
    /// the composed generation, digest and base under `held`.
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

    /// A candidate's generation claim applies to the composition. Check the range without the
    /// standing digest, then reject a standing claim if the composed digest differs from it.
    /// Contain composition panics as for a document pass.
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

    /// Read `wanted` from the bound spec store and write it as in [`Self::enforce`], without
    /// a digest guard. Ignore its generation line. After validation, a matching standing digest
    /// changes nothing. Otherwise use the next number. A bound store lacking `wanted` gives
    /// [`EnforceRefused::NotHeld`]. A missing store, read failure, failed validation or failed
    /// write counts as a rejection.
    pub fn roll_back(&self, wanted: u64) -> Result<EnforceOutcome, EnforceRefused> {
        let mut applying = self.applying.lock();
        let Some(dir) = applying.as_mut() else {
            let standing = self.standing();
            drop(applying);
            return Ok(self.enforced(standing, Vec::new(), Err(no_spec_store())));
        };
        let on_file = dir.kept().iter().copied();
        let Some(persisted) = on_file.rev().find(|kept| kept.generation == wanted) else {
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

    /// Under the apply lock, check the composition against the writer's digest as in
    /// [`Self::write`]. Return `None` if the store denies publication.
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
    /// Check [`above`] before creating the file, as in a dry run. If entry and cleanup both
    /// fail, report both errors as a failed write.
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
            // `SpecStore::forget` delists it and queues failed removals for the next write.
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
        on_file.retain(|retained| dir.kept().contains(&retained.persisted));
        drop(on_file);
        Ok((generation, digest, Some(after)))
    }

    /// The number and the digest the store runs, from one load.
    pub fn standing(&self) -> (u64, Option<Digest>) {
        let world = self.store.snapshot();
        (world.spec().generation(), world.spec().digest())
    }

    /// Report a running source's own refusal, such as a file read failure, once per document.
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

    /// Check for a bound spec store before offering enforce or rollback.
    pub fn writable(&self) -> bool {
        self.dir.get().is_some()
    }

    /// `None` when neither a bound spec store nor a held document exists. File sources retain
    /// no history. Hold the document lock across the list read. Publication swaps the document
    /// before listing its file, so an in-flight generation cannot appear as retained.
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

    /// Count startup refusals still above the running generation, whoever applied it.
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

    /// The highest term this replica led ([`MemoryStore::led`]).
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

    /// Prepare a file read the caller can run off-thread, with the listed metadata.
    /// For specs this build cannot read, return stored bytes only within the size limit.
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

/// Holds the apply lock from before the event's pass until commit or drop. No apply or
/// second source can intervene. See [`DocumentManager::follower_turn`].
#[cfg(feature = "controller")]
#[must_use = "the apply lock is let go when the turn drops"]
pub(crate) struct FollowerTurn<'a> {
    door: &'a DocumentManager,
    applying: MutexGuard<'a, Option<SpecStore>>,
}

#[cfg(feature = "controller")]
impl FollowerTurn<'_> {
    /// Whether a spec store is bound here: no standby follows beside one.
    pub(crate) fn beside_spec_store(&self) -> bool {
        self.applying.is_some()
    }

    /// Commit via [`DocumentManager::enter`]. Journal the leader event's position `at`.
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

    /// An unchanged event journals only its position under `number`.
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
