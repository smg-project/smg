//! The policy spec's generations and the standing document as its source
//! wrote it.
//!
//! One invariant: **the writer that applies mints the number.** A source
//! hands over a document; the number it runs under is decided here, one
//! apply at a time, against the generation the store holds. A document that writes
//! no `generation` line takes the standing number plus one. A line is a
//! claim the store's entry checks: it admits a number above the standing
//! one and refuses any other by naming the standing one. A document whose
//! digest is the standing one's, under no line or under the standing line,
//! is no change: nothing is applied and nothing counted. A changed document
//! under the standing line is refused by name, so on one replica a number
//! never names two documents. The validator's word comes before either: a
//! document it refuses is refused whatever its digest, which reads no line
//! the canonical form leaves out.
//!
//! A document's own pass (the bound, the form, the digest, the names an
//! audit keeps, the validator and the line) is one function, [`check`],
//! which takes no lock a reader takes: the read call waits on no
//! validation. A fault of that pass is held here: a document that panics
//! its parse, its digest, its validator or its engine's build is a
//! document that does not run, refused by name with the running generation
//! kept. A fault past the pass, in the store's entry, is not held: the
//! store may be half written.
//!
//! A dry run ([`DocumentManager::dry_run`]) runs a document's pass and applies
//! nothing: it answers what an apply would do against the generation that
//! stands at that instant, and it reserves no number. It reads that
//! generation and its source's rule on one side of a store's bind, never
//! one of each. A host can make one dry run at a time to budget one pass
//! beside the source's apply.
//!
//! A spec store is the source an apply call writes ([`SpecStore`],
//! [`DocumentManager::enforce`]): a directory held by the process. One
//! invariant holds there: **a generation is on file before the store's
//! entry is called.** The document's pass, its file and the entry run under
//! this door's one lock, so a generation that runs was persisted first, and
//! a start applies the newest one on file that runs, under the number its
//! file's name states ([`DocumentManager::bind_store`]): a store that runs
//! that document under a lower number takes the file's, and the next
//! write's number is above every file's, a refused one's included. A
//! generation the entry refuses goes off file again under that lock. Where
//! its name stays, the write says so beside the refusal, the store lists it
//! no more, and the next write tries its removal first. A call's document
//! writes the next number or none ([`Line::Next`]): another line is refused
//! by naming the standing one. A host has one source: a store can be bound
//! where no document was applied or deferred
//! ([`StoreRefused::SecondSource`]), and a source's document is refused
//! where a store is bound ([`SpecRejected::SecondSource`]).
//!
//! A rollback ([`DocumentManager::roll_back`]) is such a write of a document
//! the store has on file: it runs again under the next number, whatever
//! line its bytes write, and its file is the next number's. The read call
//! answers the standing generation's document from memory and any other
//! generation on file from its file, under the
//! digest and the time the door lists it by, and takes no lock an apply
//! holds.
//!
//! An audit ([`DocumentManager::audit`]) is such a write of a document the
//! door composes: the standing document with the audited one's profiles
//! beside its bindings as shadows ([`audit`]). The audited document
//! passes as an apply call's does and serves no request. The composed one
//! is written out by this door, runs under the next number, and is its own
//! mark: the read call and the status say that the generation is an
//! audit's, at a start and behind a rollback too. No document an operator
//! hands over bears that mark: a profile under the audit's prefix is
//! refused in every such document, by its name. A controller whose source
//! is a file enters the composed document and writes it nowhere
//! ([`DocumentManager::audit_unwritten`]): no call writes a file, and the
//! audit stands in memory beside it.
//!
//! A refusal an apply or a write returns is one event and one count, and
//! the running generation stays. A source that keeps running hands its
//! own findings back the same way ([`DocumentManager::reject`]).
//!
//! The number and the digest have one holder, the store's
//! ([`StoreSnapshot::spec`](crate::store::StoreSnapshot::spec)). What lives
//! here is the record around the bytes: the document as the source wrote it,
//! its format and when it was applied. The read answers those bytes with the
//! number and the digest beside them, never a re-serialized form. One document
//! is held, the standing generation's. A spec store also keeps the last
//! [`RETAINED`](super::spec_store::RETAINED) on file.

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

/// A generation on file under a spec store: what the read call answers
/// beside its bytes, and what a rollback finds it by.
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

/// Why a generation on file did not come to stand at a bind.
#[cfg(any(test, feature = "controller"))]
enum Unrestored {
    /// Its document was refused, at its parse or by the validator: a bind
    /// tries the generation below it.
    Refused(SpecRejected),
    /// Its file was not read, or the store's entry refused its number:
    /// the bind is refused, and no older generation is tried.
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
    /// The document's base by its digests, where the document is an
    /// audit's ([`Checked::audit`]).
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

/// The number and the digest of the standing generation `spec`, where
/// `expected` guards nothing against them: a guard is the digest its caller
/// read as standing, and an empty one guards nothing.
fn guard(spec: &AppliedSpec, expected: &str) -> Result<(u64, Option<Digest>), EnforceRefused> {
    let (standing, digest) = (spec.generation(), spec.digest());
    if !expected.is_empty() && digest.is_none_or(|digest| digest.to_string() != expected) {
        return Err(EnforceRefused::Guarded(standing, digest));
    }
    Ok((standing, digest))
}

/// What a document's pass found it to be.
pub(crate) struct Checked {
    /// The document's digest.
    pub(crate) digest: Digest,
    /// The document's own generation claim, or 0 if it is absent or
    /// the record supplies the number.
    pub(crate) line: u64,
    /// The generation the document validated into; `None` where it is the
    /// standing generation's document again, or in another form.
    pub(crate) next: Option<AppliedSpec>,
    /// The document's base by its digests where the document is an
    /// audit's, the one an apply in audit mode composed, by the mark it
    /// bears ([`audit::based`]). None for every other document.
    pub(crate) audit: Option<audit::Base>,
}

/// The validator of a document's pass, over the stages a document may
/// name and the header names its host denies.
pub(crate) type Validate =
    fn(&PolicySpec, Digest, &StageRegistry, &[&str]) -> Result<AppliedSpec, SpecError>;

/// What a host does behind a generation's entry, where it handed its door
/// one ([`DocumentManager::telling`]): [`DocumentManager::enter`] calls it
/// with the store the generation now stands in.
#[cfg(feature = "controller")]
pub(crate) type Entered = Box<dyn Fn(&MemoryStore) + Send + Sync>;

/// How a document's own `generation` line is read, by the source that hands
/// the document over.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Line {
    /// A source's claim of any number above the standing one, which the
    /// store's entry checks.
    Claim,
    /// An apply call's: a claim of the next number, which the call writes,
    /// or of the standing one for the standing document again.
    Next,
    /// None: the document is a rollback's and runs under the next number,
    /// whatever its bytes write. The standing document again is no change.
    Rollback,
    /// None: the document is a controller's push to a host that runs an
    /// engine of its own, and runs under that engine's next number,
    /// whatever its bytes write: a controller's number starts again with
    /// its process. The standing document again is no change.
    #[cfg_attr(
        not(feature = "follower"),
        expect(
            dead_code,
            reason = "Only a host under a controller reads a pushed document."
        )
    )]
    Pushed,
    /// None: the document is a record's and runs under the number the
    /// record states, whatever its bytes write: a spec store's file by its
    /// name, a leader's generation by its event. A record above the
    /// standing number runs whatever its digest: a store that runs the
    /// same document under a lower number takes the record's.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(
            dead_code,
            reason = "Only a spec store's start and a standby read a record."
        )
    )]
    Record(u64),
    /// None: the document is an audit's, composed and written out by this
    /// door ([`DocumentManager::audit`]). It runs under the next number,
    /// whatever its bytes write, and it writes the names an audit keeps.
    /// The digest is the one the writer took of what it composed: bytes
    /// that read back as another document are refused as the writer's
    /// fault. The standing document again is no change.
    Audit(Digest),
}

/// What a pass's caller does with its document: only one that runs under a
/// new number takes one, so only its pass is refused where none is left.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Purpose {
    Run,
    Read,
}

/// What a write says of an audit's document that reads back as another
/// than the one composed.
const UNLIKE_COMPOSED: &str =
    "an audit's document does not read back as the document that was composed";

/// The first steps of a document's pass, in their order: the bound and the
/// form ([`Format::read`]), then the digest.
fn digested(document: &[u8], format: Format) -> Result<(PolicySpec, Digest), SpecRejected> {
    let spec = format.read(document)?;
    let digest = spec.digest()?;
    Ok((spec, digest))
}

/// A document's own pass, in its one order: the bound, the form, the
/// digest, the names an audit keeps, the validator, then the line against
/// the standing generation, read as its source reads one (`rule`). Nothing
/// is applied, nothing held and no lock taken.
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

/// [`check`], with the document as read beside what the pass found, under
/// the number the pass gave it: for a caller that hands the document on.
/// `taken` is the highest number a document may not run under: a document
/// that writes none runs under the next one ([`next_number`]).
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
    // Where no number is left, a document that needs one is refused once
    // it is known to be no standing document again, and only where it runs.
    let next = next_number(taken).ok();
    let minted = next.unwrap_or(taken);
    let line = match rule {
        // The record states the number: a line in its bytes is no claim.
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
            // An operator's own document: it bears no mark of an audit.
            spec.writes_no_audit_profile()?;
            if spec.generation == 0 {
                spec.generation = minted;
                0
            } else {
                spec.generation
            }
        }
    };
    // The validator's word comes first: the digest reads no line the
    // canonical form leaves out, so equal digests admit nothing. The digest
    // is taken once, above, and handed on.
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
    // A record above the standing number is that number's document, not the
    // standing one's again: it runs, so the next number minted is above it.
    let recorded_above = matches!(rule, Line::Record(number) if number > standing);
    if !recorded_above && (line == 0 || line == standing) {
        if standing_digest == Some(digest) {
            // The standing generation's document again, or in another form.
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

/// The number above `taken`, the highest one taken: refused by name where
/// none is left.
fn next_number(taken: u64) -> Result<u64, SpecRejected> {
    taken
        .checked_add(1)
        .ok_or(SpecRejected::NoNumberLeft { taken })
}

/// The rule of the store's entry in its own words: a number at or under
/// the standing one is refused by naming it.
pub(crate) fn above(standing: u64, offered: u64) -> Result<(), StaleGeneration> {
    if offered <= standing {
        return Err(StaleGeneration { standing, offered });
    }
    Ok(())
}

/// A panic's message, where it has one.
fn fault_text(fault: &(dyn Any + Send)) -> String {
    fault
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| fault.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic with no message".to_owned())
}

/// Runs `pass`, a document's own, with its fault held: a panic of it is a
/// refusal by name. A host's check at its file's watch runs under it too.
pub(super) fn holding<T>(
    pass: impl FnOnce() -> Result<T, SpecRejected>,
) -> Result<T, SpecRejected> {
    panic::catch_unwind(AssertUnwindSafe(pass)).unwrap_or_else(|fault| {
        // The text first: a payload's own drop can panic, and it is freed
        // under a catch of its own.
        let told = fault_text(fault.as_ref());
        framework::release(fault);
        Err(SpecRejected::Faulted(told))
    })
}

/// A dry run's answer over the generation `standing`, by a document's own
/// `pass` against it: the caller's guard against that generation, the pass,
/// then the rule of the store's entry in its own words (a number at or
/// under the standing one is refused by naming it), and what a host must
/// feed before and after. The pass reads the document by its caller's rule
/// and validator. Nothing is applied, held or counted.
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
            // The standing document again: the feed stands.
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

/// What an apply of `document` would do against `standing`, with nothing
/// applied: the dry run of a host that runs a document and keeps no store
/// for it. `standing` is the generation that host runs, `stages` the ones
/// it validated that generation over, and `denied_headers` the header names
/// it denies a document's view.
///
/// It answers as [`DocumentManager::dry_run`] does where no spec store is
/// bound. `expected` guards the call with the digest its caller read as
/// standing, and an empty one guards nothing. The document's own pass runs with
/// its fault held, and its `generation` line is a claim of any number above the
/// standing one. The answer tells the number an apply would run the document
/// under and what a host must feed before and after. It reserves no number and
/// counts nothing.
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

/// The pass of a document its controller pushed to a host that runs a
/// document and keeps no store for it, as [`dry_run_against`] names that
/// host's generation, stages and denied header names. The document runs
/// under the next number of the host's own ([`Line::Pushed`]), and one
/// whose digest is the standing one's is no change. The pass runs with its
/// fault held. Nothing is applied, held or counted. It answers the
/// generation the document validated into, none where it is the standing
/// document again, and the document as read under its number.
///
/// One standing document is a change under its own digest: one whose
/// `share: auto` stands as one host alone, where `stages` state a count of
/// hosts ([`StageRegistry::stating_hosts`]). Under them its `auto` follows
/// the count, so it validates into the next number. A host that started
/// under its controller's document takes that document's first push so.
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

/// A source with no further admission uses the store's own publication.
fn publish_local(store: &MemoryStore, spec: AppliedSpec) -> Result<bool, StaleGeneration> {
    store.apply(spec).map(|()| true)
}

/// The refusal of a write where no spec store is bound: the document has
/// nowhere to be persisted.
fn no_spec_store() -> SpecRejected {
    SpecRejected::Unpersisted("no spec store is bound".to_owned())
}

/// What a write answers: the number its document runs under, its digest,
/// and what a host must feed under it, `None` where it is the standing
/// document again.
type Written = (u64, Digest, Option<Vec<NeedsRow>>);

/// A host's manager of its policy document: the pass, the numbering, the
/// no-change rule, the held document and counts. With a spec store it also
/// owns the directory and the generations a rollback can name.
pub struct DocumentManager {
    store: Arc<MemoryStore>,
    /// The stages a document may name: the ones the bind was handed, the
    /// host's own among them.
    catalog: Arc<StageRegistry>,
    denied_headers: Vec<String>,
    validate: Validate,
    /// The host's hook behind a generation's entry, where it handed one
    /// ([`Self::telling`]).
    #[cfg(feature = "controller")]
    entered: Option<Entered>,
    /// One apply at a time: the standing number is read, the document's
    /// pass run and the store's entry called under this lock, and a spec
    /// store's directory is written under it alone. No reader takes it. It
    /// holds the spec store, once one is bound.
    applying: Mutex<Option<SpecStore>>,
    /// One side of a store's bind: the bind holds this from before it
    /// applies a generation on file until the directory is set,
    /// and a dry run holds it while it reads the standing generation and
    /// the source's rule. No apply and no reader takes it.
    binding: Mutex<()>,
    /// The spec store's directory itself, open, once one is bound: the
    /// source takes writes, and the read call reads a generation on file
    /// through it, under no lock of the door.
    dir: OnceLock<Arc<File>>,
    /// The generations on file under a spec store, ascending, as the read
    /// call answers them. Written under the door's lock, at the bind and at
    /// each write; a reader copies one entry out.
    on_file: Mutex<Vec<Retained>>,
    /// The standing generation's document. An apply swaps it under this
    /// lock with its call of the store's entry, so a reader sees the number
    /// and the document move together and waits on no validation. `None`
    /// until a source has applied its first document.
    held: Mutex<Option<Held>>,
    /// The highest number on file when a spec store was bound, refused
    /// generations among them; 0 where none is bound.
    highest_at_bind: AtomicU64,
    /// The generations above the one a spec store's bind ran that it refused.
    #[cfg(any(test, feature = "controller"))]
    refused_at_bind: OnceLock<Vec<u64>>,
    applied: AtomicU64,
    rejected: AtomicU64,
}

impl DocumentManager {
    /// The door over `store`, for the stages of `catalog` and the header
    /// names the host denies.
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

    /// [`DocumentManager::new`] with a supplied validator.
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

    /// The door with a host's hook behind each generation that enters
    /// ([`Self::enter`]): handed once, at the door's making, as its
    /// validator is. A door that was handed none calls nothing.
    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) fn telling(mut self, entered: Entered) -> Self {
        self.entered = Some(entered);
        self
    }

    /// Applies a source's document through the store's own entry. A host
    /// with one source can apply its start's document here. For an
    /// operator write, use [`DocumentManager::enforce`]. A refusal is counted,
    /// once, and the running generation stays.
    pub fn apply(&self, document: Vec<u8>, format: Format) -> Result<ApplyOutcome, SpecRejected> {
        self.apply_where(document, format, |_| None, publish_local)
    }

    /// Applies a source's `document`. Before and after the pass, `unread`
    /// can return an outcome by the standing number. The apply lock is
    /// held during both callbacks. For a changed document, `publish` runs
    /// the store's entry under the document lock. It can return `false`
    /// to leave both the store and the door as they were. An unchanged
    /// document does not call `publish`. A refusal is counted as
    /// [`DocumentManager::apply`] counts one.
    ///
    /// Both callbacks run under the door's locks. Neither may call a
    /// method of this door: `status`, `document` and the other reads take
    /// the same locks and would wait on themselves.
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

    /// Reports the pass, or its refusal, under the apply lock before the
    /// second admission check. Reports the standing
    /// number and digest under the document lock after a publication or
    /// when the standing document is applied again.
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
            // It runs already. Where no bytes of it are held, these are
            // kept, so the read call has the standing one.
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

    /// Publishes `next` and keeps its bytes under the lock a reader takes,
    /// so the number and the bytes move together. A publication that
    /// lands is reported under that lock, then counted and logged once.
    ///
    /// Every generation that takes force passes here, under the door's
    /// lock its caller holds: an apply's, a spec store's bind's, a store's
    /// write's and a followed generation's. So a host's hook
    /// ([`Self::telling`]) runs here, once a generation: behind the store's
    /// entry and outside the document lock, and under the door's lock
    /// still, so two entries run it in the order they entered. It runs
    /// behind the count and the log's line. A publication that does not
    /// land runs none. A hook that panics leaves the generation in force,
    /// counted and logged, with what the hook had not done yet.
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

    /// A document's pass against the generation that stands, with its fault
    /// held: a panic of the pass is a refusal by name.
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

    /// [`Self::pass`], with the document as read beside what the pass
    /// found: for a caller that reads the document on.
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

    /// The highest number a write may not take: the standing one, or a
    /// higher one on file at the store's bind, so no generation the bind
    /// refused gives its number again.
    fn taken(&self, standing: u64) -> u64 {
        standing.max(self.highest_at_bind.load(Ordering::Relaxed))
    }

    /// Admits a source that passes its document and applies none. Such a
    /// source is the start of a replica under a shared lease.
    ///
    /// The whole step holds the apply lock, as an apply does. A spec store
    /// bound here refuses the source as a second one. Then `admit` runs the
    /// caller's pass against the generation that stands. Where it admits
    /// and no generation stands, the store keeps its unbound start, under
    /// which a controller makes no decision.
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

    /// Takes the apply lock for a follower's event ([`FollowerTurn`]). The
    /// caller takes it ahead of the event's pass. The turn holds it to its
    /// commit or its drop.
    #[cfg(feature = "controller")]
    pub(crate) fn follower_turn(&self) -> FollowerTurn<'_> {
        FollowerTurn {
            door: self,
            applying: self.applying.lock(),
        }
    }

    /// The catalog a document is validated over, the host's own stages and
    /// plugins among its rows.
    #[cfg(feature = "controller")]
    pub(crate) fn catalog(&self) -> &StageRegistry {
        &self.catalog
    }

    /// Whether a document is held: a source applied one, or a leader's
    /// generation was followed.
    #[cfg(feature = "controller")]
    pub(crate) fn holds(&self) -> bool {
        self.held.lock().is_some()
    }

    /// The held document, where it is `generation`'s. The read takes the
    /// lock a publication holds across the store's entry and the swap.
    #[cfg(feature = "controller")]
    pub(crate) fn held_under(&self, generation: u64) -> Option<Document> {
        let held = self.held.lock();
        held.as_ref()
            .filter(|held| held.generation == generation)
            .map(Held::document)
    }

    /// Whether the held document is `generation`'s, in `format`, with the
    /// bytes `document`. The bytes are compared, never a digest.
    #[cfg(feature = "controller")]
    pub(crate) fn holds_bytes(&self, generation: u64, format: Format, document: &[u8]) -> bool {
        self.held.lock().as_ref().is_some_and(|held| {
            held.generation == generation && held.format == format && held.document == document
        })
    }

    /// Runs `observe` under the lock a publication takes. It hands the
    /// generation that stands, its digest, and its base where this door
    /// holds that generation's document and the document is an audit's.
    /// What a source records there stands in one order with every entry,
    /// whichever thread runs first.
    #[cfg(feature = "controller")]
    pub(crate) fn observing(&self, observe: impl FnOnce(u64, Option<Digest>, Option<audit::Base>)) {
        let entry = self.held.lock();
        let (number, digest) = self.standing();
        let stands = entry.as_ref().filter(|held| held.generation == number);
        observe(number, digest, stands.and_then(|held| held.audit));
    }

    /// The standing number and digest, from one load, where `expected`
    /// guards nothing against them ([`guard`]).
    #[cfg(feature = "controller")]
    pub(crate) fn guarded(&self, expected: &str) -> Result<(u64, Option<Digest>), EnforceRefused> {
        guard(self.store.snapshot().spec(), expected)
    }

    /// What an apply of `document` would do at this instant, with nothing
    /// applied, held or counted: the caller's guard against the generation
    /// that stands now, the document's pass
    /// against that same generation, then the rule of the store's entry in
    /// its own words (a number at or under the standing one is refused by
    /// naming it), and what a host must feed before and after. One load
    /// serves the four, taken with the source's rule on one side of a
    /// store's bind. The number answered is the one an apply would run
    /// the document under now. It reserves nothing: an apply that lands
    /// first takes it.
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

    /// Binds `dir` as the spec's source, at a start: the newest generation
    /// on file that runs is applied under the number its name states, every
    /// generation on file is listed for the read call, and the write calls
    /// are taken from then on. Each newer generation whose document was
    /// refused, at its parse or by the validator, is counted and logged as
    /// [`Self::reject`] does, and stays on file; a write is numbered above
    /// it. A store where no generation runs refuses the bind by the newest
    /// one. So do a file that is not read and a generation the store cannot
    /// run under its own number ([`Unrestored::Halts`]): no older one is
    /// tried. A source bound before this one refuses it too. An
    /// older file that is no document of this build stays on file and is
    /// not listed: the read call does not answer it.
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
        // A dry run reads on one side of what follows.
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
                    // A refused generation is listed as stored, read or not:
                    // the read call answers its bytes.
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

    /// Applies the generation `persisted` of `dir` as the store's own
    /// record: under its file's number, whatever line its bytes write, as
    /// applied when its file was written. It answers the generation as the
    /// read call lists it. From then on the generation stands, with its
    /// bytes held: a store that runs its document already holds them under
    /// the file's number, and one that runs any generation above that
    /// number halts the bind.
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

    /// The generation `persisted` of `dir`, whose document this build does
    /// not read, as the read call lists it: when its file was written, and
    /// no digest.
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

    /// The generation `persisted` of `dir` as the read call lists it: its
    /// digest by the first steps of a document's pass ([`digested`]), a
    /// fault held as the pass holds one, when its file was written, and
    /// whether its document bears an audit's mark.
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

    /// Applies an operator's document where a spec store is bound: the
    /// caller's guard against the generation that stands, the document's
    /// pass, then the document persisted in the store's directory and only
    /// then handed to the store's entry, all under the door's one lock. The
    /// call writes the next number. The standing document
    /// again is no change: nothing is persisted and nothing counted. A
    /// document that does not run, or that the directory does not take, is
    /// refused with the running generation kept, and counted as rejected.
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

    /// Applies an operator's document as an audit where a spec store is
    /// bound: the document serves no request, and its profiles run as
    /// shadows beside the standing document's bindings. The caller's guard
    /// is read as an enforce's, and the document passes as an enforce's
    /// does: one that would not run alone audits nothing. The door then
    /// composes it into the standing document: that document as it
    /// stands, with each audited profile copied in under `audit/` and its
    /// own name and named as the shadow of the binding at its place. It
    /// writes the composed document out as YAML and applies that as
    /// [`DocumentManager::enforce`] applies a document, under the next
    /// number: its pass, its file, then the store's entry, under the
    /// door's one lock.
    ///
    /// The answer's digest is the composed document's, and the read call
    /// answers its bytes, which hold no comment and no layout of the
    /// standing document's. The generation is an audit's from then on, in
    /// the status and in the read call, until another document is
    /// enforced. An audit over a standing audit replaces it. One that
    /// composes the standing document again is no change, whether its
    /// document writes no line, the standing one or the next.
    ///
    /// A document that does not run alone, one an audit cannot run beside
    /// the standing document ([`SpecRejected::Audit`]), and a composed
    /// document the validator or the directory does not take are refused
    /// with the running generation kept, and counted as rejected. So is
    /// every audit of this call where no spec store is bound, in the words
    /// an enforce is refused by there: a controller under a file enters
    /// its audits by a call of its own, which writes nothing. An audit runs
    /// beside a standing document: where this door holds none, none is
    /// held.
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

    /// [`DocumentManager::audit`] for a controller whose source is a file:
    /// the composed document is entered as the next generation and written
    /// nowhere. No call writes a file, and a file states one document, so
    /// the audit stands in memory beside it: the file's next document
    /// replaces it as it replaces any generation, and a host that starts
    /// reads its file and knows of no audit.
    ///
    /// `leads` is the host's word that it publishes now, asked ahead of
    /// the guard and last under the store's entry
    /// ([`MemoryStore::apply_admitted`]): a source's entry is admitted
    /// while its replica leads, and so is this one. Where it says no,
    /// nothing is read, entered or counted, and the answer is `None`.
    ///
    /// The guard, the audited document's pass, the composition and the
    /// composed document's pass are the audit's of a spec store, and so
    /// are the refusals and their count. A spec store bound here refuses
    /// the call as a second source: its audits are written. `on_standing`
    /// runs under the lock of the bytes held, behind the entry, with the
    /// composed document's number, its digest and its base.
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

    /// The bytes this door holds of the standing generation, `standing`,
    /// with their form: what an audit composes over. An audit runs beside
    /// a standing document: where this door holds none, none is held.
    fn stood_under(&self, standing: u64) -> Result<(Vec<u8>, Format), EnforceRefused> {
        let stands = {
            let held = self.held.lock();
            let held = held.as_ref().filter(|held| held.generation == standing);
            held.map(|held| (held.document.clone(), held.format))
        };
        stands.ok_or_else(|| EnforceRefused::NotHeld(self.not_held(standing)))
    }

    /// The document an audit of `document` writes over the standing one,
    /// `stands` as its source wrote it, with the digest of what was
    /// composed: the audited document's own pass, as an apply call's
    /// document passes, then the composition and its text
    /// ([`audit::written`]). A fault of the composition is held as a
    /// pass's is.
    ///
    /// The audited document's own line claims the number the composed
    /// document runs under: the next one, or the standing one where the
    /// audit composes the standing document again. So the pass holds the
    /// line to that range and reads no standing digest, which behind an
    /// audit is the composed document's. Under the standing line any other
    /// composition is refused as changed under it, by the composed digest.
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
            // Where no number is left, the composed document runs under
            // none: its pass refuses it, unless it is the standing one.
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

    /// Applies a retained document again where a spec store is bound: the document of
    /// `wanted`, a generation on file, is read from its file and written as
    /// [`DocumentManager::enforce`] writes one, under the next number whatever
    /// line its bytes write: its pass, its file, then the
    /// store's entry, under the door's one lock. The standing generation's
    /// document is no change. A generation that is not on file is not held.
    /// A document that does not run now, or that the directory does not
    /// give or take, is refused with the running generation kept, and
    /// counted as rejected. So is every roll back where no spec store is
    /// bound, in the words an enforce is refused by there.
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

    /// A write's answer: the number its document runs under, with the feed
    /// before and after it, or its refusal, counted.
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

    /// One entry under the door's lock with no write: the pass of an
    /// audit's composed document, `document`, held to the digest of what
    /// was composed, then the store's entry, admitted while `leads` says
    /// so. It answers as a write does ([`Self::write`]), and none where
    /// the entry was not admitted: nothing was entered.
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

    /// One write under the door's lock: the pass, the persist, the entry,
    /// then the read call's list. A number that is not above the standing
    /// one is refused in the entry's words before a file is written, as a
    /// dry run refuses it. A generation the entry itself refuses goes off
    /// file again, and where it does not the refusal is a failed write's,
    /// which says both. It answers the number the document runs
    /// under with its digest, and what a host must feed under it: `None`
    /// where it is the standing document again, which is no change.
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
            // What was persisted goes before the door's lock does: a start
            // never reads a generation the entry refused. Where it does not
            // go, the store says what stays, beside the refusal.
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

    /// Counts and logs a document a running source did not apply, its own
    /// finding included (a file it could not read): one event and one count
    /// a document, and the running generation stays.
    pub(crate) fn reject(&self, rejected: SpecRejected) -> SpecRejected {
        self.count_rejected(&rejected);
        rejected
    }

    /// The count and the event of [`Self::reject`], for any refusal.
    fn count_rejected(&self, rejected: &dyn fmt::Display) {
        self.rejected.fetch_add(1, Ordering::Relaxed);
        warn!(
            generation = self.generation(),
            error = %rejected,
            "policy spec rejected: the running generation stays"
        );
    }

    /// The apply counter by result, as it stands.
    pub fn apply_counts(&self) -> ApplyCounts {
        ApplyCounts {
            applied: self.applied.load(Ordering::Relaxed),
            rejected: self.rejected.load(Ordering::Relaxed),
        }
    }

    /// Whether the spec's source takes writes: a spec store is bound. A
    /// host asks before it offers an [`enforce`](Self::enforce) or a
    /// [`roll_back`](Self::roll_back).
    pub fn writable(&self) -> bool {
        self.dir.get().is_some()
    }

    /// The spec slice of the operators' snapshot, or `None` where the
    /// host has no spec source: the number and the digest the
    /// store runs, the time its document was applied where this door holds
    /// that document, and the generations on file that a rollback can name
    /// beside the standing one, ascending. A file keeps its one document,
    /// so nothing is retained under it. The holder's lock is held across
    /// the list's read: an apply swaps the holder before it lists its file,
    /// so no number of an apply in flight is told as retained.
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

    /// How many generations a start refused above the one the store runs,
    /// whoever applied it.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn refused_above_standing(&self) -> u64 {
        let standing = self.generation();
        let refused = self.refused_at_bind.get().map_or(0, |refused| {
            refused.iter().filter(|&&number| number > standing).count()
        });
        u64::try_from(refused).unwrap_or(u64::MAX)
    }

    /// The generations on file as a refusal names them, under a spec store.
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

    /// Why no document is held for `asked`, as things stand.
    pub(crate) fn not_held(&self, asked: u64) -> NotHeld {
        let held = self.held.lock().as_ref().map(|held| held.generation);
        NotHeld {
            asked,
            held,
            standing: self.generation(),
            on_file: self.listed(),
        }
    }

    /// How this door reads a document's own line: as an apply call's where
    /// a spec store is bound, else as a file's.
    fn line(&self) -> Line {
        if self.writable() {
            Line::Next
        } else {
            Line::Claim
        }
    }

    /// The generation the store runs.
    pub(crate) fn generation(&self) -> u64 {
        self.store.snapshot().spec().generation()
    }

    /// The highest term this replica led ([`MemoryStore::led`]).
    #[cfg(feature = "controller")]
    pub(crate) fn led(&self) -> u64 {
        self.store.led()
    }

    /// The standing generation's document for `wanted` (`0`: the standing generation):
    /// the source's bytes with the number, the digest and the format beside
    /// them.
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

    /// A file read prepared from the generations on file. The caller
    /// can run it off its main threads. A document this build does not
    /// read is answered as stored, unless it is over the size bound: the
    /// read holds one bound's bytes at most.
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

/// The door's apply lock, held for a follower's event
/// ([`DocumentManager::follower_turn`]). The turn holds it from ahead of
/// the event's pass to its commit or its drop. No apply and no second
/// source comes between the two.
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

    /// Commits a generation the turn passed, and ends the turn
    /// ([`DocumentManager::enter`]). `at` is the place of the leader's
    /// event, which the store's entry journals. A restore hands none: its
    /// snapshot stands at one place for all it holds.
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

    /// Commits an event that changes nothing here, and ends the turn. The
    /// store journals the event's place alone, under `number`.
    pub(crate) fn place(self, at: Position, number: u64) {
        self.door.store.follow_generation_place(at, number);
    }
}

impl Held {
    /// The source's bytes and the record beside them.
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
