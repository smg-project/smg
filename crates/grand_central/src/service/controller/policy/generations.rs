//! The controller's policy source and replica over the operators' door ([`DocumentManager`]).

use std::{
    ops::Deref,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use parking_lot::Mutex;
use tokio::{sync::watch, task::JoinError};
use tracing::{debug, info, warn};

use super::super::{
    replication::standby::Lag,
    warm_lists, wire,
    workers::{
        membership::MembershipCalls,
        worker_wire::{self, Refused as Unfollowed},
    },
};
pub(crate) use crate::document::operator::{
    spec_file::Leading, ApplyOutcome, Format, SpecRejected,
};
use crate::{
    document::{
        operator::{
            above, audit, over_bound, spec_file::Door, Checked, DocumentManager, DryRun,
            EnforceRefused, Entered, FollowerTurn, Held, Line, Preparing, SerialTurn,
        },
        spec::{AppliedSpec, Digest, OverloadSwitch, PolicySpec, SpecError},
    },
    service::{elector::Fence, proto},
    stages::registry::StageRegistry,
    store::{MemoryStore, Position, RestoredSpec, StaleGeneration, StoreCheckpoint, WorkerRow},
    worker_host::{Members, Objects},
};

fn lead_under(fence: Option<&Fence>) -> Option<Leading> {
    match fence {
        None => Some(Leading::Alone),
        Some(fence) => fence.leader_term(Instant::now()).map(Leading::Term),
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Handed {
    Stood,
    Unstood {
        digest: Digest,
        /// Its own `generation` line, 0 where it states none. A digest reads no line, so
        /// [`stood`] checks it too.
        line: u64,
    },
    Undigested,
}

/// A base of a higher number is the newer word and has not stood: a take applies it.
fn stood(
    (handed, line): (Digest, u64),
    (generation, standing): (u64, Digest),
    base: Option<audit::Base>,
) -> bool {
    (handed == standing && (line == 0 || line == generation))
        || base.is_some_and(|base| base.is(handed) && line < generation)
}

fn file_of(checked: Result<&Checked, &SpecRejected>) -> Option<(Digest, u64)> {
    match checked {
        Ok(passed) => Some((passed.digest, passed.line)),
        Err(SpecRejected::ChangedUnderItsLine {
            generation,
            offered,
            ..
        }) => Some((*offered, *generation)),
        Err(_) => None,
    }
}

/// No digest is written longer, so a longer guard names none.
const DIGEST_TEXT_LEN: usize = "sha256:".len() + 64;

pub(crate) const DRY_RUNS_WAITING: usize = 32;

#[derive(Debug)]
pub(crate) enum Unanswered {
    Manager(EnforceRefused),
    Full,
    Unended(JoinError),
}

impl From<EnforceRefused> for Unanswered {
    fn from(refused: EnforceRefused) -> Self {
        Self::Manager(refused)
    }
}

pub(crate) struct Generations {
    door: DocumentManager,
    dry_turn: SerialTurn,
    deferred: Mutex<Option<(Vec<u8>, Format)>>,
    handing: Mutex<()>,
    file_sourced: AtomicBool,
    file_restless: AtomicBool,
    fence: Option<Arc<Fence>>,
    takes: watch::Sender<u64>,
    /// A replica that follows writes it under the lock of the door's `held`, which entries also
    /// take.
    handed: Mutex<Handed>,
    unfollowed: Mutex<Option<Unfollowable>>,
    file: Mutex<Option<(Digest, u64)>>,
    warned: Mutex<Option<(Digest, u64, u64, u64)>>,
    lag: Arc<Lag>,
    /// The cut's term of a restore that stated no generation, `0` once a leader's document lands.
    lost: AtomicU64,
    synced_term: AtomicU64,
    /// Term whose closed lead a restore replaced on this replica, `0` if none.
    replaced: AtomicU64,
    entered: watch::Sender<u64>,
}

impl Deref for Generations {
    type Target = DocumentManager;

    fn deref(&self) -> &DocumentManager {
        &self.door
    }
}

macro_rules! one_word {
    ($first:literal) => {
        concat!(
            "the ",
            $first,
            " bindings[0] says, by its block or the block's default: a controller builds its \
             workers with one default set of overload thresholds, so the bindings of its \
             document say one word"
        )
    };
}

fn one_switch(
    document: &PolicySpec,
    digest: Digest,
    catalog: &StageRegistry,
    denied_headers: &[&str],
) -> Result<AppliedSpec, SpecError> {
    if document.plans.pd_pair.overflow.is_some() {
        return Err(SpecError::BadField {
            path: "plans.pd-pair.overflow".to_owned(),
            value: "set".to_owned(),
            reason: "supported only for in-process routing, not the standalone controller",
        });
    }
    let applied = AppliedSpec::validate_digested(document, digest, catalog, denied_headers)?;
    let Some((at, says)) = OverloadSwitch::differs(&document.bindings) else {
        return Ok(applied);
    };
    let reason = if says {
        one_word!("false")
    } else {
        one_word!("true")
    };
    Err(SpecError::BadField {
        path: format!("bindings[{at}].overload.enabled"),
        value: says.to_string(),
        reason,
    })
}

fn states_on(holder: Arc<Objects<Members>>, fence: Option<Arc<Fence>>) -> Entered {
    Box::new(move |store: &MemoryStore| {
        let roles = store.with_snapshot(|world| world.spec().overload_roles());
        let leads = || lead_under(fence.as_deref()).is_some();
        holder.state_overload_roles(store, roles, &leads);
        holder.publish_again();
        warm_lists::warm_all(store, &holder);
    })
}

fn tell_sessions(entered: &watch::Sender<u64>, generation: u64) {
    entered.send_if_modified(|told| {
        let news = *told != generation;
        *told = generation;
        news
    });
}

impl Generations {
    /// The hook runs under the document door's `applying` lock, ahead of the membership door's
    /// turn and the holder's turn (the order of the locks is said at [`Objects`]).
    pub(crate) fn stating(
        store: Arc<MemoryStore>,
        catalog: Arc<StageRegistry>,
        holder: Arc<Objects<Members>>,
        fence: Option<Arc<Fence>>,
        lag: Arc<Lag>,
        membership: Option<Arc<MembershipCalls>>,
    ) -> Self {
        let warm_store = Arc::clone(&store);
        let door = DocumentManager::validating(store, catalog, Vec::new(), one_switch);
        let warm_holder = Arc::clone(&holder);
        let warm_fence = fence.clone();
        let warm: Preparing = Box::new(move |needs, leading, commit| {
            if needs.ring {
                warm_holder.warm_rings();
                #[cfg(test)]
                tests::after_outside_warm();
            }
            let mut run = || {
                warm_holder.turn(|| {
                    if needs.ring {
                        warm_holder.warm_rings();
                    }
                    let published = commit()?;
                    let moved = if published && leading {
                        match lead_under(warm_fence.as_deref()) {
                            Some(Leading::Alone) => {
                                warm_holder
                                    .restate_event_signals_locked(&warm_store, None, &|| true)
                            }
                            Some(Leading::Term(term)) => warm_holder.restate_event_signals_locked(
                                &warm_store,
                                Some(term),
                                &|| lead_under(warm_fence.as_deref()) == Some(Leading::Term(term)),
                            ),
                            None => 0,
                        }
                    } else {
                        0
                    };
                    Ok((published, moved))
                })
            };
            let (published, moved) = match &membership {
                Some(membership) => membership.in_turn(run)?,
                None => run()?,
            };
            if moved > 0 {
                let generation = warm_store.with_snapshot(|world| world.spec().generation());
                info!(
                    generation,
                    moved,
                    "found workers' rows state their cache-event signal again under the spec in force"
                );
            }
            Ok(published)
        });
        let states = states_on(holder, fence.clone());
        let entered = watch::Sender::new(0);
        let told = entered.clone();
        let hook: Entered = Box::new(move |store: &MemoryStore| {
            tell_sessions(
                &told,
                store.with_snapshot(|world| world.spec().generation()),
            );
            states(store);
        });
        Self {
            entered,
            ..Self::over(door.preparing(warm).telling(hook), fence, lag)
        }
    }

    fn over(door: DocumentManager, fence: Option<Arc<Fence>>, lag: Arc<Lag>) -> Self {
        Self {
            door,
            dry_turn: SerialTurn::new(DRY_RUNS_WAITING),
            deferred: Mutex::new(None),
            handing: Mutex::new(()),
            file_sourced: AtomicBool::new(false),
            file_restless: AtomicBool::new(false),
            fence,
            takes: watch::Sender::new(0),
            handed: Mutex::new(Handed::Stood),
            unfollowed: Mutex::new(None),
            file: Mutex::new(None),
            warned: Mutex::new(None),
            lag,
            lost: AtomicU64::new(0),
            synced_term: AtomicU64::new(0),
            replaced: AtomicU64::new(0),
            entered: watch::Sender::new(0),
        }
    }

    /// A session takes the receiver ahead of its read of the standing document, so a generation
    /// that enters between the two is shown by the read or told by the wake.
    pub(crate) fn entries(&self) -> watch::Receiver<u64> {
        self.entered.subscribe()
    }

    pub(crate) fn apply(
        &self,
        document: Vec<u8>,
        format: Format,
    ) -> Result<ApplyOutcome, SpecRejected> {
        self.apply_under(self.lead(), document, format)
    }

    pub(crate) fn apply_under(
        &self,
        lead: Option<Leading>,
        document: Vec<u8>,
        format: Format,
    ) -> Result<ApplyOutcome, SpecRejected> {
        self.apply_where(lead, document, format, true, |_| None)
    }

    fn apply_where(
        &self,
        lead: Option<Leading>,
        document: Vec<u8>,
        format: Format,
        news: bool,
        unread: impl Fn(u64) -> Option<ApplyOutcome>,
    ) -> Result<ApplyOutcome, SpecRejected> {
        self.door.apply_notifying(
            document,
            format,
            |standing| {
                unread(standing)
                    .or_else(|| (!self.leads(lead)).then_some(ApplyOutcome::Waits(standing)))
            },
            |store, spec| store.apply_admitted_deferred(spec, || self.leads(lead)),
            |checked| {
                if news {
                    match checked {
                        // It rested and passed, also where the lead is lost before it runs.
                        Ok(passed) => {
                            self.sourced(passed.digest, passed.line);
                            self.restless(false);
                        }
                        Err(_) => {
                            *self.handed.lock() = Handed::Undigested;
                            *self.file.lock() = file_of(checked);
                        }
                    }
                }
            },
            |generation, digest| {
                self.stands(generation, digest, None);
                tell_sessions(&self.entered, generation);
            },
        )
    }

    fn leads(&self, lead: Option<Leading>) -> bool {
        lead.is_some() && self.lead() == lead
    }

    pub(crate) async fn dry_run_in_turn(
        self: &Arc<Self>,
        expected: String,
        document: Vec<u8>,
        format: Format,
    ) -> Result<DryRun, Unanswered> {
        if over_bound(&document).is_some() || expected.len() > DIGEST_TEXT_LEN {
            return self
                .dry_run(&expected, &document, format)
                .map_err(Into::into);
        }
        let Some(turn) = self.dry_turn.take().await else {
            return Err(Unanswered::Full);
        };
        let door = Arc::clone(self);
        let pass = tokio::task::spawn_blocking(move || {
            let _held = turn;
            door.dry_run(&expected, &document, format)
                .map_err(Into::into)
        });
        pass.await
            .unwrap_or_else(|join| Err(Unanswered::Unended(join)))
    }

    pub(crate) fn bound(&self) -> bool {
        self.file_sourced.load(Ordering::Relaxed) || self.holds()
    }

    pub(crate) fn read(&self, wanted: u64) -> Result<proto::PolicySpecDocument, Unanswered> {
        self.document(wanted)
            .map(wire::spec_document)
            .map_err(|not_held| EnforceRefused::NotHeld(not_held).into())
    }
}

const NOT_ABOVE: &str = "a generation that is not above the one this replica runs";

const NUMBER: &str = "generation.status.generation";

impl Generations {
    pub(crate) fn sent(&self, generation: u64) -> proto::GenerationEvent {
        match self.held_under(generation) {
            Some(document) => wire::generation_event(document),
            None => worker_wire::generation_told(generation),
        }
    }

    pub(crate) fn standing_sent(&self) -> proto::GenerationEvent {
        match self.document(0) {
            Ok(document) => wire::generation_event(document),
            Err(not_held) => worker_wire::generation_told(not_held.standing),
        }
    }

    pub(crate) fn start_with(&self, document: Vec<u8>, format: Format) -> Result<(), SpecRejected> {
        match self.fence {
            None => self.apply(document, format).map(drop),
            Some(_) => self.defer(document, format),
        }
    }

    pub(crate) fn starts_deferred(&self) -> bool {
        self.fence.is_some()
    }

    /// An applied start document would run a number of its own, and a number only rises, so the
    /// replica could follow no leader whose generation is not above it.
    fn defer(&self, document: Vec<u8>, format: Format) -> Result<(), SpecRejected> {
        self.admit_deferred(|standing| {
            let Checked {
                digest, line, next, ..
            } = self.pass(standing, &document, format, Line::Claim)?;
            if let Some(next) = next {
                above(standing.0, next.generation())?;
            }
            self.sourced(digest, line);
            *self.deferred.lock() = Some((document, format));
            Ok(())
        })
    }

    pub(crate) fn lead(&self) -> Option<Leading> {
        lead_under(self.fence.as_deref())
    }

    pub(crate) fn at_take(&self) {
        self.takes.send_modify(|takes| *takes += 1);
        self.deferred_now();
    }

    /// The elector's take and the file's watch can call at once: the second waits for the first's
    /// pass and finds what it left, so a refusal is counted once.
    pub(crate) fn deferred_now(&self) {
        let _handing = self.handing.lock();
        let lead = self.lead();
        // The door would answer `Waits`: no copy of the bytes for that.
        if lead.is_none() && self.standing().0 == 0 {
            return;
        }
        let Some((document, format)) = self.deferred.lock().clone() else {
            return;
        };
        let followed = |standing| (standing != 0).then_some(ApplyOutcome::Unchanged(standing));
        match self.apply_where(lead, document, format, false, followed) {
            Ok(ApplyOutcome::Waits(_)) => return,
            Ok(ApplyOutcome::Generation(_) | ApplyOutcome::Unchanged(_)) => {}
            Err(rejected) => {
                self.reject(rejected);
            }
        }
        *self.deferred.lock() = None;
    }

    pub(crate) fn nap(&self, most: Duration) -> Duration {
        let Some(fence) = &self.fence else {
            return most;
        };
        if self.deferred.lock().is_none() {
            return most;
        }
        let now = Instant::now();
        if fence.leader_term(now).is_some() {
            return Duration::ZERO;
        }
        fence
            .turns_at(now)
            .map_or(most, |opens| opens.saturating_duration_since(now).min(most))
    }

    pub(crate) fn takes(&self) -> u64 {
        *self.takes.borrow()
    }

    pub(crate) fn taken(&self) -> watch::Receiver<u64> {
        self.takes.subscribe()
    }

    pub(crate) fn source_stood(&self) -> bool {
        *self.handed.lock() == Handed::Stood
    }

    pub(crate) fn shown(&self, document: Option<&[u8]>, format: Format) {
        let checked = document.map(|document| {
            self.look(self.standing(), document, format, Line::Claim)
                .inspect_err(|rejected| {
                    // A file refused for its line alone differs, and is told as that.
                    if file_of(Err(rejected)).is_none() {
                        warn!(%rejected, "policy spec file does not run on a standby: a takeover will refuse it");
                    }
                })
        });
        let file = checked
            .as_ref()
            .and_then(|checked| file_of(checked.as_ref()));
        let passed = checked.and_then(Result::ok);
        self.observing(|number, standing, base| {
            let stands =
                |handed| standing.is_some_and(|digest| stood(handed, (number, digest), base));
            *self.handed.lock() = match passed {
                Some(Checked { next: None, .. }) => Handed::Stood,
                Some(Checked { digest, line, .. }) if stands((digest, line)) => Handed::Stood,
                Some(Checked { digest, line, .. }) => Handed::Unstood { digest, line },
                None => Handed::Undigested,
            };
            *self.file.lock() = file;
            self.compare_file(number, standing, base);
        });
    }

    pub(crate) fn applied_or_file_digest(&self) -> Option<Digest> {
        self.standing()
            .1
            .or_else(|| self.file.lock().map(|(digest, _)| digest))
    }

    pub(crate) fn known_digests(&self) -> Vec<Digest> {
        let mut digests = self.door.seen_digests();
        let push = |digests: &mut Vec<Digest>, digest: Digest| {
            if !digests.contains(&digest) {
                digests.push(digest);
            }
        };
        if let Some((digest, _)) = *self.file.lock() {
            push(&mut digests, digest);
        }
        if let Some(digest) = self.standing().1 {
            push(&mut digests, digest);
        }
        digests
    }

    pub(crate) fn file_differs(&self, synced: bool) -> bool {
        if !synced || self.file.lock().is_none() {
            return false;
        }
        let (mut differs, led) = (false, self.led());
        self.observing(|number, standing, base| {
            differs = self.differing_file(number, standing, base, led).is_some();
        });
        differs
    }

    /// Whether the last reading of the spec file failed or did not pass, or no look finds the file at
    /// rest: it passed at the start, and only such a reading leaves none behind. A file refused for
    /// its `generation` line differs.
    pub(crate) fn file_faulted(&self) -> bool {
        self.file_restless.load(Ordering::Relaxed)
            || (self.file_sourced.load(Ordering::Relaxed) && self.file.lock().is_none())
    }

    fn differing_file(
        &self,
        number: u64,
        standing: Option<Digest>,
        base: Option<audit::Base>,
        led: u64,
    ) -> Option<(Digest, u64)> {
        let file = (*self.file.lock())?;
        let standing = standing?;
        // Silent until a successor's document stands: after a cut that stated none (`lost`), and
        // under the term this replica led unless a restore replaced that lead (`replaced`).
        let lost = self.lost.load(Ordering::Relaxed);
        let synced = self.synced_term.load(Ordering::Relaxed);
        let replaced = led != 0 && self.replaced.load(Ordering::Relaxed) == led;
        let leaders = (lost == 0 || lost < led) && (led < synced || (replaced && led == synced));
        (leaders && !stood(file, (number, standing), base)).then_some(file)
    }

    pub(crate) fn compare_now(&self) {
        self.observing(|number, standing, base| self.compare_file(number, standing, base));
    }

    pub(crate) fn compares_at_syncs(
        self: Arc<Self>,
        mut stop: watch::Receiver<bool>,
    ) -> impl std::future::Future<Output = ()> + Send {
        let mut syncs = self.lag.syncs();
        async move {
            loop {
                tokio::select! {
                    changed = syncs.changed() => {
                        if changed.is_err() {
                            return;
                        }
                        self.compare_now();
                    }
                    _ = stop.wait_for(|stop| *stop) => return,
                }
            }
        }
    }

    pub(crate) fn streams_under(&self, term: u64) {
        self.synced_term.fetch_max(term, Ordering::Relaxed);
    }

    pub(crate) fn lead_replaced(&self, term: u64) {
        self.replaced.fetch_max(term, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn synced_term(&self) -> u64 {
        self.synced_term.load(Ordering::Relaxed)
    }

    pub(crate) fn restored_without_generation(&self, term: u64) {
        self.lost.store(term, Ordering::Relaxed);
    }

    /// The caller holds the lock of the bytes held.
    fn compare_file(&self, number: u64, standing: Option<Digest>, base: Option<audit::Base>) {
        let led = self.led();
        let synced = self
            .lag
            .read(Instant::now())
            .is_some_and(|(_, lapse)| lapse.synced());
        if self.lead().is_some() || !synced || self.file_restless.load(Ordering::Relaxed) {
            return;
        }
        let differing = self
            .differing_file(number, standing, base, led)
            .map(|(digest, line)| (digest, line, number, led));
        let mut warned = self.warned.lock();
        let new = differing.filter(|differing| *warned != Some(*differing));
        let new = new.zip(standing);
        if let Some(((file_digest, file_generation, _, _), standing_digest)) = new {
            warn!(
                generation = number,
                file_generation,
                %file_digest,
                %standing_digest,
                "this replica's spec file differs from the spec its leader runs"
            );
        }
        *warned = differing;
    }

    fn sourced(&self, digest: Digest, line: u64) {
        *self.handed.lock() = Handed::Unstood { digest, line };
        *self.file.lock() = Some((digest, line));
        self.file_sourced.store(true, Ordering::Relaxed);
    }

    /// The caller holds the lock of the bytes held.
    fn stands(&self, generation: u64, digest: Digest, base: Option<audit::Base>) {
        let mut handed = self.handed.lock();
        let fits = matches!(
            *handed,
            Handed::Unstood { digest: held, line }
                if stood((held, line), (generation, digest), base)
        );
        if fits {
            *handed = Handed::Stood;
        }
        drop(handed);
        self.compare_file(generation, Some(digest), base);
    }

    pub(crate) fn following_snapshot(
        &self,
        told: &proto::GenerationEvent,
    ) -> Result<Following<'_>, Unfollowed> {
        let (Some(status), None) = (&told.status, &told.document) else {
            return self.following(told);
        };
        let (number, turn) = (status.generation, self.follower_turn());
        let (standing, digest) = self.standing();
        if number == standing {
            return Ok(Following {
                door: self,
                turn,
                number,
                change: None,
                confirms: number == 0,
            });
        }
        let (path, why) = if number < standing {
            (NUMBER, NOT_ABOVE)
        } else {
            (
                "generation.document",
                "a generation above the one this replica runs without a document",
            )
        };
        let refusal = Unfollowed { path, why };
        let (ran, told, format) = (standing, number, None);
        let mut kept = self.unfollowed.lock();
        if !kept
            .as_ref()
            .is_some_and(|k| (k.ran, k.told, k.format) == (ran, told, format))
        {
            warn!(generation = told, standing, standing_digest = ?digest, why, "a leader's generation does not run on this replica: the replica keeps its own");
            *kept = Some(Unfollowable {
                ran,
                told,
                format,
                document: Vec::new(),
                refusal,
            });
        }
        Err(refusal)
    }

    /// The bytes are compared, never the digests: a digest is its build's.
    pub(crate) fn following(
        &self,
        told: &proto::GenerationEvent,
    ) -> Result<Following<'_>, Unfollowed> {
        let number = told.status.as_ref().map_or(0, |status| status.generation);
        if number == 0 {
            return Err(Unfollowed {
                path: NUMBER,
                why: "a generation's event names its number",
            });
        }
        let turn = self.follower_turn();
        let following = |turn, change, confirms| Following {
            door: self,
            turn,
            number,
            change,
            confirms,
        };
        let Some(push) = &told.document else {
            return Ok(following(turn, None, false));
        };
        let Some(format) = Format::named(&push.format) else {
            return Err(Unfollowed {
                path: "generation.document.format",
                why: "a form this build does not know",
            });
        };
        let (standing, digest) = self.standing();
        let kept = self.unfollowed.lock();
        if let Some(again) = kept.as_ref().filter(|kept| {
            (kept.ran, kept.told, kept.format) == (standing, number, Some(format))
                && kept.document == push.document
        }) {
            debug!(
                generation = number,
                standing, "a leader's generation this replica refused is sent again"
            );
            return Err(again.refusal);
        }
        drop(kept);
        let refuse = |refusal: Unfollowed| {
            *self.unfollowed.lock() = Some(Unfollowable {
                ran: standing,
                told: number,
                format: Some(format),
                document: push.document.clone(),
                refusal,
            });
            refusal
        };
        if number <= standing {
            let same = number == standing && self.holds_bytes(standing, format, &push.document);
            if same {
                return Ok(following(turn, None, true));
            }
            warn!(
                generation = number,
                digest = %push.digest,
                standing,
                standing_digest = ?digest,
                "a leader's generation is not above the one this replica runs: the replica keeps its own"
            );
            return Err(refuse(Unfollowed {
                path: NUMBER,
                why: NOT_ABOVE,
            }));
        }
        let rule = Line::Record(number);
        let (digest, next, audit) = match self.pass((standing, None), &push.document, format, rule)
        {
            Ok(Checked {
                digest,
                next: Some(next),
                audit,
                ..
            }) => (digest, next, audit),
            Ok(Checked { next: None, .. }) => return Ok(following(turn, None, true)),
            Err(rejected) => {
                warn!(
                    generation = number,
                    error = %rejected,
                    "a leader's generation does not run on this replica: the running generation stays"
                );
                return Err(refuse(Unfollowed {
                    path: "generation.document",
                    why: "a document this replica's build does not run",
                }));
            }
        };
        // The leader's own time where it states one: the read call answers
        // one time for a generation on every replica.
        let applied = told
            .status
            .as_ref()
            .and_then(|status| u64::try_from(status.applied_unix_micros).ok())
            .filter(|micros| *micros != 0)
            .map_or_else(SystemTime::now, |micros| {
                UNIX_EPOCH + Duration::from_micros(micros)
            });
        let kept = Held {
            generation: number,
            digest,
            document: push.document.clone(),
            format,
            applied,
            audit,
        };
        Ok(following(turn, Some((next, kept)), false))
    }
}

impl Door for Generations {
    fn lead(&self) -> Option<Leading> {
        Self::lead(self)
    }

    fn deferred_now(&self) {
        Self::deferred_now(self);
    }

    fn takes(&self) -> u64 {
        Self::takes(self)
    }

    fn taken(&self) -> Option<watch::Receiver<u64>> {
        Some(Self::taken(self))
    }

    fn source_stood(&self) -> bool {
        Self::source_stood(self)
    }

    fn shown(&self, document: Option<&[u8]>, format: Format) {
        Self::shown(self, document, format);
    }

    fn restless(&self, moves: bool) {
        // The comparison that a moving file put off.
        if self.file_restless.swap(moves, Ordering::Relaxed) && !moves {
            self.compare_now();
        }
    }

    fn start_with(&self, document: Vec<u8>, format: Format) -> Result<(), SpecRejected> {
        Self::start_with(self, document, format)
    }

    fn apply_under(
        &self,
        lead: Option<Leading>,
        document: Vec<u8>,
        format: Format,
    ) -> Result<ApplyOutcome, SpecRejected> {
        Self::apply_under(self, lead, document, format)
    }

    fn reject(&self, rejected: SpecRejected) -> SpecRejected {
        DocumentManager::reject(self, rejected)
    }

    fn nap(&self, most: Duration) -> Duration {
        Self::nap(self, most)
    }
}

/// The bytes are the key, never a digest: a digest is its build's.
struct Unfollowable {
    ran: u64,
    told: u64,
    format: Option<Format>,
    document: Vec<u8>,
    refusal: Unfollowed,
}

/// It holds the door's lock: no apply comes between its pass and its entry.
pub(crate) struct Following<'a> {
    door: &'a Generations,
    turn: FollowerTurn<'a>,
    number: u64,
    change: Option<(AppliedSpec, Held)>,
    confirms: bool,
}

impl Following<'_> {
    pub(crate) fn spec<'a>(&'a self, standing: &'a AppliedSpec) -> &'a AppliedSpec {
        self.change.as_ref().map_or(standing, |(next, _)| next)
    }

    pub(crate) fn restore_handed(
        &mut self,
        store: &MemoryStore,
        cut: StoreCheckpoint,
        dropped: Vec<WorkerRow>,
    ) -> Result<bool, Unfollowed> {
        let term = cut.at.term;
        let stale = |stale: StaleGeneration| {
            warn!(
                generation = self.number,
                standing = stale.standing,
                "a leader's generation is not above the one this replica runs: the replica keeps its own"
            );
            Unfollowed {
                path: NUMBER,
                why: NOT_ABOVE,
            }
        };
        let Some((next, kept)) = self.change.take() else {
            let (confirms, door) = (self.confirms, self.door);
            return store
                .restore_handed(cut, dropped, RestoredSpec::Unchanged(self.number), || {
                    if !confirms {
                        door.restored_without_generation(term);
                    }
                })
                .map_err(stale);
        };
        let (base, door) = (kept.audit, self.door);
        let stands = |generation, digest| door.stands(generation, digest, base);
        self.turn
            .restore_handed(cut, dropped, next, kept, stands)
            .map_err(stale)
    }

    pub(crate) fn finish_restored(self, before_entered: impl FnOnce(bool)) {
        let restored = self.turn.finish_restored(before_entered);
        if (restored || self.confirms) && self.door.lost.swap(0, Ordering::Relaxed) != 0 {
            self.door.compare_now();
        }
    }

    /// `at` is none beside a restore, whose snapshot stands at one place for all it holds.
    pub(crate) fn land(self, at: Option<Position>) -> Result<(), Unfollowed> {
        let Self {
            door,
            turn,
            number,
            change,
            confirms,
        } = self;
        let establishes = change.is_some() || confirms;
        let landed = match (change, at) {
            (Some((next, kept)), at) => {
                let base = kept.audit;
                let stands = |generation, digest| door.stands(generation, digest, base);
                turn.enter(at, next, kept, stands).map_err(|stale| {
                    warn!(
                        generation = number,
                        standing = stale.standing,
                        "a leader's generation is not above the one this replica runs: the replica keeps its own"
                    );
                    Unfollowed {
                        path: NUMBER,
                        why: NOT_ABOVE,
                    }
                })
            }
            (None, Some(at)) => {
                turn.place(at, number);
                Ok(())
            }
            (None, None) => Ok(()),
        };
        if landed.is_ok() && establishes && door.lost.swap(0, Ordering::Relaxed) != 0 {
            door.compare_now();
        }
        landed
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/service/controller/policy/generations/tests/mod.rs"]
pub(crate) mod tests;
