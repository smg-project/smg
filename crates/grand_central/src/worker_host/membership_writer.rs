#![cfg_attr(
    not(any(test, feature = "discovery")),
    expect(
        dead_code,
        reason = "A drain's and a removal's rules run at the replica's own door, which the host owns."
    )
)]

use std::{mem, slice, sync::Arc};

#[cfg(feature = "discovery")]
use smg_service_discovery::DISCOVERY_ID_LABEL;
#[cfg(feature = "discovery")]
use smg_worker::{
    identity::endpoint::{endpoint_key, EndpointKey},
    labels::DISCOVERY_PROVIDER_LABEL,
};
use smg_worker::{
    identity::{basic::Worker, builder::rank_url},
    settings::UnhealthyRemovalScope,
};

use super::object::KV_ENGINE_ID_LABEL;
#[cfg(feature = "discovery")]
use super::DISCOVERY;
use crate::{
    engine::{
        view::{Phase, Role, WireModes, WorkerId},
        Engine,
    },
    store::{
        membership::{FactPastBound, NotRegistrant, WorkerFactsChange},
        MembershipChange, MemoryStore, Registrant, WorkerFacts, WorkerRow, WorkerStatus,
    },
};

/// What a write of the membership writer made of the row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MembershipWriteOutcome {
    Registered(WorkerId),
    InPlace(WorkerId),
    Another { old: WorkerId, new: WorkerId },
    Unmoved(WorkerId),
    Draining(WorkerId),
    Removed(WorkerId),
}

/// Nothing was written, except a registration refused as [`MembershipWriteRefused::NotLeading`]
/// after its first write keeps the rows written before the lead was lost.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MembershipWriteRefused {
    NotRegistrant(String),
    Past(FactPastBound),
    Absent,
    NotLeading(String),
    Moved,
    Stands,
    Draining,
    OutOfScope,
}

impl MembershipWriteRefused {
    pub(crate) const OUT_OF_SCOPE: &str = "the row's maker is outside the health removal scope";
}

/// Who asks to drain or remove a row.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Remover<'a> {
    Registrant(&'a Registrant),
    Provider(&'a str),
    Health(UnhealthyRemovalScope),
}

/// Losing the lead leaves an add's earlier rows in place. A retry needs at least one missing row
/// and no retirements, and each present row must be the same maker's and `Unmoved`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Precondition {
    Absent,
    AtRevision(RowRevision),
    /// An upsert: under `found_rows` it retires the engine's rows the call omits.
    Any,
}

/// A row's id in the store and the revision its asker read it at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RowRevision {
    pub row: WorkerId,
    pub revision: u64,
}

/// The object a guarded write replaces, named by the write's verb: the object its asker read and
/// built from.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum Over<'a> {
    /// A replacement by id: a threshold it leaves out is cleared.
    Replaced(&'a Arc<dyn Worker>),
    /// An update in place: a threshold the built worker does not state stays the row's.
    Updated(&'a Arc<dyn Worker>),
}

#[derive(Clone, Copy)]
pub(crate) struct Stated<'a> {
    pub(crate) url: &'a str,
    pub(crate) state: &'a dyn Fn(Option<&WorkerFacts>) -> WorkerFacts,
}

/// Writes, drains and removes worker rows for a host's registration and removal steps.
pub trait MembershipWriter: Send + Sync + 'static {
    /// The callback runs in the door's turn and must leave writes to the door. Facts keyed other
    /// than `url` are refused, since the store writes by the facts' key.
    fn found(
        &self,
        maker: &Registrant,
        expect: Precondition,
        url: &str,
        state: &dyn Fn(Option<&WorkerFacts>) -> WorkerFacts,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused>;

    /// Check the term before each write and removal if leadership can change; on loss, prior writes
    /// stand. Validation precedes the first write.
    fn found_rows(
        &self,
        maker: &Registrant,
        expect: Precondition,
        built: &[Arc<dyn Worker>],
        over: Option<Over<'_>>,
    ) -> Result<Vec<MembershipWriteOutcome>, MembershipWriteRefused>;

    /// Register one built worker: [`found_rows`](Self::found_rows) with one row.
    fn found_built(
        &self,
        maker: &Registrant,
        expect: Precondition,
        built: &Arc<dyn Worker>,
        over: Option<Over<'_>>,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        let wrote = self.found_rows(maker, expect, slice::from_ref(built), over)?;
        wrote.first().copied().ok_or(MembershipWriteRefused::Moved)
    }

    /// Mark the row the asker saw as draining. Its revision stays the same.
    fn drained(
        &self,
        by: Remover<'_>,
        url: &str,
        seen: RowRevision,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused>;

    /// Remove the row the asker saw under the registered URL.
    fn gone(
        &self,
        by: Remover<'_>,
        url: &str,
        seen: RowRevision,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused>;
}

pub(crate) trait Turn {
    fn asks_events(&self, facts: &WorkerFacts) -> bool;

    fn row(&self, id: WorkerId) -> Option<WorkerRow>;

    fn row_under(&self, url: &str) -> Option<WorkerRow>;

    fn rows_of(&self, engine: &str) -> Vec<WorkerRow>;

    #[cfg(feature = "discovery")]
    fn discovery_rows_at(&self, _endpoint: &EndpointKey) -> Vec<WorkerRow> {
        Vec::new()
    }

    /// `None` where another writer moved the row, or where the term or its lease ended ahead of the
    /// row's event; the routine then asks [`Self::check_term`].
    fn upsert(&self, facts: WorkerFacts, maker: Registrant) -> Option<MembershipChange>;

    fn remove(&self, id: WorkerId, revision: u64) -> Option<MembershipChange>;

    fn connect(&self, id: WorkerId, revision: u64);

    /// Returns `false` where another writer moved the row, or the turn's term or its lease ended
    /// ahead of the status's event.
    fn drain(&self, id: WorkerId, revision: u64) -> bool;

    fn check_term(&self) -> Result<(), MembershipWriteRefused> {
        Ok(())
    }

    fn life(&self) -> Result<u64, MembershipWriteRefused>;

    fn room(&self, facts: &WorkerFacts, maker: &Registrant) -> Result<(), MembershipWriteRefused>;

    fn laid(&self, _: &WorkerRow) {}

    fn told(&self, _: MembershipWriteOutcome) {}
}

pub(crate) fn asks_events_under(facts: &WorkerFacts, store: &MemoryStore) -> bool {
    store.deciding(|world| asks_events(facts, world.spec().engine()))
}

fn asks_events(facts: &WorkerFacts, engine: &Engine) -> bool {
    facts.wire_modes.contains(WireModes::GRPC)
        && facts
            .models
            .first()
            .is_some_and(|model| engine.needs_for(model, phase_of(facts.role)).events)
}

pub(super) const fn phase_of(role: Role) -> Phase {
    match role {
        Role::Single => Phase::Single,
        Role::Prefill => Phase::Prefill,
        Role::Decode => Phase::Decode,
        Role::Encode => Phase::Encode,
    }
}

fn made_by(row: &WorkerRow, maker: &Registrant) -> Result<(), MembershipWriteRefused> {
    row.made_by(maker)
        .map_err(|not| MembershipWriteRefused::NotRegistrant(not.to_string()))
}

/// If the term has ended it is refused as not leading, whatever refused the write; otherwise as a
/// row another writer moved.
fn unwritten(turn: &impl Turn) -> MembershipWriteRefused {
    turn.check_term()
        .err()
        .unwrap_or(MembershipWriteRefused::Moved)
}

fn seen_row(
    turn: &impl Turn,
    url: &str,
    seen: RowRevision,
) -> Result<WorkerRow, MembershipWriteRefused> {
    let row = turn.row_under(url).ok_or(MembershipWriteRefused::Absent)?;
    if (row.id, row.revision) != (seen.row, seen.revision) {
        return Err(MembershipWriteRefused::Moved);
    }
    Ok(row)
}

const RANKS: MembershipWriteRefused = MembershipWriteRefused::Past(FactPastBound {
    fact: "dp_rank",
    why: "a registration states every rank of one engine under its own URL",
});

pub(crate) type Reading = fn(&dyn Worker, Option<&WorkerFacts>, Option<Over<'_>>) -> WorkerFacts;

pub(crate) fn stating<T>(
    built: &[Arc<dyn Worker>],
    over: Option<Over<'_>>,
    read: Reading,
    write: impl FnOnce(&[Stated<'_>]) -> T,
) -> T {
    let states: Vec<_> = built
        .iter()
        .map(|worker| move |standing: Option<&WorkerFacts>| read(worker.as_ref(), standing, over))
        .collect();
    let rows: Vec<_> = built
        .iter()
        .zip(&states)
        .map(|(worker, state)| Stated {
            url: worker.url(),
            state,
        })
        .collect();
    write(&rows)
}

pub(crate) type Ready = (WorkerFacts, Option<(WorkerId, WorkerFactsChange)>);

/// A row under the engine's own URL with no rank is the engine whole at any width it states: a
/// worker serving several engines over one connection states their count and no rank.
fn states_the_engine_whole(ready: &[Ready]) -> bool {
    matches!(ready, [(only, _)] if only.key == only.engine && only.dp_rank == 0)
}

fn standing_under(
    turn: &impl Turn,
    expect: Precondition,
    url: &str,
) -> Result<Option<WorkerRow>, MembershipWriteRefused> {
    Ok(match expect {
        Precondition::AtRevision(seen) => Some(seen_row(turn, url, seen)?),
        Precondition::Absent | Precondition::Any => turn.row_under(url),
    })
}

fn ready_row(
    turn: &impl Turn,
    maker: &Registrant,
    expect: Precondition,
    Stated { url, state }: &Stated<'_>,
    standing: Option<WorkerRow>,
) -> Result<Ready, MembershipWriteRefused> {
    if let Some(row) = &standing {
        // An add of several rows asks no maker here: what it meets is judged over its rows
        // together, and its refusal is the same whoever made the row ([`same_add`]).
        if expect != Precondition::Absent {
            made_by(row, maker)?;
        }
        // A draining row is leaving. Laid over, it would take the URL's next life and its
        // removal would leave the worker: the removal wins over a replacement.
        if matches!(expect, Precondition::AtRevision(_)) && row.status == WorkerStatus::Draining {
            return Err(MembershipWriteRefused::Draining);
        }
    }
    let mut facts = state(standing.as_ref().map(|row| &row.facts));
    if facts.key != *url {
        return Err(MembershipWriteRefused::Past(FactPastBound {
            fact: "key",
            why: "the facts name the URL of the call",
        }));
    }
    // The host states the row's stream in the write that makes the row: the follow is told of
    // a worker once for each object laid, and reads the row then.
    facts.signals.events = turn.asks_events(&facts);
    if let Some(row) = &standing {
        facts.incarnation = row.facts.incarnation;
        keep_engine_id(&mut facts, row, maker);
    }
    facts.bounded(maker).map_err(MembershipWriteRefused::Past)?;
    turn.room(&facts, maker)?;
    let laid = standing.map(|row| (row.id, row.compare_new_facts(&facts)));
    Ok((facts, laid))
}

/// Keep the id before deciding whether to write facts, or silence can look like a change. An
/// explicit label wins, including an empty one, which clears the id.
pub(crate) fn keep_engine_id(facts: &mut WorkerFacts, standing: &WorkerRow, maker: &Registrant) {
    if facts.labels.contains_key(KV_ENGINE_ID_LABEL) {
        return;
    }
    let Some(id) = standing.facts.labels.get(KV_ENGINE_ID_LABEL) else {
        return;
    };
    if standing.compare_new_facts(facts) == WorkerFactsChange::Another {
        return;
    }
    facts
        .labels
        .insert(KV_ENGINE_ID_LABEL.to_owned(), id.clone());
    if facts.bounded(maker).is_err() {
        facts.labels.remove(KV_ENGINE_ID_LABEL);
    }
}

fn same_add(
    turn: &impl Turn,
    maker: &Registrant,
    ready: &[Ready],
) -> Result<(), MembershipWriteRefused> {
    let mut writes = false;
    for (_, laid) in ready {
        let Some((id, laid)) = laid else {
            writes = true;
            continue;
        };
        let own = turn.row(*id).is_some_and(|row| row.made_by(maker).is_ok());
        if !own || *laid != WorkerFactsChange::Unmoved {
            return Err(MembershipWriteRefused::Stands);
        }
    }
    if writes {
        Ok(())
    } else {
        Err(MembershipWriteRefused::Stands)
    }
}

pub(crate) fn lay_one(
    turn: &impl Turn,
    maker: &Registrant,
    expect: Precondition,
    url: &str,
    state: &dyn Fn(Option<&WorkerFacts>) -> WorkerFacts,
) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
    let standing = standing_under(turn, expect, url)?;
    if expect == Precondition::Absent && standing.is_some() {
        return Err(MembershipWriteRefused::Stands);
    }
    let (facts, laid) = ready_row(turn, maker, expect, &Stated { url, state }, standing)?;
    turn.check_term()?;
    write_row(turn, maker, facts, laid)
}

pub(crate) fn lay(
    turn: &impl Turn,
    maker: &Registrant,
    expect: Precondition,
    rows: &[Stated<'_>],
    check: impl FnOnce(&[Ready]) -> Result<(), MembershipWriteRefused>,
) -> Result<Vec<MembershipWriteOutcome>, MembershipWriteRefused> {
    if rows.is_empty() {
        return Err(MembershipWriteRefused::Past(FactPastBound {
            fact: "rows",
            why: "a registration states at least one row",
        }));
    }
    if matches!(expect, Precondition::AtRevision(_)) {
        let [row] = rows else {
            return Err(MembershipWriteRefused::Past(FactPastBound {
                fact: "rows",
                why: "a replacement states the one row its asker saw",
            }));
        };
        return lay_one(turn, maker, expect, row.url, row.state).map(|wrote| vec![wrote]);
    }
    let mut standing = Vec::with_capacity(rows.len());
    for row in rows {
        standing.push(standing_under(turn, expect, row.url)?);
    }
    if expect == Precondition::Absent && standing.iter().all(Option::is_some) {
        return Err(MembershipWriteRefused::Stands);
    }
    let mut ready = Vec::with_capacity(rows.len());
    for (row, standing) in rows.iter().zip(standing) {
        ready.push(ready_row(turn, maker, expect, row, standing)?);
    }
    lay_ready(turn, maker, expect == Precondition::Absent, ready, check)
}

pub(crate) fn lay_ready(
    turn: &impl Turn,
    maker: &Registrant,
    adds: bool,
    ready: Vec<Ready>,
    check: impl FnOnce(&[Ready]) -> Result<(), MembershipWriteRefused>,
) -> Result<Vec<MembershipWriteOutcome>, MembershipWriteRefused> {
    let Some((first, _)) = ready.first() else {
        return Err(MembershipWriteRefused::Past(FactPastBound {
            fact: "rows",
            why: "a registration states at least one row",
        }));
    };
    if adds {
        same_add(turn, maker, &ready)?;
    }
    let engine = first.engine.as_str();
    if !states_the_engine_whole(&ready) {
        let width = usize::from(first.dp_size);
        if width < 2 || width != ready.len() {
            return Err(RANKS);
        }
        let mut seen = vec![false; width];
        for (facts, _) in &ready {
            let rank = usize::from(facts.dp_rank);
            let Some(seen) = seen.get_mut(rank) else {
                return Err(RANKS);
            };
            if facts.engine != engine
                || usize::from(facts.dp_size) != width
                || facts.key != rank_url(engine, rank)
                || mem::replace(seen, true)
            {
                return Err(RANKS);
            }
        }
    }

    let mut left: Vec<_> = turn
        .rows_of(engine)
        .into_iter()
        .filter(|row| ready.iter().all(|(facts, _)| facts.key != row.facts.key))
        .collect();
    #[cfg(feature = "discovery")]
    if !adds && matches!(maker, Registrant::Provider(by) if by.provider() == DISCOVERY) {
        if let (Some(id), Ok(key)) = (first.labels.get(DISCOVERY_ID_LABEL), endpoint_key(engine)) {
            let provider = first.labels.get(DISCOVERY_PROVIDER_LABEL);
            left.extend(turn.discovery_rows_at(&key).into_iter().filter(|row| {
                row.facts.engine != engine
                    && row.maker == *maker
                    && row.facts.labels.get(DISCOVERY_ID_LABEL) == Some(id)
                    && row.facts.labels.get(DISCOVERY_PROVIDER_LABEL) == provider
            }));
        }
    }
    left.sort_by_key(|row| row.facts.dp_rank);
    for row in &left {
        if adds {
            return Err(MembershipWriteRefused::Stands);
        }
        made_by(row, maker)?;
    }
    check(&ready)?;

    // The term is asked ahead of each row's write and each removal: a lead lost between two of them
    // refuses at the next.
    let mut answer = Vec::with_capacity(ready.len() + left.len());
    for (facts, laid) in ready {
        turn.check_term()?;
        answer.push(write_row(turn, maker, facts, laid)?);
    }
    for row in left {
        turn.check_term()?;
        let wrote = changed(
            turn,
            turn.remove(row.id, row.revision),
            MembershipWriteOutcome::Removed,
        )?;
        turn.told(wrote);
        answer.push(wrote);
    }
    Ok(answer)
}

pub(crate) fn awaits_connect(row: &WorkerRow) -> bool {
    !row.facts.health.probes && !matches!(row.status, WorkerStatus::Ready | WorkerStatus::Draining)
}

fn write_row(
    turn: &impl Turn,
    maker: &Registrant,
    mut facts: WorkerFacts,
    laid: Option<(WorkerId, WorkerFactsChange)>,
) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
    match laid {
        None | Some((_, WorkerFactsChange::Another)) => facts.incarnation = turn.life()?,
        Some((id, WorkerFactsChange::Unmoved)) => {
            let waits = (!facts.health.probes).then(|| turn.row(id)).flatten();
            if let Some(row) = waits.filter(awaits_connect) {
                turn.connect(row.id, row.revision);
            }
            let wrote = MembershipWriteOutcome::Unmoved(id);
            turn.told(wrote);
            return Ok(wrote);
        }
        Some((_, WorkerFactsChange::InPlace)) => {}
    }
    let probes = facts.health.probes;
    let change = turn.upsert(facts, maker.clone());
    let change = change.ok_or_else(|| unwritten(turn))?;
    let wrote = match change {
        MembershipChange::Registered { id } => MembershipWriteOutcome::Registered(id),
        MembershipChange::Relabelled { id } | MembershipChange::Resized { id } => {
            MembershipWriteOutcome::InPlace(id)
        }
        MembershipChange::Replaced { old, new } => MembershipWriteOutcome::Another { old, new },
        MembershipChange::Removed { .. } | MembershipChange::StatusChanged { .. } => {
            return Err(MembershipWriteRefused::Moved);
        }
    };
    if let Some(row) = turn.row(change.id()) {
        turn.laid(&row);
        if !probes {
            turn.connect(row.id, row.revision);
        }
    }
    turn.told(wrote);
    Ok(wrote)
}

fn changed(
    turn: &impl Turn,
    change: Option<MembershipChange>,
    wrote: fn(WorkerId) -> MembershipWriteOutcome,
) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
    change
        .map(|change| wrote(change.id()))
        .ok_or_else(|| unwritten(turn))
}

fn removal_row(
    turn: &impl Turn,
    by: Remover<'_>,
    url: &str,
    seen: RowRevision,
) -> Result<WorkerRow, MembershipWriteRefused> {
    let row = seen_row(turn, url, seen)?;
    match by {
        Remover::Registrant(maker) => made_by(&row, maker)?,
        Remover::Provider(name) => match &row.maker {
            Registrant::Provider(provider) if provider.provider() == name => {}
            Registrant::Provider(provider) => {
                return Err(MembershipWriteRefused::NotRegistrant(
                    NotRegistrant::Provider {
                        provider: provider.provider(),
                    }
                    .to_string(),
                ));
            }
            Registrant::Control => {
                return Err(MembershipWriteRefused::NotRegistrant(
                    NotRegistrant::Control.to_string(),
                ))
            }
        },
        Remover::Health(scope) => {
            let allowed = match scope {
                UnhealthyRemovalScope::Disabled => false,
                UnhealthyRemovalScope::DiscoveryOwned => {
                    matches!(row.maker, Registrant::Provider(_))
                }
                UnhealthyRemovalScope::AllLocal => true,
            };
            if !allowed {
                return Err(MembershipWriteRefused::OutOfScope);
            }
        }
    }
    Ok(row)
}

pub(crate) fn drain(
    turn: &impl Turn,
    by: Remover<'_>,
    url: &str,
    seen: RowRevision,
) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
    let row = removal_row(turn, by, url, seen)?;
    if row.status == WorkerStatus::Draining {
        return Ok(MembershipWriteOutcome::Unmoved(row.id));
    }
    if !turn.drain(row.id, row.revision) {
        return Err(unwritten(turn));
    }
    Ok(MembershipWriteOutcome::Draining(row.id))
}

pub(crate) fn take(
    turn: &impl Turn,
    by: Remover<'_>,
    url: &str,
    seen: RowRevision,
) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
    let row = removal_row(turn, by, url, seen)?;
    changed(
        turn,
        turn.remove(row.id, row.revision),
        MembershipWriteOutcome::Removed,
    )
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/membership_writer/tests.rs"]
pub(super) mod tests;
