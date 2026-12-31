//! The admission step of the engine over worker lists: a request is charged in its admission's
//! limits and judged against its load limits, once, at its call's first decision.

use std::{
    cell::Cell,
    num::NonZeroU32,
    sync::{
        atomic::Ordering::{Acquire, Relaxed, Release},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::load::state::LoadSnapshot;
use tracing::warn;

#[cfg(feature = "follower")]
use super::overlap::ToldBlockSizes;
use super::{
    document::InForce,
    hold,
    lists::LentList,
    made::{first_ask, Made},
    pair::{self, PairLists},
    request::PlaceRequest,
    short_eq::eq as str_eq,
    tickets::{Rooms, TurnCharge, TRUED_UP},
    Asker, InProcess, Loaded, PoolMembers,
};
use crate::{
    engine::{
        decision::{Decision, LimitAmount, Shed, ShedReason, Trace, ADMISSION_LIMIT},
        framework::{
            admission::{
                self, AdmissionCount, AdmissionLoadLimitUse, Admitted, LoadLimits, WorkerVerdicts,
                DECODES, FIRST,
            },
            limits::{self, Charged, Held, Limit, NoRoom},
            ADMISSIONS,
        },
        view::{Phase, RequestFacts, WireModes},
        HeldDecision,
    },
    tracking::lease::Said,
};

/// `None` where no binding of the model names an admission that is on.
pub(super) type LoadLimitsWord = Option<(Arc<LoadLimits>, bool)>;

pub(super) type Pools<'m, 'a> = (&'a [&'m PoolMembers], Option<LentList<'m>>);

const FOUND_WINDOW: Duration = Duration::from_secs(5);
const FOUND_LEAST_REPORTED: u64 = 16;
const FOUND_IDLE_FOR: Duration = Duration::from_secs(30);
const FOUND_IDLE_CAP: f64 = 0.5;
const SHARED_UNDER: f64 = 0.6;
const SHARED_FOR: Duration = Duration::from_secs(30);

#[derive(Debug, Default)]
pub(super) struct FoundShare {
    window: Option<(Instant, u64, u64, u64, Duration, Duration)>,
    prev_at: Option<Instant>,
    cadence: Option<Duration>,
    last_pub: u64,
    last: Option<f64>,
    idle: Option<Instant>,
    low: Option<Instant>,
    said: bool,
}

impl FoundShare {
    pub(super) fn read(&mut self, own: u64, reported: u64, now: Instant) -> Option<f64> {
        let gap = self
            .prev_at
            .replace(now)
            .map_or(Duration::ZERO, |at| now.saturating_duration_since(at));
        let (from, reads, own, reported, enter_gap, inner_gap) = match self.window.take() {
            Some((from, r, o, n, eg, ig)) => (
                from,
                r + 1,
                o.saturating_add(own),
                n.saturating_add(reported),
                eg,
                ig.max(gap),
            ),
            None => (now, 1, own, reported, gap, Duration::ZERO),
        };
        let span = now.saturating_duration_since(from);
        if reads < 2 || span < FOUND_WINDOW {
            self.window = Some((from, reads, own, reported, enter_gap, inner_gap));
            return None;
        }
        let ratio = || (own as f64 / reported as f64).clamp(1.0 / 64.0, 1.0);
        if reported < FOUND_LEAST_REPORTED.saturating_mul(reads) {
            (self.idle, self.low) = (None, None);
            if own > 0 && reported > 0 {
                let share = ratio();
                if share > self.last.unwrap_or(1.0) {
                    self.last = Some(share);
                    self.said &= share < SHARED_UNDER;
                    return Some(share);
                }
            }
            return None;
        }
        let max_gap = enter_gap.max(inner_gap);
        let c = self.cadence.unwrap_or(span);
        let bound = c.max(FOUND_WINDOW).saturating_mul(2);
        let faster = self.cadence.is_some() && c > span.max(FOUND_WINDOW).saturating_mul(2);
        let healthy = self.cadence.is_none() || (!faster && max_gap <= bound);
        if healthy || faster {
            self.cadence = Some(span);
        }
        let step = |prev: Option<Instant>, min_for: Duration| match prev {
            Some(s) if healthy => (s, true),
            _ if !healthy && inner_gap > bound => (now, false),
            None if inner_gap >= min_for => (now, false),
            _ => (from, false),
        };
        if own == 0 {
            self.low = None;
            let (since, ran) = step(self.idle, FOUND_IDLE_FOR);
            self.idle = Some(since);
            let cap = ran
                && now.saturating_duration_since(since) >= FOUND_IDLE_FOR
                && self.last.unwrap_or(1.0) > FOUND_IDLE_CAP;
            return cap.then(|| {
                self.last = Some(FOUND_IDLE_CAP);
                FOUND_IDLE_CAP
            });
        }
        self.idle = None;
        let share = ratio();
        self.last = Some(share);
        if share >= SHARED_UNDER {
            (self.low, self.said) = (None, false);
        } else {
            let (since, ran) = step(self.low, SHARED_FOR);
            self.low = Some(since);
            if !self.said && ran && now.saturating_duration_since(since) >= SHARED_FOR {
                self.said = true;
                let gateways = (1.0 / share).round() as u32;
                warn!(share, gateways, "this gateway's own requests in flight have stayed under 60% of the running and waiting requests its workers report for 30 s: about {gateways} gateways send to the same workers, and each places without seeing the others' requests. A Grand Central controller (smg-grand-central, named on each gateway by --grand-central-address) places for all of them");
            }
        }
        Some(share)
    }
}

struct StaffWake<'a, 'd>(Loaded<'a, 'd>, Instant, admission::DeferredDrops);

impl Drop for StaffWake<'_, '_> {
    fn drop(&mut self) {
        let drops = std::mem::take(&mut self.2);
        self.0.note_upkeep(drops.faults());
        drops.finish(|| self.0.object.tickets.reported(self.0.document, self.1));
    }
}

impl PoolMembers {
    #[inline]
    pub(super) fn listed(&self, own: Loaded<'_, '_>) -> bool {
        let word = self.listed.load(Relaxed);
        word & 1 != 0 || self.listed_since(own, word)
    }

    /// A no under a number that the set of no admission reaches.
    pub(super) const LISTED_UNASKED: u64 = u64::MAX << 1;

    #[inline]
    fn listed_since(&self, own: Loaded<'_, '_>, word: u64) -> bool {
        let Some(admitted) = own.document.spec.engine().admitted() else {
            return true;
        };
        let born = admitted.listed_born();
        word >> 1 != born && self.listed_anew(own, born)
    }

    /// A set that moves between the two reads is read again at the list's next ask: a no never
    /// stands under a number later than its set's.
    #[cold]
    #[inline(never)]
    fn listed_anew(&self, own: Loaded<'_, '_>, born: u64) -> bool {
        let spec = &own.document.spec;
        let Some(admitted) = spec.engine().admitted() else {
            return true;
        };
        let listed = admitted.lists_one(self.records(spec, &own.clock).ids());
        let word = born << 1 | u64::from(listed);
        self.listed.store(word, Relaxed);
        listed
    }

    /// The load limits are found once per list and pool, for the model of its first ask; a request
    /// of another model reads `None`.
    #[inline]
    fn cached_limits(&self, pool: usize, model: &str) -> Option<Option<(&Arc<LoadLimits>, bool)>> {
        let (named, word) = self.load_limits.get(pool)?.get()?;
        let found = word
            .as_ref()
            .filter(|_| str_eq(named, model))
            .map(|(load_limits, every)| (load_limits, *every));
        Some(found)
    }

    /// The byte is of the list's first model: a gateway's list is one model's.
    pub(super) fn may_gate_encoders(&self) -> bool {
        self.encoders_load_limit.load(Relaxed) != NOT_LOAD_LIMITED
    }

    pub(super) fn may_size(&self, pool: usize) -> bool {
        let Some((_, word)) = self.load_limits.get(pool).and_then(|kept| kept.get()) else {
            return true;
        };
        word.as_ref()
            .is_some_and(|(load_limits, _)| load_limits.sized())
    }

    /// A yes stands for good, since one list may stand in two pools and be asked first in each.
    #[cold]
    #[inline(never)]
    fn keep_encoders_load_limit(&self, found: &LoadLimitsWord) {
        let load_limited = found
            .as_ref()
            .is_some_and(|(load_limits, _)| load_limits.reads_encoders());
        if load_limited {
            self.encoders_load_limit.store(LOAD_LIMITED, Relaxed);
        } else {
            let _first = self.encoders_load_limit.compare_exchange(
                UNASKED,
                NOT_LOAD_LIMITED,
                Relaxed,
                Relaxed,
            );
        }
    }
}

pub(super) const UNASKED: u8 = 0;
const LOAD_LIMITED: u8 = 1;
const NOT_LOAD_LIMITED: u8 = 2;

#[cold]
#[inline(never)]
pub(super) fn judge<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    (pools, booked_on): (Pools<'m, '_>, u8),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<&'m Arc<LoadLimits>> {
    let load_limits = own.holding_limits(facts, pools, loads, now)?;
    if load_limits.hold().keeps() || (booked_on == FIRST && load_limits.sized()) {
        return Some(load_limits);
    }
    drop(hold::step(
        own,
        load_limits,
        facts,
        booked_on,
        late,
        None,
        now,
        false,
    ));
    None
}

impl<'d> Loaded<'_, 'd> {
    #[inline]
    pub(super) fn holding_limits<'m>(
        self,
        facts: &RequestFacts<'_>,
        pools: Pools<'m, '_>,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
    ) -> Option<&'m Arc<LoadLimits>> {
        let (_, limits) = self.worker_limits(facts, pools, loads, now)?;
        limits.holds(facts.priority).then_some(limits)
    }

    #[inline]
    pub(super) fn worker_verdicts<'m>(
        self,
        facts: &RequestFacts<'_>,
        pools: &[&'m PoolMembers],
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        first: bool,
    ) -> Option<WorkerVerdicts<'m>> {
        let spec = &self.document.spec;
        if spec.engine().seat_flags() & ADMISSIONS == 0
            || !pools.first()?.admits_ahead(spec, facts.model, facts.phase)
        {
            return None;
        }
        let (admitted, limits) = self.worker_limits(facts, (pools, None), loads, now)?;
        let reserved = facts.attempt == 0 && self.reserved(limits.number());
        let band = (!reserved).then_some(facts.priority);
        let shut = first
            && facts.attempt == 0
            && !limits.scheduled()
            && limits.before_count()
            && !limits.open();
        let verdicts = admitted.verdicts(limits, band).shut(shut);
        Some(if limits.reads_request() {
            WorkerVerdicts::Sized(
                verdicts.for_request(facts.prompt_size(), facts.max_output_tokens),
            )
        } else {
            WorkerVerdicts::Plain(verdicts)
        })
    }

    /// Whether a verdict refuses any worker of the list's room. A list's first ask enters its
    /// workers and judges them.
    #[inline(never)]
    pub(super) fn refuses_one(
        self,
        facts: &RequestFacts<'_>,
        members: &PoolMembers,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
    ) -> bool {
        members.admits_ahead(&self.document.spec, facts.model, facts.phase)
            && self
                .worker_limits(facts, (&[members], None), loads, now)
                .is_some_and(|(_, limits)| limits.refuses_one())
    }

    fn worker_limits<'m>(
        self,
        facts: &RequestFacts<'_>,
        (pools, encoders): Pools<'m, '_>,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
    ) -> Option<(&'d Arc<Admitted>, &'m Arc<LoadLimits>)> {
        let engine = self.document.spec.engine();
        let admitted = engine.admitted()?;
        let place = (facts.model, facts.phase);
        // Every list is asked: a list's first ask enters its workers.
        let found = match pools
            .first()
            .filter(|_| pools.len() == 1 && encoders.is_none())
            .and_then(|p| p.cached_limits(0, place.0))
        {
            Some(found) => found,
            None => self.staff_pools((place, now), (pools, encoders), loads),
        };
        let (limits, every) = found?;
        if !every {
            let at = engine.binding_position_of(facts, facts.phase)?;
            admitted.of_binding(at)?;
        }
        let (reopened, faults) = admitted.refresh(&self.clock, now);
        self.note_upkeep(faults);
        if reopened {
            self.object.tickets.reported(self.document, now);
        }
        if limits.needs_unobservable_recheck()
            && (admitted.recheck_unobservable_in_flight(limits) | admitted.takes_owed())
        {
            self.object.tickets.reported(self.document, now);
        }
        Some((admitted, limits))
    }

    #[inline(never)]
    fn staff_pools<'m>(
        self,
        (place, now): ((&str, Phase), Instant),
        (pools, encoders): Pools<'m, '_>,
        loads: Option<&Arc<LoadSnapshot>>,
    ) -> Option<(&'m Arc<LoadLimits>, bool)> {
        let &first = pools.first()?;
        let mut found = None;
        let mut uncached = false;
        for (pool, &m) in pools.iter().enumerate() {
            if pool == LoadLimits::ENCODERS && !first.may_gate_encoders() {
                break;
            }
            match m.cached_limits(pool, place.0) {
                Some(w) => found = found.or(w),
                None => uncached = true,
            }
        }
        if let Some(lent) = encoders.filter(|_| first.may_gate_encoders()) {
            match self
                .members_kept(lent)
                .and_then(|m| m.cached_limits(2, place.0))
            {
                Some(w) => found = found.or(w),
                None => uncached = true,
            }
        }
        if uncached {
            return self.staff_pools_first((place, now), (pools, encoders), (None, loads));
        }
        found
    }

    #[cold]
    #[inline(never)]
    fn staff_pools_first<'m>(
        self,
        (place, now): ((&str, Phase), Instant),
        (pools, encoders): Pools<'m, '_>,
        (mut ahead, loads): (
            Option<&mut admission::DeferredDrops>,
            Option<&Arc<LoadSnapshot>>,
        ),
    ) -> Option<(&'m Arc<LoadLimits>, bool)> {
        let spec = &self.document.spec;
        let engine = spec.engine();
        let admitted = engine.admitted()?;
        let &first = pools.first()?;
        let adm = engine.admission_for(place.0, place.1);
        let reads_enc = adm.is_some_and(|(a, _, _, _)| admitted.admission_reads_encoders(a));
        let mut all = [first; admission::POOLS];
        let mut n = pools.len().min(LoadLimits::ENCODERS);
        all[..n].copy_from_slice(&pools[..n]);
        if first.may_gate_encoders() && reads_enc {
            if let Some(m2) = pools
                .get(2)
                .copied()
                .or_else(|| encoders.map(|l| self.members_of(l)))
            {
                all[n] = m2;
                n += 1;
            }
        }
        let batch = &all[..n];
        let Some((admission, every, catches, labels)) = adm else {
            for (pool, &m) in batch.iter().enumerate() {
                if m.load_limits[pool].get().is_none() {
                    if !m.workers.is_empty() {
                        m.keep_encoders_load_limit(&None);
                    }
                    let _ = m.load_limits[pool].set((place.0.into(), None));
                }
            }
            return None;
        };
        let schedules = admitted.schedules(admission);
        let mut joins = [None; admission::POOLS];
        for (pool, &m) in batch.iter().enumerate() {
            if m.load_limits[pool].get().is_some() {
                continue;
            }
            if m.workers.is_empty() && !schedules {
                let _ = m.load_limits[pool].set((place.0.into(), None));
                continue;
            }
            let r = m.records(spec, &self.clock);
            let cut = (labels != 0).then_some(r.carrying(labels));
            joins[pool] = Some((pool, (&m.workers, Some(m.live()), r.ids(), cut, labels)));
        }
        if joins.iter().any(Option::is_some) {
            // A pair of which one side counts nobody finds no worker, and gives no room on the other.
            let mut sides = joins.iter().take(LoadLimits::ENCODERS).flatten();
            let empty = |(_, (list, .., cut, _)): &admission::PoolJoin<'_>| {
                cut.map_or(list.is_empty(), <[_]>::is_empty)
            };
            if ahead.is_some() && sides.any(empty) {
                return None;
            }
            let load_limits = admitted.load_limits(admission, place.0)?;
            let mut wake = StaffWake(self, now, admission::DeferredDrops::default());
            let check = |p: usize| batch[p].load_limits[p].get().is_none();
            let commit = |p: usize| {
                let word = Some((Arc::clone(&load_limits), every && catches));
                if !batch[p].workers.is_empty() {
                    batch[p].keep_encoders_load_limit(&word);
                }
                let _ = batch[p].load_limits[p].set((place.0.into(), word));
            };
            let judged = admitted.joined_ahead(&load_limits, &joins, (ahead.as_deref_mut(), loads));
            (0..n).filter(|p| judged & (1 << p) != 0).for_each(commit);
            if ahead.is_some() {
                return None;
            }
            admitted.staffed_into_pools(
                &load_limits,
                &joins,
                loads,
                (&self.clock, now),
                &mut wake.2,
                (check, commit),
            );
        }
        batch
            .iter()
            .enumerate()
            .find_map(|(p, m)| m.cached_limits(p, place.0).flatten())
    }
}

#[inline(always)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the pair's decision, and a boxed one would allocate at each refused pair"
)]
pub(super) fn pair<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    (lists, encoders): (&PairLists<'m>, Option<LentList<'m>>),
    wires: WireModes,
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Result<Option<&'m Arc<LoadLimits>>, Decision> {
    if first_ask(late) {
        let Some(sides) = pair_sides(own, lists, wires) else {
            return Ok(None);
        };
        if let Some(refused) = charged_first(own, facts, late, None, now) {
            return Err(refused);
        }
        let pools = (&sides[..], encoders);
        let Some(sized) = hold::pair_inside(own, facts, pools, late, loads, now) else {
            let _judged = judge(own, facts, (pools, FIRST | DECODES), late, loads, now);
            return Ok(None);
        };
        return Ok(Some(sized));
    }
    Ok(None)
}

#[inline(always)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the pair's decision, and a boxed one would allocate at each refused pair"
)]
pub(super) fn pair_keeping<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    (lists, encoders): (&PairLists<'m>, Option<LentList<'m>>),
    wires: WireModes,
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Result<(Charged, Option<&'m Arc<LoadLimits>>), Decision> {
    let Some(sides) = pair_sides(own, lists, wires) else {
        return Ok((Charged::NONE, None));
    };
    let (stated, pools) = (super::made::body_tokens(late), FIRST | DECODES);
    let word = charge_keeping(own, facts, stated, pools, late, None, now)?;
    let pools = (&sides[..], encoders);
    let Some(sized) = hold::pair_inside(own, facts, pools, late, loads, now) else {
        if first_ask(late) {
            let _judged = judge(own, facts, (pools, FIRST | DECODES), late, loads, now);
        }
        return Ok((word, None));
    };
    Ok((word, Some(sized)))
}

/// The hold takes the ticket after this step reads it, so a request that hands its ticket back
/// ahead of its turn may be charged twice; two requests handing one turned ticket back at once
/// both pass uncharged, and behind a push the end of each gives back what the one charge left.
#[cold]
#[inline(never)]
pub(super) fn charge(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    body_tokens: u32,
    pools: u8,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
) -> Option<Decision> {
    let told = |amount| would_refuse(requested(late), asker, amount);
    charge_telling(own, facts, body_tokens, pools, late, None, asker, now, told)
}

#[cold]
#[inline(never)]
pub(super) fn charge_unmade(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    request: &PlaceRequest<'_>,
    now: Instant,
) -> Option<Decision> {
    let told = |amount| would_refuse(Some(request), None, amount);
    charge_telling(
        own,
        facts,
        request.body_tokens,
        FIRST,
        None,
        Some(request),
        None,
        now,
        told,
    )
}

#[inline(always)]
fn requested<'m, 'a>(late: Option<&'m Made<'_, 'a>>) -> Option<&'m PlaceRequest<'a>> {
    late.map(|made| made.request)
}

#[inline(always)]
fn already_paid(request: Option<&PlaceRequest<'_>>, admitted: &Admitted, at: u32) -> bool {
    let Some(cell) = request.and_then(|req| req.paid_admission) else {
        return false;
    };
    std::hint::cold_path();
    already_paid_cell(cell, admitted, at)
}

#[cold]
#[inline(never)]
fn already_paid_cell(cell: &Cell<Option<Arc<str>>>, admitted: &Admitted, at: u32) -> bool {
    let Some(named) = admitted.limited_name_of(at) else {
        return false;
    };
    let paid = cell.take();
    let matched = paid.as_deref().is_some_and(|paid| str_eq(paid, named));
    cell.set(paid);
    matched
}

#[inline(always)]
fn record_paid(request: Option<&PlaceRequest<'_>>, own: Loaded<'_, '_>, at: u32) {
    if let Some(cell) = request.and_then(|req| req.paid_admission) {
        std::hint::cold_path();
        record_paid_cell(cell, own, at);
    }
}

#[cold]
#[inline(never)]
fn record_paid_cell(cell: &Cell<Option<Arc<str>>>, own: Loaded<'_, '_>, at: u32) {
    if let Some(named) = own
        .document
        .spec
        .engine()
        .admitted()
        .and_then(|admitted| admitted.limited_name_of(at))
    {
        cell.set(Some(Arc::clone(named)));
    }
}

#[cold]
#[inline(never)]
fn would_refuse(request: Option<&PlaceRequest<'_>>, asker: Option<&Asker>, amount: LimitAmount) {
    match (asker, request) {
        (Some(_), _) => hold::would_refuse_unfiled(amount),
        (None, Some(request)) => request.would_refuse(amount),
        (None, None) => {}
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the limits' step reads of a request, and who is told of a limit that lacks"
)]
fn charge_telling(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    body_tokens: u32,
    pools: u8,
    late: Option<&Made<'_, '_>>,
    unmade: Option<&PlaceRequest<'_>>,
    asker: Option<&Asker>,
    now: Instant,
    told: impl Fn(LimitAmount),
) -> Option<Decision> {
    if facts.attempt != 0 || !first_ask(late) {
        return None;
    }
    let engine = own.document.spec.engine();
    let admitted = engine.admitted()?;
    let at = engine.binding_position_of(facts, facts.phase)?;
    let (list, enforces, named) = admitted.limited_of(at)?;
    let request = unmade.or_else(|| requested(late));
    let charged = match asker {
        Some(asker) => asker.ticket.is_some_and(|id| {
            let tickets = &own.tickets;
            tickets.own_for(id, asker.gateway, named, facts.model, pools)
        }),
        None => late
            .and_then(|made| turned_ticket(own, made, (admitted, at), facts, pools))
            .is_some(),
    };
    // Asked second: a paid request's ticket must be read too, for what it was charged.
    if charged || already_paid(request, admitted, at) {
        return None;
    }
    let (tenant, now_micros) = (facts.tenant.hash, own.clock.micros(now));
    hold::would_refuse_begins(asker);
    if let Some(no_room) = limits::judge(list, enforces, tenant, body_tokens, now_micros, told) {
        return Some(limited_at(own, facts, no_room, late, asker, at));
    }
    record_paid(request, own, at);
    None
}

#[inline(never)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
pub(super) fn charge_keeping(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    body_tokens: u32,
    pools: u8,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
) -> Result<Charged, Decision> {
    let Some(listed) = listed_of(own, facts) else {
        return Ok(Charged::NONE);
    };
    charge_at(own, listed, facts, body_tokens, pools, late, asker, now)
}

/// [`charge_keeping`] for a host that sizes its body here, and only where a limit counts tokens.
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
pub(super) fn charge_sizing(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    size: impl FnOnce() -> u32,
    made: &Made<'_, '_>,
) -> Result<Charged, Decision> {
    let Some(listed) = listed_of(own, facts) else {
        return Ok(Charged::NONE);
    };
    let (.., counted) = listed;
    let tokens = if counted.is_some() { size() } else { 0 };
    let now = Instant::now();
    charge_at(own, listed, facts, tokens, FIRST, Some(made), None, now)
}

type Listed<'d> = (&'d Arc<Admitted>, u32, &'d [Limit], bool, Option<usize>);

/// The rate limits of the binding that takes the request, and the place that counts tokens.
#[inline(always)]
fn listed_of<'d>(own: Loaded<'_, 'd>, facts: &RequestFacts<'_>) -> Option<Listed<'d>> {
    let engine = own.document.spec.engine();
    let admitted = engine.admitted()?;
    let at = engine.binding_position_of(facts, facts.phase)?;
    let (list, enforces, place) = admitted.kept_of(at)?;
    Some((admitted, at, list, enforces, place))
}

#[inline(always)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the limits' step reads of a request, and what its caller looked up"
)]
fn charge_at(
    own: Loaded<'_, '_>,
    (admitted, at, list, enforces, place): Listed<'_>,
    facts: &RequestFacts<'_>,
    body_tokens: u32,
    pools: u8,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
) -> Result<Charged, Decision> {
    let tenant = facts.tenant.hash;
    let again = |gives| {
        let word = |place| Charged::again(list, place, tenant, body_tokens, gives);
        place.map_or(Charged::NONE, word)
    };
    if facts.attempt != 0 || !first_ask(late) {
        if late.is_some_and(Made::passed) {
            return Ok(Charged::NONE);
        }
        let placed = facts.attempt == 0 || !facts.tried.is_empty();
        let gives = facts.attempt == 0 && late.is_some_and(Made::arrived);
        return Ok(if placed { again(gives) } else { Charged::NONE });
    }
    let issued = match asker {
        Some(asker) => asker.ticket.and_then(|id| {
            let (.., named) = admitted.limited_of(at)?;
            let (tickets, model) = (&own.tickets, facts.model);
            let (under, filed_under, first) =
                tickets.own_under(id, asker.gateway, named, model, pools)?;
            // No refund under a later term: a copy may have replaced the counters that charged it.
            Some((under, filed_under == asker.minted_under, first))
        }),
        None => late.and_then(|made| {
            let (under, _, charged_here, first) =
                turned_ticket(own, made, (admitted, at), facts, pools)?;
            Some((under, charged_here, first))
        }),
    };
    if let Some(issued) = issued {
        let word = |place| turned(own, issued, list, place, (tenant, body_tokens));
        return Ok(place.map_or(Charged::NONE, word));
    }
    let request = requested(late);
    if already_paid(request, admitted, at) {
        if let Some(made) = late {
            made.mark_uncharged();
        }
        return Ok(again(false));
    }
    let now_micros = own.clock.micros(now);
    hold::would_refuse_begins(asker);
    let told = |amount| would_refuse(request, asker, amount);
    let no_room = match place {
        Some(place) => match limits::judge_marking(list, tenant, body_tokens, now_micros, told) {
            Ok(charged) => {
                record_paid(request, own, at);
                return Ok(Charged::first(list, place, charged, tenant, body_tokens));
            }
            Err(no_room) => no_room,
        },
        None => match limits::judge(list, enforces, tenant, body_tokens, now_micros, told) {
            None => {
                record_paid(request, own, at);
                return Ok(Charged::NONE);
            }
            Some(no_room) => no_room,
        },
    };
    Err(limited_at(own, facts, no_room, late, asker, at))
}

#[inline(always)]
fn turned_ticket(
    own: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    (admitted, at): (&Admitted, u32),
    facts: &RequestFacts<'_>,
    pools: u8,
) -> Option<TurnCharge> {
    // Most requests state no ticket: read nothing else ahead of it.
    let (ticket, named) = (made.ticket()?, admitted.limited_of(at)?.2);
    let tickets = &own.tickets;
    let charge = tickets.turned_charged(ticket.id, named, facts.model, pools);
    made.turned.set(charge);
    if matches!(charge, Some((_, _, false, _))) {
        made.mark_uncharged();
    }
    charge
}

/// A ticket that states [`TRUED_UP`] is a put-back whose charge a good end trued up first; its turn
/// takes no word, so the request is charged what the trued-up run used. Behind a push, `first` says
/// which limits charged the ticket; a ticket without it is given nothing back.
fn turned(
    own: Loaded<'_, '_>,
    (under, charged_here, first): (u64, bool, Charged),
    list: &[Limit],
    place: usize,
    (tenant, tokens): (u64, u32),
) -> Charged {
    if under == TRUED_UP {
        return Charged::NONE;
    }
    let same = under == Rooms::number(own.document);
    if !same && charged_here && first.any() {
        return Charged::turned(list, place, (under, first), (tenant, tokens));
    }
    Charged::again(list, place, tenant, tokens, same && charged_here)
}

pub(super) enum Looked<'d> {
    Kept(Charged),
    Owed(Owed<'d>),
}

#[derive(Clone, Copy)]
pub(super) struct Owed<'d> {
    at: u32,
    list: &'d [Limit],
    place: usize,
    tenant: u64,
    body_tokens: u32,
    now_micros: u64,
}

impl Owed<'_> {
    pub(super) const fn body_tokens(&self) -> u32 {
        self.body_tokens
    }
}

/// [`limits::look_ahead`] can settle a refusal but cannot charge the request.
#[inline(never)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
pub(super) fn charge_looking<'d>(
    own: Loaded<'_, 'd>,
    facts: &RequestFacts<'_>,
    body_tokens: u32,
    pools: u8,
    late: Option<&Made<'_, '_>>,
    now: Instant,
) -> Result<Looked<'d>, Decision> {
    let Some(listed) = listed_of(own, facts) else {
        return Ok(Looked::Kept(Charged::NONE));
    };
    let (admitted, at, list, enforces, place) = listed;
    let estimated = place.filter(|&place| admitted.estimates_at(place));
    let engine = own.document.spec.engine();
    let reads = || engine.profile_reads_affinity(facts.model, facts.phase);
    let first = || facts.attempt == 0 && first_ask(late);
    let sized = estimated.filter(|_| body_tokens != 0);
    let tenant = facts.tenant.hash;
    // The part is read ahead of the profile's word: a spec pushed since may have turned the
    // profile, and the part still stands in the cached budget.
    let turn = sized.zip(late).filter(|_| first());
    let turn = turn.and_then(|(place, made)| {
        let (under, cached, charged_here, first) =
            turned_ticket(own, made, (admitted, at), facts, pools)?;
        let issued = (under, charged_here, first);
        let word = turned(own, issued, list, place, (tenant, body_tokens));
        // No estimate stands beside a kept first charge.
        Some(if cached == 0 {
            word
        } else {
            word.holding(cached)
        })
    });
    if let Some(word) = turn {
        return Ok(Looked::Kept(word));
    }
    let Some(place) =
        sized.filter(|_| reads() && first() && !already_paid(requested(late), admitted, at))
    else {
        let word = charge_at(own, listed, facts, body_tokens, pools, late, None, now);
        return word.map(Looked::Kept);
    };
    let now_micros = own.clock.micros(now);
    if enforces {
        if let Some(no_room) = limits::look_ahead(list, tenant, body_tokens, now_micros) {
            return Err(limited_at(own, facts, no_room, late, None, at));
        }
    }
    Ok(Looked::Owed(Owed {
        at,
        list,
        place,
        tenant,
        body_tokens,
        now_micros,
    }))
}

/// A request that passed the look may still be refused here, where another request took the room
/// since.
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
pub(super) fn charge_owed(
    own: Loaded<'_, '_>,
    owed: &Owed<'_>,
    facts: &RequestFacts<'_>,
    late: Option<&Made<'_, '_>>,
    cached: u32,
) -> Result<Charged, Decision> {
    let held = Held::of(owed.body_tokens, cached);
    let request = requested(late);
    let told = |amount| would_refuse(request, None, amount);
    match limits::judge_estimated(owed.list, owed.tenant, held, owed.now_micros, told) {
        Ok(charged) => {
            record_paid(request, own, owed.at);
            let (list, tokens) = (owed.list, owed.body_tokens);
            let word = Charged::first(list, owed.place, charged, owed.tenant, tokens);
            Ok(word.holding(held.cached()))
        }
        Err(no_room) => Err(limited_at(own, facts, no_room, late, None, owed.at)),
    }
}

/// The retry hint is the seconds until every limit that refused has room, zero where no retry
/// helps.
fn limited(no_room: NoRoom, seed: u64, generation: u64) -> Decision {
    Decision::Shed(Shed {
        reason: ShedReason::FlowLimit,
        emptied_by: ADMISSION_LIMIT,
        retry_after_secs: no_room.retry_after_secs,
        wait_allowed: false,
        amount: no_room.amount,
        side: None,
        trace: Trace {
            seed,
            generation,
            ..Trace::default()
        },
    })
}

/// A placing call's typed refusal has no field for the amount, so it is also written in the cell
/// that request lends ([`Made::refused_for`]).
fn limited_at(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    no_room: NoRoom,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    at: u32,
) -> Decision {
    if let Some(made) = late {
        made.refused_for(own, at, no_room.amount);
    } else if asker.is_some() {
        super::refusal::note_asked_limit(own, at, no_room.amount);
    }
    limited(no_room, facts.seed, own.document.spec.generation())
}

#[inline(always)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
pub(super) fn charge_unleased(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    holds: bool,
    asker: Option<&Asker>,
    now: Instant,
) -> Result<Option<Charged>, Decision> {
    if let Some(a) = asker.filter(|_| holds && own.document.settles) {
        let on = FIRST | DECODES;
        return charge_keeping(own, facts, a.body_tokens, on, None, Some(a), now).map(Some);
    }
    match charged_first(own, facts, None, asker, now) {
        Some(refused) => Err(refused),
        None => Ok(None),
    }
}

#[inline(always)]
pub(super) fn pair_sides<'m>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'m>,
    wires: WireModes,
) -> Option<[&'m PoolMembers; 2]> {
    let sides = [own.members_of(lists.prefill), own.members_of(lists.decode)];
    let dialed = sides[0].wires().union(sides[1].wires());
    (wires.is_empty() || wires.contains(dialed)).then_some(sides)
}

#[inline(always)]
fn judged<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: (Pools<'m, '_>, u8),
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> (Option<Decision>, Option<&'m Arc<LoadLimits>>) {
    let refused = charged_first(own, facts, late, asker, now);
    if refused.is_some() {
        return (refused, None);
    }
    (None, judge(own, facts, pools, late, loads, now))
}

#[inline(always)]
pub(super) fn charged_first(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
) -> Option<Decision> {
    if !own.document.charges {
        return None;
    }
    let own_size = || super::made::body_tokens(late);
    let stated = asker.map_or_else(own_size, |asker| asker.body_tokens);
    let on = FIRST | DECODES;
    charge(own, facts, stated, on, late, asker, now)
}

#[inline(always)]
pub(super) fn unleased(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: (Pools<'_, '_>, u8),
    (late, charged): (Option<&Made<'_, '_>>, bool),
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<Decision> {
    let (refused, load_limits) = if charged {
        (None, judge(own, facts, pools, late, loads, now))
    } else {
        judged(own, facts, pools, late, asker, loads, now)
    };
    if let Some(load_limits) = load_limits.filter(|load_limits| !load_limits.hold().enforce) {
        // The booking ends at this value's drop.
        drop(hold::step(
            own,
            load_limits,
            facts,
            pools.1,
            late,
            None,
            now,
            true,
        ));
    }
    refused
}

#[inline(always)]
pub(super) fn leased<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: (Pools<'m, '_>, u8),
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> hold::Step<'m> {
    let (refused, load_limits) = judged(own, facts, pools, late, asker, loads, now);
    if let Some(refused) = refused {
        return hold::Step::Answer(refused);
    }
    stepped(own, facts, (load_limits, pools.1), late, asker, now)
}

#[inline(always)]
pub(super) fn leased_charged<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: (Pools<'m, '_>, u8),
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> hold::Step<'m> {
    let load_limits = judge(own, facts, pools, late, loads, now);
    stepped(own, facts, (load_limits, pools.1), late, asker, now)
}

#[inline(always)]
fn stepped<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    (load_limits, booked_on): (Option<&'m Arc<LoadLimits>>, u8),
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
) -> hold::Step<'m> {
    let epd = || own.document.spec.engine().binds_epd(facts);
    match load_limits {
        Some(load_limits) if epd() => {
            hold::step(own, load_limits, facts, booked_on, late, asker, now, true)
        }
        Some(load_limits) if !load_limits.hold().enforce => {
            drop(hold::step(
                own,
                load_limits,
                facts,
                booked_on,
                late,
                None,
                now,
                true,
            ));
            hold::Step::Go
        }
        _ => hold::Step::Go,
    }
}

impl InProcess {
    /// A count never goes down while its name stands in the document in force; a name that leaves a
    /// document and comes back later starts at zero.
    pub fn admission_counts(&self, each: impl FnMut(AdmissionCount<'_>)) {
        if let Some(admitted) = self.in_force().spec.engine().admitted() {
            admitted.counts(each);
        }
    }

    /// It takes the lock the load limits are restated under: `each` must not ask the engine a
    /// decision. Between two lists of a `single`, `prefill` or `decode` pool, a load limit that
    /// counts no worker is left out.
    pub fn admission_load_limits(&self, each: impl FnMut(AdmissionLoadLimitUse<'_>)) {
        if let Some(admitted) = self.in_force().spec.engine().admitted() {
            admitted.uses(each);
        }
    }

    /// The engine's task calls it at each snapshot it takes; a host that runs no such task calls it
    /// at each snapshot it reads itself, or its load limits get no report.
    pub(crate) fn admitted_loads(&self, loads: &Arc<LoadSnapshot>, now: Instant) {
        let document = self.in_force();
        if let Some(admitted) = document.spec.engine().admitted() {
            self.note_upkeep(admitted.reported(loads, &self.clock, now));
            self.tickets.reported(&*document, now);
        }
    }

    /// Joins the lists that the host hands for each phase that `document` places, for the caller's
    /// pass. Hold them and the workers they replace past it: a list replaced meanwhile stands there.
    pub(super) fn join_lists(
        &self,
        document: &InForce,
        now: Instant,
    ) -> (impl Sized, admission::DeferredDrops) {
        let (mut held, mut drops) = (Vec::new(), admission::DeferredDrops::default());
        let engine = document.spec.engine();
        let Some((lists, admitted)) = self.lists.get().zip(engine.admitted()) else {
            return (held, drops);
        };
        let (own, newest) = (self.under(document), self.loads.newest());
        let loads = newest.as_deref().map(|kept| &kept.1);
        for model in admitted.models() {
            let mut join = |phase, lent: &[LentList<'_>]| {
                // A `single` plan answers for a pair's phases too, and places no pair.
                if !engine.plan_places(&model, phase) {
                    return;
                }
                let _joined = self.held(|| {
                    let pools: Vec<_> = lent.iter().map(|lent| own.members_of(*lent)).collect();
                    let stand = pools.iter().map(|of| (&of.workers, of.live()));
                    held.extend(stand.map(|(list, live)| (Arc::clone(list), Arc::clone(live))));
                    let place = ((&*model, phase), now);
                    own.staff_pools_first(place, (&pools, None), (Some(&mut drops), loads));
                });
            };
            let _asked = self.held(|| lists.pools_of(&model, &mut join));
        }
        (held, drops)
    }

    pub(super) fn admitted_swept(&self, now: Instant) -> admission::DeferredDrops {
        let document = self.in_force();
        let _found = self.held(|| self.find_hosts(&document, now));
        self.follow_hosts(&document, now);
        if let Some(admitted) = document.spec.engine().admitted() {
            let (_lists, mut joined) = self.join_lists(&document, now);
            let (mut deferred, faults) = admitted.swept(&self.clock, now);
            deferred.workers.append(&mut joined.workers);
            self.note_upkeep(faults);
            admitted.limits_swept(&self.clock, now);
            return deferred;
        }
        admission::DeferredDrops::default()
    }

    /// Call once ahead of the first request and at each change of the count. The engine states the
    /// amounts anew at its next upkeep; until the one behind the first count, `auto` reads as 0.
    pub fn set_hosts(&self, hosts: NonZeroU32) {
        self.hosts.store(hosts.get(), Release);
    }

    // Serializes hashing-cell binding, generation checks, and `hosts` stores with claim and retire.
    #[cfg(feature = "follower")]
    pub(crate) fn claim_hosts_writer(&self, told: Arc<ToldBlockSizes>) -> u64 {
        let mut generation = self.hosts_generation.lock();
        self.affinity.set_told_block_sizes(told);
        *generation += 1;
        *generation
    }

    #[cfg(feature = "follower")]
    pub(crate) fn retire_hosts_writer(&self, generation: u64) {
        let mut current = self.hosts_generation.lock();
        if *current == generation {
            *current += 1;
        }
    }

    #[cfg(feature = "follower")]
    pub(crate) fn set_hosts_for(&self, generation: u64, hosts: Option<NonZeroU32>) -> bool {
        let current = self.hosts_generation.lock();
        if *current != generation {
            return false;
        }
        if let Some(hosts) = hosts {
            self.set_hosts(hosts);
        }
        true
    }

    /// The answer turns `false` at the engine's next upkeep after the first count, not at the call.
    #[must_use]
    pub fn awaits_hosts(&self) -> bool {
        let document = self.in_force();
        let admitted = document.spec.engine().admitted();
        admitted.is_some_and(|admitted| admitted.awaits_hosts())
    }

    fn find_hosts(&self, document: &InForce, now: Instant) {
        let seen = self.loads.seen_published();
        let finds = document.spec.engine().finds_share;
        if !finds || seen == super::task::UNSEEN {
            return;
        }
        let kept = self.loads.newest();
        let (Some(registry), Some(kept)) = (self.members.get(), kept.as_deref()) else {
            return;
        };
        if self.found_seen.swap(seen, Relaxed) == seen {
            return;
        }
        let (mut own, mut reported, mut latest_pub) = (0_u64, 0_u64, 0_u64);
        for (id, worker) in registry.standing() {
            let src = registry.load_source(&id, &worker);
            let Some(src) = src.as_ref().map_or(Some(&worker), Option::as_ref) else {
                continue;
            };
            let Some((report, _, local)) = kept.1.report_for_worker(src) else {
                continue;
            };
            let expected = usize::try_from(report.dp_rank_count).unwrap_or(0).max(1);
            let sum = report
                .current_ranks()
                .try_fold((0_usize, 0_u64), |(c, s), r| {
                    let reqs = r.num_running_reqs.max(0) as u64 + r.num_waiting_reqs.max(0) as u64;
                    (!r.is_placeholder).then(|| (c + 1, s.saturating_add(reqs)))
                });
            if let Some((_, in_flight)) = sum.filter(|&(c, _)| c >= expected) {
                let pub_no = kept.1.publication_at(src.url(), src.as_ref()).unwrap_or(0);
                latest_pub = latest_pub.max(pub_no);
                own = own.saturating_add(local.unwrap_or_else(|| worker.load()) as u64);
                reported = reported.saturating_add(in_flight);
            }
        }
        let mut found = self.found.lock();
        if latest_pub <= found.last_pub {
            return;
        }
        found.last_pub = latest_pub;
        if let Some(share) = found.read(own, reported, now) {
            self.found_share.store(share.to_bits(), Release);
        }
    }

    pub(super) fn follow_hosts(&self, document: &InForce, now: Instant) {
        if let Some(admitted) = document.spec.engine().admitted() {
            admitted.share_first(&self.first);
            let share = || f64::from_bits(self.found_share.load(Acquire));
            let hosts = || f64::from(self.hosts.load(Acquire));
            let stated = || if admitted.finds { share() } else { hosts() };
            admitted.turn(stated, &self.clock, now);
        }
    }

    pub(super) fn hosts_stated(&self) -> u32 {
        self.hosts.load(Relaxed)
    }

    /// Call in line behind each call of `document` that, while a ticket waited, ended a turn at a
    /// pick, gave one up or took a part off a worker that has room again.
    #[inline(always)]
    pub(super) fn wake_owed(&self, document: &InForce) {
        let admitted = document.spec.engine().admitted();
        if admitted.is_some_and(|admitted| admitted.takes_owed()) {
            self.woken(document);
        }
        if admitted.is_some() && document.applied != self.applied.load(Acquire) {
            self.wake_in_force();
        }
    }

    /// [`Self::wake_owed`] for a word no `word_caught` encloses, such as a guard's drop: a
    /// waker's panic counts toward [`Self::unheard`] instead of unwinding.
    #[inline(always)]
    pub(super) fn wake_owed_in_word(&self, document: &InForce) {
        let admitted = document.spec.engine().admitted();
        if admitted.is_some_and(|admitted| admitted.takes_owed()) {
            self.woken_caught(document);
        }
        if admitted.is_some() && document.applied != self.applied.load(Acquire) {
            self.wake_in_force_caught();
        }
    }

    #[cold]
    #[inline(never)]
    fn woken_caught(&self, document: &InForce) {
        self.word_caught(|| self.woken(document));
    }

    #[cold]
    #[inline(never)]
    fn wake_in_force_caught(&self) {
        self.word_caught(|| self.wake_in_force());
    }

    #[cold]
    #[inline(never)]
    fn wake_in_force(&self) {
        (self.in_flight_wake.0)();
    }

    /// A release, a prefill ending before decode, or a dispatch that revises a
    /// booking can give a worker room. Wake the next ticket in that same call.
    #[inline(always)]
    pub(super) fn told_in_line(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        let sends = document.spec.engine();
        self.told_of(sends, sends, held, said);
        let frees = match said {
            Said::Released(..) => true,
            Said::Completed(_) | Said::Dispatched(..) => {
                sends.admitted().is_some_and(|admitted| admitted.holds())
            }
        };
        if frees {
            self.wake_owed_in_word(document);
        }
    }

    /// Wakes read the instant of the clock the upkeep's pass reads, so under a host whose clock
    /// stands still, a wake behind a release reads the age the next pass reads.
    #[cold]
    #[inline(never)]
    fn woken(&self, document: &InForce) {
        let now = tokio::time::Instant::now().into_std();
        pair::keeping_turns(document.spec.engine(), || self.tickets.woken(document, now));
    }

    #[cold]
    #[inline(never)]
    pub(super) fn wake_one(&self, document: &InForce, room: &Arc<LoadLimits>, model: &str) {
        let now = tokio::time::Instant::now().into_std();
        let wake = || self.tickets.wake_one((room, model), document, now);
        pair::keeping_turns(document.spec.engine(), wake);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/admitted/tests.rs"]
mod tests;
