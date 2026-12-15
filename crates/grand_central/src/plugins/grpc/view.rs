//! Each gRPC frame owns its message because the stream takes it whole. Identity and header
//! exposure follows the WebAssembly rules. [`shown_hashes`] applies the plugin's declared needs.

use crate::{
    document::spec::Needs,
    engine::{
        decision,
        decision::{Decision, Target},
        view::{
            AffinityFacts, Candidate, HashKind, Health, Identity, LoadRow, OverloadRegime, Phase,
            PoolFacts, RequestFacts, Role, SignalSource, WireModes, ZoneCapacity,
        },
    },
    plugins::shared::{
        config::{Exposure, Reveal},
        shown_hashes, shown_size,
    },
    service::proto,
    tracking::lease::{
        wire, Lease, LeaseId, LeaseKind, Membership, Outcome, ReleaseReason, Side, Signal,
    },
};

pub(crate) const FILTER: u32 = proto::Stage::Filter as u32;
pub(crate) const SCORE: u32 = proto::Stage::Score as u32;
pub(crate) const PICK: u32 = proto::Stage::Pick as u32;

pub(crate) fn health_bits(h: Health) -> u32 {
    // The same numbering as the WIT's `health` flags and the packed row.
    let mut bits = 0;
    for (on, bit) in [
        (h.healthy, proto::HealthFlag::Healthy),
        (h.breaker_open, proto::HealthFlag::BreakerOpen),
        (h.stalled, proto::HealthFlag::Stalled),
        (h.draining, proto::HealthFlag::Draining),
        (h.overloaded, proto::HealthFlag::Overloaded),
    ] {
        if on {
            bits |= bit as u32;
        }
    }
    bits
}

fn wire_bits(w: WireModes) -> u32 {
    let mut bits = 0;
    for (on, bit) in [
        (w.contains(WireModes::HTTP), proto::WireMode::Http),
        (w.contains(WireModes::GRPC), proto::WireMode::Grpc),
        (w.contains(WireModes::ZMQ), proto::WireMode::Zmq),
    ] {
        if on {
            bits |= bit as u32;
        }
    }
    bits
}

fn role(r: Role) -> i32 {
    (match r {
        Role::Single => proto::Role::Single,
        Role::Prefill => proto::Role::Prefill,
        Role::Decode => proto::Role::Decode,
        Role::Encode => proto::Role::Encode,
    }) as i32
}

fn phase(p: Phase) -> i32 {
    (match p {
        Phase::Single => proto::Phase::Single,
        Phase::Prefill => proto::Phase::Prefill,
        Phase::Decode => proto::Phase::Decode,
        Phase::Encode => proto::Phase::Encode,
    }) as i32
}

fn side(s: Side) -> i32 {
    proto::Side::from(s).into()
}

fn hash_kind(k: HashKind) -> i32 {
    (match k {
        HashKind::Token => proto::HashKind::Token,
        HashKind::Text => proto::HashKind::Text,
    }) as i32
}

fn source(s: SignalSource) -> i32 {
    (match s {
        SignalSource::None => proto::SignalSource::None,
        SignalSource::Events => proto::SignalSource::Events,
        SignalSource::Scrape => proto::SignalSource::Scrape,
        SignalSource::Relay => proto::SignalSource::Relay,
        SignalSource::Poll => proto::SignalSource::Poll,
    }) as i32
}

fn regime(r: OverloadRegime) -> i32 {
    (match r {
        OverloadRegime::None => proto::OverloadRegime::None,
        OverloadRegime::Partial => proto::OverloadRegime::Partial,
        OverloadRegime::Saturated => proto::OverloadRegime::Saturated,
    }) as i32
}

pub(crate) fn load(row: &LoadRow) -> proto::LoadRow {
    proto::LoadRow {
        running: row.running,
        queued: row.queued,
        waiting_uncached_tokens: row.waiting_uncached_tokens,
        kv_usage_permille: u32::from(row.kv_usage_permille),
        active_kv_permille: u32::from(row.active_kv_permille),
        live_rate: row.live_rate,
        resident_tokens: row.resident_tokens,
        report_age_ms: row.report_age_ms,
        source: source(row.source),
        max_running: row.max_running,
    }
}

fn candidate(c: &Candidate, held: AffinityFacts, in_flight: u32) -> proto::Candidate {
    proto::Candidate {
        id: c.id.0,
        role: role(c.role),
        dp_rank: u32::from(c.dp_rank),
        dp_size: u32::from(c.dp_size),
        health: health_bits(c.health),
        wire_modes: wire_bits(c.wire_modes),
        engine_kind: u32::from(c.engine_kind),
        connector: u32::from(c.connector),
        in_flight,
        load: c.load.as_ref().map(load),
        overlap_blocks: held.overlap_blocks,
        predicted_blocks: held.predicted_blocks,
        session_hit: c.session_hit,
        session_in_flight: u32::from(c.session_in_flight),
        pair_class: c.pair_class,
        has_capacity: c.has_capacity,
        has_room: c.has_room,
        admitted_age_ms: held.admitted_age_ms,
        indexed_growth: held.indexed_growth,
        zone: u32::from(c.zone),
        labels: c.labels,
        ec_compatible: c.ec_compatible,
        vision: c.vision,
        host_local: c.host_local,
        active_sessions: u32::from(c.active_sessions),
        key: c.key,
        indexed_blocks: held.indexed_blocks,
    }
}

fn identity(id: &Identity<'_>, reveal: Reveal) -> Option<proto::Identity> {
    exposed(id, reveal, || id.hash)
}

/// Call `hash` only for the hash form. Plain exposure falls back to it if only a hash exists.
fn exposed(
    id: &Identity<'_>,
    reveal: Reveal,
    hash: impl FnOnce() -> u64,
) -> Option<proto::Identity> {
    if id.is_none() {
        return None;
    }
    let form = match (reveal, id.plain) {
        (Reveal::None, _) => return None,
        (Reveal::Plain, Some(plain)) => proto::identity::Form::Plain(plain.to_owned()),
        (Reveal::Hash | Reveal::Plain, _) => proto::identity::Form::Hash(hash()),
    };
    Some(proto::Identity { form: Some(form) })
}

/// Use the lease's session value for the hash so the plugin can match lease and request.
fn session_identity(facts: &RequestFacts<'_>, reveal: Reveal) -> Option<proto::Identity> {
    exposed(&facts.session_key, reveal, || facts.session().get())
}

pub(crate) fn exposure(e: &Exposure) -> proto::Exposure {
    fn mode(r: Reveal) -> i32 {
        (match r {
            Reveal::None => proto::exposure::Mode::None,
            Reveal::Hash => proto::exposure::Mode::Hash,
            Reveal::Plain => proto::exposure::Mode::Plain,
        }) as i32
    }
    proto::Exposure {
        tenant: mode(e.tenant),
        session_key: mode(e.session_key),
        headers: (0..=u8::MAX)
            .filter(|p| e.headers.contains(*p))
            .map(u32::from)
            .collect(),
    }
}

fn request(facts: &RequestFacts<'_>, exposure: &Exposure, needs: Needs) -> proto::RequestFacts {
    proto::RequestFacts {
        model: facts.model.to_owned(),
        namespace_seed: facts.namespace_seed,
        tenant: identity(&facts.tenant, exposure.tenant),
        priority: facts.priority,
        streaming: facts.streaming,
        max_output_tokens: facts.max_output_tokens,
        prompt_tokens: shown_size(facts, needs),
        block_hashes: shown_hashes(facts, needs).to_vec(),
        hash_kind: hash_kind(facts.hash_kind),
        session_key: session_identity(facts, exposure.session_key),
        phase: phase(facts.phase),
        attempt: u32::from(facts.attempt),
        tried: facts.tried.iter().map(|w| w.0).collect(),
        budget_micros: 0,
        headers: facts
            .headers
            .iter()
            .filter(|h| exposure.headers.contains(h.name))
            .map(|h| proto::Header {
                name: u32::from(h.name),
                value: h.value.to_owned(),
            })
            .collect(),
        media: Some(proto::MediaCounts {
            images: u32::from(facts.media.images),
            audio: u32::from(facts.media.audio),
            video: u32::from(facts.media.video),
            bytes: facts.media.bytes,
        }),
        seed: facts.seed,
        prompt_text: Vec::new(),
        block_size: facts.block_size,
        // The client key, session key source and ring positions belong to the host and
        // controller. No exposure reveals them, and the host lends plugins no ring.
        client_key: 0,
        session_key_from_rid: false,
        ring_positions: Vec::new(),
    }
}

fn zone(z: &ZoneCapacity) -> proto::ZoneCapacity {
    proto::ZoneCapacity {
        zone: u32::from(z.zone),
        healthy: z.healthy,
        total: z.total,
    }
}

fn pool(p: &PoolFacts<'_>) -> proto::PoolFacts {
    proto::PoolFacts {
        pool_size: p.pool_size,
        membership_epoch: p.membership_epoch,
        ring_epoch: p.ring_epoch,
        regime: regime(p.regime),
        generation: p.generation,
        zones: p.zones.iter().map(zone).collect(),
    }
}

/// At send time, add combined scores for pick-only requests and [`stamp`] the stages and budgets.
pub(crate) fn decide(
    decision_id: u64,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    pool_facts: &PoolFacts<'_>,
    exposure: &Exposure,
    needs: Needs,
) -> proto::PluginDecide {
    // The candidate and its affinity facts must use the same row index.
    let rows: Vec<proto::Candidate> = (0u32..)
        .zip(candidates)
        .map(|(index, c)| candidate(c, facts.affinity_at(index), facts.in_flight(c)))
        .collect();
    proto::PluginDecide {
        decision_id,
        request: Some(request(facts, exposure, needs)),
        candidates: rows,
        pool: Some(pool(pool_facts)),
        stages: 0,
        scores_in: Vec::new(),
        budget_micros: 0,
    }
}

/// The frame carries the plugin's deadline in microseconds. The request carries the
/// decision's remaining budget at send time, never less than the frame's grant.
pub(crate) fn stamp(
    frame: &mut proto::PluginDecide,
    stages: u32,
    frame_micros: u32,
    remaining_micros: u32,
) {
    frame.stages = stages;
    frame.budget_micros = frame_micros;
    if let Some(request) = frame.request.as_mut() {
        request.budget_micros = remaining_micros.max(frame_micros);
    }
}

// --- the lifecycle ---------------------------------------------------------

fn lease(l: &Lease, exposure: &Exposure) -> proto::Lease {
    // Gateway-minted lease IDs set OWN and carry no term. Controller IDs encode the minting term.
    // The minter gives the origin only because controllers don't re-mint gateway
    // fallbacks. A re-minted fallback would still have LOCAL origin.
    let (origin, term) = if l.id.0 & LeaseId::OWN == 0 {
        (
            proto::LeaseOrigin::Controller,
            l.id.0 >> LeaseId::MINTED_UNDER,
        )
    } else {
        (proto::LeaseOrigin::Local, 0)
    };
    proto::Lease {
        id: l.id.0,
        kind: (match l.kind {
            LeaseKind::Credit => proto::LeaseKind::Credit,
            LeaseKind::Reservation => proto::LeaseKind::Reservation,
        }) as i32,
        side: side(l.side),
        target_index: u32::from(l.target_index),
        generation: l.generation,
        session_key: match exposure.session_key {
            Reveal::None => 0,
            Reveal::Hash | Reveal::Plain => l.session.get(),
        },
        tokens: l.prompt_size(),
        term,
        dispatch_ttl_ms: 0,
        origin: origin as i32,
    }
}

fn target(t: &Target) -> proto::Target {
    proto::Target {
        id: t.id.0,
        dp_rank: u32::from(t.dp_rank),
        pair: t.pair.map(|p| proto::Pair {
            decode_id: p.decode_id.0,
            decode_dp_rank: u32::from(p.decode_dp_rank),
        }),
    }
}

fn decision(d: &Decision, l: &Lease, exposure: &Exposure) -> proto::Decision {
    use proto::decision::Outcome;
    let (outcome, t) = match d {
        Decision::Pick(pick) => (
            Outcome::Pick(proto::Pick {
                targets: pick.targets.iter().map(target).collect(),
            }),
            &pick.trace,
        ),
        Decision::Shed(shed) => (
            Outcome::Shed(proto::Shed {
                reason: (match shed.reason {
                    decision::ShedReason::Saturated => proto::ShedReason::Saturated,
                    decision::ShedReason::FlowLimit => proto::ShedReason::FlowLimit,
                    decision::ShedReason::NoEndpoints => proto::ShedReason::NoEndpoints,
                    decision::ShedReason::PolicyDeclined => proto::ShedReason::PolicyDeclined,
                    decision::ShedReason::Deadline => proto::ShedReason::Deadline,
                }) as i32,
                emptied_by: shed.emptied_by.to_owned(),
                retry_after_secs: u32::from(shed.retry_after_secs),
                wait_allowed: shed.wait_allowed,
                amount: (match shed.amount {
                    None => proto::LimitAmount::Unspecified,
                    Some(decision::LimitAmount::Requests) => proto::LimitAmount::Requests,
                    Some(decision::LimitAmount::Tokens) => proto::LimitAmount::Tokens,
                    Some(decision::LimitAmount::OutputTokens) => proto::LimitAmount::OutputTokens,
                    Some(decision::LimitAmount::UncachedTokens) => {
                        proto::LimitAmount::UncachedTokens
                    }
                    Some(decision::LimitAmount::CachedTokens) => proto::LimitAmount::CachedTokens,
                    Some(decision::LimitAmount::InputTokens) => proto::LimitAmount::InputTokens,
                }) as i32,
            }),
            &shed.trace,
        ),
        Decision::Queue(queue) => (
            Outcome::Queue(proto::Queue {
                ticket: queue.ticket,
                max_wait_micros: queue.max_wait_micros,
            }),
            &queue.trace,
        ),
    };
    proto::Decision {
        leases: vec![lease(l, exposure)],
        outcome: Some(outcome),
        trace: Some(t.wire()),
        // A controller's answer states it: the lifecycle shows none.
        would_refuse: proto::LimitAmount::Unspecified as i32,
    }
}

pub(crate) fn issued(
    l: &Lease,
    d: &Decision,
    exposure: &Exposure,
) -> proto::lifecycle_event::Event {
    proto::lifecycle_event::Event::Issued(proto::Issued {
        decision: Some(decision(d, l, exposure)),
        decision_id: l.id.0,
    })
}

pub(crate) fn dispatched(
    l: &Lease,
    s: Side,
    since_decision_micros: u32,
) -> proto::lifecycle_event::Event {
    proto::lifecycle_event::Event::Dispatched(proto::Dispatched {
        lease_id: l.id.0,
        target_index: u32::from(l.target_index),
        side: side(s),
        since_decision_micros,
    })
}

/// Both plugin kinds use the same completion record, omitting the cached count.
/// Adding a field to a module's record requires a new minor contract version.
pub(crate) fn completed(l: &Lease, o: &Outcome) -> proto::lifecycle_event::Event {
    proto::lifecycle_event::Event::Completed(proto::Completed {
        tokens_cached: 0,
        ..wire::completed(l.id, o)
    })
}

pub(crate) fn released(l: &Lease, r: ReleaseReason) -> proto::lifecycle_event::Event {
    proto::lifecycle_event::Event::Released(proto::Released {
        what: Some(proto::released::What::LeaseId(l.id.0)),
        reason: proto::released::Reason::from(r).into(),
        side: side(l.side),
    })
}

pub(crate) fn membership(m: &Membership<'_>) -> proto::lifecycle_event::Event {
    use proto::membership_change::Kind;
    let mut models = Vec::new();
    let (kind, worker_id, old_worker_id, ids) = match m {
        Membership::Left { id, models: left } => {
            models.extend_from_slice(left);
            (Kind::Left, id.0, 0, Vec::new())
        }
        Membership::Added(w) => (Kind::Added, w.0, 0, Vec::new()),
        Membership::Removed(w) => (Kind::Removed, w.0, 0, Vec::new()),
        Membership::Replaced { old, new } => (Kind::Replaced, new.0, old.0, Vec::new()),
        Membership::Relabelled(w) => (Kind::Relabelled, w.0, 0, Vec::new()),
        Membership::Resized(w) => (Kind::Resized, w.0, 0, Vec::new()),
        Membership::Snapshot(workers) => {
            (Kind::Snapshot, 0, 0, workers.iter().map(|w| w.0).collect())
        }
    };
    proto::lifecycle_event::Event::Membership(proto::MembershipChange {
        kind: kind as i32,
        worker_id,
        old_worker_id,
        ids,
        models,
    })
}

/// Check before building the event. Must match [`since`] for the result of [`membership`].
#[inline]
pub(crate) fn since_of(change: &Membership<'_>) -> u32 {
    match change {
        Membership::Left { .. } => 2,
        Membership::Added(_)
        | Membership::Removed(_)
        | Membership::Replaced { .. }
        | Membership::Relabelled(_)
        | Membership::Resized(_)
        | Membership::Snapshot(_) => 1,
    }
}

/// First version that can carry this event. Older streams neither send nor number it.
#[inline]
pub(crate) fn since(event: &proto::lifecycle_event::Event) -> u32 {
    use proto::{lifecycle_event::Event, membership_change::Kind};
    match event {
        Event::Membership(change) if change.kind == Kind::Left as i32 => 2,
        _ => 1,
    }
}

/// A veto carries the microseconds left at `now_micros` on the host clock, zero if expired.
pub(crate) fn signal(s: &Signal<'_>, now_micros: u64) -> proto::lifecycle_event::Event {
    use proto::signal::Kind;
    let (worker_id, dp_rank, kind) = match s {
        Signal::Load {
            worker,
            dp_rank,
            row,
            ..
        } => (worker.0, u32::from(*dp_rank), Kind::Load(load(row))),
        Signal::Health { worker, health: h } => (worker.0, 0, Kind::Health(health_bits(*h))),
        Signal::GatewayVeto {
            worker,
            until_micros,
        } => (
            worker.0,
            0,
            Kind::GatewayVetoMicros(
                u32::try_from(until_micros.saturating_sub(now_micros)).unwrap_or(u32::MAX),
            ),
        ),
    };
    proto::lifecycle_event::Event::Signal(proto::Signal {
        worker_id,
        dp_rank,
        kind: Some(kind),
    })
}

// --- the answer ------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Invalid {
    DeclinedAndAnswered,
    Survivor,
    Scores,
    Band,
    Pick,
    Counters,
}

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::DeclinedAndAnswered => "a declined stage carries an answer",
            Self::Survivor => "a surviving position is out of range or repeated",
            Self::Scores => "the scores are not one finite value per candidate",
            Self::Band => "the tie band is not a finite value from 0 to 1 beside its scores",
            Self::Pick => "the pick is outside the surviving set",
            Self::Counters => "more counter increments than declared counters",
        })
    }
}

/// Stages share the result of one [`read`].
#[derive(Debug, Default)]
pub(crate) struct Answer {
    /// Requested stages explicitly declined or left unanswered, as bits.
    pub(crate) declined: u32,
    /// A valid budget decline counts as Busy without a plugin failure.
    pub(crate) busy: bool,
    /// The survivors as bits over the candidates, when the filter answered.
    pub(crate) mask: Vec<u64>,
    pub(crate) mask_set: bool,
    /// One clamped score per candidate if the scorer answered.
    pub(crate) scores: Vec<f32>,
    pub(crate) band: Option<f32>,
    pub(crate) pick: Option<u32>,
    /// The counter increments by declared id.
    pub(crate) counters: Vec<proto::CounterDelta>,
}

pub(crate) fn bit(mask: &[u64], position: u32) -> bool {
    mask.get((position / 64) as usize)
        .is_some_and(|word| word & (1 << (position % 64)) != 0)
}

/// An invalid answer counts against the breaker and triggers fallback for the whole frame.
/// Check counters first so the deciding thread handles at most `declared` increments after waiting.
/// A requested stage cannot both decline and answer. For a requested filter without an explicit
/// decline, a missing survivor list means decline and an empty list means shed.
/// A requested scorer's tie band requires scores and must be finite and in `0..=1`.
/// Check a requested pick against the plugin's survivors if its filter answered in this frame,
/// or the candidate count otherwise. The picker also checks the profile's survivors. The caller
/// must reject a pick-only reply that picks a row shown as dropped. If the profile's filters
/// later remove a valid whole-view pick, the picker falls back without fault.
pub(crate) fn read(
    d: proto::PluginDecision,
    asked: u32,
    count: u32,
    declared: usize,
) -> Result<Answer, Invalid> {
    if d.counters.len() > declared {
        return Err(Invalid::Counters);
    }
    let mut answer = Answer {
        counters: d.counters,
        ..Answer::default()
    };
    if let Some(decline) = &d.decline {
        answer.declined = decline.stage & asked;
        answer.busy = decline.reason == proto::decline::Reason::Budget as i32;
    }
    let named = answer.declined;
    if named & FILTER != 0 {
        if d.survivors.is_some() {
            return Err(Invalid::DeclinedAndAnswered);
        }
    } else if asked & FILTER != 0 {
        match &d.survivors {
            Some(survivors) => {
                answer.mask.resize((count as usize).div_ceil(64), 0);
                for &p in &survivors.positions {
                    if p >= count || bit(&answer.mask, p) {
                        return Err(Invalid::Survivor);
                    }
                    answer.mask[(p / 64) as usize] |= 1 << (p % 64);
                }
                answer.mask_set = true;
            }
            None => answer.declined |= FILTER,
        }
    }
    if named & SCORE != 0 {
        if !d.scores.is_empty() || d.tie_band.is_some() {
            return Err(Invalid::DeclinedAndAnswered);
        }
    } else if asked & SCORE != 0 {
        if d.scores.is_empty() {
            if d.tie_band.is_some() {
                return Err(Invalid::Band);
            }
            answer.declined |= SCORE;
        } else {
            if d.scores.len() != count as usize || d.scores.iter().any(|s| !s.is_finite()) {
                return Err(Invalid::Scores);
            }
            if let Some(band) = d.tie_band {
                if !(0.0..=1.0).contains(&band) {
                    return Err(Invalid::Band);
                }
                answer.band = Some(band);
            }
            answer.scores = d.scores;
            for s in &mut answer.scores {
                *s = s.clamp(0.0, 1.0);
            }
        }
    }
    if named & PICK != 0 {
        if d.pick.is_some() {
            return Err(Invalid::DeclinedAndAnswered);
        }
    } else if asked & PICK != 0 {
        match d.pick {
            None => answer.declined |= PICK,
            Some(p) => {
                let within = if answer.mask_set {
                    bit(&answer.mask, p)
                } else {
                    p < count
                };
                if !within {
                    return Err(Invalid::Pick);
                }
                answer.pick = Some(p);
            }
        }
    }
    Ok(answer)
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/grpc/view/tests.rs"]
mod tests;
