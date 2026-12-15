//! The host sends request facts, constraints and lifecycle reports. The controller builds
//! the decision view and records reports. Picks carry targets and leases give the dispatch span.

use std::{
    iter::successors,
    time::{Duration, Instant},
};

use crate::{
    engine::{
        decision::{
            Decision, LiftedVeto, LimitAmount, Pair, Pick, Queue, Shed, ShedReason, Survivors,
            Target, Targets, Trace, ADMISSION, ADMISSION_LIMIT, BINDING, CONTROLLER, DECODE_LATER,
            MAX_TARGETS, PROFILE_OVERRIDE, TARGET_WORKER, TRACE_TOP,
        },
        decision_engine::{DecideOutcome, Leased, Request},
        demands::{Demands, References, UnmetDemand},
        framework::{EncodeItems, EncodePlaced},
        view::{HashKind, Identity, Phase, RequestFacts, Session, WorkerId},
    },
    service::{
        client::MAX_HASHES,
        proto::{
            self,
            decision::Outcome,
            gateway_frame::Frame,
            identity::Form,
            released::{Reason, What},
        },
        protocol::frame_ranges::MAX_RING_POSITIONS,
    },
    tracking::lease::{self, Lease, LeaseId, LeaseKind, ReleaseReason, Said, Side},
};

/// Return the frame and omitted block hash count. Copy at most a frame's worth to avoid
/// queuing hashes the link would trim. The link adds further cuts from the tail to that count.
/// When sending ring positions, supply the value's position or its heads' positions deepest first.
/// Longer lists keep just the first 64 positions in order. The ring stays on the host.
///
/// Pass `named` from [`KeySources::target`](crate::document::KeySources::target).
/// Send a parsed worker number as is. For invalid text (`Some(None)`), send `u32::MAX`,
/// which reaches no worker. For `None` (no worker named), omit the field as on hosts without it.
pub(crate) fn request(
    request: &Request<'_>,
    named: Option<Option<u32>>,
) -> (proto::DecideRequest, usize) {
    let (facts, constraints) = (&request.facts, &request.constraints);
    let held = facts.block_hashes.len().min(MAX_HASHES);
    let asked = proto::DecideRequest {
        request_id: request.id.to_vec(),
        facts: Some(proto::RequestFacts {
            model: facts.model.to_owned(),
            namespace_seed: facts.namespace_seed,
            tenant: identity(facts.tenant, || facts.tenant.hash),
            priority: facts.priority,
            streaming: facts.streaming,
            max_output_tokens: facts.max_output_tokens,
            // The wire has one prompt count. For text alone, use bytes divided by four.
            prompt_tokens: facts.prompt_size(),
            block_hashes: facts.block_hashes[..held].to_vec(),
            hash_kind: match facts.hash_kind {
                HashKind::Token => proto::HashKind::Token,
                HashKind::Text => proto::HashKind::Text,
            }
            .into(),
            session_key: identity(facts.session_key, || facts.session().get()),
            phase: match facts.phase {
                Phase::Single => proto::Phase::Single,
                Phase::Prefill => proto::Phase::Prefill,
                Phase::Decode => proto::Phase::Decode,
                Phase::Encode => proto::Phase::Encode,
            }
            .into(),
            attempt: u32::from(facts.attempt),
            tried: facts.tried.iter().map(|id| id.0).collect(),
            budget_micros: facts.budget_micros,
            headers: facts
                .headers
                .iter()
                .map(|header| proto::Header {
                    name: u32::from(header.name),
                    value: header.value.to_owned(),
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
            client_key: facts.client_key,
            session_key_from_rid: facts.session_key_from_rid,
            ring_positions: {
                let places = facts.ring_positions;
                places[..places.len().min(MAX_RING_POSITIONS)].to_vec()
            },
        }),
        constraints: Some(proto::Constraints {
            excluded: constraints.excluded.iter().map(|id| id.0).collect(),
            wire_modes: u32::from(constraints.wire_modes.bits()),
            overload_lifted: constraints.overload_lifted,
            subset_hint: constraints.subset_hint,
        }),
        again: false,
        // Pairs default to both sides at once. Placement and handle calls can set
        // `decode_later` only if requested and supported by the link.
        decode_later: false,
        decode_of: None,
        encode: None,
        named_worker: named.map(|number| number.unwrap_or(u32::MAX)),
        demands: stated_demands(constraints.demands),
        // Placement adds a requested profile only on sessions that read names.
        named_profile: Vec::new(),
        // Placement returns only controller tickets, on sessions that support them.
        ticket: None,
        // Placement supplies the body size in tokens. A handle has none to report.
        body_tokens: 0,
        // Placement states whether the host holds requests, except on `decode_of`, which
        // leaves this false and the ticket unset. Handle calls never file tickets.
        holds_requests: false,
    };
    (asked, facts.block_hashes.len() - held)
}

/// Omit empty demands to match hosts without this field.
fn stated_demands(demands: Demands) -> Option<proto::Demands> {
    // Destructure exhaustively so a new demand cannot silently go unsent.
    let Demands {
        runtime,
        vision,
        references,
        input_window,
        output_window,
        decoding,
        realtime,
        cache_salt,
        extra_key,
        prefill_vision,
        references_unless_stripped,
        media_hints,
        media_detail,
    } = demands;
    let wire = |references| match references {
        References::None => proto::demands::References::None,
        References::Any => proto::demands::References::Any,
        References::Caller => proto::demands::References::Caller,
        References::Worker => proto::demands::References::Worker,
    };
    (!demands.is_none()).then(|| proto::Demands {
        runtime,
        vision,
        references: wire(references).into(),
        input_window,
        output_window,
        decoding: u32::from(decoding),
        realtime,
        cache_salt,
        extra_key,
        prefill_vision,
        references_unless_stripped: wire(references_unless_stripped).into(),
        media_hints,
        media_detail,
    })
}

/// Pass the pair's prefill request. Items require the encode phase on the wire.
/// The session hash uses [`RequestFacts::session`] in that phase so the controller can
/// recover the key and decide at prefill with the same session as in process.
///
/// Item keys and `one` use their own fingerprints for hashes. An absent item key keeps
/// its slot as an identity without a form so encoder order matches key order. Supplying
/// `one` requests a single placement even without a form. Its form only guides placement.
///
/// See [`request`] for `named` and the omitted hash count. The frame carries at most
/// one worker number for the pair's two sides. Encoders take none.
pub(crate) fn encode_request(
    request: &Request<'_>,
    items: EncodeItems<'_>,
    named: Option<Option<u32>>,
) -> (proto::DecideRequest, usize) {
    let stated = Request {
        facts: RequestFacts {
            phase: Phase::Encode,
            ..request.facts
        },
        ..*request
    };
    let (mut asked, left_out) = self::request(&stated, named);
    asked.encode = Some(proto::EncodeItems {
        keys: items
            .keys
            .iter()
            .map(|key| proto::Identity {
                form: form(*key, || key.hash),
            })
            .collect(),
        one: items.one.map(|one| proto::Identity {
            form: form(one, || one.hash),
        }),
        references: items.references,
        decode_images: items.decode_images,
    });
    (asked, left_out)
}

/// Hashes identify a tenant by fingerprint and a session within its model and phase.
fn identity(key: Identity<'_>, hash: impl FnOnce() -> u64) -> Option<proto::Identity> {
    form(key, hash).map(|form| proto::Identity { form: Some(form) })
}

fn form(key: Identity<'_>, hash: impl FnOnce() -> u64) -> Option<Form> {
    if key.is_none() {
        return None;
    }
    // Hash empty text because the controller treats it as absent but the local engine
    // treats it as a key.
    Some(match key.plain {
        Some(plain) if !plain.is_empty() => Form::Plain(plain.to_owned()),
        _ => Form::Hash(hash()),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{path}: {why}")]
pub(crate) struct Unread {
    path: &'static str,
    why: &'static str,
}

const fn unread(path: &'static str, why: &'static str) -> Unread {
    Unread { path, why }
}

fn narrow<T: TryFrom<u32>>(number: u32, path: &'static str) -> Result<T, Unread> {
    T::try_from(number).map_err(|_| unread(path, "out of range"))
}

/// Keep demand stages and six names reserved to the engine so hosts respond as in process.
/// Other stages read as `controller`. A `context-window` shed signals a request error.
/// Even without demands, `wires` can mean gateway reach and `vision` can mean encode media.
fn emptied_by(stage: &str) -> &'static str {
    successors(Some(UnmetDemand::Runtime), |demand| behind(*demand))
        .map(UnmetDemand::stage)
        .chain([
            // With no matching binding, the host can report that retrying won't help.
            BINDING,
            // If the named worker cannot take the request, any shed here means a decline.
            TARGET_WORKER,
            // If an encode is declined for requesting `decode_later`, retry without it.
            DECODE_LATER,
            // At the admission's ticket cap, return the shed's retry hint.
            ADMISSION,
            // Decline a profile the binding cannot take.
            PROFILE_OVERRIDE,
            // Report a rate limit with the shed's retry hint.
            ADMISSION_LIMIT,
        ])
        .find(|kept| *kept == stage)
        .unwrap_or(CONTROLLER)
}

/// Match exhaustively so adding a demand forces a check of its wire stage.
const fn behind(demand: UnmetDemand) -> Option<UnmetDemand> {
    match demand {
        UnmetDemand::Runtime => Some(UnmetDemand::Vision),
        UnmetDemand::Vision => Some(UnmetDemand::References),
        UnmetDemand::References => Some(UnmetDemand::Pipeline),
        UnmetDemand::Pipeline => Some(UnmetDemand::CachePartition),
        UnmetDemand::CachePartition => Some(UnmetDemand::Window),
        UnmetDemand::Window => Some(UnmetDemand::Decoding),
        UnmetDemand::Decoding => Some(UnmetDemand::Realtime),
        UnmetDemand::Realtime => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Asks {
    /// Both sides at once: a pair's pick carries its two leases.
    Whole,
    /// With `decode_later`, a paired pick may carry the prefill lease alone or both leases.
    /// Controllers that predate the field issue both.
    Later,
    /// A `decode_of` pick must carry only the decode lease with this id.
    DecodeOf(u64),
}

/// Pass the original frame's [`Asks`]. A pick with the wrong lease count is unreadable.
/// Dispatch spans start at `now`. With both leases, the prefill lease supplies the shared id
/// and span for reporting both sides. The flag is true only for a prefill lease alone,
/// when decode is chosen but unbooked.
pub(crate) fn decided_asking(
    told: &proto::Decision,
    now: Instant,
    asks: Asks,
) -> Result<(DecideOutcome, bool), Unread> {
    let trace = told
        .trace
        .as_ref()
        .map(trace)
        .transpose()?
        .unwrap_or_default();
    let decision = match told
        .outcome
        .as_ref()
        .ok_or_else(|| unread("outcome", "missing"))?
    {
        Outcome::Pick(pick) => Decision::Pick(Pick {
            targets: targets(&pick.targets)?,
            trace,
            ..Pick::default()
        }),
        Outcome::Shed(shed) => Decision::Shed(Shed {
            reason: shed_reason(shed.reason)?,
            emptied_by: emptied_by(&shed.emptied_by),
            retry_after_secs: narrow(shed.retry_after_secs, "shed.retry_after_secs")?,
            wait_allowed: shed.wait_allowed,
            amount: limit_amount(shed.amount),
            // The message has no field for the side of a pair.
            side: None,
            trace,
        }),
        Outcome::Queue(queue) => Decision::Queue(Queue {
            ticket: queue.ticket,
            max_wait_micros: queue.max_wait_micros,
            trace,
        }),
    };
    let (lease, later) = match decision.pick() {
        Some(pick) => pick_lease(&told.leases, &pick.targets, now, asks)?,
        None if told.leases.is_empty() => (None, false),
        None => return Err(unread("leases", "only a pick carries a lease")),
    };
    // A controller's file of leases holds the decode side whole.
    let decided = DecideOutcome {
        decision,
        lease,
        decode_session: Session::NONE,
    };
    Ok((decided, later))
}

/// Fill `placed` in key order as in process ([`EncodePlaced::encoders`]). Errors and
/// non-picks leave it empty. Non-picks ignore `told`. An encoder cannot name a pair.
/// A pick with `told.one` requires exactly one encoder, at least one item and a request
/// that supplied `items.one`. Other picks require one encoder per key or chunk
/// ([`EncodePlaced::runs`]) and none for zero keys. Without an encoder no item can be sent.
pub(crate) fn placed(
    told: Option<&proto::EncodePlaced>,
    decision: &Decision,
    items: &EncodeItems<'_>,
    placed: &mut EncodePlaced,
) -> Result<(), Unread> {
    placed.clear();
    if decision.pick().is_none() {
        return Ok(());
    }
    let Some(told) = told else {
        return match items.keys {
            [] => Ok(()),
            _ => Err(unread("encode", "a pick names no encoder for its keys")),
        };
    };
    if told.one && (items.one.is_none() || items.keys.is_empty()) {
        return Err(unread("encode.one", "the request stated no items as one"));
    }
    let (named, keys) = (told.encoders.len(), items.keys.len());
    let fits = if told.one {
        named == 1
    } else {
        named <= keys && (named == 0) == (keys == 0)
    };
    if !fits {
        return Err(unread("encode.encoders", "encoder count out of range"));
    }
    let room = placed.room(told.one);
    let read = told
        .encoders
        .iter()
        .try_for_each(|told| encoder(told).map(|encoder| room.push(encoder)));
    if read.is_err() {
        placed.clear();
    }
    read
}

fn encoder(told: &proto::Target) -> Result<Target, Unread> {
    if told.pair.is_some() {
        return Err(unread("encode.encoders.pair", "an encoder names no pair"));
    }
    Ok(Target {
        position: 0,
        id: WorkerId(told.id),
        dp_rank: narrow(told.dp_rank, "encode.encoders.dp_rank")?,
        pair: None,
    })
}

fn targets(told: &[proto::Target]) -> Result<Targets, Unread> {
    if !(1..=MAX_TARGETS).contains(&told.len()) {
        return Err(unread("pick.targets", "target count out of range"));
    }
    let mut targets = Targets::new();
    for target in told {
        let pair = target
            .pair
            .map(|pair| {
                Ok(Pair {
                    decode_id: WorkerId(pair.decode_id),
                    decode_dp_rank: narrow(
                        pair.decode_dp_rank,
                        "pick.targets.pair.decode_dp_rank",
                    )?,
                    ..Pair::default()
                })
            })
            .transpose()?;
        targets.push(Target {
            position: 0,
            id: WorkerId(target.id),
            dp_rank: narrow(target.dp_rank, "pick.targets.dp_rank")?,
            pair,
        });
    }
    Ok(targets)
}

fn pick_lease(
    told: &[proto::Lease],
    targets: &Targets,
    now: Instant,
    asks: Asks,
) -> Result<(Option<Leased>, bool), Unread> {
    let paired = targets.first().is_some_and(|target| target.pair.is_some());
    if targets.iter().any(|target| target.pair.is_some() != paired) {
        return Err(unread("pick.targets.pair", "mixed single and pair targets"));
    }
    let first = !matches!(asks, Asks::DecodeOf(_));
    match (paired, told) {
        (false, []) if first => Ok((None, false)),
        (false, [single]) if first => {
            let single = leased(single, Side::Single, targets, now)?;
            Ok((Some(single), false))
        }
        (true, [prefill]) if asks == Asks::Later => {
            let prefill = leased(prefill, Side::Prefill, targets, now)?;
            Ok((Some(prefill), true))
        }
        (true, [decode]) if !first => {
            let decode = leased(decode, Side::Decode, targets, now)?;
            if asks != Asks::DecodeOf(decode.lease.id.0) {
                return Err(unread("leases.id", "not the lease the call named"));
            }
            Ok((Some(decode), false))
        }
        (true, [prefill, decode]) if first => {
            let prefill = leased(prefill, Side::Prefill, targets, now)?;
            let decode = leased(decode, Side::Decode, targets, now)?;
            if prefill.lease.id != decode.lease.id {
                return Err(unread("leases.id", "pair sides must share an id"));
            }
            if prefill.due != decode.due {
                return Err(unread(
                    "leases.dispatch_ttl_ms",
                    "pair sides must share a deadline",
                ));
            }
            Ok((Some(prefill), false))
        }
        _ => Err(unread("leases", "wrong number of leases for the pick")),
    }
}

fn leased(
    told: &proto::Lease,
    side: Side,
    targets: &Targets,
    now: Instant,
) -> Result<Leased, Unread> {
    if told.side != i32::from(proto::Side::from(side)) {
        return Err(unread("leases.side", "unexpected side for the pick"));
    }
    let target_index = narrow(told.target_index, "leases.target_index")?;
    let target = targets
        .as_slice()
        .get(usize::from(target_index))
        .ok_or_else(|| unread("leases.target_index", "no target at this index"))?;
    let booked = target
        .pair
        .filter(|_| side == Side::Decode)
        .map_or(target.id, |pair| pair.decode_id);
    let kind = match proto::LeaseKind::try_from(told.kind) {
        Ok(proto::LeaseKind::Credit) => LeaseKind::Credit,
        Ok(proto::LeaseKind::Reservation) => LeaseKind::Reservation,
        Ok(proto::LeaseKind::Unspecified) | Err(_) => {
            return Err(unread("leases.kind", "unknown lease kind"))
        }
    };
    let due = now
        .checked_add(Duration::from_millis(u64::from(told.dispatch_ttl_ms)))
        .ok_or_else(|| unread("leases.dispatch_ttl_ms", "deadline out of range"))?;
    Ok(Leased {
        lease: Lease {
            id: LeaseId(told.id),
            kind,
            side,
            target_index,
            booked,
            generation: told.generation,
            session: Session::from_raw(told.session_key),
            tokens: told.tokens,
            ..Lease::default()
        },
        due,
    })
}

fn shed_reason(number: i32) -> Result<ShedReason, Unread> {
    match proto::ShedReason::try_from(number) {
        Ok(proto::ShedReason::Saturated) => Ok(ShedReason::Saturated),
        Ok(proto::ShedReason::FlowLimit) => Ok(ShedReason::FlowLimit),
        Ok(proto::ShedReason::NoEndpoints) => Ok(ShedReason::NoEndpoints),
        Ok(proto::ShedReason::PolicyDeclined) => Ok(ShedReason::PolicyDeclined),
        Ok(proto::ShedReason::Deadline) => Ok(ShedReason::Deadline),
        Ok(proto::ShedReason::Unspecified) | Err(_) => {
            Err(unread("shed.reason", "unknown shed reason"))
        }
    }
}

/// A shed may name the refused amount. `Decision.would_refuse` can name the amount a
/// controller's `count-only` limit would have refused while letting the request proceed.
/// Senders predating the field omit it. Missing or unknown amounts read as `None`
/// without invalidating a shed.
pub(crate) fn limit_amount(number: i32) -> Option<LimitAmount> {
    match proto::LimitAmount::try_from(number) {
        Ok(proto::LimitAmount::Requests) => Some(LimitAmount::Requests),
        Ok(proto::LimitAmount::Tokens) => Some(LimitAmount::Tokens),
        Ok(proto::LimitAmount::OutputTokens) => Some(LimitAmount::OutputTokens),
        Ok(proto::LimitAmount::UncachedTokens) => Some(LimitAmount::UncachedTokens),
        Ok(proto::LimitAmount::CachedTokens) => Some(LimitAmount::CachedTokens),
        Ok(proto::LimitAmount::InputTokens) => Some(LimitAmount::InputTokens),
        Ok(proto::LimitAmount::Unspecified) | Err(_) => None,
    }
}

fn trace(told: &proto::Trace) -> Result<Trace, Unread> {
    if told.top.len() > TRACE_TOP {
        return Err(unread("trace.top", "score count out of range"));
    }
    let mut top = [(WorkerId(0), 0.0); TRACE_TOP];
    for (entry, scored) in top.iter_mut().zip(&told.top) {
        *entry = (WorkerId(scored.worker_id), scored.score);
    }
    let survivors = match told.survivors {
        Some(u32::MAX) => return Err(unread("trace.survivors", "count out of range")),
        Some(count) => Survivors::counted(count),
        None => Survivors::NOT_COUNTED,
    };
    let lifted = match proto::LiftedVeto::try_from(told.lifted) {
        Ok(proto::LiftedVeto::None) => LiftedVeto::None,
        Ok(proto::LiftedVeto::Overload) => LiftedVeto::Overload,
        Ok(proto::LiftedVeto::Liveness) => LiftedVeto::Liveness,
        Err(_) => return Err(unread("trace.lifted", "unknown veto")),
    };
    // Before any profile, the writer sets no_profile with position zero.
    // The local NO_PROFILE sentinel is never a wire position.
    let profile = match (
        told.no_profile,
        narrow::<u16>(told.profile, "trace.profile")?,
    ) {
        (true, 0) => Trace::NO_PROFILE,
        (true, _) | (false, Trace::NO_PROFILE) => {
            return Err(unread("trace.profile", "out of range"));
        }
        (false, at) => at,
    };
    Ok(Trace {
        profile,
        survivors,
        top,
        top_len: u8::try_from(told.top.len()).unwrap_or_default(),
        seed: told.seed,
        generation: told.generation,
        lifted,
    })
}

/// For a pair, omitting the side releases both. A single's release names its side.
pub(crate) fn frame(lease: LeaseId, side: Side, said: Said) -> Frame {
    match said {
        Said::Dispatched(dispatch, _) => Frame::Dispatched(proto::Dispatched {
            lease_id: lease.0,
            target_index: u32::from(dispatch.target_index),
            side: proto::Side::from(dispatch.side).into(),
            since_decision_micros: dispatch.since_decision_micros,
        }),
        Said::Completed(outcome) => Frame::Completed(lease::wire::completed(lease, &outcome)),
        Said::Released(released, reason) => Frame::Released(proto::Released {
            what: Some(What::LeaseId(lease.0)),
            reason: Reason::from(reason).into(),
            side: match (released, side) {
                (Some(released), _) => proto::Side::from(released),
                (None, Side::Single) => proto::Side::Single,
                (None, Side::Prefill | Side::Decode | Side::Encode) => proto::Side::Unspecified,
            }
            .into(),
        }),
    }
}

/// A ticket has no lease, so its release names no side.
pub(crate) fn ticket_released(ticket: u64, reason: ReleaseReason) -> Frame {
    Frame::Released(proto::Released {
        what: Some(What::Ticket(ticket)),
        reason: Reason::from(reason).into(),
        side: proto::Side::Unspecified.into(),
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/service/client/wire/tests.rs"]
mod tests;
