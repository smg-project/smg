//! The host's side of the decide and lifecycle wire. An ask carries the
//! request's facts and constraints, and the answer supplies the targets and
//! the dispatch span. The controller supplies the view used to decide and
//! writes the reports it receives.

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

/// A request as the wire carries it, and the block hashes left out of the
/// copy. The controller builds the view it decides over.
///
/// The list is copied no further than one frame can hold. The link cuts a
/// frame to its size from the list's tail, so a longer copy would wait in
/// the link's queue for nothing. The link counts the hashes left out with
/// its own cut.
///
/// The request's places on the ring its host lent cross as it states them
/// (`RequestFacts.ring_positions`), the first 64 of a longer list: the
/// field's range. The ring itself crosses in no frame.
///
/// `named` is what the spec's target source answered for the request
/// ([`KeySources::target`](crate::document::KeySources::target)): the
/// number the request names its worker by, `Some(None)` for a text that is
/// no number, and `None` for a request that names no worker. The frame
/// states the number (`DecideRequest.named_worker`), and a text that is no
/// number as the widest one: neither reaches a worker of any list. A
/// request that names none states nothing, as the frame of a host older
/// than the field does.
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
            // A frame states one count: a request of text alone states
            // its text's bytes over four, the number a frame stated before
            // a request told its sizes apart.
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
            // The places the request states, as many as a frame carries.
            // What makes the request states them where the frame is to
            // carry them: a value's own place, one entry, or the places
            // of its heads, the deepest head's first.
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
        // A frame made here alone asks both sides at once. The placing call
        // and a handle's own ask state a later decode over it, where their
        // request does and the link's frames state the word.
        decode_later: false,
        decode_of: None,
        // An encode request's frame states its items ([`encode_request`]).
        encode: None,
        named_worker: named.map(|number| number.unwrap_or(u32::MAX)),
        demands: stated_demands(constraints.demands),
        // A frame made here alone names no profile. The placing call states
        // the name its request names over it, on a session that reads one.
        named_profile: Vec::new(),
        // The placing call states the ticket its request hands back.
        ticket: None,
        // A frame made here alone states no size of its body. The placing
        // call states its request's own over it, and a handle's own ask
        // holds none to state.
        body_tokens: 0,
        // The placing call says whether its host holds requests. A
        // handle's own ask says no: no call of a handle files a ticket.
        holds_requests: false,
    };
    (asked, facts.block_hashes.len() - held)
}

/// A request's hard demands as its frame states them
/// (`DecideRequest.demands`). A request that demands nothing states no
/// message, as the frame of a host older than the field does.
fn stated_demands(demands: Demands) -> Option<proto::Demands> {
    // Every part by its name: one the engine's type gains stops the build
    // here, so no demand stays behind unsent.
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

/// An encode request as the wire carries it: its pair's one request, with
/// its `items` stated (`DecideRequest.encode`), and the block hashes left
/// out of the copy ([`request`]).
///
/// `request` is the request as the door in process takes it, at the
/// prefill phase. The frame states the encode phase, where the contract
/// reads items. A session key in its hash form crosses as the session's
/// value under that phase: the controller reads the key back under the
/// phase the facts state and decides at the prefill phase, so both doors
/// hold one session. The one formula makes the value
/// ([`RequestFacts::session`]), on the facts as the frame states them.
///
/// Each item's key crosses by the rule of a frame's key, with the key's
/// own fingerprint as its hash form. A key that is none keeps its place,
/// as an identity with no form: the answer's encoders stand in the keys'
/// order. The items' one key crosses by the same rule where the host
/// states it. One that is none is stated with no form too: it still says
/// that the items are taken as one, and its form is only what that one
/// placement is placed by.
///
/// `named` is the number the request names its worker by, as [`request`]
/// takes it. The frame states the one number for its pair's two sides: no
/// encoder takes a number.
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

/// The hash form carries a tenant's fingerprint or the value of a session
/// within its model and phase.
fn identity(key: Identity<'_>, hash: impl FnOnce() -> u64) -> Option<proto::Identity> {
    form(key, hash).map(|form| proto::Identity { form: Some(form) })
}

/// The form a key crosses in; none for the absent key.
fn form(key: Identity<'_>, hash: impl FnOnce() -> u64) -> Option<Form> {
    if key.is_none() {
        return None;
    }
    // The controller reads an empty text as no key, and the door in process
    // reads it as a key. So the empty key crosses as its hash, and the two
    // doors decide alike.
    Some(match key.plain {
        Some(plain) if !plain.is_empty() => Form::Plain(plain.to_owned()),
        _ => Form::Hash(hash()),
    })
}

/// Why an answer cannot be read, and where in the answer it failed.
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

/// The stage a shed keeps off the wire. A demand's stage stays by its
/// name, as the door in process names it, since a host answers by it: a
/// window that holds too little is the request's fault and none of the
/// pool's. So do six names of the engine's own that a host answers by,
/// which no stage of a document bears. One is the name a request is
/// declined under where no binding takes it ([`BINDING`]): a host answers
/// that no retry changes it. Another is the name a request that names its
/// worker is shed under where that worker cannot take it
/// ([`TARGET_WORKER`]): a host answers a shed under it as a decline,
/// whatever its reason. The third is the name an encode request that states
/// the later decode is declined under ([`DECODE_LATER`]): a host asks such
/// a request again with no such word. The fourth is the name an admission
/// sheds under at its cap ([`ADMISSION`]): a host answers it with the
/// shed's retry hint. The fifth is the name a request is
/// declined under where it names a profile its binding cannot take
/// ([`PROFILE_OVERRIDE`]): a host answers it as its own engine's decline of
/// that name. The last is the name a request is shed under where a limit
/// of its admission refuses it ([`ADMISSION_LIMIT`]): a host answers that
/// its caller is over a rate limit, with the shed's retry hint. Any other
/// stage is named by the controller's own document, and reads
/// `controller`. `wires` and `vision` also name the controller's own shed
/// of a gateway's reach and of an encode request's media, as they do in
/// process: a frame that states no demand reads them by name too.
fn emptied_by(stage: &str) -> &'static str {
    successors(Some(UnmetDemand::Runtime), |demand| behind(*demand))
        .map(UnmetDemand::stage)
        .chain([
            BINDING,
            TARGET_WORKER,
            DECODE_LATER,
            ADMISSION,
            PROFILE_OVERRIDE,
            ADMISSION_LIMIT,
        ])
        .find(|kept| *kept == stage)
        .unwrap_or(CONTROLLER)
}

/// The demand a host answers for behind `demand`, and none behind the
/// last. Every demand by its name: one the engine's type gains stops the
/// build here, so its stage is kept too.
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

/// What the frame an answer is read for asked of a pair's decode. The
/// leases a pick carries follow from it, so the answer is read with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Asks {
    /// Both sides at once: a pair's pick carries its two leases.
    Whole,
    /// The decode later (`DecideRequest.decode_later`): a pair's pick may
    /// carry the prefill's lease alone, and its decode then stands chosen.
    /// A controller that predates the word issues both sides.
    Later,
    /// The decode side of the lease under this id
    /// (`DecideRequest.decode_of`): a pick carries that side's one lease.
    DecodeOf(u64),
}

/// The controller's decision as the door's own record, told at `now`.
/// A pair gives the handle a prefill and a decode to report, under the
/// one id and dispatch span the door keeps in its prefill lease.
///
/// The answer is read for a frame that asked `asks` of its pair's decode,
/// with whether that decode stands chosen: the pick came under the
/// prefill's lease alone. A pick under any other count of leases than its
/// frame asked for cannot be read.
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

/// Where an encode request's answer puts its items, read onto `placed`,
/// the host's room, emptied first: the encoder of each placed key in the
/// keys' order, as the engine's entry writes them in process
/// ([`EncodePlaced::encoders`]). Only a pick places items: beside any
/// other decision `placed` stays empty and `told` is not read.
///
/// By the contract the encoders are one where the answer says `one`, else
/// one a key or one a chunk of keys ([`EncodePlaced::runs`]): no more than
/// the keys. An encoder names no pair. An answer that says otherwise
/// cannot be read. Neither can one that says `one` to a request that
/// stated no key for its items as one, or that stated no item: the one key
/// is placed in the stead of items alone. Nor can a pick of a request with
/// keys that names no encoders: its host could send no item. `placed` is
/// left empty then.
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
    // The one key's encoder alone, else an encoder a key at most: an
    // answer by chunks names fewer, and none names no encoder for a key.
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

/// One key's encoder as an answer names it: its worker and its rank. Its
/// row in the encode pool stays with the controller.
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

/// Checks the leases a pick carries before keeping its own side's record,
/// with whether a pair's decode stands chosen. A decode call's pick keeps
/// the decode side's record, which comes under the id the call named.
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

/// The amount a shed names, or the one an answer states beside its
/// decision (`Decision.would_refuse`: a rate limit under `count-only` had no
/// room for it at the controller, and the request went on), where its
/// sender wrote one that this build knows. A sender older than the field
/// writes none. An amount of a newer sender reads as none too: the shed
/// stands, and its answer says no word of an amount.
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
    // The mark is read first: ahead of every profile the position on the
    // wire stays zero. The writer sends neither the mark over a position
    // nor the mark's own number as a position, so both are refused.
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

/// What a host says of a lease, as the session's frame. An unnamed side
/// releases a whole pair. A single's release names its one side.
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

/// A host's word that it gives the ticket of number `ticket` up, by
/// `reason`, as the session's frame. A ticket holds no lease, so the frame
/// names no side.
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
