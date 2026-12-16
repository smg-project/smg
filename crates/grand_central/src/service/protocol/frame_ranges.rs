//! The controller checks incoming `Decide` frames here. A link sharing one stream must
//! apply the same ranges before sending, since an out-of-range frame ends the stream.
//! The tests live with `service::controller::wire`.
//!
//! Stream windows and decider queues count frames. Budget the received bytes (at most
//! [`MAX_FRAME`]) plus a record per decoded header (at most [`MAX_HEADERS`] records).
//! The spec's [`MAX_BLOCK_HASHES`](crate::document::MAX_BLOCK_HASHES) must fit in one frame.

use crate::{
    document::spec::MAX_HEADERS,
    engine::{
        demands::{Demands, References},
        view::{fingerprint, key_of_session, HashKind, Phase},
    },
    service::proto::{self, identity::Form},
};

/// Identify the offending field by its contract path before any decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum Refusal {
    #[error("{0} is out of its range in this protocol version")]
    OutOfRange(&'static str),
}

/// The request key echoed in every answer must be one to `MAX_REQUEST_ID` bytes.
pub(crate) const MAX_REQUEST_ID: usize = 256;

/// The transport rejects oversized `DecideRequest` frames whole by byte length before
/// decoding, including unknown fields. Senders trim trailing block hashes to fit.
pub(crate) const MAX_FRAME: usize = 64 * 1024;

/// Cap vetoes across all workers per gateway so the next `Hello` can list them all.
pub(crate) const VETOES_MAX: usize = 4_096;

/// On sessions supporting pages, the controller rejects a `Hello` declaring more leases.
/// A link over the limit lists no leases.
pub(crate) const HELLO_LEASES: u32 = 65_536;

/// The protocol bounds `EncodeItems.keys` because the engine sets no limit.
pub(crate) const MAX_ITEMS: usize = 256;

/// Stages read from the start, so send only the first positions up to this wire limit.
/// The engine sets none. Eight bytes per position would let a frame hold far more.
pub(crate) const MAX_RING_POSITIONS: usize = 64;

/// The spec leaves profile names unbounded. The wire and the host's header reader
/// must enforce the same byte limit.
pub(crate) use crate::engine::in_process::MAX_NAMED_PROFILE;

/// Only an absent `decode_of` maps to zero. Zero cannot identify a lease.
#[inline(always)]
pub(crate) fn asked_decode(decode_of: Option<u64>) -> Result<u64, Refusal> {
    match decode_of {
        Some(0) => Err(Refusal::OutOfRange("decode_of")),
        asked => Ok(asked.unwrap_or(0)),
    }
}

/// Only an absent ticket maps to zero. Pass `decode_of` from [`asked_decode`].
/// A lease's decode is past its first decision, so admission cannot hold it on a ticket.
#[inline(always)]
pub(crate) fn asked_ticket(ticket: Option<u64>, decode_of: u64) -> Result<u64, Refusal> {
    match ticket {
        Some(0) => Err(Refusal::OutOfRange("ticket")),
        Some(_) if decode_of != 0 => Err(Refusal::OutOfRange("ticket")),
        asked => Ok(asked.unwrap_or(0)),
    }
}

/// Return the phase, block hash kind and session key fingerprint, or refuse the first
/// out-of-range field. Plain and absent session keys return zero.
#[inline(always)]
pub(crate) fn ranges(facts: &proto::RequestFacts) -> Result<(Phase, HashKind, u64), Refusal> {
    let phase = match proto::Phase::try_from(facts.phase) {
        Ok(proto::Phase::Unspecified | proto::Phase::Single) => Phase::Single,
        Ok(proto::Phase::Prefill) => Phase::Prefill,
        Ok(proto::Phase::Decode) => Phase::Decode,
        Ok(proto::Phase::Encode) => Phase::Encode,
        Err(_) => return Err(Refusal::OutOfRange("facts.phase")),
    };
    let hash_kind = match proto::HashKind::try_from(facts.hash_kind) {
        Ok(proto::HashKind::Unspecified | proto::HashKind::Token) => HashKind::Token,
        // The host chooses the text window. The view's block size is in tokens, so text
        // hashes need an explicit size for pricing. Without hashes the size may be omitted.
        Ok(proto::HashKind::Text) if facts.block_size == 0 && !facts.block_hashes.is_empty() => {
            return Err(Refusal::OutOfRange("facts.block_size"));
        }
        Ok(proto::HashKind::Text) => HashKind::Text,
        Err(_) => return Err(Refusal::OutOfRange("facts.hash_kind")),
    };
    // Even an empty header costs two bytes on the wire but a whole record in memory.
    // More headers than the view has names would also repeat a name.
    if facts.headers.len() > MAX_HEADERS {
        return Err(Refusal::OutOfRange("facts.headers"));
    }
    if facts
        .headers
        .iter()
        .any(|header| u8::try_from(header.name).is_err())
    {
        return Err(Refusal::OutOfRange("facts.headers.name"));
    }
    if facts.ring_positions.len() > MAX_RING_POSITIONS {
        return Err(Refusal::OutOfRange("facts.ring_positions"));
    }
    // A zero hash means no session. For a nonzero session value, recover the key's
    // fingerprint within the request's model and phase.
    let session = facts.session_key.as_ref();
    let session_key = match session.and_then(|key| key.form.as_ref()) {
        Some(Form::Hash(value @ 1..)) => {
            let model = fingerprint(facts.model.as_bytes());
            match key_of_session(*value, model, phase) {
                0 => return Err(Refusal::OutOfRange("facts.session_key.hash")),
                key => key,
            }
        }
        _ => 0,
    };
    Ok((phase, hash_kind, session_key))
}

/// Only encode frames may state items, up to [`MAX_ITEMS`] keys. Pass [`asked_decode`]'s
/// result and the phase from [`ranges`]. For a lease's decode, the receiver can substitute
/// the decode phase because `decode_of` rules out items whatever the facts say.
#[inline(always)]
pub(crate) fn stated_items(
    encode: Option<&proto::EncodeItems>,
    phase: Phase,
    decode_of: u64,
) -> Result<(), Refusal> {
    match encode {
        Some(_) if phase != Phase::Encode || decode_of != 0 => Err(Refusal::OutOfRange("encode")),
        Some(stated) if stated.keys.len() > MAX_ITEMS => Err(Refusal::OutOfRange("encode.keys")),
        _ => Ok(()),
    }
}

/// An empty `named_profile` names no profile on any frame.
#[inline(always)]
pub(crate) fn named_profile(named: &[u8]) -> Result<(), Refusal> {
    if named.len() > MAX_NAMED_PROFILE {
        return Err(Refusal::OutOfRange("named_profile"));
    }
    Ok(())
}

/// An empty message demands nothing. Validate stated demands on every frame by field
/// path. The frame kind alone never disqualifies a demand.
#[cold]
#[inline(never)]
pub(crate) fn stated_demands(stated: &proto::Demands) -> Result<Demands, Refusal> {
    // Destructure exhaustively so adding a demand forces a read here.
    let proto::Demands {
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
    } = *stated;
    let read = |value: i32, path| match proto::demands::References::try_from(value) {
        Ok(proto::demands::References::None) => Ok(References::None),
        Ok(proto::demands::References::Any) => Ok(References::Any),
        Ok(proto::demands::References::Caller) => Ok(References::Caller),
        Ok(proto::demands::References::Worker) => Ok(References::Worker),
        Err(_) => Err(Refusal::OutOfRange(path)),
    };
    let references = read(references, "demands.references")?;
    let references_unless_stripped = read(
        references_unless_stripped,
        "demands.references_unless_stripped",
    )?;
    let Ok(decoding) = u8::try_from(decoding) else {
        return Err(Refusal::OutOfRange("demands.decoding"));
    };
    Ok(Demands {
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
    })
}
