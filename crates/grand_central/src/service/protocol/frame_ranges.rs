//! A link sharing one stream must apply the same ranges before sending, since an out-of-range frame
//! ends the stream.

use crate::{
    document::spec::MAX_HEADERS,
    engine::{
        demands::{Demands, References},
        view::{fingerprint, key_of_session, HashKind, Phase},
    },
    service::proto::{self, identity::Form},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum Refusal {
    #[error("{0} is out of its range in this protocol version")]
    OutOfRange(&'static str),
}

pub(crate) const MAX_REQUEST_ID: usize = 256;

/// The transport rejects oversized `DecideRequest` frames whole by byte length before
/// decoding, including unknown fields. Senders trim trailing block hashes to fit.
pub(crate) const MAX_FRAME: usize = 64 * 1024;

pub(crate) const VETOES_MAX: usize = 4_096;

/// A link over the limit lists no leases.
pub(crate) const HELLO_LEASES: u32 = 65_536;

pub(crate) const MAX_ITEMS: usize = 256;

pub(crate) const MAX_RING_POSITIONS: usize = 64;

/// Maximum representative engine IDs carried in `DecideRequest.tried_engines`.
pub(crate) const MAX_TRIED_ENGINES: usize = VETOES_MAX;

/// The wire and the host's header reader must enforce the same byte limit.
pub(crate) use crate::engine::in_process::MAX_NAMED_PROFILE;

/// Only an absent `decode_of` maps to zero. Zero cannot identify a lease.
#[inline(always)]
pub(crate) fn asked_decode(decode_of: Option<u64>) -> Result<u64, Refusal> {
    match decode_of {
        Some(0) => Err(Refusal::OutOfRange("decode_of")),
        asked => Ok(asked.unwrap_or(0)),
    }
}

#[inline(always)]
pub(crate) fn asked_ticket(ticket: Option<u64>, decode_of: u64) -> Result<u64, Refusal> {
    match ticket {
        Some(0) => Err(Refusal::OutOfRange("ticket")),
        Some(_) if decode_of != 0 => Err(Refusal::OutOfRange("ticket")),
        asked => Ok(asked.unwrap_or(0)),
    }
}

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
        // The view's block size is in tokens, so text hashes need an explicit size for pricing.
        Ok(proto::HashKind::Text) if facts.block_size == 0 && !facts.block_hashes.is_empty() => {
            return Err(Refusal::OutOfRange("facts.block_size"));
        }
        Ok(proto::HashKind::Text) => HashKind::Text,
        Err(_) => return Err(Refusal::OutOfRange("facts.hash_kind")),
    };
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

#[inline(always)]
pub(crate) fn named_profile(named: &[u8]) -> Result<(), Refusal> {
    if named.len() > MAX_NAMED_PROFILE {
        return Err(Refusal::OutOfRange("named_profile"));
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn canary_ring_positions(places: &[u64]) -> Result<(), Refusal> {
    if places.len() > MAX_RING_POSITIONS {
        return Err(Refusal::OutOfRange("canary_ring_positions"));
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn tried_engines(
    engines: &[u64],
    phase: Phase,
    native_realtime: bool,
    decode_later: bool,
) -> Result<(), Refusal> {
    if engines.is_empty() {
        return Ok(());
    }
    if engines.len() > MAX_TRIED_ENGINES
        || phase != Phase::Single
        || !native_realtime
        || decode_later
    {
        return Err(Refusal::OutOfRange("tried_engines"));
    }
    Ok(())
}

#[cold]
#[inline(never)]
pub(crate) fn asked_mirror(
    phase: Phase,
    decode_of: u64,
    ticket: u64,
    decode_later: bool,
    named_profile: &[u8],
) -> Result<(), Refusal> {
    if phase != Phase::Single
        || decode_of != 0
        || ticket != 0
        || decode_later
        || !named_profile.is_empty()
    {
        return Err(Refusal::OutOfRange("mirror"));
    }
    Ok(())
}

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
        native_realtime,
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
        native_realtime,
    })
}
