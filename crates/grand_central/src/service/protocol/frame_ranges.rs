//! The ranges of a `Decide` frame's fields and the bounds a frame is held
//! to. A controller checks a frame it receives here, and a link whose
//! callers share one stream checks a frame here before it sends it. Both
//! read one rule, so a frame a link sends is a frame its controller takes.
//!
//! The cases of these items are a controller build's: they stand with the
//! cases of `service::controller::wire`, the file that reads every item
//! here for a frame received.

use crate::{
    document::spec::MAX_HEADERS,
    engine::{
        demands::{Demands, References},
        view::{fingerprint, key_of_session, HashKind, Phase},
    },
    service::proto::{self, identity::Form},
};

/// Why a frame is refused before any decision: the field, by its path in
/// the contract. A frame's size is the transport's to refuse
/// ([`MAX_FRAME`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum Refusal {
    /// The field holds a number its record has no place for.
    #[error("{0} is out of its range in this protocol version")]
    OutOfRange(&'static str),
}

/// The longest `request_id` a frame carries, in bytes; the shortest is one.
/// The id is its request's key and rides back on every answer, so its
/// length is a range of the contract.
pub(crate) const MAX_REQUEST_ID: usize = 256;

/// The largest `DecideRequest`, in bytes as received: the transport refuses
/// a longer one on the `Decide` call at its length, before it reads it, so
/// a field this build does not know counts too. A stream's window and a
/// decider's queue hold frames by the place, so the frame's size is what
/// bounds their bytes: as read, a frame holds no more than it was received
/// as and one record for each of its headers, [`MAX_HEADERS`] of them at
/// most. A frame over the bound is refused whole, whatever its lists hold:
/// a sender cuts its hashes at the tail until its frame fits, and the
/// spec's range for their cap ends at what one frame carries
/// ([`MAX_BLOCK_HASHES`](crate::document::spec::MAX_BLOCK_HASHES)).
pub(crate) const MAX_FRAME: usize = 64 * 1024;

/// How many vetoes one gateway holds at most, over all its workers: what a
/// `Hello` lists whole. A frame is held to it, so every state a session
/// reaches is one its next `Hello` can carry.
pub(crate) const VETOES_MAX: usize = 4_096;

/// How many leases a `Hello` counts for its pages at most. A controller
/// refuses a `Hello` that counts more, so a link that holds more lists
/// none.
pub(crate) const HELLO_LEASES: u32 = 65_536;

/// The most keys an encode request's items hold (`EncodeItems.keys`): a
/// longer list is out of the field's range. The engine states no bound of
/// its own, so the contract does.
pub(crate) const MAX_ITEMS: usize = 256;

/// The most places a frame states of its request on its host's hash ring
/// (`RequestFacts.ring_positions`): a longer list is out of the field's
/// range. A stage reads the list from its first place, and a host whose
/// request stands at more places states the first of them: the engine
/// states no bound of its own, so the contract does.
pub(crate) const MAX_RING_POSITIONS: usize = 64;

/// The longest name a frame states for the profile its request names
/// (`DecideRequest.named_profile`), in bytes: a longer one is out of the
/// field's range. A document bounds no profile's name, so the contract
/// does. The engine's read of the name a host's header states is held to
/// the same bound, and the one number stands with it.
pub(crate) use crate::engine::in_process::MAX_NAMED_PROFILE;

/// The lease a frame asks the decode side of (`DecideRequest.decode_of`),
/// `0` where it asks none. An id of 0 is no lease's and out of the field's
/// range. The check of a frame received reads the field here, and so does
/// a sender whose callers share one stream, as both read [`ranges`].
#[inline(always)]
pub(crate) fn asked_decode(decode_of: Option<u64>) -> Result<u64, Refusal> {
    match decode_of {
        Some(0) => Err(Refusal::OutOfRange("decode_of")),
        asked => Ok(asked.unwrap_or(0)),
    }
}

/// The ticket a frame's request holds (`DecideRequest.ticket`), `0` where
/// it holds none. A number of 0 is no ticket's and out of the field's
/// range. So is a ticket on a frame that asks a lease's decode side
/// (`decode_of`, as [`asked_decode`] read it): that frame is no request's
/// first decision, and no admission holds it. The check of a frame
/// received reads the field here, and so does a sender whose callers share
/// one stream.
#[inline(always)]
pub(crate) fn asked_ticket(ticket: Option<u64>, decode_of: u64) -> Result<u64, Refusal> {
    match ticket {
        Some(0) => Err(Refusal::OutOfRange("ticket")),
        Some(_) if decode_of != 0 => Err(Refusal::OutOfRange("ticket")),
        asked => Ok(asked.unwrap_or(0)),
    }
}

/// What the ranges of a frame's facts read as: its phase, the kind of its
/// block hashes and its session key's fingerprint (`0` for a key carried
/// plain, and for none). Refuses by the first field the record cannot
/// hold. The check of a frame received reads its facts here
/// (`Checked::new`), and so does a sender whose callers share one
/// stream: a frame out of its ranges ends the stream it is sent on.
/// Inline in both, so the check of a frame received pays no call for it.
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
        // A text request states its window: the window is its host's
        // choice, and the view's block size is in tokens. One that carries
        // hashes and states none cannot be priced. One with no hash prices
        // nothing and is taken.
        Ok(proto::HashKind::Text) if facts.block_size == 0 && !facts.block_hashes.is_empty() => {
            return Err(Refusal::OutOfRange("facts.block_size"));
        }
        Ok(proto::HashKind::Text) => HashKind::Text,
        Err(_) => return Err(Refusal::OutOfRange("facts.hash_kind")),
    };
    // The headers by their count first: an empty one is two bytes as
    // encoded and a record of its own as read, so the frame's size
    // does not bound them, and a list longer than a view's names
    // repeats one.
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
    // The places by their count: eight bytes each, so the frame's size
    // bounds them only far past what any stage reads.
    if facts.ring_positions.len() > MAX_RING_POSITIONS {
        return Err(Refusal::OutOfRange("facts.ring_positions"));
    }
    // A session key's hash form is the session's value: the key's
    // fingerprint is read back from it within the request's model and
    // phase. A value of zero is no session.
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

/// The range of the items a frame states (`DecideRequest.encode`). `phase`
/// is the phase the frame is read at ahead of its items and `decode_of`
/// the lease whose decode side it asks ([`asked_decode`]). A sender hands
/// the phase its facts state ([`ranges`]). The check of a frame received
/// hands that phase too, or the decode phase where the frame asks a
/// lease's decode side (`Checked::new`): the answer is the same, since
/// such a frame is refused here by its lease. Items are read on a frame
/// of the encode phase, [`MAX_ITEMS`] keys at most. A frame of another
/// phase that states them is out of range, and one that asks a lease's
/// decode side is such a frame, whatever its facts say. The check of a
/// frame received reads the field here, and so does a sender whose
/// callers share one stream, as both read [`ranges`].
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

/// The range of the profile a frame's request names
/// (`DecideRequest.named_profile`): [`MAX_NAMED_PROFILE`] bytes at most. An
/// empty field names none, on any frame. The check of a frame received
/// reads the field here (`Checked::new`), and so does a sender whose
/// callers share one stream, as both read [`ranges`].
#[inline(always)]
pub(crate) fn named_profile(named: &[u8]) -> Result<(), Refusal> {
    if named.len() > MAX_NAMED_PROFILE {
        return Err(Refusal::OutOfRange("named_profile"));
    }
    Ok(())
}

/// The hard demands a frame states (`DecideRequest.demands`), or the field
/// that puts them out of range. A message with no part demands nothing, on
/// any frame. A stated demand is read on every frame: a part out of its
/// own range is refused by its name, and no demand is refused for the kind
/// of its frame.
///
/// The check of a frame received reads the field here (`Checked::new`).
/// A sender whose callers share one stream reads it here too.
///
/// Out of line: a frame that states no message reads none of it.
#[cold]
#[inline(never)]
pub(crate) fn stated_demands(stated: &proto::Demands) -> Result<Demands, Refusal> {
    // Every field by its name: one the contract gains stops the build here,
    // so no demand passes unread.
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
