//! Only a binding with `issue_session_id` tries the issued source, and only
//! when no earlier session source yielded a key. The synthetic name combines
//! `ISSUED_SESSION` and the return header. It appears as `KeySource::Header`
//! on the placement. The sessions rule pins the issued key like a supplied key.

use std::cell::OnceCell;

use super::HeaderRead;
use crate::document::spec::routing_key::ISSUED_BYTES;

/// To issue ids, enable `StageRegistry::issuing_session_ids` for spec validation
/// and lend each request a value via `PlaceRequest::issued_session`. A keyless
/// request needs a nonempty host request id to receive a session id. Return it
/// for the client to send back under the header named by `KeySources::issues`.
/// `Placed::issuing` takes both the id and header from here.
///
/// The same host request id yields the same session id across requests, retries,
/// later decodes and controller waits. Neither id is secret. See [`Self::over`].
pub struct IssuedSession<'h> {
    headers: &'h dyn HeaderRead,
    own: &'h str,
    /// The first ask caches even a missing id. A later ask cannot change the return header.
    issued: OnceCell<Option<Issued>>,
}

struct Issued {
    id: [u8; ISSUED_BYTES],
    under: Box<str>,
}

impl<'h> IssuedSession<'h> {
    /// `own` is the lowercase header name for the host's request id. Anyone with
    /// that id can compute the session id, even with a fresh [`IssuedSession`].
    #[must_use]
    pub const fn over(headers: &'h dyn HeaderRead, own: &'h str) -> Self {
        Self {
            headers,
            own,
            issued: OnceCell::new(),
        }
    }

    /// The issued id in 32 lowercase hex digits. Returns `None` before lookup, when
    /// the request supplied a key, when the binding issues none or when the host's
    /// request id is missing or empty.
    ///
    /// An unplaced request may have an id if refused after lookup. It has no pin.
    /// The host may return or discard the id. A request bringing it back is placed
    /// like the first request of a session.
    #[must_use]
    pub fn id(&self) -> Option<&str> {
        let (id, _) = self.issued()?;
        std::str::from_utf8(id).ok()
    }

    /// The bytes of [`Self::id`] and the header the binding reads them back under.
    pub(crate) fn issued(&self) -> Option<(&[u8; ISSUED_BYTES], &str)> {
        let issued = self.issued.get()?.as_ref()?;
        Some((&issued.id, &issued.under))
    }

    /// `under` names the return header. Derive the id on demand from the host's request id.
    pub(crate) fn asked(&self, under: &str) -> Option<&[u8]> {
        let issued = self.issued.get_or_init(|| {
            let own = self.headers.header(self.own)?;
            (!own.is_empty()).then(|| Issued {
                id: derived(own),
                under: under.into(),
            })
        });
        issued.as_ref().map(|issued| &issued.id[..])
    }
}

/// The two seeds of an id's two words: the offset basis of FNV-1a, and its
/// two halves the other way round.
const SEEDS: [u64; 2] = [0xcbf2_9ce4_8422_2325, 0x8422_2325_cbf2_9ce4];

/// Two seeded FNV-1a words, high digit first, stable across processes and builds.
/// The final mix carries the last bytes into the high bits. Each step is reversible
/// for a fixed byte, so changing only the last byte cannot give the same id.
fn derived(own: &[u8]) -> [u8; ISSUED_BYTES] {
    let mut id = [0; ISSUED_BYTES];
    for (digits, seed) in id.as_chunks_mut::<16>().0.iter_mut().zip(SEEDS) {
        let mut word = seed;
        for &byte in own {
            word = (word ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        word = (word ^ (word >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for (at, digit) in digits.iter_mut().enumerate() {
            let nibble = (word >> (60 - 4 * at)) & 0xf;
            *digit = b"0123456789abcdef"[nibble as usize];
        }
    }
    id
}
