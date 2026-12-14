//! The session id a host issues to a request that brings none.
//!
//! A sessions rule that says `issue_session_id` adds one source for its
//! binding alone, after the other sources its requests read. No request
//! header bears its name ([`ISSUED_SESSION`] and the header the id comes
//! back under). The value here, [`IssuedSession`], is what a host lends a
//! request for that source ([`PlaceRequest::issued_session`]). The engine
//! asks it under such a name, and it answers an id derived of the host's
//! own id of the request. A request that brings a key is never asked, and
//! none is derived for it.
//!
//! So the id is a routing value as any header's is. The one call reads it
//! where it reads the others, the sessions rule pins it, and no step of a
//! decision knows that it was issued. The source of the key the placement
//! names tells it ([`KeySource::Header`] of that name).
//!
//! The id is no draw. One own id hands one session id, at every call and
//! in every process: so a host that states a request more than once, each
//! time with a value of its own, is answered one id. Neither id is a
//! secret, and the session id can be computed from the request's.
//!
//! [`ISSUED_SESSION`]: crate::document::ISSUED_SESSION
//! [`KeySource::Header`]: crate::document::KeySource::Header
//! [`PlaceRequest::issued_session`]: super::PlaceRequest::issued_session

use std::cell::OnceCell;

use super::HeaderRead;
use crate::document::spec::routing_key::ISSUED_BYTES;

/// The session id a call issues its request, and what it is derived of.
///
/// A host that issues ids lends one to each request
/// ([`PlaceRequest::issued_session`](super::PlaceRequest::issued_session)).
/// It says so on the catalog its documents are validated over
/// ([`StageRegistry::issuing_session_ids`](crate::stages::StageRegistry::issuing_session_ids)).
/// The engine asks the value where the rule of the request's binding says
/// `issue_session_id` and no source of its key holds a value, and at no
/// other place: it reads the request's headers as the host states them.
/// The id is then the request's routing key: the sessions rule pins it as
/// it pins a key the request brought.
///
/// The id is derived of the host's own id of the request, which the host
/// holds among the request's headers under the name it hands here, as it
/// hands that name for a kept decision
/// ([`PlaceRequest::explain_id_header`](super::PlaceRequest::explain_id_header)).
/// A request that bears no such header is issued nothing: it stays
/// keyless, as under a rule that issues none. So a host owes the header
/// for the word to act.
///
/// The host hands the id to its client, which sends it back under the
/// return header of the sources its binding reads
/// ([`KeySources::issues`](crate::document::KeySources::issues)). That
/// request keys as this one did, and follows its pin. The call's own ask
/// names that header, so the value holds it beside the id, and the host's
/// owned answer takes both from here
/// ([`Placed::issuing`](crate::tracking::Placed::issuing)).
///
/// One own id is one session id. A host may lend a request a new value at
/// each call: at each attempt, at a pair's decode decided again behind its
/// prefill, on each side of a wait for its controller. Each value answers
/// the same id, so the request follows one pin. Two requests that bear one
/// own id are one session for the same reason.
pub struct IssuedSession<'h> {
    headers: &'h dyn HeaderRead,
    /// The name of the header that holds the host's own id of the request.
    own: &'h str,
    /// What a call was answered: the id with the header it comes back
    /// under, or nothing for a request that bears no own id. Empty until a
    /// call asks.
    issued: OnceCell<Option<Issued>>,
}

/// An id a call was answered, and the header the call's ask named for it.
struct Issued {
    id: [u8; ISSUED_BYTES],
    under: Box<str>,
}

impl<'h> IssuedSession<'h> {
    /// A value for the request whose headers are `headers`: it answers the
    /// request's id where it brings no key. `own` is the name of the header
    /// that holds the host's own id of the request, lowercase: the id is
    /// derived of that header's value.
    #[must_use]
    pub const fn over(headers: &'h dyn HeaderRead, own: &'h str) -> Self {
        Self {
            headers,
            own,
            issued: OnceCell::new(),
        }
    }

    /// The id a call issued the request: thirty-two lowercase hex digits.
    /// `None` where no call was answered one: the request brought a key,
    /// its binding issues none, it bears no own id, or no call has read
    /// its key yet.
    ///
    /// A request that was not placed may hold an id all the same: its
    /// call asked the id where it read the request's key, and refused the
    /// request behind that. No pin stands under such an id. A host may
    /// hand it on or drop it: the request that brings it back is placed
    /// as a session's first request is.
    #[must_use]
    pub fn id(&self) -> Option<&str> {
        let (id, _) = self.issued()?;
        std::str::from_utf8(id).ok()
    }

    /// The id a call issued the request ([`Self::id`]), in its bytes, and
    /// the header that call's ask named for it: the one the request's
    /// binding reads the id back under.
    pub(crate) fn issued(&self) -> Option<(&[u8; ISSUED_BYTES], &str)> {
        let issued = self.issued.get()?.as_ref()?;
        Some((&issued.id, &issued.under))
    }

    /// The id, in its bytes, for the engine's ask at an issued source:
    /// derived at the first ask, of the host's own id of the request, and
    /// the same at every later one. `under` is the header that ask names
    /// for the id, the one the request's binding reads it back under: the
    /// value keeps it beside the id. `None` for a request that bears no
    /// own id, or an empty one.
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

/// The session id of one own id: two words, each in sixteen lowercase hex
/// digits, the highest first. A word is the FNV-1a hash of the own id's
/// bytes from a seed of its own, with one more step that carries the last
/// bytes into the word's top bits. Each step maps a word to one word and
/// back, so two own ids of one length that differ in their last byte never
/// hand one id. The same bytes hand the same id in every process and in
/// every build.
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
