use std::cell::OnceCell;

use super::HeaderRead;
use crate::document::spec::routing_key::ISSUED_BYTES;

/// The session id the engine may issue a request: enable `StageRegistry::issuing_session_ids` and
/// lend each request one via `PlaceRequest::issued_session`.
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

    /// The issued id in 32 lowercase hex digits, or `None` where none was issued.
    #[must_use]
    pub fn id(&self) -> Option<&str> {
        let (id, _) = self.issued()?;
        std::str::from_utf8(id).ok()
    }

    pub(crate) fn issued(&self) -> Option<(&[u8; ISSUED_BYTES], &str)> {
        let issued = self.issued.get()?.as_ref()?;
        Some((&issued.id, &issued.under))
    }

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

const SEEDS: [u64; 2] = [0xcbf2_9ce4_8422_2325, 0x8422_2325_cbf2_9ce4];

/// Two seeded FNV-1a words, high digit first, stable across processes and builds.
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
