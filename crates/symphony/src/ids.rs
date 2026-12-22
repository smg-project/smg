//! An id must not repeat between one turn's calls and the next's; `call_` and 24 lowercase hex
//! characters is the shape the gateway's other parsers mint.

const PREFIX: &str = "call_";
const HEX: usize = 24;
const DIGITS: &[u8; 16] = b"0123456789abcdef";
const MASK: u128 = (1u128 << (4 * HEX)) - 1;

/// The nonce is random; a UUIDv7 would not do, since its counter steps consecutive values by one,
/// making one engine's call 1 the next engine's call 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallIds {
    base: u128,
}

impl CallIds {
    /// Ids counting from a nonce drawn at random, which no other engine shares.
    pub fn fresh() -> Self {
        Self {
            base: rand::random::<u128>() & MASK,
        }
    }

    /// Ids counting from `nonce`, 24 hex characters; `None` when it is not that.
    pub fn from_nonce(nonce: &str) -> Option<Self> {
        if nonce.len() != HEX || !nonce.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u128::from_str_radix(nonce, 16)
            .ok()
            .map(|base| Self { base })
    }

    /// The id of the output's call `index`.
    pub fn id(&self, index: u32) -> String {
        let number = self.base.wrapping_add(u128::from(index)) & MASK;
        let mut id = String::with_capacity(PREFIX.len() + HEX);
        id.push_str(PREFIX);
        id.extend(
            (0..HEX)
                .rev()
                .map(|digit| char::from(DIGITS[((number >> (4 * digit)) & 0xf) as usize])),
        );
        id
    }
}

#[cfg(test)]
pub(crate) fn is_minted(id: &str) -> bool {
    id.strip_prefix("call_").is_some_and(|hex| {
        hex.len() == HEX
            && hex
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_takes_the_nonce_its_index_steps_on() {
        let ids = CallIds::from_nonce("0123456789abcdef00000000").expect("24 hex");
        assert_eq!(ids.id(0), "call_0123456789abcdef00000000");
        assert_eq!(ids.id(1), "call_0123456789abcdef00000001");
        assert_eq!(ids.id(255), "call_0123456789abcdef000000ff");
        assert!(is_minted(&ids.id(0)));
    }

    #[test]
    fn fresh_nonces_differ_and_keep_the_shape() {
        let (first, second) = (CallIds::fresh(), CallIds::fresh());
        assert_ne!(first, second);
        assert_ne!(first.id(0), second.id(0));
        assert_ne!(first.id(1), second.id(0));
        for ids in [first, second] {
            assert!(is_minted(&ids.id(0)), "{}", ids.id(0));
            assert!(is_minted(&ids.id(7)), "{}", ids.id(7));
            assert_ne!(ids.id(0), ids.id(1));
        }
    }

    #[test]
    fn a_nonce_is_24_hex_characters_in_either_case() {
        assert!(CallIds::from_nonce("").is_none());
        assert!(CallIds::from_nonce("0123456789abcdef0000000").is_none());
        assert!(CallIds::from_nonce("0123456789abcdef000000000").is_none());
        assert!(CallIds::from_nonce("0123456789abcdef0000000g").is_none());
        assert!(CallIds::from_nonce("call_0123456789abcdef000").is_none());
        let upper = CallIds::from_nonce("0123456789ABCDEF00000000").expect("hex in upper case");
        assert_eq!(upper.id(0), "call_0123456789abcdef00000000");
    }

    #[test]
    fn the_count_stays_within_the_24_characters() {
        let ids = CallIds::from_nonce("ffffffffffffffffffffffff").expect("24 hex");
        assert_eq!(ids.id(0), "call_ffffffffffffffffffffffff");
        assert_eq!(ids.id(1), "call_000000000000000000000000");
    }

    #[test]
    fn an_id_takes_its_own_length_of_room() {
        let ids = CallIds::from_nonce("000000000000000000000000").expect("24 hex");
        for index in [0, 9, u32::MAX] {
            let id = ids.id(index);
            assert!(is_minted(&id), "{id}");
            assert_eq!(id.capacity(), id.len(), "{id}");
        }
    }
}
