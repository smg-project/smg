use crate::{
    document::SessionSource,
    engine::{decision::Decision, SessionVerdict},
};

/// The kind of source one side's routing key came from, where that side's sessions rule read it as
/// an override of the profile's own picker ([`Placement::key_read`](super::Placement::key_read)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeyRead(u8);

impl KeyRead {
    /// The side states no key: no rule read one as an override.
    pub const NONE: Self = Self(0);
    /// The key came from a request header.
    pub const HEADER: Self = Self(1);
    /// The key came from the request's own id.
    pub const REQUEST_ID: Self = Self(2);

    #[must_use]
    pub(crate) const fn of(source: SessionSource) -> Self {
        match source {
            SessionSource::Header(_) => Self::HEADER,
            SessionSource::Rid => Self::REQUEST_ID,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct KeyReads(u8);

impl KeyReads {
    pub(crate) const NONE: Self = Self(0);

    #[must_use]
    pub(crate) const fn of(read: [KeyRead; 2]) -> Self {
        let [first, decode] = read;
        Self(first.0 | (decode.0 << 4))
    }

    #[must_use]
    pub(crate) const fn sides(self) -> [KeyRead; 2] {
        [KeyRead(self.0 & 0x0f), KeyRead(self.0 >> 4)]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Told(u8);

impl Told {
    /// Both sides' words on the key ([`KeyReads`]'s own bits).
    const SIDES: u8 = 0x33;
    const ENDS: u8 = 0x04;
    const PICKS: u8 = 0x08;
    /// The sides' words are a call's own judgement ([`Self::stating`]). Unset, the first side's
    /// bits are the kind of source a single request's key came from ([`Self::keyed`]).
    const STATED: u8 = 0x40;

    #[must_use]
    pub(crate) const fn of(ends: bool, picks: bool) -> Self {
        let ends = if ends { Self::ENDS } else { 0 };
        let picks = if picks { Self::PICKS } else { 0 };
        Self(ends | picks)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn keyed(self, from: KeyRead) -> Self {
        Self(self.0 | from.0)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn stating(self, read: KeyReads) -> Self {
        Self((self.0 & !Self::SIDES) | read.0 | Self::STATED)
    }

    /// None where no call stated words: a single request's kind is no such word.
    #[inline]
    #[must_use]
    pub(crate) const fn stated(self) -> KeyReads {
        if self.0 & Self::STATED == 0 {
            KeyReads::NONE
        } else {
            KeyReads(self.0 & Self::SIDES)
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn takes_end(self) -> bool {
        self.0 & Self::ENDS != 0
    }

    /// Stated words stand as they are; a single request's kind counts only where the decision
    /// carries a key verdict and the profile's picker picks by itself.
    #[inline]
    #[must_use]
    pub(crate) fn key_read(self, decision: &Decision) -> [KeyRead; 2] {
        let words = self.0 & Self::SIDES;
        if words == 0 {
            return [KeyRead::NONE; 2];
        }
        if self.0 & Self::STATED != 0 {
            return KeyReads(words).sides();
        }
        let pick = decision.pick();
        let read = self.0 & Self::PICKS != 0
            && pick.is_some_and(|pick| pick.session_verdict != SessionVerdict::None);
        let first = if read { KeyRead(words) } else { KeyRead::NONE };
        [first, KeyRead::NONE]
    }
}
