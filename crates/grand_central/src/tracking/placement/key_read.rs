//! The byte a placement keeps of the words its sides read of a request's
//! routing key: the kind of source the key came from, per side, and
//! whether a call stated them or the decision's picker is read for them.
//! The bits are this module's own; callers name words and sides alone.

use crate::{
    document::KeySource,
    engine::{decision::Decision, SessionVerdict},
};

/// What a placement states of one side's routing key
/// ([`Placement::key_read`](super::Placement::key_read)): the kind of source the key came from, where
/// that side's sessions rule read it as an override of the profile's own
/// picker.
///
/// It is a byte with a name for each word, and no enum, as a pair keeps its
/// decode side's verdict ([`DecodeVerdict`](crate::engine::DecodeVerdict)):
/// every value of the byte is a word's or reads as none. It names the kind
/// of the source alone, and no header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeyRead(u8);

impl KeyRead {
    /// The side states no key: no rule read one as an override.
    pub const NONE: Self = Self(0);
    /// The key came from a request header.
    pub const HEADER: Self = Self(1);
    /// The key came from the request's own id.
    pub const REQUEST_ID: Self = Self(2);

    /// The word of a key that came from `source`.
    #[must_use]
    pub(crate) const fn of(source: KeySource<'_>) -> Self {
        match source {
            KeySource::Header(_) => Self::HEADER,
            KeySource::Rid => Self::REQUEST_ID,
        }
    }
}

/// A placement's two words on its routing key in one byte, the first
/// side's low ([`Placement::key_read`](super::Placement::key_read)): what the call that places a pair
/// or an encode request states where its walk makes the placement's guard
/// ([`Placement::taken`](super::Placement::taken)). That guard keeps them in the byte it is told
/// ([`Told`]). A request with no key states nothing: its guard is made
/// with no word. So is the guard of a single request, which is told its
/// key's source alone: the placement reads its word off that byte and its
/// decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct KeyReads(u8);

impl KeyReads {
    /// Neither side states a word.
    pub(crate) const NONE: Self = Self(0);

    /// The byte of two sides' words.
    #[must_use]
    pub(crate) const fn of(read: [KeyRead; 2]) -> Self {
        let [first, decode] = read;
        Self(first.0 | (decode.0 << 4))
    }

    /// The two sides' words.
    #[must_use]
    pub(crate) const fn sides(self) -> [KeyRead; 2] {
        [KeyRead(self.0 & 0x0f), KeyRead(self.0 >> 4)]
    }
}

/// What the call that places a request states of its leased placement in
/// one byte, where its walk makes the placement's guard
/// ([`Placement::taken`](super::Placement::taken)), and what that guard keeps.
///
/// Two words are the deciding profile's own, kept beside its label
/// ([`Loaded::told_at`](crate::engine::in_process::Loaded::told_at)): whether the document takes an end, and whether
/// the profile's picker picks by itself. The call joins its word on the
/// request's routing key. For a single request that is the kind of source
/// the key came from ([`DecisionGuard::tell_key_from`](crate::tracking::DecisionGuard::tell_key_from)): the placement
/// reads it with its decision's verdict where it is asked
/// ([`Placement::key_read`](super::Placement::key_read)). A call that judges its sides, a pair's or an
/// encode request's, states both sides' words
/// ([`DecisionGuard::set_key_read`](crate::tracking::DecisionGuard::set_key_read)).
///
/// The sides' words lie where their own byte holds them ([`KeyReads`]),
/// the first side's low and the decode side's high. The profile's two
/// words lie between them, and the mark of a call's stated words
/// ([`Self::STATED`]) above the decode side's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Told(u8);

impl Told {
    /// Both sides' words on the key ([`KeyReads`]'s own bits).
    const SIDES: u8 = 0x33;
    /// The document takes an end.
    const ENDS: u8 = 0x04;
    /// The profile's picker picks by itself: a sessions rule that read a
    /// key stood over it as an override.
    const PICKS: u8 = 0x08;
    /// The sides' words are a call's own judgement, stated as they stand
    /// ([`Self::stating`]). Unset, the first side's bits are the kind of
    /// source a single request's key came from ([`Self::keyed`]).
    const STATED: u8 = 0x40;

    /// The word of a profile under a document that takes an end or takes
    /// none (`ends`), whose picker picks by itself or leaves the placement
    /// to its sessions rule (`picks`).
    #[must_use]
    pub(crate) const fn of(ends: bool, picks: bool) -> Self {
        let ends = if ends { Self::ENDS } else { 0 };
        let picks = if picks { Self::PICKS } else { 0 };
        Self(ends | picks)
    }

    /// The word with the kind of source a single request's key came
    /// `from`, in the first side's bits.
    #[inline]
    #[must_use]
    pub(crate) const fn keyed(self, from: KeyRead) -> Self {
        Self(self.0 | from.0)
    }

    /// The word with both sides' words as a call that judged them states
    /// them (`read`), in place of any stated before.
    #[inline]
    #[must_use]
    pub(crate) const fn stating(self, read: KeyReads) -> Self {
        Self((self.0 & !Self::SIDES) | read.0 | Self::STATED)
    }

    /// Both sides' words as a call stated them ([`Self::stating`]), and
    /// none where no call did: a single request's kind is no such word.
    #[inline]
    #[must_use]
    pub(crate) const fn stated(self) -> KeyReads {
        if self.0 & Self::STATED == 0 {
            KeyReads::NONE
        } else {
            KeyReads(self.0 & Self::SIDES)
        }
    }

    /// Whether the document takes an end.
    #[inline]
    #[must_use]
    pub(crate) const fn takes_end(self) -> bool {
        self.0 & Self::ENDS != 0
    }

    /// What a placement states of its routing key
    /// ([`Placement::key_read`](super::Placement::key_read)), by the `decision` its guard holds.
    ///
    /// The words a call stated stand as they are. A single request states
    /// the kind of source its call joined, where the decision carries a
    /// verdict of the key and the profile's picker picks by itself.
    /// Nothing replaces the decision of a single request behind its
    /// placement, so the verdict read here is the one its walk met.
    ///
    /// A request with no key is answered by one test of the byte, as is
    /// every side that states none: the decision is read for a single
    /// request's kind alone.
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
