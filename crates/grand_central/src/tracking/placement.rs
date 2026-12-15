//! The placement: one placed request as its host keeps it, from the
//! engine's answer to the request's end.
//!
//! The engine of a gateway's own process answers a request in two shapes
//! ([`Decided`](crate::engine::Decided)): a place of which nothing is owed,
//! or a whole decision, whose pick is leased where the document takes a word
//! of a lease (by a stage, a count of sends or its session table), where a
//! pair's request states a later decode, and always for an encode request.
//! A [`Placement`] is the
//! one value for both. It names the worker the request goes to, and a
//! pair's decode worker, as the host's own worker objects. Where the pick
//! is leased it holds the lease behind a [`DecisionGuard`], and its host
//! says two things of the request: [`Placement::sent`] and
//! [`Placement::ended`]. Where no lease stands the two calls say nothing
//! and read no clock, but for a placement that owes its send.
//!
//! **A send owed under no lease.** Under a document where a count of sends
//! is all that takes a word of a lease, a count reads of a single request's
//! lease its dispatch alone: the rank, the instant and the size. A single
//! request the one call decides with none made is issued no lease there,
//! and its placement owes its send ([`Placement::taken`]). That send,
//! said by [`Placement::sent`], enters every count of sends in force, by
//! the function a lease's dispatch counts it by. What it keeps for that
//! rides the pointer of its encoders, as a controller's tell does
//! ([`Encoders`]). So does the placement of a single request that call
//! made. A count that credits a send's remainder reads one thing more of
//! a dispatch: what the decision says the worker holds. An owed send
//! states that share too, so such a count takes it as it takes a lease's
//! dispatch. The count in force at the send may be a later document's.
//!
//! **Who makes one.** The host contract has one call for a request, which
//! answers a placement ([`InProcess::place`], the design's section 8.2).
//! No host makes one itself. The call places a single request, a pair
//! over its two lists and an encode request over its three today. A host
//! under a controller makes one of the controller's answer by the same
//! call's two halves (`Asked::place`, under the feature `follower`). Where
//! that host's own engine decides the request, its placement tells the
//! controller each side's end too, best effort.
//!
//! **A decode decided again.** A pair whose first decision booked its
//! prefill alone names a decode that stands chosen
//! ([`PlaceRequest::decode_again`]). When the prefill has answered, its host
//! asks the decode again on the same placement
//! ([`Placement::decode_again`]), and the decode the request goes to is the
//! one that call takes.
//!
//! **The instants.** A host reads no clock for the engine: the call that
//! says a word reads it.
//!
//! **The drop.** A placement dropped with a side not ended says what its
//! guard says there: a release before the side went out, an end of class
//! cancelled after it. Its host states no reason.
//!
//! **Its sides.** A host that keeps a value with each send, as a gateway
//! keeps a worker's load guard, takes a kept placement apart
//! ([`Placement::sides`]): each side then says its own dispatch, and its
//! end at its drop.
//!
//! **The ids.** A placement keeps no id of its own. Under a lease it
//! answers the ids of the target its guard holds, and so follows a target
//! taken later. With no lease it takes a worker's id from the worker when
//! asked: a request that is never asked again pays nothing for it.

use std::{fmt, num::NonZeroU16, sync::Arc, time::Instant};
#[cfg(feature = "follower")]
use std::{future::Future, time::Duration};

use smg_worker::identity::basic::{Worker, WorkerLoadGuard};
#[cfg(feature = "follower")]
use smg_worker::registry::Generation;

#[cfg(feature = "follower")]
use super::lease::{LeaseId, Said};
use super::{
    ahead_guard::AheadGuard,
    decision_guard::{micros, DecisionGuard},
    lease::{Outcome, Side},
    rank_credit::{RankSend, SendSize},
};
use crate::{
    document::KeySource,
    engine::{
        decision::{Decision, Share},
        decision_engine::{DecideOutcome, DecisionRefused, DecodeRefused},
        framework::admission::booked,
        in_process::{InFlightDrop, InProcess, Loaded},
        records::{stated_rank, worker_id},
        view::{Session, WorkerId},
        Overlap, PlaceRequest, SessionVerdict, Unplaced,
    },
    store::GatewayId,
};
#[cfg(feature = "follower")]
use crate::{
    engine::{
        decision::CONTROLLER, framework::admission::put_out::Mark, DecodeAsked, GivenUp,
        WithoutController,
    },
    service::client::{wire, Link},
    worker_host::Objects,
};

/// What a placement states of one side's routing key
/// ([`Placement::key_read`]): the kind of source the key came from, where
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
/// side's low ([`Placement::key_read`]): what the call that places a pair
/// or an encode request states where its walk makes the placement's guard
/// ([`Placement::taken`]). That guard keeps them in the byte it is told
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
/// ([`Placement::taken`]), and what that guard keeps.
///
/// Two words are the deciding profile's own, kept beside its label
/// ([`Loaded::told_at`]): whether the document takes an end, and whether
/// the profile's picker picks by itself. The call joins its word on the
/// request's routing key. For a single request that is the kind of source
/// the key came from ([`DecisionGuard::tell_key_from`]): the placement
/// reads it with its decision's verdict where it is asked
/// ([`Placement::key_read`]). A call that judges its sides, a pair's or an
/// encode request's, states both sides' words
/// ([`DecisionGuard::set_key_read`]).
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
    /// ([`Placement::key_read`]), by the `decision` its guard holds.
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

/// [`Placement::decode_parts`].
#[cfg(feature = "follower")]
pub(crate) type DecodeParts<'p> = (
    &'p Arc<dyn Worker>,
    &'p mut Option<Arc<dyn Worker>>,
    Option<&'p mut DecisionGuard<&'static InProcess>>,
);

/// The encoders of an encode request's items, as the host's own worker
/// objects. Nothing is owed of an encoder: the placement's lease is the
/// pair's, and no word of an encode side reaches a stage.
///
/// The value is one pointer wide, and names nothing for a request with no
/// item: a placement of such a request allocates nothing for it.
///
/// The same pointer holds two things more, which are no encoder: what a
/// placement the host's own engine made under a controller owes, its count
/// and its tell to that controller (`Asked::place`), and the send a placement owes its engine's
/// counts of sends under no lease ([`InProcess::place`]), or its session
/// table where the request followed its key's pin. A placement is no
/// wider for either, and the encoders read as they do without them: none
/// for a request with no item.
#[derive(Debug, Default)]
pub struct Encoders(Option<Box<Named>>);

/// What a placement keeps behind its one pointer, in one room: what an
/// encode request's placement names of its encoders, and the send a
/// placement owes under no lease ([`Owed`]). A placement that owes
/// its send allocates this room and no other, as a lease's guard is one
/// room. What a placement its controller did not place owes
/// ([`HostPlaced`], under the feature `follower`) rides the pointer too, in
/// a room of its own.
#[derive(Debug)]
struct Named {
    workers: Box<[Arc<dyn Worker>]>,
    one: bool,
    send: Option<Owed>,
    #[cfg(feature = "follower")]
    host_placed: Option<Box<HostPlaced>>,
}

/// What the call that placed a request states of a send its placement owes
/// under no lease ([`Placement::taken`]): what a lease of the request would
/// state of it to a count of sends.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Unleased {
    /// The send's size: the tokens the request states, or an estimate of
    /// them by its text's bytes ([`SendSize::stating`]).
    pub(crate) size: SendSize,
    /// The decision's instant on its engine's clock: the instant a lease
    /// of the request is issued at
    /// ([`Lease::issued_micros`](super::lease::Lease::issued_micros)).
    pub(crate) issued_micros: u64,
}

/// What a placement still owes of a send under no lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owes {
    /// The send: it is counted where it is said.
    Send,
    /// The end alone: the send was said. The end is told to the counts
    /// where the document that counted the send states a load limit
    /// ([`SendOwed::let_go`]), and a host is answered that an event is owed
    /// until then, as under a lease ([`Placement::owes_events`]).
    End,
    /// Nothing: the side ended.
    Nothing,
}

/// The send a placement owes its engine's counts of sends under no lease
/// ([`Placement::taken`]): the door of the engine that decided, the rank
/// of the target taken, what dates and sizes the send as a lease's
/// dispatch would, and the share of the prompt its decision said the
/// worker holds. It rides the pointer of the placement's encoders
/// ([`Encoders`]): a placement that owes no send keeps none of it and
/// tests that pointer alone.
struct SendOwed {
    door: &'static InProcess,
    /// The worker of the target taken, by the id its decision knew it by,
    /// and the rank taken of it.
    worker: WorkerId,
    dp_rank: u16,
    /// What the call that placed the request stated of the send
    /// ([`Unleased`]): its size, and the decision's instant on its
    /// engine's clock.
    size: SendSize,
    issued_micros: u64,
    /// The decision's instant on its host's clock. The send is dated the
    /// whole microseconds from here behind the issue's instant, as a
    /// lease's dispatch is
    /// ([`Dispatch::since_decision_micros`](super::lease::Dispatch::since_decision_micros)).
    decided: Instant,
    owes: Owes,
    /// The share of the prompt the decision said the worker holds, by the
    /// test a lease's dispatch reads its pick by
    /// ([`Pick::share_at`](crate::engine::Pick::share_at) of the target
    /// taken, as [`Placement::taken`] writes it): a count that credits a
    /// send's remainder counts the send less it. Four bytes inside the 56.
    /// The send keeps its own: a host may write its placement's statement
    /// ([`Placement::overlap`]).
    share: Share,
    /// What the send's word took of the document whose counts took the
    /// send (`InForce::ends_unleased`), by which the send's end is told to
    /// those counts ([`InProcess::sent_ended`]). Zero ahead of the send,
    /// behind its end, and where that document states no load limit: the
    /// placement then tells no end. Four bytes inside the 56.
    ends: u32,
}

impl fmt::Debug for SendOwed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut send = f.debug_struct("SendOwed");
        send.field("worker", &self.worker)
            .field("dp_rank", &self.dp_rank)
            .field("owes", &self.owes);
        send.finish_non_exhaustive()
    }
}

impl SendOwed {
    /// The request went out at `now`: every count of sends in force takes
    /// the send ([`InProcess::sent`]), once. A second word says nothing, as
    /// a lease's second dispatch says nothing. The door hands the send
    /// what its end states of the document that counts it, and the send
    /// keeps that where it states itself ([`Self::ends`]): the door reads
    /// the document once, and the decision carries nothing for the end.
    fn sent(&mut self, now: Instant) {
        if self.owes != Owes::Send {
            return;
        }
        self.owes = Owes::End;
        let since = micros(now.saturating_duration_since(self.decided));
        let door = self.door;
        door.sent(|ends| {
            self.ends = ends;
            RankSend {
                rank: (self.worker, self.dp_rank),
                at_micros: self.issued_micros + u64::from(since),
                size: self.size,
                share: self.share,
            }
        });
    }

    /// The side ended with an outcome. A send never said is said first, at
    /// the end's instant, as a lease's end with no dispatch says its
    /// dispatch first ([`DecisionGuard::completed`]): a request whose send
    /// failed was sent. `at` is asked there alone. The send's end is then
    /// told ([`Self::let_go`]), as the end's last step: an end that tells
    /// none keeps no register across that call.
    fn ended(&mut self, at: impl FnOnce() -> Instant) {
        if self.owes == Owes::Send {
            self.sent(at());
        }
        self.owes = Owes::Nothing;
        self.let_go();
    }

    /// The request ended behind its send, by its end's word or with its
    /// placement ([`release`]): the counts are told the send's end, once
    /// ([`Self::end_said`]). So an admission's load limit reads the send
    /// from its dispatch to its request's end. A send that a document
    /// with no load limit counted tells none, and a send never said ends
    /// nothing ([`Self::ends`]). One test in line, and the word out of
    /// line: as a call of its own the test cost a request 42
    /// instructions, counted with Callgrind.
    #[inline]
    fn let_go(&mut self) {
        if self.ends != 0 {
            self.end_said();
        }
    }

    /// Tells the counts the send's end ([`InProcess::sent_ended`]) and
    /// keeps the word no longer: a second end says nothing. The end
    /// states the send's issue, as a lease's end states its lease's.
    #[inline(never)]
    fn end_said(&mut self) {
        let ends = std::mem::take(&mut self.ends);
        self.door.sent_ended(
            RankSend {
                rank: (self.worker, self.dp_rank),
                at_micros: self.issued_micros,
                size: self.size,
                share: self.share,
            },
            ends,
        );
    }
}

/// What the call that placed a request states of the pin it followed with
/// no request made ([`InProcess::place`]): what a lease of the request
/// would state of it to the session table.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Followed {
    /// The key's session.
    pub(crate) key: Session,
    /// The pin's worker, by the id the table holds it under.
    pub(crate) worker: WorkerId,
    /// The follow's instant on its engine's clock: the instant a lease of
    /// the request is issued at.
    pub(crate) at_micros: u64,
}

/// The send a placement owes its engine's session table under no lease:
/// the placement of a request that followed its key's settled pin with no
/// request made ([`Encoders::following`]). Its send tells the table what a
/// lease's dispatch tells it ([`InProcess::pin_sent`]). The table reads
/// that word as it stands then: where a claim took the pin's place since
/// the follow, the worker joins the key's pins again. The send rides the
/// pointer of the placement's encoders, in the slot of a send owed to the
/// counts ([`Owed`]), and its states are that send's ([`Owes`]).
struct PinOwed {
    door: &'static InProcess,
    stated: Followed,
    owes: Owes,
}

impl fmt::Debug for PinOwed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut send = f.debug_struct("PinOwed");
        send.field("stated", &self.stated).field("owes", &self.owes);
        send.finish_non_exhaustive()
    }
}

impl PinOwed {
    /// The request went out: the session table is told the dispatch, once.
    /// A second word says nothing, as a lease's second dispatch says
    /// nothing. Out of line: the word of a send owed to the counts keeps
    /// the body it had ([`Encoders::send_said`]).
    #[inline(never)]
    fn sent(&mut self) {
        if self.owes != Owes::Send {
            return;
        }
        self.owes = Owes::End;
        self.door.pin_sent(self.stated);
    }

    /// The side ended with an outcome. A send never said is said first, as
    /// a lease's end with no dispatch says its dispatch first: a request
    /// whose send failed was sent. Out of line, as its send is.
    #[inline(never)]
    fn ended(&mut self) {
        self.sent();
        self.owes = Owes::Nothing;
    }
}

/// The send a placement owes under no lease, in the one slot its room has
/// for it ([`Named`]): to its engine's counts of sends, or to its session
/// table. A placement owes one of the two or neither, and the slot is as
/// wide as the wider of them: the room is no wider for the second.
///
/// Each reader of the slot asks for a send owed to the counts first, and
/// for one owed to the session table behind it, whose words stand out of
/// line ([`PinOwed::sent`]).
#[derive(Debug)]
enum Owed {
    /// To the counts of sends ([`Encoders::owing`]).
    Counts(SendOwed),
    /// To the session table ([`Encoders::following`]).
    Table(PinOwed),
}

impl Encoders {
    /// The encoders the call that placed a request read for it: `workers`
    /// in the placed keys' order, and whether the items were placed as
    /// `one`.
    #[must_use]
    pub(crate) fn named(workers: Vec<Arc<dyn Worker>>, one: bool) -> Self {
        Self(Some(Self::room(workers.into_boxed_slice(), one, None)))
    }

    /// The room behind the pointer: the encoders named, the send owed
    /// where one is, and no tell yet.
    fn room(workers: Box<[Arc<dyn Worker>]>, one: bool, send: Option<Owed>) -> Box<Named> {
        Box::new(Named {
            workers,
            one,
            send,
            #[cfg(feature = "follower")]
            host_placed: None,
        })
    }

    /// What the placement owes where the host's own engine made it in its
    /// controller's stead. A placement that names no encoder and owes no
    /// send allocates the room, and the encoders one names stay as named.
    /// What it owes takes a room of its own behind it.
    #[cfg(feature = "follower")]
    fn host_placed(&mut self) -> &mut HostPlaced {
        let named = self
            .0
            .get_or_insert_with(|| Self::room(Box::default(), false, None));
        named.host_placed.get_or_insert_with(Box::default)
    }

    /// No encoder, and one send owed under no lease, behind the pointer:
    /// the one room of a placement that owes its send. `door` is the
    /// engine that decided at `decided`, `rank` the worker and the rank of
    /// the target taken, as the decision named them, and `stated` what the
    /// call states of the send. The send is dated from the decision's
    /// instant, as the lease's dispatch would date it. The call that
    /// places a request makes it, out of line
    /// ([`Placement::taken`], `owes`).
    #[inline]
    pub(crate) fn owing(
        door: &'static InProcess,
        rank: (WorkerId, u16),
        stated: Unleased,
        decided: Instant,
    ) -> Self {
        let send = Owed::Counts(SendOwed {
            door,
            worker: rank.0,
            dp_rank: rank.1,
            size: stated.size,
            issued_micros: stated.issued_micros,
            decided,
            owes: Owes::Send,
            share: Share::default(),
            ends: 0,
        });
        Self(Some(Self::room(Box::default(), false, Some(send))))
    }

    /// These encoders, with the send owed behind the pointer stating
    /// `share`: what its decision said of the worker it goes to
    /// ([`Placement::taken`]). Nothing is written where no send is owed.
    #[inline]
    #[must_use]
    pub(crate) fn stating(mut self, share: Share) -> Self {
        if let Some(Owed::Counts(send)) = self.send() {
            send.share = share;
        }
        self
    }

    /// No encoder, and one send owed to the session table under no lease,
    /// behind the pointer: the one room of a placement that followed its
    /// key's settled pin with no request made ([`PinOwed`]). `door` is the
    /// engine that followed the pin, and `stated` what its call states of
    /// it. The call that places a request makes it.
    #[inline]
    pub(crate) fn following(door: &'static InProcess, stated: Followed) -> Self {
        let pin = Owed::Table(PinOwed {
            door,
            stated,
            owes: Owes::Send,
        });
        Self(Some(Self::room(Box::default(), false, Some(pin))))
    }

    /// Whether a send owed or a tell rides the pointer: one test for a
    /// placement that names nothing here.
    #[cfg(feature = "follower")]
    #[inline]
    fn rides(&self) -> bool {
        let rides = |named: &Named| named.send.is_some() || named.tell().is_some();
        self.0.as_deref().is_some_and(rides)
    }

    /// The send owed behind the pointer, for a placement that owes one.
    #[inline]
    fn send(&mut self) -> Option<&mut Owed> {
        self.0.as_deref_mut()?.send.as_mut()
    }

    /// `side` of a request placed under no lease went out: a send owed
    /// behind the pointer is counted, at the clock read here
    /// ([`SendOwed::sent`]), and one owed to the session table is told
    /// there ([`PinOwed::sent`]). An encode side's word counts nothing, as
    /// it says nothing under a lease. Out of line: the send of a leased
    /// placement keeps its body.
    #[inline(never)]
    fn send_said(&mut self, side: Side) {
        let Some(named) = self.0.as_deref_mut().filter(|_| side != Side::Encode) else {
            return;
        };
        if let Some(Owed::Counts(send)) = named.send.as_mut() {
            send.sent(Instant::now());
        } else if let Some(Owed::Table(pin)) = named.send.as_mut() {
            pin.sent();
        }
    }

    /// `side` ended with an outcome: what rides the pointer hears it. A
    /// tell is told `told` ([`Tell::ended`]). A send owed under no lease
    /// ends ([`SendOwed::ended`], [`PinOwed::ended`]), under any side but
    /// an encode's, which ends no side of the request. Out of line, and
    /// one call for both: the end of a placement keeps the body it had
    /// beside a tell alone.
    #[inline(never)]
    fn riders_end(&mut self, side: Side, told: Option<&Outcome>, at: impl FnOnce() -> Instant) {
        let Some(named) = self.0.as_deref_mut() else {
            return;
        };
        #[cfg(feature = "follower")]
        if let Some(tell) = named.tell_mut() {
            tell.ended(side, told);
        }
        #[cfg(not(feature = "follower"))]
        let _ = told;
        if side == Side::Encode {
            return;
        }
        if let Some(Owed::Counts(send)) = named.send.as_mut() {
            send.ended(at);
        } else if let Some(Owed::Table(pin)) = named.send.as_mut() {
            pin.ended();
        }
    }

    /// Whether what rides the pointer still owes a word: a send or its
    /// end ([`SendOwed`], [`PinOwed`]), or a side's end to tell
    /// ([`Self::owes_tell`]). One test for a placement that names nothing
    /// here.
    #[inline]
    fn owes(&self) -> bool {
        self.0.as_deref().is_some_and(|named| {
            let send = named.send.as_ref();
            let owes = if let Some(Owed::Counts(send)) = send {
                send.owes != Owes::Nothing
            } else if let Some(Owed::Table(pin)) = send {
                pin.owes != Owes::Nothing
            } else {
                false
            };
            #[cfg(feature = "follower")]
            let owes = owes || named.tell().is_some_and(Tell::owes);
            owes
        })
    }

    /// Whether an unleased send behind the pointer has not yet been said.
    #[inline]
    fn owes_send(&self) -> bool {
        self.0
            .as_deref()
            .is_some_and(|named| match named.send.as_ref() {
                Some(Owed::Counts(send)) => send.owes == Owes::Send,
                Some(Owed::Table(pin)) => pin.owes == Owes::Send,
                None => false,
            })
    }

    /// Whether an owed send behind the pointer will report its end to the
    /// engine via [`InProcess::sent_ended`] when dropped.
    fn sends_end(&self) -> bool {
        matches!(
            self.0.as_deref().and_then(|named| named.send.as_ref()),
            Some(Owed::Counts(send)) if send.ends != 0
        )
    }

    /// The in-process engine door, `(worker, dp_rank)`, and lease id (`None`
    /// under no lease) of a send owed behind the pointer.
    fn in_flight_target(
        &self,
        worker: &dyn Worker,
    ) -> Option<(&'static InProcess, (WorkerId, u16), Option<u64>)> {
        match self.0.as_deref()?.send.as_ref()? {
            Owed::Counts(send) => Some((send.door, (send.worker, send.dp_rank), None)),
            Owed::Table(pin) => Some((
                pin.door,
                (pin.stated.worker, stated_rank(&worker.metadata().spec)),
                None,
            )),
        }
    }

    /// The id of the worker a send owed behind the pointer goes to: the
    /// target's, as its decision knew it, or the pin's that the request
    /// followed. `None` for a placement that owes no send under no lease.
    fn sends_to(&self) -> Option<WorkerId> {
        let send = self.0.as_deref()?.send.as_ref();
        if let Some(Owed::Counts(send)) = send {
            Some(send.worker)
        } else if let Some(Owed::Table(pin)) = send {
            Some(pin.stated.worker)
        } else {
            None
        }
    }

    /// The tell behind the pointer, for a placement that tells: one test
    /// for a placement that names nothing here.
    #[cfg(feature = "follower")]
    #[inline]
    fn tell(&mut self) -> Option<&mut Tell> {
        self.0.as_deref_mut()?.tell_mut()
    }

    /// Whether a side's end is still to tell: a row its tell has not taken
    /// out. One test for a placement that names nothing here.
    #[cfg(feature = "follower")]
    #[inline]
    pub(super) fn owes_tell(&self) -> bool {
        let tell = self.0.as_deref().and_then(Named::tell);
        tell.is_some_and(Tell::owes)
    }

    /// Each placed key's encoder, in the keys' order, read at the place
    /// the decision names in the host's encoder list: one an item, one
    /// where the items were placed as one, or one a chunk of items
    /// ([`EncodePlaced::runs`](crate::engine::EncodePlaced::runs)). Empty
    /// for a request with no item.
    #[must_use]
    pub fn workers(&self) -> &[Arc<dyn Worker>] {
        self.0.as_deref().map_or(&[], |named| &named.workers)
    }

    /// Whether the items were placed as one, on the one encoder
    /// ([`EncodePlaced::one`](crate::engine::EncodePlaced::one)).
    #[must_use]
    pub fn one(&self) -> bool {
        self.0.as_deref().is_some_and(|named| named.one)
    }
}

impl Drop for Encoders {
    /// One test where no encoder is named, which is the end of every
    /// placement but an encode request's: what is named is released out of
    /// line.
    #[inline]
    fn drop(&mut self) {
        if let Some(named) = self.0.take() {
            release(named);
        }
    }
}

/// Releases an encode request's named encoders. It stands out of line, so
/// that the end of a placement that names none holds one test and no call.
/// A send owed to the counts ends here where no word ended it: a placement
/// let go behind its send is its request's end ([`SendOwed::let_go`]).
#[inline(never)]
fn release(mut named: Box<Named>) {
    if let Some(Owed::Counts(send)) = named.send.as_mut() {
        send.let_go();
    }
    drop(named);
}

/// The lease a placement holds: its guard, behind one pointer.
///
/// A guard holds the whole decision, and a placement goes on by value from
/// the call that decides to the side its host keeps. A guard held in line
/// is copied whole at each of those steps. The value is one pointer wide,
/// and a placement that holds no lease allocates nothing for it.
#[derive(Debug)]
pub(super) struct Held(Option<Box<DecisionGuard<&'static InProcess>>>);

impl Held {
    /// The guard, where a lease is held.
    #[inline]
    pub(super) fn guard(&self) -> Option<&DecisionGuard<&'static InProcess>> {
        self.0.as_deref()
    }

    /// The guard, to say a word of the request through it.
    #[inline]
    pub(super) fn guard_mut(&mut self) -> Option<&mut DecisionGuard<&'static InProcess>> {
        self.0.as_deref_mut()
    }
}

impl Drop for Held {
    /// One test where no lease is held, which is the end of a placement of
    /// which nothing is owed: a guard is let go out of line.
    #[inline]
    fn drop(&mut self) {
        if let Some(guard) = self.0.take() {
            let_go(guard);
        }
    }
}

/// Lets a placement's guard go: the guard says what it says at its drop.
/// It stands out of line, so that the end of a placement that holds no
/// lease holds one test and no call.
#[inline(never)]
fn let_go(guard: Box<DecisionGuard<&'static InProcess>>) {
    drop(guard);
}

/// What a placement the host's own engine made in its controller's stead
/// owes: its count, made where its request is sent, and the tell of its
/// sides' ends where the controller holds rows of its workers.
#[cfg(feature = "follower")]
#[derive(Debug, Default)]
struct HostPlaced {
    count: Option<WithoutController>,
    tell: Option<Tell>,
}

#[cfg(feature = "follower")]
impl Named {
    fn tell(&self) -> Option<&Tell> {
        self.host_placed.as_deref()?.tell.as_ref()
    }

    fn tell_mut(&mut self) -> Option<&mut Tell> {
        self.host_placed.as_deref_mut()?.tell.as_mut()
    }
}

/// The tell of a placement the host's own engine made under a controller:
/// each side's end, said once over the host's link as a completion under
/// an id of the host's own ([`Link::tell`]). It rides the pointer of the
/// placement's encoders ([`Encoders`]).
#[cfg(feature = "follower")]
struct Tell {
    link: Link,
    /// The id every side is told under: the placement's own lease's, or
    /// one of the engine's count where it holds no lease.
    lease: LeaseId,
    /// The controller's rows of the worker and of a pair's decode whose
    /// end is still to tell. A worker the host's holder has no row for is
    /// told nothing of, nor one whose object it laid another in the place
    /// of.
    rows: [Option<WorkerId>; 2],
    /// Whether the placement is a pair's, read where it was made: its host
    /// may take the decode worker out.
    pair: bool,
}

#[cfg(feature = "follower")]
impl fmt::Debug for Tell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut tell = f.debug_struct("Tell");
        tell.field("lease", &self.lease).field("rows", &self.rows);
        tell.finish_non_exhaustive()
    }
}

#[cfg(feature = "follower")]
impl Tell {
    /// Whether a side's end is still to tell: a row not taken out.
    fn owes(&self) -> bool {
        self.rows != [None, None]
    }

    /// The end of `side`, with the `outcome` its host said or with none.
    /// An outcome is told the controller, once: a completion that names
    /// the controller's row of the worker that served, under the
    /// placement's one id. The link's door takes it or drops it
    /// ([`Link::tell`]). No dispatch is said: a dispatch names no worker,
    /// and the controller holds no decision to read one against. An end
    /// with no outcome tells nothing, and ends what the placement owes of
    /// the side. An encode side ends no side of the request. It stands out
    /// of line: a placement that tells nothing pays one test.
    #[inline(never)]
    fn ended(&mut self, side: Side, outcome: Option<&Outcome>) {
        let at = match side {
            Side::Encode => return,
            Side::Decode if self.pair => 1,
            Side::Single | Side::Prefill | Side::Decode => 0,
        };
        // Taken out: a side's end is told once, and the end of a worker
        // with no row never.
        let (Some(served), Some(outcome)) = (self.rows[at].take(), outcome) else {
            return;
        };
        let outcome = Outcome {
            side,
            served,
            ..*outcome
        };
        self.link
            .tell(wire::frame(self.lease, side, Said::Completed(outcome)));
    }
}

/// One placed request, kept by its host until the request ends.
///
/// `'a` is the life of what the request lends: the text its routing key
/// borrows. [`Placement::kept`] gives that up, for a value the request
/// keeps to its end.
#[derive(Debug)]
pub struct Placement<'a> {
    /// Where the request goes, as the host's own worker object: a pair's
    /// prefill.
    pub worker: Arc<dyn Worker>,
    /// A pair's decode worker. Its host reads it and leaves it in place:
    /// [`Placement::decode_id`] answers `None` once it is taken out.
    pub decode: Option<Arc<dyn Worker>>,
    /// An encode request's encoders ([`Encoders`]). It names none for every
    /// other request, and allocates nothing then. A host that splits the
    /// placement into its sides ([`Placement::sides`]) reads the encoders
    /// first: a side names none, and they stay in the placement the sides
    /// share until the request ends.
    ///
    /// Its host leaves the value in place. Beside the encoders it carries
    /// two things the placement owes: what it owes where its controller
    /// did not place it, its tell and its count (`Asked::place`), and the
    /// send a placement owes under no lease ([`Self::sent`]). A host that
    /// takes the value out takes both with it, and one line of
    /// `std::mem::take` does that. The placement then tells its controller
    /// nothing, owes no count, and its send is not counted: the
    /// count of sends reads its worker one send short until that worker's
    /// next report. The send of a request that followed its key's settled
    /// pin is then not told to the session table either: where a claim
    /// took that pin's place since the follow, the worker stays out of the
    /// key's pins. A value taken out behind its send tells that send's
    /// end where it is dropped: beside a load limit the send leaves there,
    /// ahead of its request's end where the host drops the value sooner.
    /// Such a placement answers that no event is owed
    /// ([`Self::owes_events`]). Where it owed its send under no lease, its
    /// id ([`Self::id`]) is then the fingerprint of the worker's address:
    /// another id where the host states ids of its own.
    pub encoders: Encoders,
    /// The routing key the document derived for the request, for its
    /// host's in-flight counters. `None` where none was derived. Neither
    /// constructor derives one: the call that places the request writes it.
    pub routing_key: Option<&'a str>,
    /// The profile whose picker picked, by its label: a labelled model's
    /// policy, and for any other profile its name as the document writes
    /// it. A string that lives as long as the process: what a host counts
    /// the decision under. The call that decided writes it, so it names
    /// the profile of the document that decided, whatever document is in
    /// force later. The empty label for a decision made ahead of every
    /// profile.
    pub profile: &'static str,
    /// The label of the profile that picks a pair's decode side: the
    /// binding's decode profile, and its one profile where it names no
    /// other. For a pair the binding's canary decided it is the canary's
    /// profile of that side
    /// ([`DecodePlacing::under_canary`](crate::engine::DecodePlacing::under_canary)).
    /// What a host counts the decode side under. `None` for a single
    /// request. Neither constructor reads one: the call that places a pair
    /// writes it, under the document it decided with.
    pub decode_profile: Option<&'static str>,
    /// What the pick states of the worker the request goes to
    /// ([`Overlap`]): how much of the request that worker holds, of how
    /// much. The two counts are leading blocks, or inside a lent tree the
    /// match's tokens or UTF-8 bytes. A host observes its cache series from it,
    /// once a placement that states one. The head a lent placement map
    /// names is the one statement a host observes no series from
    /// ([`OverlapSource::Map`](crate::engine::OverlapSource::Map)): it
    /// stands for a count of sends that credits a send's remainder. A pick
    /// states its overlap of its first target's worker alone
    /// ([`Pick::overlap`](crate::engine::Pick::overlap)), so the statement
    /// stands here where the request goes to that worker. A single
    /// request's first target is the one such. A pair's pick states what
    /// its prefill holds and nothing of its decode, and every target of a
    /// pair names that prefill: a pair sent to a later one is stated the
    /// same, and a decode decided again leaves it as it stood.
    /// [`Overlap::NONE`], which states nothing, where the pick states none.
    /// So too for a place of which nothing is owed, and for a single request
    /// that goes to a later target of its pick.
    pub overlap: Overlap,
    /// The profile the request named, where a named profile decided it
    /// ([`InProcess::place_overriding`]): the name's number in this
    /// process. A pair's decode decided again is decided by the profile of
    /// that name, under the spec in force at its own call
    /// ([`Self::decode_again`]). A single request's placement keeps the
    /// number too, and nothing reads it there. A pair keeps the number of
    /// its binding's own profile too, where its request named that one:
    /// a spec put in force between its two decisions may write another
    /// profile on that binding. So does a pair that its controller's
    /// answer placed, whose decode call states the name again
    /// (`InProcess::place_asked_overriding`). `None` for every other
    /// placement. Two bytes beside the six of `overlap`: a placement is no
    /// larger for it.
    pub(crate) named: Option<NonZeroU16>,
    /// The pick's lease, where the pick has one: an encode request's
    /// always, a pair's and a single request's where the document takes a
    /// word of a lease (by a stage, a count of sends or its session
    /// table), and a pair's too where its request states a later decode.
    /// It holds no guard for an answer of which nothing is owed.
    pub(super) held: Held,
}

impl Placement<'_> {
    /// The placement of a place
    /// ([`AlonePick`](crate::engine::decision_engine::AlonePick)): `worker`
    /// is the worker at the pick's place in the list its host handed, and
    /// `profile` the label of the pick's profile, which the call that
    /// decided read ([`Loaded::label_at`]). Nothing is owed of it, so
    /// it holds no lease, takes no id and reads no clock. The one call for
    /// a request makes it ([`InProcess::place`]).
    #[must_use]
    pub(crate) fn alone(worker: Arc<dyn Worker>, profile: &'static str) -> Self {
        Self {
            worker,
            decode: None,
            encoders: Encoders::default(),
            routing_key: None,
            profile,
            decode_profile: None,
            overlap: Overlap::NONE,
            named: None,
            held: Held(None),
        }
    }

    /// The placement of a whole decision, with the target at `index` of
    /// its pick taken, best first: `decided` and `later` as `engine`
    /// answered them at `now`
    /// ([`Decided::Whole`](crate::engine::Decided::Whole)), and the workers
    /// its host read at that target's positions in its lists, `decode` for
    /// a pair. The answer is read in the room its call keeps it in: the
    /// one place it is written to from there is a lease's guard.
    /// `states` is handed the guard a lease is held behind, where
    /// it is made: the call that places a request states its word on the
    /// request's routing key there ([`Self::key_read`]). A decision with
    /// no lease is stated nothing.
    ///
    /// A lease the answer carries is held from here, under the gateway of
    /// the engine's own process, and its dispatch names `index`
    /// ([`DecisionGuard::take`]).
    ///
    /// `owes` is asked where the answer carries no lease, and of no answer
    /// that is leased: the encoders of the placement, for the worker and
    /// the rank of the target taken. Under a document whose counts of sends
    /// take a lease's word, alone or with an admission's load limits
    /// ([`Engine::owes_sends_unadmitted`](crate::engine::Engine::owes_sends_unadmitted)),
    /// the call answers the send the placement owes ([`Encoders::owing`]):
    /// the door, that rank and what the call states of the send
    /// ([`Unleased`]). The placement counts it where its send is said
    /// ([`Self::sent`]). For an answer of which nothing is owed the call
    /// answers no encoder.
    ///
    /// `None` where the decision picked no target at `index`. A lease the
    /// answer carried is then given up as a guard gives one up at its
    /// drop. The call that places a request makes it
    /// ([`InProcess::place`]). Where none of the targets can be sent
    /// to, that call holds the answer in a guard itself and releases it
    /// under its reason ([`DecisionGuard::released`]).
    #[must_use]
    // In line in the walk that makes it: under a plain mark the compiler
    // keeps it a call, which every request a whole decision places pays.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "a whole decision as its call holds it, the target's workers and what the placement owes under no lease"
    )]
    pub(crate) fn taken(
        engine: Loaded<'static, '_>,
        decided: &DecideOutcome,
        later: bool,
        now: Instant,
        index: usize,
        worker: Arc<dyn Worker>,
        decode: Option<Arc<dyn Worker>>,
        owes: impl FnOnce((WorkerId, u16)) -> Encoders,
        states: impl FnOnce(&mut DecisionGuard<&'static InProcess>),
    ) -> Option<Self> {
        let pick = decided.decision.pick();
        // Read here, in the call that decided: the trace's number is a
        // position in the document that decided. The profile's word on
        // its leases stands beside its label, and is read with it.
        let profile = pick.map(|pick| engine.told_at(pick.trace.profile));
        let target = pick.and_then(|pick| pick.targets.as_slice().get(index).copied());
        // A pick states what its first target's worker holds: the request
        // is stated it where it goes to that worker. A single request's
        // later target is another worker and is stated nothing. A pair's
        // targets share their prefill, so each is stated what the first is.
        let first = pick.and_then(|pick| pick.targets.first());
        let overlap = match (pick, first, target) {
            (Some(pick), Some(first), Some(target)) if target.id == first.id => pick.overlap(),
            _ => Overlap::NONE,
        };
        // Held ahead of every refusal below: a lease ends at this guard's
        // drop where the placement is not made, and the guard allocated is
        // freed there. The walk that places a request is refused nothing
        // here: it hands an index it read off the pick.
        let leased = decided.lease.is_some();
        let mut held = Held(if leased {
            let (door, gateway) = (engine.object, GatewayId::LOCAL);
            // The guard's room is taken first and the guard written into
            // it, the decision out of its call's room: made as a value and
            // boxed behind, the guard was written twice, behind the
            // decision's own way out of that room. No closure holds the
            // decision ahead of the test: one that stands out of line is
            // handed it as a copy on every road.
            let room = Box::new_uninit();
            let guard = DecisionGuard::holding(door, gateway, decided.copied(), later, now);
            Some(Box::write(room, guard))
        } else {
            None
        });
        let ((profile, told), target) = (profile?, target?);
        let encoders = match held.guard_mut() {
            Some(held) => {
                // Stated here, in the call that decided: a word of the
                // lease goes to the stages that stood at its issue,
                // whatever document is in force when the placement is
                // split. One byte holds it with the profile's word on a
                // routing key ([`Told`]), read off the profile's row with
                // its label.
                held.take_as_told(told, index)?;
                // The word on the request's routing key stands with the
                // lease ([`Self::key_read`]): its call states it here. A
                // single request's joins the kind of its key's source to
                // that byte, and reads nothing of the decision. A pair's
                // and an encode request's judge their sides by the
                // decision the guard holds. Behind the take, which
                // reads the guard last: a call that may write the guard
                // ahead of it has every later read load its field again.
                states(held);
                Encoders::default()
            }
            // No lease: the call is asked, on this arm alone, whether the
            // placement owes its send. The send states its pick's share by
            // the test a lease's dispatch reads it by.
            None => {
                let share = pick.map_or_else(Share::default, |pick| pick.share_at(index));
                owes((target.id, target.dp_rank)).stating(share)
            }
        };
        debug_assert_eq!(
            (worker_id(worker.as_ref()), decode.as_deref().map(worker_id)),
            (target.id, target.pair.map(|pair| pair.decode_id)),
            "the workers stand at the target's positions"
        );
        Some(Self {
            worker,
            decode,
            encoders,
            routing_key: None,
            profile,
            decode_profile: None,
            overlap,
            named: None,
            held,
        })
    }

    /// The placement of a controller's decision, which `held` holds over
    /// the host's link, with the target at `index` of its pick taken, best
    /// first: `worker` is the host's own object of that target's worker,
    /// and `decode` that of a pair's decode.
    /// The call that asks a controller for a request makes it
    /// ([`Asked::place`](crate::engine::Asked::place)).
    ///
    /// A lease the answer carries is held from here, and its dispatch
    /// names `index` ([`DecisionGuard::take`]). Each side's end is the
    /// controller's to hear, so a side its host keeps reports its outcome
    /// ([`Placement::sides`]). A pick with no lease owes nothing: its
    /// guard goes here and says nothing.
    ///
    /// The profile is `controller`, and a pair's decode profile too: the
    /// trace's number is a position in the controller's document, and the
    /// host's own may be another. The placement states no overlap: an
    /// answer carries none.
    ///
    /// `None` where the decision picked no target at `index`. A lease the
    /// answer carried is then given up as a guard gives one up at its
    /// drop.
    #[cfg(feature = "follower")]
    #[must_use]
    pub(crate) fn linked(
        held: Box<DecisionGuard<&'static InProcess>>,
        index: usize,
        worker: Arc<dyn Worker>,
        decode: Option<Arc<dyn Worker>>,
    ) -> Option<Self> {
        let mut held = Held(held.lease().is_some().then_some(held));
        if let Some(held) = held.guard_mut() {
            // A controller's answer carries no word of a rule's read: the
            // guard is told its end alone.
            held.take_as_told(Told::of(true, false), index)?;
        }
        Some(Self {
            worker,
            decode_profile: decode.is_some().then_some(CONTROLLER),
            decode,
            encoders: Encoders::default(),
            routing_key: None,
            profile: CONTROLLER,
            overlap: Overlap::NONE,
            named: None,
            held,
        })
    }

    /// Keeps `blocks` with a pair's lease: the count its placing call took
    /// for the request's estimated uncached tokens
    /// ([`DecisionGuard::keep_held_blocks`]), which the pair's decode
    /// decided again states ([`Self::decode_again`]). The call that places
    /// a pair says it, under a spec a binding of which matches by that
    /// estimate. A placement that holds no lease keeps nothing: no decode
    /// of it is decided again.
    pub(crate) fn keep_held_blocks(&mut self, blocks: u16) {
        if let Some(held) = self.held.guard_mut() {
            held.keep_held_blocks(blocks);
        }
    }

    /// The guard of the placement's lease, for the call that placed it:
    /// behind its walk that call states the word of a pair's decode side
    /// on the routing key there ([`Self::key_read`]), where the pair's
    /// request alone says which profile ran the side. `None` for a
    /// placement that holds no lease.
    #[inline]
    pub(crate) fn lease_mut(&mut self) -> Option<&mut DecisionGuard<&'static InProcess>> {
        self.held.guard_mut()
    }

    /// The request's items go out to their encoders from here, ahead of
    /// its pair's send: the controller whose lease the placement holds
    /// for the pair is told so, at `now` ([`DecisionGuard::encode_out`]).
    /// The call that places an encode request by its controller's answer
    /// says it, once ([`Asked::place`](crate::engine::Asked::place)). A
    /// placement that holds no lease says nothing.
    #[cfg(feature = "follower")]
    pub(crate) fn encode_out(&mut self, now: Instant) {
        if let Some(held) = self.held.guard_mut() {
            held.encode_out(now);
        }
    }

    /// Makes this placement tell `link`'s controller each side's end: for
    /// one the host's own engine made of a request its controller was to
    /// place ([`Asked::place`](crate::engine::Asked::place)). `rows` are
    /// the controller's rows of the worker and of a pair's decode; a
    /// worker with none is told nothing of. Every side is told under one
    /// id: the placement's own lease's, or one of `engine`'s count where it
    /// holds no lease. The tell is best effort ([`Link::tell`]): it waits
    /// for nothing, and its controller may hear none of it. The engine's
    /// own words go as before.
    ///
    /// While a row's end is still to tell, the placement owes it
    /// ([`Self::owes_events`]), and its sides report an outcome as under a
    /// document that takes an end ([`Self::sides`]).
    #[cfg(feature = "follower")]
    pub(crate) fn tells(
        &mut self,
        link: &Link,
        engine: &'static InProcess,
        rows: [Option<WorkerId>; 2],
    ) {
        let own = self.held.guard().and_then(DecisionGuard::lease);
        let lease = own.map_or_else(|| engine.own_id(), |own| own.lease.id);
        let tell = Tell {
            link: link.clone(),
            lease,
            rows,
            pair: self.decode.is_some(),
        };
        self.encoders.host_placed().tell = Some(tell);
    }

    /// The controller's row of the decode a call took again, for the
    /// placement's tell ([`Self::tells`]): `row` reads it of the decode's
    /// own object, as the call's holder knows it, and the decode's end is
    /// told under it. The decode call's second half reads it
    /// ([`Self::decode_placed`]); the placement's own call reads no row
    /// ([`Self::decode_again`]). A placement that tells nothing pays one
    /// test: no row is read for it.
    #[cfg(feature = "follower")]
    pub(crate) fn tells_decode(&mut self, row: impl FnOnce() -> Option<WorkerId>) {
        if let Some(tell) = self.encoders.tell() {
            tell.rows[1] = row();
        }
    }

    /// One side's end for the placement's tell ([`Self::tells`]), with the
    /// `outcome` its host said or with none: an outcome is told the
    /// controller, and an end with none ends what the placement owes of
    /// the side. One test for a placement that tells nothing.
    #[cfg(feature = "follower")]
    #[inline]
    pub(super) fn tell(&mut self, side: Side, outcome: Option<&Outcome>) {
        if let Some(tell) = self.encoders.tell() {
            tell.ended(side, outcome);
        }
    }

    /// The source of the routing key that each side's sessions rule read,
    /// where the rule stands over the profile's own picker, as an override
    /// of that picker: the request's one side or a pair's prefill first,
    /// then a pair's decode. A side states it where its decision carries a
    /// verdict of the key ([`SessionVerdict`], and a pair's decode side's
    /// [`DecodeVerdict`](crate::engine::DecodeVerdict)).
    ///
    /// [`KeyRead::NONE`] for every other side. Under a picker that leaves
    /// the placement to the rule there is no override, and nothing is
    /// stated. Nothing is stated of a request with no key, of a side under
    /// no rule or one its rule leaves out, nor of a side whose decision
    /// was answered ahead of the rule's read: its filters kept nobody, and
    /// the default of a pool vetoed whole placed it. Two orders read the
    /// key and carry no verdict: a key a full session table has no room
    /// for, and a key at its cap placed on another worker at the cap.
    ///
    /// The word stands with the placement's lease, so the placement is no
    /// wider for it: a side whose rule read the key holds a lease, which
    /// its session table takes a word of. A placement that holds no lease
    /// states none, as a place's answer does. Nothing states one of a
    /// controller's placement: its answer carries no word of a rule's
    /// read. A kept placement states what its placement stated
    /// ([`Self::kept`]).
    ///
    /// A pair's and an encode request's words are the ones their call
    /// wrote where it made the placement. A single request has its word
    /// read here, off what its guard holds: the kind of its key's source
    /// beside its profile's word, and its decision's verdict. The call
    /// that placed it read no verdict for the word.
    #[must_use]
    #[inline]
    pub fn key_read(&self) -> [KeyRead; 2] {
        match self.held.guard() {
            Some(held) => held.was_told().key_read(held.decision()),
            None => [KeyRead::NONE; 2],
        }
    }

    /// The placement without what it borrowed of its request, the routing
    /// key: a value that owns all it holds, which the request keeps to its
    /// end, across threads and past the request's own text. Its host reads
    /// the key first.
    #[must_use]
    pub fn kept(self) -> Placement<'static> {
        Placement {
            worker: self.worker,
            decode: self.decode,
            encoders: self.encoders,
            routing_key: None,
            profile: self.profile,
            decode_profile: self.decode_profile,
            overlap: self.overlap,
            named: self.named,
            held: self.held,
        }
    }

    /// The count owed where the host's own engine placed the request in
    /// its controller's stead ([`WithoutController`]): an answer made of
    /// this placement ([`Placed::counting`](super::Placed::counting))
    /// makes it once, where its request is sent. `None` for every other
    /// placement.
    #[cfg(feature = "follower")]
    #[must_use]
    #[inline]
    pub fn without_controller(&self) -> Option<WithoutController> {
        self.encoders.0.as_deref()?.host_placed.as_deref()?.count
    }

    /// Makes this placement owe `count` ([`Self::without_controller`]).
    #[cfg(feature = "follower")]
    pub(crate) fn owes_count(&mut self, count: WithoutController) {
        self.encoders.host_placed().count = Some(count);
    }

    /// The id of the worker the request goes to, for the workers a next
    /// attempt states as tried: the host's own id of it. A controller's
    /// target names its worker by its record's id, which the lease's words
    /// state and no host's list does: a placement a controller decided
    /// answers its worker's id here, as one with no lease does. A placement
    /// that owes its send under no lease answers its target's id, as a
    /// leased one does.
    #[must_use]
    pub fn id(&self) -> WorkerId {
        match self.held.guard() {
            #[cfg(feature = "follower")]
            Some(held) if held.door().is_none() => worker_id(self.worker.as_ref()),
            Some(held) => held.target().id,
            None => {
                let sends_to = self.encoders.sends_to();
                sends_to.unwrap_or_else(|| worker_id(self.worker.as_ref()))
            }
        }
    }

    /// For an in-process single placement, returns the engine door,
    /// `(worker, dp_rank)`, and optional lease id so extra guards on the same
    /// `Placed` can report added in-flight load to `sent.in_flight` admission
    /// limits and update any preemption listing.
    pub(super) fn in_flight_target(
        &self,
    ) -> Option<(&'static InProcess, (WorkerId, u16), Option<u64>)> {
        if let Some(held) = self.held.guard() {
            let door = *held.door()?;
            let target = held.target();
            let lease = held.lease().map(|leased| leased.lease.id.0);
            return Some((door, (target.id, target.dp_rank), lease));
        }
        self.encoders.in_flight_target(self.worker.as_ref())
    }

    /// For an unleased single placement whose drop does not call
    /// [`InProcess::sent_ended`] (e.g. a pinned-table send or an owed send
    /// with `ends == 0`), returns the in-process engine door and target rank so
    /// [`PlacementSide::drop`](super::PlacementSide) can still rejudge live
    /// `sent.in_flight` members behind `worker.decrement_load()`.
    pub(super) fn in_flight_unreported_target(
        &self,
    ) -> Option<(&'static InProcess, (WorkerId, u16))> {
        if self.decode.is_some()
            || self.held.guard().is_some_and(DecisionGuard::owes)
            || self.encoders.sends_end()
        {
            return None;
        }
        let (door, target, _) = self.in_flight_target()?;
        Some((door, target))
    }

    /// For a booked in-process single placement, returns the engine door and
    /// admission booking key so [`Placed::ahead`](crate::tracking::Placed::ahead)
    /// can pair its primary guard with the standing booking before dispatch.
    pub(super) fn in_flight_booking_key(&self) -> Option<(&'static InProcess, booked::Key)> {
        if self.decode.is_some() {
            return None;
        }
        let held = self.held.guard()?;
        let door = *held.door()?;
        let leased = held.lease()?;
        let key = booked::booked(held.decision(), &leased.lease)?;
        Some((door, key))
    }

    /// The id of a pair's decode worker: the host's own id of it, as
    /// [`Self::id`] answers the prefill's. `None` for a single request.
    #[must_use]
    pub fn decode_id(&self) -> Option<WorkerId> {
        let decode = self.decode.as_deref()?;
        let held = self.held.guard();
        // A controller's target names its decode by its record's id.
        #[cfg(feature = "follower")]
        let held = held.filter(|held| held.door().is_some());
        let pair = held.and_then(|held| held.target().pair);
        Some(pair.map_or_else(|| worker_id(decode), |pair| pair.decode_id))
    }

    /// Whether an event of this request is still owed. Where it answers
    /// `true` its host keeps the placement to the request's end, or its
    /// sides ([`Self::sides`]), and says the request's events. Where it
    /// answers `false` nobody hears one: a host may take the worker and
    /// let the placement go.
    ///
    /// Three things are owed. A side placed under a lease that has not
    /// ended: the engine's stages hear its words. A send the placement
    /// owes the engine's counts of sends under no lease
    /// ([`InProcess::place`]), until the side's end is said, as under a lease:
    /// so too the send of a request that followed its key's settled pin
    /// with no request made, which the engine's session table hears.
    /// And a side whose end the host's controller is still to be told: of
    /// a placement the host's own engine made of a request that
    /// controller was to place (`Asked::place`), under a lease or under
    /// none. `false` for an answer of which nothing was owed, and once
    /// every side ended, with an outcome or with none. The word does not
    /// say whether the engine placed the request under a lease.
    #[must_use]
    pub fn owes_events(&self) -> bool {
        match self.held.guard() {
            // Under a lease its guard says it, and a tell beside it. A
            // send is owed apart where no guard stands, and nowhere else:
            // the word of a leased placement reads as it did.
            #[cfg(feature = "follower")]
            Some(held) => held.owes() || self.encoders.owes_tell(),
            #[cfg(not(feature = "follower"))]
            Some(held) => held.owes(),
            None => self.encoders.owes(),
        }
    }

    /// Whether the placement holds a lease's guard, for the cases: the word
    /// of [`Self::owes_events`] does not say it.
    #[cfg(all(test, feature = "in-process"))]
    pub(crate) fn leased(&self) -> bool {
        self.held.guard().is_some()
    }

    /// The seed of the placement's request, the number of its lease and
    /// the target its host takes, for the engine's call that lists a
    /// placed request (`InProcess::preemptible`): the admission step left
    /// the request under that seed, its listing ends at that lease's last
    /// word, and its part stands on that target's workers. `None` for a
    /// placement that holds no lease.
    #[cfg(feature = "in-process")]
    pub(crate) fn listed_as(&self) -> Option<(u64, u64, crate::engine::Target)> {
        let held = self.held.guard()?;
        let leased = held.lease()?;
        let seed = held.decision().trace().seed;
        Some((seed, leased.lease.id.0, *held.target()))
    }

    /// The wait of a request that its controller's answer placed, for a
    /// host that takes it: the mark that the controller's `Preempt` takes
    /// ([`DecisionGuard::waits_put_out`]). `None` for a placement of the
    /// host's own engine, and for one that holds no lease.
    #[cfg(feature = "follower")]
    pub(crate) fn waits_put_out(&self) -> Option<Arc<Mark>> {
        self.held.guard()?.waits_put_out()
    }

    /// Whether the pair's decode stands chosen, as the lease's guard says
    /// it ([`DecisionGuard::decode_chosen`]): the document picks the decode
    /// after the prefill, the first decision named a decode and booked
    /// nothing for it, and [`Self::decode_again`] may decide it again.
    /// `false` for a decode booked with its prefill and for a single
    /// request, and from that call's pick, from the decode's send and from
    /// the prefill's end. A host asks it ahead of [`Self::decode_again`]:
    /// where it answers `false` that call is refused by name with no
    /// decision made, so the host states no request again.
    ///
    /// A placement a controller's answer made reads the same. Its decode
    /// stands chosen where the answer came under the prefill's lease alone:
    /// nothing is booked for it until its send, so the order of
    /// [`Self::decode_again`] holds for it too. A host under a controller
    /// asks this ahead of the call's two halves (`decode_asked`, then
    /// `decode_placed`), and reads `false` between them. The two halves
    /// are that placement's call: [`Self::decode_again`] refuses it by
    /// name ([`DecodeRefused::NotChosen`]) where this answers `true`.
    #[must_use]
    pub fn decode_chosen(&self) -> bool {
        self.held.guard().is_some_and(DecisionGuard::decode_chosen)
    }

    /// Decides a pair's decode again, behind its prefill's answer, for a
    /// pair whose first decision booked the prefill alone
    /// ([`PlaceRequest::decode_again`] under a document that picks the
    /// decode after the prefill). The engine decides the decode on the
    /// records of this instant, behind the prefill that was sent, and the
    /// first of the decodes it names that can be sent to is taken: ready,
    /// and let through by its circuit breaker. [`Placement::decode`] is
    /// then that worker, and [`Placement::decode_id`] follows. The prefill
    /// never moves.
    ///
    /// `request` states the request again, as its first call stated it: the
    /// same model, and [`PlaceRequest::decode_again`]. The engine makes the
    /// request of it anew, as it makes a first call's, and decides under
    /// the binding that takes the request it states. Every fact of the
    /// decode's decision is this request's: the pair's two lists as their
    /// caller holds them now, with their pair classes, the request's size,
    /// its routing value and the workers it tried among them. The prefill
    /// is found again in its list by its id. [`Placement::routing_key`],
    /// [`Placement::profile`] and [`Placement::decode_profile`] stay as
    /// the first call wrote them.
    ///
    /// Under a spec whose bindings match on a fact of the request, a
    /// request stated with another size or other headers is decided under
    /// the binding those take: that binding's sessions rule answers, and
    /// the key is read by its sources. Where none of the model's pair
    /// bindings takes them, the first of those bindings decides.
    ///
    /// **The key.** A call that reads another key than the first call
    /// read, since its request takes another binding or a spec came in
    /// force between the two, places the decode as one of that key's
    /// requests. The request was counted under the first call's key until
    /// now, so the call takes it off no count of the key it reads
    /// ([`PlaceRequest::counted_on_decode`]). A host that counts its
    /// requests by key counts the decode under the call's key from here on,
    /// where the decode stands and where it moved:
    /// [`Self::decode_again_keyed`] answers that key, and an answer a host
    /// keeps moves its guard by itself
    /// ([`Placed::decode_again`](super::Placed::decode_again)).
    ///
    /// This call goes by the key the first call read. A host whose guard
    /// counts the request under another key, as under its route's own where
    /// the first call named none, is read right through that answer alone:
    /// it holds the guard and says the guard's key. Here such a request
    /// stays in the count of the key the call reads.
    ///
    /// **A named pair.** A pair that named its profile
    /// ([`InProcess::place_overriding`]) is decided again by the profile of
    /// that name, as the spec in force at this call decides with both
    /// sides of the binding written as that name. The placement keeps the
    /// name: its caller hands it once. Behind a spec whose binding no
    /// longer says `override: allowed` the name is ignored, as at a first
    /// call. Behind one whose binding cannot take the name the call is
    /// declined ([`Unplaced::Shed`], under `profile-override`).
    ///
    /// **The order.** The call is made once the prefill's send was said
    /// ([`Placement::sent`]) and before the prefill's end is said
    /// ([`Placement::ended`]). A caller asks it, or says the send of the
    /// first decision's decode, before it says the prefill's end: a decode
    /// that still stands chosen at that end leaves with it. Behind a
    /// decode this call took, the prefill's end is said when the prefill
    /// answers and the decode's send at its own later instant.
    ///
    /// **The prefill.** The call is held to the worker object this
    /// placement names as its prefill ([`Self::worker`]). A worker
    /// registered again at its address is another object, with pairing
    /// facts of its own: its partners are not the sent prefill's. So where
    /// `request`'s prefill list lends this object no more, and another
    /// under the prefill's id, the call takes no decode and asks no stage.
    /// It is shed with no endpoint under `prefill-gone`, of the prefill
    /// side, as a call whose prefill left its list is. A host hands this
    /// call lists that hold the worker objects its first call was handed,
    /// for the workers that stand, and no id twice. Over a list that holds
    /// the prefill's id twice, a call that finds this object at the place
    /// the first decision read goes on, and its decision reads the first
    /// row that carries the id.
    ///
    /// **A panic.** A route's own rule ([`PlaceRequest::admits`]) that
    /// panics as it is asked of a decode passes its panic to this call's
    /// caller. The decode side the call issued is given up by name first,
    /// and the placement stands as it stood before the call. A stage that
    /// panics inside the decode's decision reaches no caller: the engine
    /// holds the panic, counts it and refuses the call
    /// ([`DecisionRefused::Faulted`]), and nothing was issued.
    ///
    /// **A tell.** A placement that tells its controller each side's end
    /// (`Asked::place`) tells nothing of the decode this call took: the
    /// tell read the first decode's row, and the call reads no other. The
    /// decode call's second half reads the row of the decode it took
    /// (`Placement::decode_placed`, under the feature `follower`): a host
    /// under a controller asks its decode by the two halves.
    ///
    /// # Errors
    ///
    /// Why no decode was taken. The placement stands as it stood before
    /// the call.
    ///
    /// - [`Unplaced::Shed`]: the decode's own decision placed nobody, under
    ///   the reason and the stage it names. Under `prefill-gone` the row
    ///   the decision reads under the prefill's id is not this placement's
    ///   prefill: no worker stands under the id, or another object does.
    ///   [`Unplaced::Queued`]: it queued
    ///   the request. The first decision's decode still stands chosen, and
    ///   no stage holds it booked: the caller may send it, or answer its
    ///   client.
    /// - [`Unplaced::NoWorkers`]: the decision named decodes and none can
    ///   be sent to now. The decode side the call issued is given up at
    ///   once, and the stages that take a release hear it. The first
    ///   decision's decode stands chosen as before the call, and the
    ///   caller may also ask again, stating what it tried. Under an
    ///   admission that keeps a booking, the part the pair booked on the
    ///   decodes' load limits stands there again, as before the call.
    /// - [`Unplaced::Refused`] with [`DecisionRefused::Decode`]: the call
    ///   came out of turn, and no decision was made. The guard refuses by
    ///   name, in this order ([`DecisionGuard::decide_decode`]). A single
    ///   request has no decode side ([`DecodeRefused::NotChosen`]), and a
    ///   pair that holds no lease is answered the same, whatever of it
    ///   ended: its decode was booked with its prefill. A pair
    ///   neither of whose sides is owed anything is gone: both ended, or
    ///   the prefill's end was said with the decode still chosen
    ///   ([`DecodeRefused::NoLease`]). A decode side that ended beside a
    ///   prefill still owed, that a call took, or whose first decode's
    ///   send was said, stands ([`DecodeRefused::DecodeStands`]). A decode
    ///   booked with its prefill never stood chosen
    ///   ([`DecodeRefused::NotChosen`]). A decode that stands chosen is
    ///   asked once its prefill's send was said
    ///   ([`DecodeRefused::PrefillNotHeld`]).
    /// - [`Unplaced::Refused`] with any other reason: the engine made no
    ///   decision, as at a first call.
    pub fn decode_again(&mut self, request: &PlaceRequest<'_>) -> Result<(), Unplaced> {
        self.decode_taken(request, None).map(|_| ())
    }

    /// [`Self::decode_again`], and beside its answer the routing key the
    /// call's decision read, where the pair's first decision read another
    /// key or none: the key its host counts the decode under from this
    /// call on, in the place of [`Self::routing_key`], whether the decode
    /// stands or moved. `None` where the call read the first call's key,
    /// and where its request has no key that leaves in the clear: the
    /// host's count stands as it is. The key is read off `request`.
    ///
    /// # Errors
    ///
    /// As [`Self::decode_again`].
    pub fn decode_again_keyed<'k>(
        &mut self,
        request: &PlaceRequest<'k>,
    ) -> Result<Option<&'k str>, Unplaced> {
        self.decode_taken(request, None).map(|(_, key)| key)
    }

    /// [`Self::decode_again_keyed`], answering the decode it took as the
    /// placement holds it: a pair's decode side copies that handle for its
    /// host, and the public calls copy none.
    ///
    /// `counted` is the fingerprint of the key the host's load guard counts
    /// the request under on its first decode, `0` for no key, where the
    /// holder of that guard said it ([`PlacementSide::counted_under`]): the
    /// decision reads that decode without the request under that key. With
    /// `None`, as from the public calls, it goes by the key the pair's
    /// first decision read.
    ///
    /// [`PlacementSide::counted_under`]: super::PlacementSide::counted_under
    pub(crate) fn decode_taken<'k>(
        &mut self,
        request: &PlaceRequest<'k>,
        counted: Option<u64>,
    ) -> Result<(&Arc<dyn Worker>, Option<&'k str>), Unplaced> {
        // An answer of which nothing is owed: a single request's, or a
        // pair's that holds no lease.
        let Some(held) = self.held.guard_mut() else {
            let refused = DecisionRefused::Decode(DecodeRefused::NotChosen);
            return Err(Unplaced::Refused(refused));
        };
        // The pair's decode session ahead of the call: a call that leaves
        // another read another key than the pair's first decision read.
        let first = held.decode_session();
        // The call is held to the prefill this placement names: the object
        // its first decision placed.
        let prefill = &self.worker;
        let (decode, key) = InProcess::decode_placed(held, request, prefill, self.named, counted)?;
        let key = key.filter(|_| held.decode_session() != first);
        // The tell read the first decode's row, and nothing here reads the
        // row of the decode taken: its end is told nobody, unless the
        // call's holder reads that row behind this (`Self::tells_decode`).
        #[cfg(feature = "follower")]
        if let Some(tell) = self.encoders.tell() {
            tell.rows[1] = None;
        }
        Ok((self.decode.insert(decode), key))
    }

    /// Asks the controller for the pair's decode again, behind its
    /// prefill's answer: the first half of [`Self::decode_again`] for a
    /// host that runs under a controller, and [`Self::decode_placed`] is
    /// the second. One road for a host: for a placement its own engine
    /// made this half asks nothing, and the second half is
    /// [`Self::decode_again`].
    ///
    /// For a placement a controller's answer made
    /// ([`InProcess::place_asked`]), whose decode stands chosen
    /// ([`Self::decode_chosen`]): the call's turn is read as
    /// [`Self::decode_again`] reads it, `request` is made again as its
    /// first ask made it, and its frame names the lease, states `wait` as
    /// the controller's time and no item. The future holds the frame and
    /// the link, and nothing of `request`: it is [`Send`], and no lock of a
    /// pair crosses its wait. A wait of zero, a link no session stands on
    /// and a session welcomed on a version the hello did not offer, whose
    /// controller may predate the call's word, send nothing. The link reads
    /// the protocol of the session that takes the frame, under the lock it
    /// queues the frame under.
    ///
    /// A placement whose request named its profile
    /// ([`InProcess::place_asked_overriding`]) keeps the name by its
    /// number. The frame states the name again, as the document in force at
    /// this call writes the name of that number, over a session that reads
    /// one. It states none where that document writes no such name, or the
    /// placement kept no number: the controller then decides the decode by
    /// the binding's own profile.
    ///
    /// From this half to the second the decode stands chosen for nobody:
    /// [`Self::decode_chosen`] answers `false`, a second first half is
    /// refused by name, and a send of the decode says nothing and ends the
    /// call. Such a send says the first decision's decode went out: the
    /// second half behind it gives back what the answer issued and refuses
    /// the call ([`DecodeRefused::DecodeStands`]), as
    /// [`Self::decode_again`] refuses one behind the decode's send.
    #[cfg(feature = "follower")]
    pub fn decode_asked<'k, G: Generation>(
        &mut self,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        wait: Duration,
    ) -> impl Future<Output = DecodeAsked<'k, G>> + Send + use<'k, G> {
        let named = self.named;
        DecodeAsked::of(self.held.guard_mut(), objects, request, wait, named).answered()
    }

    /// What a decode call's second half reads and writes of the placement:
    /// the prefill that was sent, the decode's room, and the guard.
    #[cfg(feature = "follower")]
    pub(crate) fn decode_parts(&mut self) -> DecodeParts<'_> {
        (&self.worker, &mut self.decode, self.held.guard_mut())
    }

    /// Places the pair's decode by the answer [`Self::decode_asked`]
    /// waited for: the second half. `request` is the request stated again,
    /// over its lists as they stand now. The first decode of the answer
    /// that holds is taken: it names the prefill that was sent, the host's
    /// own object of its record stands in the request's decode list, the
    /// host's own word pairs it with that prefill, and it is ready and
    /// passes the route's own rule. [`Self::decode`] is then that worker,
    /// and its send books it.
    ///
    /// With no decode taken, [`Self::decode`] stays the first decision's,
    /// and its host sends it:
    ///
    /// - The frame did not leave, the controller refused the call, or its
    ///   decision placed nobody: the decode stands chosen again on both
    ///   ends, and its send books it.
    /// - The frame left and no answer was read, none of the answer's
    ///   decodes holds, or the answer is past its dispatch deadline at
    ///   this half: the side is given up, and what the answer issued is
    ///   released by name, a late answer's as abandoned. The send says
    ///   nothing, and the controller counts no request on that worker.
    ///   [`Self::decode_chosen`] answers `false` from here, and a second
    ///   first half is refused. A session that ends under the call gives
    ///   the side up too, though its frame may not have left: the link
    ///   cannot say which.
    ///
    /// [`Self::decode_placed_saying`] is this call with a word beside its
    /// answer for a pick given up: none of its decodes held, or its
    /// deadline passed ([`GivenUp`]).
    ///
    /// **The order** is [`Self::decode_again`]'s, for the two halves
    /// together: both stand between the prefill's send and its end. Where
    /// no decode was taken, the send of the first decision's decode is
    /// said before the prefill's end, for a side given up too.
    ///
    /// **A tell.** For a placement the host's own engine made that tells
    /// its controller each side's end ([`Asked::place`](crate::engine::Asked::place)),
    /// this half reads the controller's row of the decode it took, of the
    /// decode's own object in the holder the first half named. The
    /// decode's end is told under that row. A decode the holder keeps no
    /// row for, or has laid another object in the place of, is told
    /// nothing of. A placement whose prefill and first decode both read
    /// no row tells nothing, and this half reads no row for it either.
    ///
    /// **The key.** This half names no key. Where the host's own engine
    /// took the decode under another routing key than the pair's first
    /// decision read ([`Self::decode_again_keyed`]), a host that counts its
    /// requests by key keeps the answer, whose second half moves the load
    /// guard under that key
    /// ([`Placed::decode_placed`](super::Placed::decode_placed)).
    ///
    /// # Errors
    ///
    /// Why no decode was taken. [`Unplaced::Shed`] and [`Unplaced::Queued`]
    /// are the controller's own. [`Unplaced::NoWorkers`]: any other call
    /// in turn that took no decode. [`Unplaced::Refused`] with
    /// [`DecisionRefused::Decode`]: the call was out of turn at one of its
    /// halves, as [`Self::decode_again`] names it. An answer of another
    /// placement's call is refused too ([`DecodeRefused::NoLease`]), and
    /// is then one dropped unplaced. For a placement the host's own engine
    /// made, what [`Self::decode_again`] answers.
    #[cfg(feature = "follower")]
    pub fn decode_placed<G: Generation>(
        &mut self,
        asked: DecodeAsked<'_, G>,
        request: &PlaceRequest<'_>,
    ) -> Result<(), Unplaced> {
        asked.placed(self, request, &mut None, None).map(|_| ())
    }

    /// [`Self::decode_placed`], and beside its answer why the call gave a
    /// pick up: for a host that counts or logs it.
    ///
    /// The word is of an answer that picked and whose decode this half
    /// did not take. It is [`GivenUp::PastDeadline`] where the answer
    /// was past its side's dispatch deadline at this half, and
    /// [`GivenUp::NoTargetHeld`] where none of its decodes held. In
    /// both the side the call issued is given up, released by name,
    /// and the first decision's decode is sent.
    ///
    /// `None` for every other answer:
    ///
    /// - a decode taken;
    /// - a frame that did not leave;
    /// - the controller's own refusal of the call;
    /// - a decision that placed nobody, which is its shed or its queue;
    /// - an answer that was lost, as where its session ended under the
    ///   call;
    /// - a call refused by name: one out of turn at either half, or an
    ///   answer of another placement's call. What such an answer
    ///   issued is given back all the same, and the refusal names why;
    /// - a placement the host's own engine made, whose second half is
    ///   the engine's own call.
    ///
    /// The word is written where a pick is given back in the call's turn
    /// and nowhere else. Nothing is kept in the placement.
    #[cfg(feature = "follower")]
    pub fn decode_placed_saying<G: Generation>(
        &mut self,
        asked: DecodeAsked<'_, G>,
        request: &PlaceRequest<'_>,
    ) -> (Result<(), Unplaced>, Option<GivenUp>) {
        let mut gave_up = None;
        let placed = asked.placed(self, request, &mut gave_up, None).map(|_| ());
        (placed, gave_up)
    }

    /// One side of the request went out: its dispatch, said once
    /// ([`DecisionGuard::dispatched`], and
    /// [`DecisionGuard::dispatched_decode`] for a pair's decode). No lease
    /// stands for an encode side, so its word says nothing. A single
    /// request's lease goes out under any other side its host names, as
    /// [`Self::ended`] ends it under any.
    ///
    /// A pair's decode that stood chosen when its prefill's end was said
    /// left with that end ([`Placement::decode_again`], the order): its
    /// send then says nothing and the decode runs unbooked. A debug build
    /// stops on a decode's send said behind the end of both sides of a
    /// pair that asked its decode later.
    ///
    /// A placement that owes its send under no lease ([`InProcess::place`])
    /// counts it here, once, in every count of sends in force: under any
    /// side but an encode's, as a single request's lease goes out. One
    /// that followed its key's settled pin tells the session table its
    /// dispatch here, once, as its lease would.
    ///
    /// Hosts holding a standalone [`WorkerLoadGuard`] beside `Placement` under
    /// `sent.in_flight` acquire each guard through [`Self::guard`] (or
    /// [`Self::guard_ahead`] before calling `sent`) so the booking transfers
    /// into `worker.load()` atomically and preemption lookahead tracks every
    /// guard's lifetime.
    pub fn sent(&mut self, side: Side) {
        let Some(held) = self.held.guard_mut() else {
            self.encoders.send_said(side);
            return;
        };
        let pair = held.pairs();
        match side {
            Side::Encode => {}
            Side::Decode if pair => {
                debug_assert!(
                    !held.later_ended(),
                    "a pair's decode is sent behind the end of both its sides: where it stood \
                     chosen, its send or its second ask is said before the prefill's end"
                );
                held.dispatched_decode(Instant::now());
            }
            Side::Single | Side::Prefill | Side::Decode => held.dispatched(Instant::now()),
        }
    }

    /// Acquires a standalone [`WorkerLoadGuard`] for this single placement and
    /// records its dispatch (`Side::Single`) on the first guard.
    ///
    /// Hosts that dispatch through [`Placed::guard`](crate::tracking::Placed::guard)
    /// track guards automatically; hosts that hold their own
    /// [`WorkerLoadGuard`] beside `Placement` under
    /// [`StageRegistry::counting_worker_load`](crate::stages::StageRegistry::counting_worker_load)
    /// acquire each guard here (or via [`Self::guard_ahead`] before calling
    /// [`Self::sent`]) instead of constructing a raw [`WorkerLoadGuard`]
    /// separately. Creating the primary guard here transfers the booking's
    /// unsent `sent.in_flight` unit into `worker.load()` in one lock-free
    /// transaction so a concurrent load report, sweep, or batch refresh never
    /// counts both the guard and the unsent booking.
    ///
    /// Calling this again on an already-sent single placement acquires and
    /// registers an additional guard for `sent.in_flight` (e.g. a multi-guard
    /// batch) without repeating the dispatch. Host payloads attached via
    /// [`WorkerLoadGuard::keeping`] on the returned guard are preserved in
    /// [`WorkerLoadGuard::kept`] alongside any internal release hook.
    #[must_use = "dropping the returned guard releases the worker's in-flight load at once"]
    pub fn guard(&mut self, key: Option<&str>) -> WorkerLoadGuard {
        if self.decode.is_some() {
            return WorkerLoadGuard::with_key(Arc::clone(&self.worker), key);
        }
        let unsent = match self.held.guard() {
            Some(held) => held.is_unsent(),
            None => self.encoders.owes_send(),
        };
        let target = self.in_flight_target();
        if unsent {
            let booking = self.in_flight_booking_key();
            let (guard, _) = match booking
                .map(|(door, _)| door)
                .or_else(|| target.map(|(door, ..)| door))
            {
                Some(door) => door.pair_primary_guard(
                    booking.map(|(_, key)| key),
                    target.map(|(_, wr, _)| wr),
                    false,
                    || WorkerLoadGuard::with_key(Arc::clone(&self.worker), key),
                ),
                None => (
                    WorkerLoadGuard::with_key(Arc::clone(&self.worker), key),
                    None,
                ),
            };
            let hold = target.and_then(|(door, (worker, rank), lease)| {
                InProcess::primary_guard_added(door, worker, rank, lease)
            });
            self.sent(Side::Single);
            if let Some(hold) = hold {
                return guard.keeping_with_release(Box::new(hold));
            }
            if let Some((door, (worker, rank), _)) = target {
                return guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker, rank)));
            }
            return guard;
        }
        let guard = WorkerLoadGuard::with_key(Arc::clone(&self.worker), key);
        if let Some((door, (worker, rank), lease)) = target {
            if let Some(hold) = InProcess::in_flight_guard_added(door, worker, rank, lease) {
                return guard.keeping_with_release(Box::new(hold));
            }
            return guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker, rank)));
        }
        guard
    }

    /// Acquires a standalone [`WorkerLoadGuard`] for this single placement
    /// ahead of [`Self::sent`], atomically transferring the unsent booking's
    /// `sent.in_flight` unit into `worker.load()` in one lock-free transaction.
    ///
    /// If the returned guard drops while the placement is still unsent, its
    /// release moves the unit back to the booking in the same change as its
    /// load decrement. Once [`Self::sent`] runs, the guard's drop releases the
    /// worker's in-flight load and wakes any waiting tickets (or hands an
    /// evicted listing's room). On an already-sent single placement, behaves
    /// like [`Self::guard`] for an additional batch guard.
    #[must_use = "dropping the returned guard releases the worker's in-flight load at once"]
    pub fn guard_ahead(&self, key: Option<&str>) -> WorkerLoadGuard {
        if self.decode.is_some() {
            return WorkerLoadGuard::with_key(Arc::clone(&self.worker), key);
        }
        let unsent = match self.held.guard() {
            Some(held) => held.is_unsent(),
            None => self.encoders.owes_send(),
        };
        let target = self.in_flight_target();
        if !unsent {
            let guard = WorkerLoadGuard::with_key(Arc::clone(&self.worker), key);
            if let Some((door, (worker, rank), lease)) = target {
                if let Some(hold) = InProcess::in_flight_guard_added(door, worker, rank, lease) {
                    return guard.keeping_with_release(Box::new(hold));
                }
                return guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker, rank)));
            }
            return guard;
        }
        let booking = self.in_flight_booking_key();
        let door = booking
            .map(|(door, _)| door)
            .or_else(|| target.map(|(door, ..)| door));
        let (guard, paired) = match door {
            Some(door) => door.pair_primary_guard(
                booking.map(|(_, key)| key),
                target.map(|(_, wr, _)| wr),
                true,
                || WorkerLoadGuard::with_key(Arc::clone(&self.worker), key),
            ),
            None => (
                WorkerLoadGuard::with_key(Arc::clone(&self.worker), key),
                None,
            ),
        };
        let hold = target.and_then(|(door, (worker, rank), lease)| {
            InProcess::primary_guard_added(door, worker, rank, lease)
        });
        let has_hold = hold.is_some();
        let guard = match paired {
            Some(state) => {
                guard.keeping_with_release(Box::new(AheadGuard::new(state, target, has_hold)))
            }
            None => match target {
                Some((door, (worker, rank), _)) if !has_hold => {
                    guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker, rank)))
                }
                _ => guard,
            },
        };
        match hold {
            Some(hold) => guard.keeping_with_release(Box::new(hold)),
            None => guard,
        }
    }

    /// One side of the request ended with `outcome`
    /// ([`DecisionGuard::completed`]). The placement writes into it the
    /// side and the worker that served, whatever its host wrote there: the
    /// worker of the target taken, or that target's decode worker for a
    /// pair's decode side. No lease stands for an encode side, so its end
    /// says nothing, as its send says nothing: it ends no side of the
    /// request.
    ///
    /// A placement the host's own engine made of a request its controller
    /// was to place (`Asked::place`) tells that controller the end too,
    /// once a side and whether or not a lease stands: a completion under an
    /// id of the host's own, which waits for nothing and may be dropped.
    ///
    /// An end said of a side whose send was never said says the send
    /// first, at the same instant: the stages hear a request's events in
    /// their order, and one that times a request from its dispatch reads a
    /// span of zero for it. A placement that owes its send under no lease
    /// ([`InProcess::place`]) counts a send never said the same way, or
    /// tells it to the session table, and owes nothing from here.
    pub fn ended(&mut self, side: Side, outcome: Outcome) {
        self.end(side, outcome, Instant::now);
    }

    /// One side of the request ended with the `outcome` a handle on that
    /// side's end reported at `at` ([`SideEnd`](super::SideEnd)):
    /// [`Self::ended`], with one thing more written into the outcome,
    /// whatever the handle's holder wrote there: the span from the side's
    /// dispatch to `at`, as an end with no outcome states the span to its
    /// side's drop. Zero for a side whose send was never said. The
    /// in-process engine reads no instant of a word, so `at` reaches a
    /// stage through that span alone.
    pub(super) fn reported(&mut self, side: Side, outcome: Outcome, at: Instant) {
        let Some(held) = self.held.guard() else {
            // No lease times the side: its controller is told the outcome
            // as the handle's holder wrote it, and a send the placement
            // owes is counted ahead of its end.
            self.encoders.riders_end(side, Some(&outcome), || at);
            return;
        };
        let outcome = Outcome {
            duration_micros: held.since_sent(side, at),
            ..outcome
        };
        self.end(side, outcome, || at);
    }

    /// The one way an outcome reaches the lease: [`Self::ended`] and
    /// [`Self::reported`] by it. The clock is asked for `at` where the end
    /// is said, and not for an end that says nothing.
    fn end(&mut self, side: Side, outcome: Outcome, at: impl FnOnce() -> Instant + Copy) {
        // A placement the host's own engine made under a controller tells
        // that controller the end too, whether or not a lease stands. The
        // tell reads a copy made behind its test, with no served worker:
        // it names the controller's row. So the outcome of a placement that
        // tells nothing is written out once, for its lease's word, as it
        // was, and what its host wrote as the served worker is read nowhere.
        // A send the placement owes under no lease rides the same pointer
        // and hears the end by the same call.
        #[cfg(feature = "follower")]
        if self.encoders.rides() {
            let told = Outcome {
                side,
                served: WorkerId(0),
                ..outcome
            };
            self.encoders.riders_end(side, Some(&told), at);
        }
        let Some(held) = self.held.guard_mut() else {
            // No lease. Where no tell's test stands, the end of a send the
            // placement owes is said here.
            #[cfg(not(feature = "follower"))]
            self.encoders.riders_end(side, None, at);
            return;
        };
        let target = *held.target();
        let served = match (side, target.pair) {
            (Side::Encode, _) => return,
            (Side::Decode, Some(pair)) => pair.decode_id,
            _ => target.id,
        };
        let outcome = Outcome {
            side,
            served,
            ..outcome
        };
        held.completed(&outcome, at());
    }
}

#[cfg(test)]
#[path = "../../tests/unit/tracking/placement/tests.rs"]
mod tests;
