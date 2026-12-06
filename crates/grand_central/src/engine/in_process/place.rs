//! One call for one request ([`InProcess::place`]): what a caller states
//! of the request, the request's facts made of that in one place, and the
//! worker the request goes to.
//!
//! A caller fills a [`PlaceRequest`] from what it already holds: the model,
//! its worker lists, the prompt, the headers. It names no policy, derives
//! nothing and looks inside no decision. The engine makes the request of it
//! ([`Made`]), under the document that decides:
//!
//! - the routing value and the client's value come from the sources the
//!   document's binding names, read in the caller's headers and in the
//!   request's own id ([`AppliedSpec::key_sources_for`]), with where the
//!   value stands on the hash ring the caller lends
//!   ([`PlaceRequest::ring`]). Under a document a binding of which matches
//!   by a fact of the request, the binding is the request's own, found by
//!   what a match reads of it ahead of its keys
//!   ([`AppliedSpec::key_sources_of`]);
//! - the seed is one no other request of the thread was given
//!   ([`fresh_seed`]);
//! - the prompt's blocks are hashed under its cache partition, at the first
//!   making, or where the lookup of the request's holders reads the list
//!   when no stage reads it itself ([`Made::hashed_whole`]), and never for
//!   a request a place answers ([`RequestMaker::plain`]): such a request is
//!   not made at all. Nor are they hashed for a pair each side of which is
//!   decided inside a token tree its host lends ([`pair::ask`]).
//!
//! A plain request of a place whose whole decision reads of a request its
//! seed and the instant alone is not made either. That decision runs over
//! the request's bare facts ([`Made::bare`]), under a seed drawn as a
//! making draws it.
//!
//! What a binding's match reads of a request is stated in one more place,
//! with no request made ([`Made::matched`]). A request that names its
//! profile, under a document where no one binding answers for its model,
//! has its binding found by those facts ahead of its decision
//! ([`InProcess::place_overriding`]). A debug build asserts at each making
//! that those facts and the facts made find one binding
//! ([`Made::found_alike`]).
//!
//! One thing of the request the engine does not make: the prompt's entry in
//! a tree or a placement map its caller lends. The caller names it
//! ([`Prompt::entry`]), by its own rule for a cache partition, and a
//! decision that reads the tree or the map asks it. That decision stores
//! the prompt there for the first of its targets this call can send to
//! ([`RequestMaker::sends_to`]), and for none where it can send to none.
//!
//! The engine then decides, and takes the first target of the decision that
//! can be sent to: ready ([`ready`]), and admitted by its route's own rule
//! ([`PlaceRequest::admits`]). Where no target of a decision can be sent
//! to, the engine decides again with the workers it could not send to
//! excluded, three decisions a call ([`ASKS`]), and one more behind a
//! first decision that named fewer than four workers, a ring's first or
//! those a rank left in front ([`Call::alone`]). Behind the first decision
//! none of whose targets can be sent to, the later decisions of a request
//! that states a rule are held to the workers the rule takes
//! ([`hold_to_rule`]): those of a single request's list, and those of each
//! of a pair's two, whatever kept its targets from being sent to, and
//! where a pair's first decision shed the request as saturated. Under a
//! picker that takes turns, a single request whose rule refuses a worker
//! of its list and takes another is held so ahead of its first decision,
//! but for one exception named there ([`ruled`]): its
//! turn goes among the workers the rule takes, and it takes no turn of
//! the whole list. The
//! caller is answered a [`Placement`], which it keeps with the request, or
//! the reason there is none ([`Unplaced`]).
//!
//! A single request that names its worker, under a document whose binding
//! says which header names it, is held to that one worker and goes to no
//! other ([`target`]). A pair that names its worker is held so on each
//! side whose profile is the hash ring keyed by no prefix. Where its
//! prefill's is another, each decision counts the decode's number behind
//! the prefill it picks.
//!
//! A request with a pair's two lists is placed a target at a time over both
//! its workers ([`pair`]). Its later decisions are held to the workers the
//! rule takes on each list, as a single request's are to those of its one.
//!
//! A request with an encode request's three lists is placed the same way:
//! a decision names its pair and each item's encoder, and the request is
//! placed where its pair's two workers and every encoder can be sent to
//! ([`encode`]), three decisions a call at most. Its later decisions are
//! held to the workers the rule takes on each of its pair's two lists, as
//! a pair's are, with the items it carries or with none.
//!
//! A pair's decode decided again behind its prefill is placed by the same
//! read of a worker, over the decodes that decision names
//! ([`decode_again`]). Its caller states the request again, and the
//! request is made of that anew: its routing value derived and its prompt's
//! blocks hashed a second time.
//!
//! A host that runs under a controller asks the controller for a single
//! request's worker, for a pair's and for an encode request's over its
//! link, in two halves around the wait (`InProcess::place_asked`, under
//! the feature `follower`), and this call decides the request where the
//! controller gives no answer. Such a host places by one call whether it
//! holds an answer or none ([`InProcess::place_by`]), which every build of
//! this engine declares.

#[cfg(feature = "follower")]
mod asked;
mod decode_again;
mod encode;
pub(crate) mod issued;
mod overriding;
mod pair;
pub(crate) mod target;

use std::{
    any::Any,
    cell::{Cell, OnceCell, RefCell},
    fmt,
    future::Future,
    num::NonZeroU16,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::Arc,
    time::Instant,
};
#[cfg(not(feature = "follower"))]
use std::{convert::Infallible, marker::PhantomData};

use smg_worker::{identity::basic::Worker, registry::Generation, runtime::RoutingState};

#[cfg(feature = "follower")]
pub use self::asked::{Asked, DecodeAsked};
use self::issued::IssuedSession;
pub use self::pair::RuleCell;
use super::{
    document::SingleFirst,
    encode::{splits, EncodeLists},
    single::Ahead,
    InProcess, LendsLists, Loaded, WorkerLists,
};
use crate::{
    document::{
        spec::{
            routing_key::{issued_under, KeptName, SourceRead},
            AppliedSpec, DecodePick,
        },
        DerivedKey, DerivedKeys, KeySource, KeySources,
    },
    engine::{
        decision::{
            Decision, LimitAmount, PairSide, Pick, ShedReason, Target, ADMISSION, ADMISSION_CLOSED,
            ADMISSION_LIMIT, ADMITS, BINDING, BUDGET, ENCODE_ITEMS, MAX_TARGETS, PROFILE_OVERRIDE,
            TARGET_WORKER,
        },
        decision_engine::{
            AlonePick, DecideOutcome, DecisionRefused, Plain, Request, RequestMaker, TextKey,
            TokenKey,
        },
        demands::Demands,
        framework::{admission::FIRST, AloneAsks, EncodeItems},
        in_process::lists::LentList,
        prompt_hashes::{
            prompt_bytes_of, prompt_chars_of, prompt_tokens_of, HashSeeds, PromptHashes,
        },
        records::{worker_id, worker_rank},
        view::{
            Constraints, Header, Identity, MediaCounts, Phase, RequestFacts, WireModes, WorkerId,
        },
    },
    fresh_seed,
    policies::{
        consistent_hashing::{Head, LentRing},
        prefix_hash::HeadRule,
    },
    store::GatewayId,
    tracking::{
        lease::ReleaseReason,
        placement::{Followed, Unleased},
        rank_credit::SendSize,
        DecisionGuard, Encoders, Placement,
    },
};

/// A request's headers, as its caller holds them.
///
/// The engine reads the headers the document names: the sources of a
/// request's routing value and of its client's value, the header a
/// request names its worker by, and the headers its view shows a stage
/// ([`AppliedSpec::view_headers`]). It reads two more where the request's
/// host names them: one for the id a kept decision is found by
/// ([`PlaceRequest::explain_id_header`]), and one for the profile a
/// request names, by the host's own call ([`InProcess::named_profile`]).
/// It reads no other.
pub trait HeaderRead {
    /// The value of the header `name`, where the request carries it. `name`
    /// is lowercase, as a document writes it.
    fn header(&self, name: &str) -> Option<&[u8]>;

    /// [`Self::header`] by a name parsed ahead. The engine parses a
    /// document's names once, where the document is applied, and asks for
    /// each header here: a reader that finds a header by a parsed name
    /// parses none at a request. A reader that does not provide this is
    /// asked by the name's text, the lowercase name [`Self::header`] is
    /// handed. A name that is no HTTP header name is asked of
    /// [`Self::header`], as the document writes it.
    fn header_by(&self, name: &http::HeaderName) -> Option<&[u8]> {
        self.header(name.as_str())
    }
}

/// A request that carries no header.
impl HeaderRead for () {
    fn header(&self, _: &str) -> Option<&[u8]> {
        None
    }

    fn header_by(&self, _: &http::HeaderName) -> Option<&[u8]> {
        None
    }
}

/// Headers as pairs of a lowercase name and a value. Where a name stands
/// twice, the first pair is the header.
impl<const N: usize> HeaderRead for [(&str, &str); N] {
    fn header(&self, name: &str) -> Option<&[u8]> {
        let (_, value) = self.iter().find(|(held, _)| *held == name)?;
        Some(value.as_bytes())
    }
}

/// A request's headers as an HTTP server holds them. The map keeps its
/// names lowercase, and where a name stands twice the first value is the
/// header. A value that is not text is handed as its bytes: a source that
/// reads it passes it over.
impl HeaderRead for http::HeaderMap {
    fn header(&self, name: &str) -> Option<&[u8]> {
        self.get(name).map(http::HeaderValue::as_bytes)
    }

    fn header_by(&self, name: &http::HeaderName) -> Option<&[u8]> {
        self.get(name).map(http::HeaderValue::as_bytes)
    }
}

/// A request's headers as the engine's own call reads them for the names
/// its document writes: by the name the document keeps parsed
/// ([`HeaderRead::header_by`]), and by its text where the document keeps
/// none.
///
/// An issued id's source is such a name and no header's
/// ([`ISSUED_SESSION`](crate::document::ISSUED_SESSION)). Under it the
/// reader asks the value the request's host lends
/// ([`PlaceRequest::issued_session`]), and the headers are asked nothing.
/// A request that is lent none holds no value there.
#[derive(Clone, Copy)]
struct ByKeptName<'a>(&'a dyn HeaderRead, Option<&'a IssuedSession<'a>>);

impl<'a> ByKeptName<'a> {
    /// The reader of `request`: its headers, and the value its host lends
    /// it for an issued id.
    const fn of(request: &PlaceRequest<'a>) -> Self {
        Self(request.headers, request.issued_session)
    }
}

impl<'a> SourceRead<'a> for ByKeptName<'a> {
    fn by_name(&self, name: &str) -> Option<&'a [u8]> {
        match issued_under(name) {
            Some(under) => self.1?.asked(under),
            None => self.0.header(name),
        }
    }

    fn by_parsed(&self, name: &http::HeaderName) -> Option<&'a [u8]> {
        self.0.header_by(name)
    }
}

/// A request's headers as a view's walk reads them: the headers alone, by
/// the name the document keeps parsed and by its text where it keeps none.
/// A view lists headers, and no name of it is an issued id's source: this
/// read tests no name for one and holds no lent value.
impl<'a> SourceRead<'a> for &'a dyn HeaderRead {
    fn by_name(&self, name: &str) -> Option<&'a [u8]> {
        self.header(name)
    }

    fn by_parsed(&self, name: &http::HeaderName) -> Option<&'a [u8]> {
        self.header_by(name)
    }
}

/// The headers of `spec`'s view that a request carries, each named by its
/// place in the view's list: what `own` answers for a header's name, and
/// else the header's value where it is text. A value that is not text is
/// passed over. A view lists 256 names at most: the range ends where
/// they do.
#[inline]
fn shown<'a>(
    spec: &AppliedSpec,
    read: &'a dyn HeaderRead,
    own: impl Fn(&str) -> Option<&'a str>,
) -> Vec<Header<'a>> {
    let stated = |((name, kept), at): ((&str, &KeptName), u8)| {
        let value = match own(name) {
            Some(text) => text,
            None => std::str::from_utf8(kept.read(name, &read)?).ok()?,
        };
        Some(Header { name: at, value })
    };
    let listed = spec.view_headers_kept().zip(0..=u8::MAX);
    listed.filter_map(stated).collect()
}

/// A prompt's entry in a tree its caller lends, as the caller names it: the
/// one question a decision asks where it reads the caller's token tree
/// ([`CacheIndexes::token_tree`]), and the one it asks where it reads the
/// caller's string tree ([`CacheIndexes::string_tree`]). A caller of
/// [`InProcess::place`] answers them for its request
/// ([`Prompt::entry`]), as a maker written by hand answers
/// [`RequestMaker::token_key`] and [`RequestMaker::text_key`].
///
/// A caller that keeps no string tree answers the first alone. Under a hash
/// index a decision asks the first for the prompt's entry in the caller's
/// placement map ([`CacheIndexes::placement_map`]).
///
/// [`CacheIndexes::token_tree`]: crate::engine::CacheIndexes::token_tree
/// [`CacheIndexes::string_tree`]: crate::engine::CacheIndexes::string_tree
/// [`CacheIndexes::placement_map`]: crate::engine::CacheIndexes::placement_map
pub trait PromptEntry {
    /// The entry by token ids for a tree whose page is `page` tokens
    /// ([`TokenKey`]): `None` where the caller holds no token ids of the
    /// prompt. The marker of a cache partition fills whole pages, which is
    /// why the page is asked with. A placement map is asked for at a page
    /// of one token: its marker is the partition's two ids.
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>>;

    /// The entry by text for the caller's string tree ([`TextKey`]):
    /// `None`, the default, where the caller holds the prompt's token ids
    /// or no text of it, or lends no string tree.
    fn text_key(&self) -> Option<TextKey<'_>> {
        None
    }
}

/// A request's prompt, as its caller holds it: what the stages that place a
/// prompt on the worker that holds its beginning read.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct Prompt<'a> {
    /// The prompt's token ids, where the caller tokenized it.
    pub tokens: Option<&'a [u32]>,
    /// The prompt's text, where the caller holds no token ids. Token ids
    /// win where both are stated.
    pub text: Option<&'a str>,
    /// The two seeds of the prompt's cache partition, and
    /// [`HashSeeds::PLAIN`] for a request with none. The caller's own rule
    /// keeps two partitions apart.
    pub seeds: HashSeeds,
    /// The prompt's entry in the tree the caller lends: its token tree
    /// ([`CacheIndexes::token_tree`]), or its string tree for a prompt it
    /// holds as text ([`CacheIndexes::string_tree`]). The caller's own
    /// rule names it as the seeds are: the same cache partition, for a
    /// tree's lookup. `None` from a caller that lends no tree: under a
    /// tree index a request that is named its rows is then named by
    /// nothing but its model's index of cache events. One
    /// entry answers for every tree the request is decided in, a pair's
    /// two sides too when a pair reads one: the token tree's page is that
    /// question's argument. Under a hash index the same entry is the
    /// prompt's in the placement map the caller lends
    /// ([`CacheIndexes::placement_map`]), asked for by token ids at a page
    /// of one token: a request with no entry is then named nobody.
    ///
    /// It is asked once by each decision of the call that reads the tree
    /// or the map, and never where no stage of the request's place reads
    /// it. The tree or the map then stores the prompt for the worker the
    /// call can send to: the first target of that decision that is ready
    /// and that the route's rule admits ([`PlaceRequest::admits`]), and no
    /// worker where no target is.
    ///
    /// The object is borrowed as its caller holds it and is not asked to
    /// be [`Sync`], so a prompt is neither [`Send`] nor [`Sync`], whether
    /// it states an entry or not: its caller makes it with the request,
    /// between two awaits.
    ///
    /// [`CacheIndexes::token_tree`]: crate::engine::CacheIndexes::token_tree
    /// [`CacheIndexes::string_tree`]: crate::engine::CacheIndexes::string_tree
    /// [`CacheIndexes::placement_map`]: crate::engine::CacheIndexes::placement_map
    pub entry: Option<&'a dyn PromptEntry>,
}

impl Prompt<'_> {
    /// A request that states no prompt. Code outside this crate starts
    /// here and assigns what its request states: the record gains fields,
    /// so no literal of it builds there.
    pub const NONE: Self = Self {
        tokens: None,
        text: None,
        seeds: HashSeeds::PLAIN,
        entry: None,
    };
}

/// Sizes alone: a client's tokens and text reach no log line.
impl fmt::Debug for Prompt<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Prompt")
            .field("tokens", &self.tokens.map(<[u32]>::len))
            .field("text", &self.text.map(str::len))
            .field("seeds", &self.seeds)
            .field("entry", &self.entry.is_some())
            .finish()
    }
}

/// A route's own rule for a worker: whether the worker can take the
/// request, by what the route alone knows of the two
/// ([`PlaceRequest::admits`]).
pub type WorkerRule<'a> = &'a dyn Fn(&dyn Worker) -> bool;

/// What a caller states of one request.
///
/// Every field is the caller's own reading of its request. A caller starts
/// from [`PlaceRequest::of`], which states nothing else, and assigns the
/// fields it holds: `request.streaming = true; request.tried = &tried;`.
/// The record gains fields, so no literal of it builds outside this crate.
///
/// A request is not [`Send`]: its headers, its route's rule and its
/// prompt's entry in a lent tree or placement map are borrowed as their
/// caller holds them, and none is asked to be [`Sync`]. A caller makes one
/// for each call, between two awaits.
#[non_exhaustive]
pub struct PlaceRequest<'a> {
    /// The model the request is for, as its caller resolved it.
    pub model: &'a str,
    /// The workers the request may be sent to, as the caller holds them
    /// for this request: one list, a pair's two with their pair classes,
    /// or an encode request's three.
    pub lists: WorkerLists<'a>,
    /// The request's prompt.
    pub prompt: Prompt<'a>,
    /// The request's headers.
    pub headers: &'a dyn HeaderRead,
    /// The request's own id, where it has one: a source of its routing
    /// value where the document names it, and what a decision the engine
    /// kept of the request is found by ([`InProcess::explained`]). A
    /// request with none is found by its `explain_id`, or else by the
    /// header its `explain_id_header` names, and is not kept where it
    /// states none of the three.
    pub request_id: Option<&'a str>,
    /// The id a decision the engine kept of the request is found by where
    /// the request states no id of its own: its host's name for it. It is
    /// no source of a routing value and no lease holds it. The engine
    /// reads it under a document that keeps a sample, and nowhere else.
    pub explain_id: Option<&'a str>,
    /// The name of the header that holds its host's id of the request,
    /// lowercase: for a host that holds that id among the request's
    /// headers and states no `explain_id`, which wins. Under a document
    /// that keeps a sample the engine reads the header's value off
    /// `headers`, for a request that states no id of its own. Under a
    /// document that keeps none, no request pays a read for it.
    pub explain_id_header: Option<&'a str>,
    /// The value a host that issues session ids lends the request
    /// ([`IssuedSession`]). The engine asks it for an id at one place
    /// alone: where the request's binding says `issue_session_id` and no
    /// source of its key holds a value. The id is then the request's
    /// routing key. `None` lends none: there the request is issued no id
    /// and stays keyless, as under a rule that issues none.
    pub issued_session: Option<&'a IssuedSession<'a>>,
    /// The tenant the request is of.
    pub tenant: Option<&'a str>,
    /// The fingerprint of the request's tenant
    /// ([`fingerprint`](crate::engine::fingerprint) of its id), for a host
    /// that hands the engine no text of the tenant. Zero states none, and
    /// `tenant` wins where both are stated.
    pub tenant_hash: u64,
    /// The request's priority band.
    pub priority: i32,
    /// Whether the answer is streamed.
    pub streaming: bool,
    /// The most tokens the answer may hold. Zero states none.
    pub max_output_tokens: u32,
    /// The size in tokens of the request's body, every prompt of it, as
    /// its host states it apart from the prompt
    /// ([`Stated::sized`](crate::tracking::Stated::sized)). Zero states
    /// none. An admission's limit of tokens charges it, and charges a
    /// request that states none no token. Nothing else reads it: the
    /// stages, a binding's match and a send's count read the size of the
    /// prompt itself ([`RequestFacts::prompt_size`]), which this word does
    /// not change.
    pub body_tokens: u32,
    /// The media the request carries, by count.
    pub media: MediaCounts,
    /// What the request demands of the worker that takes it.
    pub demands: Demands,
    /// The items of an encode request, which hands its three lists
    /// ([`WorkerLists::Encode`]), and `None` for every other. Three lists
    /// with `None` are placed as their pair. The call lends the items the
    /// ring this request states ([`Self::ring`]): a ring written into the
    /// items themselves ([`EncodeItems::ring`]) is not read.
    pub encode: Option<EncodeItems<'a>>,
    /// The retry number, `0` for the first attempt. It is stated and not
    /// counted: a failed attempt of a pair names two workers as tried.
    pub attempt: u8,
    /// The workers the request's failed attempts were sent to, a pair's
    /// two sides each by its own id.
    pub tried: &'a [WorkerId],
    /// The time left for the decision, in microseconds. Zero leaves it
    /// unbounded. A single request's first decision is given all of it,
    /// and each later one what its call has left: the call reads the
    /// clock once ahead of its first decision, for a request that states
    /// a budget and for no other. Under a picker that takes turns, where
    /// the call asks the rule of a single request that names no worker
    /// of its list ahead of that decision ([`Self::admits`]), the clock
    /// is read ahead of those calls, and the first decision is given what
    /// they left. A later decision is given the budget less the time
    /// since that read, the time of a pick's rule call among it. The
    /// rule's calls for a request that names its worker come ahead of
    /// the read. A pair's call and an encode request's count as a single
    /// request's does: the first decision is given all of it, and each
    /// later one what the call has left. Where the rule of such a request
    /// is asked of its pair's two lists ahead of that decision, the clock
    /// is read ahead of those calls too. A call with none left when a
    /// decision is due makes none: its request is shed under `budget`,
    /// on no side. So is one whose first decision said the wait for a
    /// prefill's room ([`Unplaced::PrefillsFull`]), once its rule was
    /// asked: it does not wait. Where the decision due is the one held
    /// to the prefills of a rule that takes no decode, the call answers
    /// the rule's own shed.
    pub budget_micros: u32,
    /// Whether the request's host asks it again at one [`Self::attempt`]
    /// with no [`Self::ticket`], as behind a wait of its own for a
    /// prefill's room: the engine then charges no limit, judges and
    /// counts the request against no admission, and holds it nowhere.
    pub asked_again: bool,
    /// Whether the caller asks a pair's decode again behind its prefill's
    /// answer. Where the document picks the decode after the prefill, such
    /// a request's first decision books the prefill alone. A caller that
    /// sends both sides at once states nothing here and keeps one decision
    /// under every document. The word is a pair's: over one list, or over
    /// none, it asks nothing. The request made states no later decode
    /// then, and a first attempt that carries it is plain still. An
    /// encode request whose decode is held to the workers that take images
    /// ([`EncodeItems::decode_images`], or references beside an image or a
    /// video) books its decode with its prefill whatever it states here: a
    /// decode asked again reads no image fact. So does one with items
    /// that demands vision or a way of processing its references
    /// ([`Self::demands`]): its encoders meet that part of the demand, and
    /// a decode asked again would hold the decode to it. So does a pair
    /// that names its decode, on both sides or on the decode's alone: a
    /// decode asked again would be picked by the pair's routing value.
    pub decode_again: bool,
    /// Whether the caller counts this request on the decode its first
    /// decision named while it asks that decode again: one of that
    /// decode's requests in flight, as a guard the caller holds on that
    /// decode across the call counts it. The decode asked again then reads
    /// that decode with one request less in flight
    /// ([`Constraints::counted_on_decode`]), and every other decode as it
    /// stands. That decode is the worker of its id in the list handed at
    /// this call, and its count of session keys is read as the worker
    /// states it. Where a stage reads the count of the request's key on a
    /// worker, that decode is read with one of the key's requests less
    /// too, where the call reads the key the first decision read: the
    /// caller's guard counts the request under that key. A caller whose
    /// guard counts under another key, as under its route's own where the
    /// first decision named none, hands that guard to the answer's call:
    /// the key is then the guard's
    /// ([`Placed::decode_again`](crate::tracking::Placed::decode_again)).
    /// A call that reads
    /// another key takes the request off no count of it, and names that
    /// key for the caller's guard
    /// ([`Placement::decode_again_keyed`](crate::tracking::Placement::decode_again_keyed)).
    /// The caller puts its guard under that key, raised before the count
    /// of the key it held is lowered, where the decode stands and where it
    /// moved. A caller that states nothing here is read as it counts:
    /// a request it counted on that decode stands among that decode's
    /// requests. A first decision reads nothing here.
    pub counted_on_decode: bool,
    /// The hash ring the caller keeps of the model's workers, lent to the
    /// request's decision ([`LentRing`]): one ring for a pair's two lists,
    /// and no part of a list. Under a document whose ring stage places a
    /// routing value by its own text, the value goes to the worker this
    /// ring's walk reaches, where the caller's own ring policy puts it:
    /// the engine reads the value's place on the ring with the request's
    /// keys. Under the prefix form of the ring stage the engine asks the
    /// ring where each head of the request stands
    /// ([`LentRing::head_position`]). A ring that answers nothing for a
    /// head is asked about no further head and is not lent, and neither
    /// is a ring to a request that has no head. A pair whose two sides
    /// read the ring by two words is asked for each side's own places: a
    /// key's own place for one side and its heads' for the other, or the
    /// heads two rules cut. Its ring stays lent while either side has a
    /// place, and a side the ring places nothing for goes by its stage's
    /// own ring. Under any other document the ring is asked nothing.
    /// `None` from a caller that keeps no ring: the stage places by its
    /// own.
    ///
    /// An encode request's items are lent this ring too
    /// ([`EncodeItems::ring`]). An item that carries its text goes to the
    /// encoder the ring's walk reaches from where that text stands, where
    /// the caller's own ring policy puts an item. The encode profile's
    /// word alone says whether the ring is asked for an item and by which
    /// of its two questions: a request whose own profile reads no ring
    /// lends its items one all the same.
    pub ring: Option<&'a dyn LentRing>,
    /// The route's own rule for a worker its request may be sent to, and
    /// `None` for a route that has none. It is asked of the workers the
    /// engine picked: under a picker that keeps no order, a request whose
    /// first pick it admits pays one call of it, and a pair's request one
    /// for each of its two workers. A
    /// request whose decision stores where its prompt went, in a tree or
    /// a placement map its caller lends ([`Prompt::entry`]) or in the
    /// record of sent prefixes a `cache_aware` profile keeps, has the rule
    /// asked inside that decision, ahead of the write, so the prompt is
    /// stored for a worker the rule takes. The pick takes that answer and
    /// asks the rule of that worker no second time. A rule asked there
    /// runs inside a decision: it asks the engine nothing, and where it
    /// panics the prompt is stored for no worker and the panic reaches the
    /// caller behind the decision.
    /// Behind the first decision none of whose picks can be sent to,
    /// whether it refused them or they were not ready, it is asked of
    /// every worker of the list, once a call, and the call decides again
    /// among the workers it takes ([`InProcess::place`]): those of a
    /// single request's list, and those of each of a pair's two, among the
    /// places its caller states for that side. Under the crate's own
    /// `passthrough`, which picks in the list's order, a single request
    /// whose one pick the rule refuses is not decided again: the rule is
    /// asked on of the list in that order, of a worker ready or not, and
    /// the first worker it takes that is eligible is the request's. It
    /// is asked of no worker behind that one, and of each worker once.
    /// A document that keeps a sample of its decisions or takes a word on
    /// a lease, a host's own picker and a call that holds places already
    /// decide again, as above.
    /// A first call may ask the
    /// rule of any worker
    /// of its lists, picked or not. A pick it is asked of is ready. A
    /// worker of a list it is asked of may not be: it answers for a worker
    /// in any state. No request is sent to a worker it refuses when it is
    /// asked of that worker as a pick, whatever it said of the worker
    /// before. A rule that holds for every request of a route belongs to
    /// the list its caller hands.
    ///
    /// Under a profile whose picker takes turns
    /// ([`Picker::takes_turns`](crate::engine::Picker::takes_turns)), the
    /// rule of a single request that names no worker is asked of every
    /// worker of its list ahead of the call's first decision, on the
    /// request's wire or off it, and of its pick behind that. Where it
    /// refuses a worker and takes another, every decision of the call is
    /// held to the workers it takes: the request's turn goes among them,
    /// and it takes no turn of the whole list. Where a request with no
    /// rule is one pick, such a request is one pick among those workers
    /// under the crate's own `round-robin`: each of them is read once,
    /// and no whole decision is made for it. Over a list every worker
    /// of which publishes its state available, none of them is read
    /// where the rule takes a third of the list's workers or more.
    /// A retry, a request that
    /// states a demand, and every such request under a host's own picker
    /// are decided whole among them. Where it takes every
    /// worker, the request takes its list's turn, and the rule is asked
    /// of the list a second time behind a first decision none of whose
    /// picks can be sent to. Where it takes none, the request is shed
    /// ahead of a decision, under the rule's name. A request whose
    /// demands no worker of the list meets is the exception: its first
    /// decision refuses it by its own word, as it refuses one with no
    /// rule. The time those calls take is counted in the request's
    /// budget ([`Self::budget_micros`]). A request of a model whose first
    /// binding asks a fact of the request is not held so, whatever its
    /// picker: its rule is asked of its picks.
    ///
    /// Where a picker that may decide a side of its pair takes turns,
    /// the rule of a pair or of an encode request that names no worker
    /// is asked of both of the pair's lists ahead of the call's first
    /// decision. Such a picker is either picker of a pair binding the
    /// model's requests can take, or of that binding's canary. The rule
    /// is asked of every prefill and then of every decode,
    /// among the places the caller states for each, ready or not, and of
    /// each pick's two workers behind that. A list of which it refuses a
    /// worker and takes another is decided among the workers it takes, at
    /// every decision of the call: the request's turn of that list goes
    /// among them. A list of which it refuses no worker takes the turn a
    /// request with no rule takes. Where it takes a worker of each list,
    /// a first decision that sheds the request or says its wait answers
    /// the call: it judged the rule's workers alone, and the rule is
    /// asked no second time. Behind a first decision none of whose picks
    /// can be sent to, the rule is asked a second time, of the workers it
    /// took.
    /// Where it takes no worker of a list, or no prefill that pairs with
    /// a decode, nothing is held and no request is shed ahead: the first
    /// decision is made over the lists whole, and the rule is asked of
    /// both lists again behind it. That first decision takes no turn of
    /// a list: under the crate's own `round-robin` its picks turn a
    /// rotation of such requests' own. The time those calls take is the
    /// request's: the call's clock is read ahead of the first of them,
    /// and each decision is given what the call has left of the budget
    /// ([`Self::budget_micros`]).
    ///
    /// For a single request that names its
    /// worker ([`InProcess::place`]) it is asked ahead of the call's
    /// decision too, of each available worker the request's number counts.
    /// For a pair that names its worker it is asked there too, in each
    /// list's order, of workers that meet the request's hard demands at
    /// places the caller states for the list and does not mask. Where the
    /// prefill's side reads the name, they are the available workers of
    /// the two lists and, where the rule takes no available decode under
    /// a binding that steers a pool all over its thresholds, the decodes
    /// that pass every veto but the overload one. Where the decode's side
    /// alone reads the name, they are the available decodes, and the
    /// available prefills as far as the first that opens the pair: the
    /// rule is asked of no prefill behind that one. Where none of them
    /// opens it, under a profile that places among prefills over their
    /// thresholds, the prefills that pass every veto but the overload one
    /// are asked so too, an available one a second time. Where a prefill
    /// opens the pair, the rule is then asked of every prefill at the
    /// places the caller states, ready or not. Where the rule alone
    /// leaves a pair no prefill to count, or none that opens it, the
    /// first decision of its call takes no turn of a list either. A
    /// decision behind it is made among the rule's workers: where it
    /// places the pair, it takes the turn any decision takes.
    ///
    /// Where a pair's decode is decided again on its decode side
    /// ([`PlacementSide::decode_again`](crate::tracking::PlacementSide::decode_again)),
    /// the rule is asked of that decision's picks and of no other worker,
    /// under the lock the pair's two sides share. It must leave both sides
    /// alone: the send or the drop of one, from inside the rule, waits on
    /// that lock and never returns. That decision asks the request's
    /// headers, its ring, its lists' admission and their workers' own calls
    /// under the same lock, and each is held to the same.
    ///
    /// A rule that takes something of a worker on a yes is sound only
    /// where a pair's decode is decided again, which asks it of picks
    /// alone, best first, and of none behind the first it admits: at a
    /// first placement a rule answers by reading alone, because a request
    /// that names its worker asks it of workers the request is never sent
    /// to.
    ///
    /// For an encode request the rule is its pair's: it is asked of the
    /// pair's two workers and of the pair's two lists, and of no encoder.
    pub admits: Option<WorkerRule<'a>>,
    /// The cell the host keeps beside [`Self::admits`], where that rule
    /// answers of a worker's construction alone ([`RuleCell`]). The
    /// engine keeps in it the places of a pair's two lists the rule
    /// takes, and asks the rule of neither list ahead again while the
    /// cell stands. The promise is the host's, and the cell's text states
    /// it: one rule a cell, over the lists of one generation. `None` asks
    /// the rule ahead at every request. A request that states no rule, a
    /// single request and one that names its worker read no cell.
    pub admits_kept: Option<&'a RuleCell>,
    /// The ticket the request waited on, where an admission held it
    /// ([`Unplaced::Held`]) and its turn came ([`InProcess::turn`]): the
    /// request is placed again by the same call, with its ticket. `None`
    /// for a request no admission held. A host states the wait left to
    /// the ticket, not the wait it was issued
    /// ([`RequestHold::stated`](super::request_hold::RequestHold::stated)).
    pub ticket: Option<Ticket>,
    /// The cell the host lends for the amount that a limit's refusal of
    /// the request's placing call names ([`Self::refusal_amount`]). The
    /// call writes there at such a refusal alone, so a request that no
    /// limit refuses pays nothing for it. `None`, as a request is made:
    /// the call then writes the amount nowhere, and the host reads none.
    pub refusal_amount_kept: Option<&'a Cell<Option<LimitAmount>>>,
}

impl<'a> PlaceRequest<'a> {
    /// A first attempt for `model` over `lists` that states no other fact:
    /// no prompt, no header, no id, no value for an issued id, no tenant,
    /// no size of its body, no media, no demand, no encode item, nothing
    /// tried, no budget, no ask made again, no second ask of a decode, no
    /// count on a decode, no ring, no rule of its route and no ticket.
    #[must_use]
    pub fn of(model: &'a str, lists: WorkerLists<'a>) -> Self {
        Self {
            model,
            lists,
            prompt: Prompt::NONE,
            headers: &(),
            request_id: None,
            explain_id: None,
            explain_id_header: None,
            issued_session: None,
            tenant: None,
            tenant_hash: 0,
            priority: 0,
            streaming: false,
            max_output_tokens: 0,
            body_tokens: 0,
            media: MediaCounts::NONE,
            demands: Demands::default(),
            encode: None,
            attempt: 0,
            tried: &[],
            budget_micros: 0,
            asked_again: false,
            decode_again: false,
            counted_on_decode: false,
            ring: None,
            admits: None,
            admits_kept: None,
            ticket: None,
            refusal_amount_kept: None,
        }
    }

    /// The amount that the refusal of this request's placing call names,
    /// read in the cell the host lent ([`Self::refusal_amount_kept`]): the
    /// first with no room. `None` where no limit refused the call, and
    /// where the host lent no cell.
    ///
    /// A caller reads it beside the call's typed refusal, where that says
    /// a limit's ([`Unplaced::refusal`], [`Refusal::Limit`]): the refusal
    /// has no field for it. The order is the one a limit tests its
    /// amounts in ([`LimitAmount`]), over every limit that refused.
    ///
    /// The call writes the cell at a limit's refusal alone, and nothing
    /// clears it: a cell lent to a later call keeps the amount until a
    /// limit refuses again. A refusal that a controller made names the
    /// amount its message states (`Shed.amount`): `None` under a controller
    /// older than that field.
    #[must_use]
    pub fn refusal_amount(&self) -> Option<LimitAmount> {
        self.refusal_amount_kept.and_then(Cell::get)
    }

    /// The phase the request is decided at: a pair is asked at its
    /// prefill, over its two lists or an encode request's three, and every
    /// other request is single.
    const fn phase(&self) -> Phase {
        match self.lists {
            WorkerLists::Pair(_) | WorkerLists::Encode(_) => Phase::Prefill,
            WorkerLists::None | WorkerLists::Single(_) => Phase::Single,
        }
    }

    /// Whether the request asks a pair's decode again
    /// ([`Self::decode_again`]). The word is a pair's, over its two lists
    /// or an encode request's three: over one list, and over none, it asks
    /// nothing. The request made and its plain test both read this.
    const fn asks_decode_again(&self) -> bool {
        self.decode_again && matches!(self.lists, WorkerLists::Pair(_) | WorkerLists::Encode(_))
    }
}

/// One request as the engine makes it of what its caller stated: the one
/// place a fact of a request is made.
pub(super) struct Made<'r, 'a> {
    /// The engine that decides: the size of a cache block of the request's
    /// model is read of its record of cache events. The document is the
    /// one each making is handed.
    engine: &'a InProcess,
    request: &'r PlaceRequest<'a>,
    /// The targets earlier decisions of this call named that could not be
    /// sent to.
    missed: &'r [WorkerId],
    /// The lists the decision is lent ([`LendsLists::workers`]): the
    /// request's own. A pair's ask, or one of an encode request that
    /// carries items, behind the decision that had the rule asked of the
    /// pair's two lists is lent the same lists with each side's places
    /// beside it ([`pair`]).
    lists: &'r WorkerLists<'r>,
    /// The places of a single request's list the decision is held to: the
    /// workers the route's rule takes, where the call holds them
    /// ([`Call::admitted`]). `None`: every
    /// place, and for a pair, whose places stand beside its lent lists.
    places: Option<&'r [u32]>,
    /// The time left for the decision, in microseconds: the request's own
    /// budget, or what its call has left of it ([`Call::left`]).
    budget_micros: u32,
    /// The prompt's block hashes, made at the request's first making and
    /// borrowed by each one after it.
    hashes: OnceCell<PromptHashes>,
    /// The call the request is asked in ([`Call`]): the hashes are then
    /// made in its cell, once a call, and `hashes` stays empty. Where the
    /// call says so, the request is made with no routing value and no
    /// client's value, whatever its sources hold ([`Call::unkeyed`]).
    of_call: Option<&'r Call>,
    /// The headers of the document's view that the request carries, made
    /// at the request's first making.
    headers: OnceCell<Vec<Header<'a>>>,
    /// The request's routing value in the clear, as the last making
    /// derived it ([`Made::key`]).
    key: Cell<Option<&'a str>>,
    /// The generation of the document the maker's word was asked under,
    /// ahead of the request's making
    /// ([`RequestMaker::states_session_key`]): the next making under that
    /// document takes what the word derived ([`Self::said`]) and derives
    /// the routing value no second time ([`Made::keys`]). None where the
    /// word was not asked, and behind the making that took it.
    said_under: Cell<Option<u64>>,
    /// The request's routing value as the maker's word derived it, with
    /// its text as its source handed it
    /// ([`KeySources::session`](crate::document::KeySources::session)):
    /// none where no source of the binding holds one. Read where
    /// [`Self::said_under`] names the making's document.
    said: Cell<Option<(DerivedKey<'a>, &'a str)>>,
    /// The request's client's value as the maker's second word found it
    /// ([`RequestMaker::states_client_key`],
    /// [`KeySources::client`](crate::document::KeySources::client)), which
    /// is asked behind a first word that found no routing value, under the
    /// same document: the inner none where no client source of the binding
    /// holds one. None where that word was not asked, and behind the
    /// making that took it.
    said_client: Cell<Option<Option<&'a str>>>,
    /// The place the engine's lookup lends this request's decision, where
    /// the call's ask ahead of the making ran that lookup and named no
    /// pick ([`picked_by_request`], [`behind_pick`]): the decision is
    /// stated it over the facts this maker makes, and looks its binding
    /// up no second time ([`Self::lent`]). None for every other request.
    lent: Cell<Option<usize>>,
    /// Where the request's key stands on the ring its caller lends, taken
    /// at the request's first making and borrowed by each one after it:
    /// none where the request carries no key or is lent no ring.
    place: OnceCell<Option<u64>>,
    /// Where the request's heads stand on that ring under the prefix form
    /// of the ring stage: asked of the lender at the request's first
    /// making, like the key's place.
    heads: OnceCell<Places>,
    /// Where the request's heads stand on that ring for a pair's decode
    /// side, where the two sides cut a prompt by two rules
    /// ([`Made::stated_apart`]) or the two sides' shadows do (`shadow_heads`):
    /// `heads` holds the prefill side's then. Under a binding of one
    /// profile, where its canary profile cuts the prompt by a rule of its
    /// own, the heads of a request the canary takes
    /// ([`Made::canary_ring`]).
    decode_heads: OnceCell<Places>,
    /// The first shadow profile whose heads' places this maker was asked
    /// for ([`RequestMaker::shadow_ring`]): its rule cut `heads`, and a
    /// shadow of another rule is stated its own in `decode_heads`.
    shadow_heads: OnceCell<u16>,
    /// The panic of the route's rule where it was asked inside a decision
    /// ([`RequestMaker::sends_to`]): kept for the call, which raises it
    /// again outside the decision ([`raise`]).
    panicked: OnceCell<Box<dyn Any + Send>>,
    /// What a decision was answered on the targets it asked
    /// ([`RequestMaker::sends_to`]): the call's pick takes these answers,
    /// and reads none of those targets again.
    sent: Cell<Sent>,
    /// The same on the decodes of a pair's targets, by their places in the
    /// decode list: `sent` holds the prefills' then.
    decodes: Cell<Sent>,
    /// What a decision was answered on the encoders it placed
    /// ([`RequestMaker::sends_to_encoder`]): the call takes these answers,
    /// and reads none of those encoders again.
    encoders: RefCell<Answered>,
    /// Whether the request is a pair's decode decided again: a target's
    /// prefill was sent already, and its decode alone is asked.
    decode_alone: bool,
    /// The count a pair's first call took for the request's estimated
    /// uncached tokens, as the pair's guard keeps it
    /// ([`DecisionGuard::held_blocks`](crate::tracking::DecisionGuard::held_blocks)):
    /// the pair's decode decided again states it and takes no estimate of
    /// its own ([`Self::held_blocks`]). `0` for every other request.
    held_first: u16,
    /// Whether a stage of the document the request's decisions run under
    /// reads a request's size: a plain pick's lease sizes the text by it
    /// ([`RequestMaker::prompt_chars`]). A call says it ([`Made::asked`]).
    /// False outside one: the decode entry leases no plain pick.
    sized: bool,
    /// Whether each side of the request's pair may be decided inside a
    /// token tree its host lends, as the two lists' words said where the
    /// call asked ([`pair::ask`]): a request of token ids that states its
    /// entry is then made with no block hashed ([`Self::leaves_hashes`]).
    /// False for every other request, and under a document whose making
    /// leaves no list out.
    side_trees: bool,
    /// The number a pair's request names its decode by, where the decision
    /// counts it behind the prefill it picks ([`Call::named_decode`]): the
    /// request made states it ([`Constraints::target_worker`]). `None` for
    /// every other request.
    named_decode: Option<u32>,
}

/// What a call's maker answered on a decision's targets where the decision
/// asked which of them a prompt is stored for, in a lent tree, in a lent
/// placement map or in the record of sent prefixes: each place asked, and
/// whether the call sends to it. A pick's targets are asked best first up
/// to the first one the call sends to, so a pick's targets fit.
#[derive(Clone, Copy)]
struct Sent {
    /// The places asked, in the order asked.
    places: [u32; MAX_TARGETS],
    /// How many were asked and kept.
    asked: u8,
    /// A bit a place kept, in that order: set where the call sends to it.
    sendable: u8,
}

impl Sent {
    /// No target asked.
    const NONE: Self = Self {
        places: [0; MAX_TARGETS],
        asked: 0,
        sendable: 0,
    };

    /// The answer on the target at `place`: whether the call sends to it.
    /// `None` where the lookup did not ask it.
    fn answer(&self, place: u32) -> Option<bool> {
        let asked = &self.places[..usize::from(self.asked)];
        let at = asked.iter().position(|&asked| asked == place)?;
        Some(self.sendable & (1 << at) != 0)
    }

    /// Keeps the answer on the target at `place`. A target past the room
    /// is not kept, and the pick reads it itself.
    fn keep(&mut self, place: u32, sendable: bool) {
        let at = usize::from(self.asked);
        if let Some(slot) = self.places.get_mut(at) {
            *slot = place;
            self.sendable |= u8::from(sendable) << at;
            self.asked += 1;
        }
    }
}

/// What a call's maker answered on the encoders an encode request's
/// decision placed, by their places in the encoders' list: each place
/// asked, and whether the call sends to it. A request's items have no
/// ceiling, so the list grows with the encoders asked of.
#[derive(Default)]
struct Answered(Vec<(u32, bool)>);

impl Answered {
    /// The answer on the encoder at `place`: whether the call sends to it.
    /// `None` where the decision did not ask of it.
    fn answer(&self, place: u32) -> Option<bool> {
        let kept = self.0.iter().find(|(asked, _)| *asked == place);
        kept.map(|&(_, sendable)| sendable)
    }
}

impl<'r, 'a> Made<'r, 'a> {
    /// `request` for a decision of `engine` that leaves `missed` out.
    pub(super) const fn new(
        engine: &'a InProcess,
        request: &'r PlaceRequest<'a>,
        missed: &'r [WorkerId],
    ) -> Self {
        Self {
            engine,
            request,
            missed,
            lists: &request.lists,
            places: None,
            budget_micros: request.budget_micros,
            hashes: OnceCell::new(),
            of_call: None,
            headers: OnceCell::new(),
            key: Cell::new(None),
            said_under: Cell::new(None),
            said: Cell::new(None),
            said_client: Cell::new(None),
            lent: Cell::new(None),
            place: OnceCell::new(),
            heads: OnceCell::new(),
            decode_heads: OnceCell::new(),
            shadow_heads: OnceCell::new(),
            panicked: OnceCell::new(),
            sent: Cell::new(Sent::NONE),
            decodes: Cell::new(Sent::NONE),
            encoders: RefCell::new(Answered(Vec::new())),
            decode_alone: false,
            held_first: 0,
            sized: false,
            side_trees: false,
            named_decode: None,
        }
    }

    /// `request` for one ask of `call`: its decision leaves out the targets
    /// the call missed so far, is held to the places the call keeps
    /// ([`Call::admitted`]), and borrows the prompt's hashes where an
    /// earlier ask of the call made them. The headers of the document's
    /// view and the key's place on a lent ring, or the heads' places, are
    /// made again by each ask that makes the request: a later ask is the
    /// call's cold path. `engine` is the engine as the call's decisions
    /// read it: whether its document sizes a request is kept of it, so
    /// the maker reads no document the engine holds in force later.
    pub(super) fn asked(
        engine: Loaded<'a, '_>,
        request: &'r PlaceRequest<'a>,
        call: &'r Call,
    ) -> Self {
        Self {
            of_call: Some(call),
            places: call.admitted.as_deref(),
            sized: engine.document.spec.needs().prompt_size,
            ..Self::new(engine.object, request, call.missed.as_slice())
        }
    }

    /// The request's routing value in the clear, where a making derived
    /// one that leaves so: what the request's placement names. None ahead
    /// of a making, and for a request a place answers, which is not made.
    pub(super) fn key(&self) -> Option<&'a str> {
        self.key.get()
    }

    /// The place the call's ask ahead of this request's making found for
    /// its binding, as the engine's lookup lends it
    /// ([`Engine::lend_of`](crate::engine::framework::Engine::lend_of)):
    /// the pass that makes the request states it for the decision
    /// ([`Loaded::placed_or`]). None where no ask ahead ran the lookup.
    pub(super) fn lent(&self) -> Option<usize> {
        self.lent.get()
    }

    /// What a request that the crate's own rotation held ahead of its
    /// call's first ask states, with the places it was held to
    /// ([`hold_ahead`]): `Some` where the request is plain but for those
    /// places, by the one test of a plain request asked with none
    /// ([`plain_of`]). The engine's pass then picks among the workers at
    /// the places, and makes no whole decision
    /// ([`super::single::alone_among`]).
    ///
    /// `None` for every other request. A call's later ask names the
    /// workers the call missed. A request that names its worker is held to
    /// that worker's place by its own count, not by this hold ([`target`]):
    /// a whole decision answers it, as before. A request held under a
    /// host's own picker that takes turns is a whole decision's too
    /// ([`Call::held_by_rotation`]).
    pub(super) fn held(&self) -> Option<(Plain, &'r [u32])> {
        let places = self.places?;
        if !self.of_call.is_some_and(|call| call.held_by_rotation) {
            return None;
        }
        plain_of(self.request, self.missed, None).map(|plain| (plain, places))
    }

    /// The bare facts of the plain request `plain` was read of, under
    /// `seed`: what a making states ([`RequestMaker::make`]) of the facts
    /// a whole decision reads where no stage of its profile reads a
    /// request beside its seed and the instant, and its binding asks
    /// nothing beside the profile
    /// ([`AloneAsks::Bare`]).
    /// These are the model and the phase, which name the binding, the seed,
    /// the budget, and what a lease states of a request: the size `plain`
    /// states and the two lengths of its text. The id is the request's own,
    /// which a kept decision is found by.
    ///
    /// Every other fact stands at its default, as a making under such a
    /// place's binding states the keys: it names no source, so the request
    /// has no routing value and no client's value. No header is read, no
    /// block is hashed and the lender of a ring is asked nothing. A plain
    /// request states no constraint, so none is stated here.
    ///
    /// The seed is its caller's to draw, by the function a making draws it
    /// with ([`fresh_seed`]).
    pub(super) fn bare(&self, plain: Plain, seed: u64) -> Request<'a> {
        let request = self.request;
        let facts = RequestFacts {
            model: request.model,
            phase: plain.phase,
            budget_micros: self.budget_micros,
            seed,
            prompt_tokens: plain.prompt_tokens,
            prompt_chars: self.prompt_chars(),
            prompt_bytes: self.prompt_bytes(),
            ..RequestFacts::default()
        };
        Request {
            id: request.request_id.map_or(&[], str::as_bytes),
            facts,
            constraints: Constraints::default(),
        }
    }

    /// Whether the request's call reads the first target of this ask's
    /// decision and no other: the call's first ask, of a request that
    /// states no rule of its route. The call sends to that target or gives
    /// the decision up ([`walk`]), and its next ask is another decision.
    /// An ask behind a miss is told the workers the call missed, and a
    /// rule may refuse the first target of every decision: both read the
    /// targets behind the first.
    pub(super) fn reads_first_target_alone(&self) -> bool {
        self.request.admits.is_none() && self.of_call.is_some_and(|call| call.spent.get() == 0)
    }

    /// [`Self::reads_first_target_alone`], asked where a ring's walk is
    /// then named its first target alone ([`super::keys::decide`]), and
    /// where a single request's decision is then named the rows a rank
    /// left in front, down to one ([`super::single::decide`]). A
    /// `true` is kept with the call ([`Call::alone`]): an ask that names
    /// fewer than four workers where every other names four is none of
    /// the call's three.
    pub(super) fn names_first_target_alone(&self) -> bool {
        match self.of_call {
            Some(call) if self.reads_first_target_alone() => {
                call.alone.set(true);
                true
            }
            _ => false,
        }
    }

    /// Whether the request's making leaves the prompt's block hashes to the
    /// lookup that names the request's holders ([`Self::hashed_whole`]): a
    /// call's request whose caller states an entry for its prompt
    /// ([`Prompt::entry`]), of token ids or of text, over one list, under a
    /// document none of whose stages reads the hashes itself
    /// ([`AppliedSpec::hashes_named_alone`]). The entry is what a token
    /// tree, a placement map or a string tree its host lends is asked by.
    /// Whether the host lends one is not asked here. That lookup reads the
    /// list by an index of cache events and by the record of sent prefixes,
    /// and reads none of it for a request it decides inside a lent tree's
    /// match or a lent placement map. A request its caller's ring places
    /// is made with no block hashed too, where no stage reads the list
    /// ([`Self::keyed_by_no_block`]): one over one list, and a pair on
    /// both its sides. Every other request is hashed at its making. Under
    /// a lookup of holders a pair's sides read the list in their columns,
    /// and the list of a prompt of more token ids, or of more bytes of
    /// text, than a request's size counts may be what sizes it. The asks
    /// of a call answer alike: its decisions are one document's.
    ///
    /// A pair's request leaves the list too where each of its two lists
    /// says that its side may be decided inside a token tree its host lends
    /// ([`Self::walks_its_sides`]): a side that walks its tree reads none of
    /// the list, and a side that walks none after all asks for it as that
    /// lookup does ([`super::overlap::decide_in_trees`]). A list's word may
    /// turn to yes between two asks of a call. The call's one value of the
    /// prompt's blocks stands as its first making left it, and a request
    /// whose facts hold the list asks for none.
    fn leaves_hashes(&self, spec: &AppliedSpec) -> bool {
        (self.sized_with_no_list() || self.walks_its_sides())
            && self.request.prompt.entry.is_some()
            && spec.hashes_named_alone()
    }

    /// Whether the request is a pair's each side of which may walk its
    /// tree: both lists' words said yes at its ask ([`Self::side_trees`]),
    /// and its prompt is of token ids a request's size counts. Token ids
    /// alone are walked: a pair's request of text reads the list in its
    /// columns. And a prompt of more ids than a request's size counts may
    /// be sized by its list, as a single request's.
    fn walks_its_sides(&self) -> bool {
        let counted = |tokens: &[u32]| u32::try_from(tokens.len()).is_ok();
        self.side_trees && self.request.prompt.tokens.is_some_and(counted)
    }

    /// Whether the request's making hashes no block that no stage reads:
    /// a call's request over one list or over a pair's two, `placed` on a
    /// ring its caller lends under a document whose hashes a hash ring
    /// keyed by a prefix alone reads
    /// ([`AppliedSpec::hashes_keyed_on_rings_alone`]). Placed, it states a
    /// place there, and a pair one for each of its sides
    /// ([`RequestFacts::decode_ring_positions`]). Such a ring places the
    /// request where the lender put its heads
    /// ([`LentRing::head_position`]) and keys it by no block. A request
    /// the lender placed no head of is keyed on the stage's own ring, by
    /// its blocks: it is hashed at its making. So is a pair one side of
    /// which states no place: that side's ring keys it by its blocks. An
    /// encode request is hashed too: the rule asks nothing of its third
    /// side.
    ///
    /// The call's first making says it for the call's later asks: what it
    /// states of the blocks is the call's one value ([`Call::hashes`]). The
    /// rule relies on a lender that answers alike for every ask of one
    /// call. A call borrows one lender and makes one request, and a lender
    /// answers nothing for a head by its program, not by the head.
    fn keyed_by_no_block(&self, placed: bool) -> bool {
        let lists = &self.request.lists;
        placed
            && self.counted_with_no_list()
            && matches!(lists, WorkerLists::Single(_) | WorkerLists::Pair(_))
    }

    /// Whether the engine sizes the request the same with its list of
    /// block hashes and with none: a call's request over one list, of a
    /// prompt whose length a request's size counts.
    fn sized_with_no_list(&self) -> bool {
        self.counted_with_no_list() && matches!(self.request.lists, WorkerLists::Single(_))
    }

    /// [`Self::sized_with_no_list`] of whatever lists the request is over:
    /// a call's request, of a prompt whose length a request's size counts.
    /// The list of such a prompt is never longer than the count its length
    /// gives, so the size stands with the list and with none.
    fn counted_with_no_list(&self) -> bool {
        let prompt = self.request.prompt;
        // Token ids win, as they do where the prompt is hashed.
        let counted = match (prompt.tokens, prompt.text) {
            (Some(tokens), _) => u32::try_from(tokens.len()).is_ok(),
            (None, Some(text)) => u32::try_from(text.len()).is_ok(),
            (None, None) => false,
        };
        self.of_call.is_some() && counted
    }

    /// The prompt's block hashes as deep as `spec` reads them, for the
    /// lookup of a request whose making left them out
    /// ([`Self::leaves_hashes`]), on a road that reads the list, and for a
    /// pair's side that walks no tree: hashed at
    /// the call's first such ask, by the block size its making read. `None`
    /// for a request hashed at its making: its facts hold the list. `None`
    /// too under a document that reads no block: there is no list.
    pub(super) fn hashed_whole(&self, spec: &AppliedSpec) -> Option<&PromptHashes> {
        let call = self.of_call.filter(|_| self.leaves_hashes(spec))?;
        let (prompt, made) = (self.request.prompt, call.hashes.get()?);
        let whole = call
            .whole
            .get_or_init(|| made.whole(spec, prompt.tokens, prompt.text, prompt.seeds));
        whole.as_ref()
    }

    /// The sources of the request's key in `spec`, for its making: those
    /// of the binding the request resolves to. Under a document none of
    /// whose bindings names a source there are none, and no binding is
    /// looked up ([`AppliedSpec::names_key_source`]). Else the model's own
    /// lookup answers first, as [`AppliedSpec::key_sources_for`] asks it,
    /// and a lookup that finds its binding runs nothing else. Where it
    /// finds none, under a document that matches on a fact of the request,
    /// the binding is found by the request ([`Self::sources_by_request`]):
    /// no one binding answers for a model whose first binding asks such a
    /// fact.
    #[inline(always)]
    fn sources<'s>(&self, spec: &'s AppliedSpec) -> Option<&'s KeySources> {
        if !spec.names_key_source() {
            return None;
        }
        let (engine, request) = (spec.engine(), self.request);
        match engine.binding_position(request.model, request.phase()) {
            Some(at) => spec.key_sources_at(at),
            None if engine.matches_requests() => self.sources_by_request(spec),
            None => None,
        }
    }

    /// [`Self::sources`] where no one binding answers for the request's
    /// model: the sources of the binding that takes the request, found by
    /// what a binding's match reads of it ([`Self::matched`],
    /// [`AppliedSpec::key_sources_of`]). Cold and out of line: a request
    /// whose model one binding takes whole never comes here.
    #[cold]
    #[inline(never)]
    fn sources_by_request<'s>(&self, spec: &'s AppliedSpec) -> Option<&'s KeySources> {
        spec.key_sources_of(&self.matched(spec))
    }

    /// What a binding's match reads of the request, in facts that hold
    /// nothing else: its model, its phase, its tenant, its priority band,
    /// the headers the view shows and the prompt's size. Each is stated as
    /// the request's making states it ([`RequestMaker::make`]): the
    /// headers are the list that making takes, and the rest is what the
    /// request states of it by itself ([`matched_of`]). So the binding
    /// these facts find is the one the request's decision finds by the
    /// facts made, with no request made for the lookup. A match reads no
    /// key and nothing a key changes, so the facts are stated ahead of the
    /// request's keys too ([`Self::sources_by_request`]).
    ///
    /// Under a document a binding of which matches by a request's
    /// estimated uncached tokens the facts state what that estimate reads
    /// too, the call's one ([`Self::estimated`]): the making states the
    /// same numbers.
    fn matched(&self, spec: &AppliedSpec) -> RequestFacts<'_> {
        let mut facts = RequestFacts {
            headers: self.shown_unkeyed(spec),
            ..matched_of(self.request)
        };
        if spec.engine().matches_by_estimate() {
            self.estimated(spec, &mut facts);
        }
        facts
    }

    /// The call's one value of the prompt's block hashes, out of its cell:
    /// the call's own cell where the maker stands in a placing call, else
    /// this maker's. The cell's first reader makes the value of the
    /// request's prompt, and every later one borrows it: by the block size
    /// of the model the request's list registered under, and with no block
    /// hashed where the lookup alone reads the list
    /// ([`Self::leaves_hashes`]) or the request's caller's ring places it
    /// (`placed`, [`Self::keyed_by_no_block`]).
    ///
    /// The request's making ([`RequestMaker::make`]) and the estimate
    /// stated ahead of it ([`Self::estimated`]) both read the cell here,
    /// so the value's maker stands once in the program: the making's cell
    /// holds the code it held.
    #[inline(always)]
    fn hashes_of_call(&self, spec: &AppliedSpec, placed: bool) -> &PromptHashes {
        let cell = self.of_call.map_or(&self.hashes, |call| &call.hashes);
        cell.get_or_init(|| {
            let request = self.request;
            // By the id the list's workers registered under, as their table
            // finds its index: a request may name the model by another.
            let listed = match &request.lists {
                WorkerLists::None => None,
                WorkerLists::Single(list) => list.workers.first(),
                WorkerLists::Pair(lists) => lists.prefill.workers.first(),
                WorkerLists::Encode(lists) => lists.pair.prefill.workers.first(),
            };
            let model = listed.map_or(request.model, |worker| worker.model_id());
            let size = self.engine.affinity.block_size(model);
            let prompt = request.prompt;
            // A list the lookup alone reads is hashed where it is read, and no
            // stage reads the list of a request its caller's ring places.
            if self.leaves_hashes(spec) || self.keyed_by_no_block(placed) {
                PromptHashes::unhashed(spec, size, prompt.tokens, prompt.text, prompt.seeds)
            } else {
                PromptHashes::under_document(spec, size, prompt.tokens, prompt.text, prompt.seeds)
            }
        })
    }

    /// States in `facts`, the facts stated with no request made
    /// ([`Self::matched`]), what the request's estimated uncached tokens
    /// read under `spec`, a document a binding of which matches by them
    /// ([`RequestFacts::uncached_tokens`]): the leading blocks of the
    /// prompt that a worker of the request's list holds, a pair's prefill
    /// list, the call's one count ([`Self::held_blocks`]), and the size
    /// those blocks were counted with. Where no making hashed the prompt
    /// yet it is hashed here, into the call's one value and as its making
    /// hashes it: whole, since the estimate itself reads the list under
    /// such a document, and placed on no ring. The making behind this
    /// borrows the value and the count kept with it.
    ///
    /// A request over an encode request's three lists, or over none, is
    /// estimated whole with no block hashed: no list is asked for it, and
    /// the facts stay as they are. So do those of a call that states no
    /// prompt, whose estimate is zero.
    ///
    /// Out of line and cold: a request under any other document runs none
    /// of it.
    #[cold]
    #[inline(never)]
    fn estimated(&self, spec: &AppliedSpec, facts: &mut RequestFacts<'_>) {
        let prompt = self.request.prompt;
        let lists = &self.request.lists;
        let listed = matches!(lists, WorkerLists::Single(_) | WorkerLists::Pair(_));
        if listed && (prompt.tokens.is_some() || prompt.text.is_some()) {
            let hashes = self.hashes_of_call(spec, false);
            facts.block_size = hashes.block_size();
            facts.held_blocks = self.held_blocks(spec, hashes);
        }
    }

    /// The leading blocks of the request's prompt that a worker of its
    /// list holds by the model's index of cache events
    /// ([`super::overlap::deepest_held`]): what the estimate of the
    /// request's uncached tokens takes off its prompt's size
    /// ([`RequestFacts::uncached_tokens`]). A pair's list is its prefill
    /// list: a prefill computes the prompt. None where the index names no
    /// worker for the request, and for a request over an encode request's
    /// three lists or over none: such a request is estimated whole.
    ///
    /// One estimate a call. The first count taken is kept with the call's
    /// value of the prompt's hashes (`hashes`), and every later statement
    /// of the request reads that number: the facts stated with no request
    /// made, the making, and a later ask of the call. A match that found
    /// its binding by the number finds it again.
    ///
    /// A request that hands back a ticket of its own is asked no list: it
    /// states the count its ticket keeps ([`Self::held_blocks_of_ticket`]),
    /// the one its first call took and zero where that call took none,
    /// whatever the index learned while the ticket waited. So the ask at a
    /// ticket's turn finds the binding whose admission issued the ticket.
    /// The count is of blocks, read by the size this call counts its own
    /// with: the first call's size, but where the model's workers taught
    /// its host another between the two.
    ///
    /// A pair's decode decided again is asked no list either. It states
    /// the count its pair's guard keeps of the call that placed the pair
    /// ([`Self::held_first`]), zero where that call took none: the pair's
    /// own prefill has moved the record since. So the decode's decision
    /// finds the binding that the pair's first decision found.
    ///
    /// The lookup is dated here, on the engine's clock: the list's table
    /// stands by that instant, as it does by a decision's.
    ///
    /// Out of line and cold: a request under a document no binding of
    /// which matches by the estimate runs none of it.
    #[cold]
    #[inline(never)]
    fn held_blocks(&self, spec: &AppliedSpec, hashes: &PromptHashes) -> u16 {
        if let Some(taken) = hashes.held_blocks() {
            return taken;
        }
        let kept = if self.decode_alone {
            Some(self.held_first)
        } else {
            self.held_blocks_of_ticket()
        };
        if let Some(kept) = kept {
            hashes.keep_held_blocks(kept);
            return kept;
        }
        let lent = match &self.request.lists {
            WorkerLists::Single(lent) => Some(*lent),
            WorkerLists::Pair(lists) => Some(lists.prefill),
            WorkerLists::None | WorkerLists::Encode(_) => None,
        };
        let members = lent.and_then(|lent| self.engine.members_under(spec, lent));
        let held = members.map_or(0, |members| {
            let clock = self.engine.clock();
            let mut facts = matched_of(self.request);
            hashes.write_to(&mut facts);
            facts.now_micros = clock.micros(Instant::now());
            super::overlap::deepest_held(
                &self.engine.affinity,
                members.affinity(),
                spec,
                members.workers(),
                members.records(spec, clock).ids(),
                &facts,
            )
        });
        hashes.keep_held_blocks(held);
        held
    }

    /// The count that the request's ticket keeps of the call that took it
    /// ([`Tickets::held_blocks`](super::tickets::Tickets::held_blocks)):
    /// none for a request that hands no ticket back, and where the file
    /// of tickets holds no ticket of the request's own under that number.
    /// A placing call's request is its host's own, as its word of the
    /// hold says ([`Asker::own`](super::hold::Asker::own)).
    fn held_blocks_of_ticket(&self) -> Option<u16> {
        let ticket = self.request.ticket?;
        let (own, model) = (GatewayId::LOCAL, self.request.model);
        self.engine.tickets.held_blocks(ticket.id, own, model)
    }

    /// The headers of `spec`'s view that the request carries, each read
    /// off the request: the list a making takes where it holds no key's
    /// text to state a header by ([`shown`]). Made once, and none for a
    /// view that lists no header.
    fn shown_unkeyed(&self, spec: &AppliedSpec) -> &[Header<'a>] {
        if spec.view_headers().next().is_none() {
            return &[];
        }
        let read = self.request.headers;
        self.headers.get_or_init(|| shown(spec, read, |_| None))
    }

    /// Whether the binding found with no request made ([`Self::matched`])
    /// is the one the made `facts` find, under a document that matches on
    /// a fact of the request: the two statements of one request agree. A
    /// debug build asserts it at each making, so a fact a match comes to
    /// read is stated in both places.
    ///
    /// The check reads the header list this making built, not a second
    /// one. Where that list states a header by a key's text, it agrees
    /// with the list read off the request by the document's own word: the
    /// text is that header's whole value
    /// ([`AppliedSpec::hands_keys_whole`]).
    fn found_alike(&self, spec: &AppliedSpec, facts: &RequestFacts<'_>) -> bool {
        let engine = spec.engine();
        if !engine.matches_requests() {
            return true;
        }
        let ahead = engine.binding_position_of(&self.matched(spec), facts.phase);
        ahead == engine.binding_position_of(facts, facts.phase)
    }

    /// The request's routing value and its client's value, by the sources
    /// its binding names in `spec`, the decision's document, with where the
    /// value a ring places it by stands on a ring, as `place` answers for
    /// that value's text and its source, `None` for the client's value
    /// ([`KeySources::derive_keys`](crate::document::KeySources::derive_keys)).
    /// The routing value is the first source that holds one; none where
    /// the binding names no source or none holds a value. The client's
    /// value is read only where the request has no routing value: it
    /// places where no session does. A request its call makes with no key
    /// has neither ([`Call::unkeyed`]).
    ///
    /// Where the engine asked ahead of this making whether the request
    /// states a key ([`RequestMaker::states_session_key`]), the routing
    /// value is the one that word derived under the same document: it is
    /// derived once a decision, and a value the word found asks the
    /// binding's sources no second time. Where it asked for the client's
    /// value behind that word ([`RequestMaker::states_client_key`]), the
    /// client's value is the one the second word found: no source is read
    /// a second time. A making under a document of another generation
    /// derives both by that document's own sources.
    fn keys(
        &self,
        spec: &AppliedSpec,
        place: impl FnOnce(&str, Option<KeySource<'a>>) -> Option<u64>,
    ) -> DerivedKeys<'a> {
        let request = self.request;
        // The word is asked of a request its binding's sources key, and
        // never of one its call makes with no key: a value it found is the
        // request's, and where it found none the client's value is read.
        let said = match self.said_under.take() {
            Some(generation) if generation == spec.generation() => Some(self.said.get()),
            _ => None,
        };
        // The second word stands behind a first that found no value, under
        // the first's document: under any other it is dropped unread.
        let said_client = self.said_client.take();
        match (said, said_client) {
            (Some(Some((key, text))), _) => {
                return DerivedKeys::keyed(key, place(text, Some(key.source)));
            }
            (Some(None), Some(client)) => return DerivedKeys::of_client(client, place),
            _ => {}
        }
        let sources = self.sources(spec);
        let unkeyed = || self.of_call.is_some_and(|call| call.unkeyed);
        let Some(sources) = sources.filter(|_| !unkeyed()) else {
            return DerivedKeys::default();
        };
        let headers = ByKeptName::of(request);
        let session = match said {
            Some(_) => None,
            None => sources.session(&headers, request.request_id),
        };
        sources.derive_keys_from(session, headers, place)
    }

    /// The profile the request is placed by on a lent ring where no one
    /// binding answers for its model and the model's bindings read the
    /// ring by two rules: that of the binding that takes the request,
    /// found by what a match reads of it ([`Self::matched`]), as its key's
    /// sources are found ([`Self::sources_by_request`]). The engine says
    /// where that is, on the miss of the model's lookup
    /// ([`Engine::ring_profiles_by`](crate::engine::Engine::ring_profiles_by)).
    ///
    /// Cold and out of line: a request of any other document runs none of
    /// it, and its making holds none of these facts in its own frame.
    #[cold]
    #[inline(never)]
    fn ring_by_request(&self, spec: &AppliedSpec, phase: Phase) -> Option<usize> {
        spec.engine().asked_ring_of(&self.matched(spec), phase)
    }

    /// The request's keys, the ring its decision is lent and where the
    /// request stands on it, by the word of the profile that decides the
    /// request. A stage that places a routing value by its own text
    /// ([`Engine::states_key_place`](crate::engine::Engine::states_key_place))
    /// is stated that text's place, read with the keys. The prefix form of
    /// the ring
    /// ([`Engine::states_head_places`](crate::engine::Engine::states_head_places))
    /// is stated where the lender puts each head of the request
    /// ([`LentRing::head_position`]): the routing value where a header
    /// handed the request one, else the prompt's heads, the deepest first.
    /// A value the request's own id handed names the session alone
    /// ([`RequestFacts::session_key_from_rid`]). A lender
    /// that places no head lends no ring, a request that has no head is
    /// lent none, and a request under any other profile lends none: its
    /// stage places by its own. For a model whose first binding asks a
    /// fact of the request the word is the model's first profile that reads
    /// a ring ([`Engine::ring_profiles`](crate::engine::Engine::ring_profiles)):
    /// a request another profile decides is stated the same places, and
    /// reads them by the same word or none of them. Where two bindings of
    /// such a model read the ring by two rules, the word is the request's
    /// own binding's, found by what a match reads of the request
    /// ([`Self::ring_by_request`]): the request is stated the
    /// places of the profile that decides it.
    /// The lender is asked
    /// at the first making
    /// of one ask of the call, and a later making of that ask borrows
    /// what it answered. A call that asks again makes its request anew,
    /// and asks the lender again.
    ///
    /// A pair's two profiles answer together, and their one list is both
    /// sides'. Where they read the ring by two words no one list is, and
    /// each side is stated its own ([`Self::stated_apart`]). The keys of
    /// such a pair are derived here, once, as every other request's are,
    /// and the lender is asked with them for each word a side reads
    /// ([`Self::words_apart`]).
    ///
    /// `ring` is the ring the request lends. A request that lends none
    /// states no place where it is made ([`RequestMaker::make`]), and asks
    /// nothing here.
    fn stated<'w>(&'w self, spec: &'w AppliedSpec, ring: &'a dyn LentRing) -> Stated<'a, 'w> {
        let request = self.request;
        let (model, phase) = (request.model, request.phase());
        // The two questions are asked of one lookup of the binding. Under
        // a document of two rules for one model that lookup's miss asks
        // the request's own binding.
        let engine = spec.engine();
        let asked = move || self.ring_by_request(spec, phase);
        let profiles = engine.ring_profiles_by(model, phase, asked);
        if engine.key_place_of(profiles) {
            return self.stated_key::<false>(spec, ring);
        }
        let Some(rule) = engine.head_rule_of(profiles) else {
            let (Some(own), Some(decode)) = profiles else {
                return (self.keys(spec, |_, _| None), None, &[], None);
            };
            // A pair whose two sides read the ring by two words: the
            // lender is asked for each word a side reads, with the keys'
            // one derivation.
            let words = self.words_apart(spec, (own, decode));
            let (first_key, first_heads) = (words.first_key, words.first_heads);
            let key_at = Cell::new(None);
            let keys = self.keys(spec, |text, source| {
                if first_heads && source.is_some_and(leads_a_prompt) {
                    key_at.set(Some(ring.head_position(Head::Text(text))));
                }
                first_key.then(|| ring.position(text))
            });
            let (places, decode_places) =
                self.stated_apart(ring, &words, keys.ring_position, key_at.take());
            // The ring is lent where either side has a place.
            let lent = !(places.is_empty() && decode_places.is_empty());
            return (
                keys,
                lent.then_some(ring),
                places,
                lent.then_some(decode_places),
            );
        };
        self.stated_heads::<false>(spec, ring, rule, &self.heads)
    }

    /// [`Self::stated`] by a stage that places a routing value by its own
    /// text: that text's place on `ring`. `SHADOW` parts the copy a
    /// shadow's statement compiles ([`RequestMaker::shadow_ring`]) from
    /// the live one: a closure called from one place is built into its
    /// caller, so the live statement stays whole inside [`Self::stated`].
    #[inline(always)]
    fn stated_key<'w, const SHADOW: bool>(
        &'w self,
        spec: &AppliedSpec,
        ring: &'a dyn LentRing,
    ) -> Stated<'a, 'w> {
        let first = self.place.get().is_none();
        let keys = self.keys(spec, |text, _| first.then(|| ring.position(text)));
        let place = self.place.get_or_init(|| keys.ring_position);
        (keys, Some(ring), place.as_slice(), None)
    }

    /// [`Self::stated`] by the prefix form of the ring, which cuts the
    /// request by `rule`: the places of its heads on `ring`, kept in
    /// `heads`. `SHADOW` as in [`Self::stated_key`].
    #[inline(always)]
    fn stated_heads<'w, const SHADOW: bool>(
        &'w self,
        spec: &AppliedSpec,
        ring: &'a dyn LentRing,
        rule: HeadRule<'_>,
        heads: &'w OnceCell<Places>,
    ) -> Stated<'a, 'w> {
        let request = self.request;
        // A routing value a header handed leads the prompt: its text is the
        // one head. A client's value places nothing under this form, and
        // neither does a value the request's own id handed: that request
        // is placed by its prompt's heads.
        let key_at = Cell::new(None);
        let first = heads.get().is_none();
        let keys = self.keys(spec, |text, source| {
            if first && source.is_some_and(leads_a_prompt) {
                key_at.set(Some(ring.head_position(Head::Text(text))));
            }
            None
        });
        let heads = heads.get_or_init(|| {
            let prompt = (request.prompt.tokens, request.prompt.text);
            Places::of_heads::<SHADOW>(ring, rule, prompt, key_at.take())
        });
        // The ring is lent with a place: a request that has no head, and
        // one whose lender places none, state nothing and lend nothing.
        let places = heads.as_slice();
        let ring = (!places.is_empty()).then_some(ring);
        (keys, ring, places, None)
    }

    /// The word each side of a pair reads the lent ring by, where the two
    /// sides read it by two words: `own` and `decode` are the pair's two
    /// profiles
    /// ([`Engine::ring_profiles`](crate::engine::Engine::ring_profiles)).
    /// A side's word is the one a single request of its own profile is
    /// stated by. A side that places a routing value by its own text
    /// reads that text's place. A side of the prefix form reads the
    /// places of the request's heads by its own rule. A side that reads
    /// no ring, or reads it by two words itself, reads nothing.
    ///
    /// With the words, whether this making is the first to ask the lender
    /// where the key's own text stands, and where the key stands as a
    /// head: the lender's answers are kept at the first making, as a
    /// single request's are.
    #[inline(never)]
    fn words_apart<'e>(&self, spec: &'e AppliedSpec, (own, decode): (usize, usize)) -> Words<'e> {
        let engine = spec.engine();
        let word = |at: usize| {
            let alone = (Some(at), None);
            if engine.key_place_of(alone) {
                Word::Key
            } else {
                engine.head_rule_of(alone).map_or(Word::Unread, Word::Heads)
            }
        };
        let (prefill, decode) = (word(own), word(decode));
        let by_key = matches!(prefill, Word::Key) || matches!(decode, Word::Key);
        let by_heads = matches!(prefill, Word::Heads(_)) || matches!(decode, Word::Heads(_));
        Words {
            prefill,
            decode,
            first_key: by_key && self.place.get().is_none(),
            first_heads: by_heads && self.heads.get().is_none(),
        }
    }

    /// [`Self::stated`] for a pair whose two sides read the lent ring by
    /// two words (`words`), so that no one list is both sides': each
    /// side's own places, the prefill side's first. Each side is stated
    /// what a single request of its own profile is stated. `key_place` is
    /// where the lender put the routing value's own text, and `key_at`
    /// its answer for that value as a head, where this making asked.
    ///
    /// A routing value that leads the prompt is the one head under every
    /// rule, so two sides of the prefix form then stand at one place. A
    /// side that has no place places by its stage's own ring: its list
    /// is empty ([`RequestFacts::decode_ring_positions`]). So a lender
    /// that places no head leaves the side of the prefix form alone to
    /// its own ring, and under two rules is asked about no head behind
    /// the one it declined.
    ///
    /// The keys are derived in [`Self::stated`] and not here: a statement
    /// that an out-of-line function returns whole passes every request's
    /// statement through memory, a single request's too.
    #[inline(never)]
    fn stated_apart<'w>(
        &'w self,
        ring: &'a dyn LentRing,
        words: &Words<'_>,
        key_place: Option<u64>,
        key_at: Option<Option<u64>>,
    ) -> (&'w [u64], &'w [u64]) {
        let request = self.request;
        let prompt = (request.prompt.tokens, request.prompt.text);
        let side = |word: Word<'_>, heads: &'w OnceCell<Places>| -> &'w [u64] {
            match word {
                Word::Unread => &[],
                Word::Key => self.place.get_or_init(|| key_place).as_slice(),
                Word::Heads(rule) => heads
                    .get_or_init(|| Places::of_heads::<true>(ring, rule, prompt, key_at))
                    .as_slice(),
            }
        };
        let (prefill, decode) = (words.prefill, words.decode);
        let places = side(prefill, &self.heads);
        // Two rules cut two lists: the decode side's stands in its own
        // cell where the prefill side's fills the first. A lender that
        // placed no head for the first is asked about none for the second.
        let second = matches!((prefill, decode), (Word::Heads(_), Word::Heads(_)));
        let declined = second && self.heads.get().is_some_and(|heads| heads.unplaced);
        let decode_places: &[u64] = match (declined, second) {
            (true, _) => &[],
            (false, true) => side(decode, &self.decode_heads),
            (false, false) => side(decode, &self.heads),
        };
        (places, decode_places)
    }

    /// What the request states of a lent ring by the word of its binding's
    /// canary profile alone, the profile `canary` of the document: the
    /// ring, and the request's places on it. For a canary profile that
    /// reads a hash ring by a place of its own
    /// ([`Canary::ring_of_its_own`](crate::engine::framework::Canary::ring_of_its_own)),
    /// asked for a request the canary takes, where the canary is asked
    /// ([`super::by_canary::decide`]). The request then stands on the ring
    /// where its deciding profile reads it, and nowhere else.
    ///
    /// `None` where the request is lent no ring, where it has no place on
    /// it by that word, and where the profile reads the ring by two words:
    /// each ring stage of the canary then places by its own ring, as it
    /// does for a host that lends none.
    ///
    /// A place of the key's own text is one place, whichever profile reads
    /// it: the canary shares the cell the binding's own profile and its
    /// shadow read ([`Self::stated_key`]). Its heads stand in a cell of
    /// their own. The binding's own profile, or its shadow, may have cut
    /// the request by another rule into `heads`, and a later making of
    /// this ask may fall to either side of the canary. The cell is the one
    /// a pair's decode side fills: a canary of this kind stands on a
    /// binding of one profile, which fills it by no other road.
    ///
    /// Cold and out of line: a request no such canary takes holds no part
    /// of this.
    #[cold]
    #[inline(never)]
    pub(super) fn canary_ring<'w>(
        &'w self,
        spec: &AppliedSpec,
        canary: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        let ring = self.request.ring?;
        // The canary profile alone is asked what a deciding profile is.
        let (engine, profiles) = (spec.engine(), (Some(usize::from(canary)), None));
        let (_, ring, places, _) = if engine.key_place_of(profiles) {
            self.stated_key::<true>(spec, ring)
        } else {
            let rule = engine.head_rule_of(profiles)?;
            // A lender that placed no head under another rule of this ask
            // is asked about none under the canary's.
            if self.heads.get().is_some_and(|heads| heads.unplaced) {
                return None;
            }
            self.stated_heads::<true>(spec, ring, rule, &self.decode_heads)
        };
        Some((ring?, places))
    }
}

/// What a request states of a lent ring ([`Made::stated`]): its keys, the
/// ring its decision is lent, its places on it, and a pair's decode side's
/// own places where the two sides are stated apart
/// ([`RequestFacts::decode_ring_positions`]). A statement of one list
/// ([`Made::stated_key`], [`Made::stated_heads`]) holds `None` there.
type Stated<'a, 'w> = (
    DerivedKeys<'a>,
    Option<&'a dyn LentRing>,
    &'w [u64],
    Option<&'w [u64]>,
);

/// The words a pair's two sides read a lent ring by
/// ([`Made::words_apart`]), and what the lender is still to be asked.
#[derive(Clone, Copy)]
struct Words<'e> {
    /// The prefill side's word.
    prefill: Word<'e>,
    /// The decode side's word.
    decode: Word<'e>,
    /// A side reads the key's own place, and no making took it yet.
    first_key: bool,
    /// A side reads the heads' places, and no making took them yet.
    first_heads: bool,
}

/// What one profile reads of a ring its request is lent
/// ([`Made::words_apart`]).
#[derive(Clone, Copy)]
enum Word<'e> {
    /// No place of the request's: the profile reads no ring, or reads it
    /// by two words itself.
    Unread,
    /// The place of the routing value's own text.
    Key,
    /// The places of the request's heads, cut by this rule.
    Heads(HeadRule<'e>),
}

/// Whether a routing value from `source` leads a request's prompt under a
/// ring's prefix form: every source but the request's own id, whose value
/// names the session alone. One test for the place the one call states on
/// a lent ring ([`Made::stated`]) and for the word its request carries
/// ([`RequestFacts::session_key_from_rid`]), so the stated place and the
/// stage's own key cannot part where a source gains a kind.
fn leads_a_prompt(source: KeySource<'_>) -> bool {
    source != KeySource::Rid
}

/// How many of a request's places on a lent ring its maker keeps in the
/// list itself ([`Places`]).
const HEADS_INLINE: usize = 8;

/// Where a request's heads stand on the ring its caller lends, as the
/// lender answered for each ([`Made::stated`]). As many as [`HEADS_INLINE`]
/// stand in the list itself. A prompt that reaches more boundaries has its
/// list on the heap, made once an ask of the call: the gateway's own
/// policy lists every boundary a prompt reaches
/// (`model_gateway/src/policies/prefix_hash.rs`, lines 172 to 180 at
/// 882be6f4f).
#[derive(Default)]
struct Places {
    inline: [u64; HEADS_INLINE],
    /// How many places `inline` holds. `spilled` holds none before they
    /// are eight: it takes those eight with each place behind them.
    len: usize,
    spilled: Vec<u64>,
    /// The lender places no head: this list states no place, and a
    /// request with no other place on the ring is lent none.
    unplaced: bool,
}

impl Places {
    /// Where a request's heads stand on `ring`, the deepest first: the one
    /// place of `key_at`, the lender's answer for a routing value that
    /// leads the prompt, where the request has one, else its answers for
    /// the heads `rule` cuts of `prompt`, its token ids and its text. A
    /// lender that places no head is asked nothing more, and the list is
    /// then none. `APART` parts the copy a pair's sides stated apart
    /// compile ([`Made::stated_apart`]), and a shadow's own statement with
    /// them ([`RequestMaker::shadow_ring`], by [`Made::stated_heads`]), from
    /// the live one list's: a closure called from one place is built into
    /// its caller, so that statement stays whole inside [`Made::stated`].
    #[inline(always)]
    fn of_heads<const APART: bool>(
        ring: &dyn LentRing,
        rule: HeadRule<'_>,
        (tokens, text): (Option<&[u32]>, Option<&str>),
        key_at: Option<Option<u64>>,
    ) -> Self {
        let mut places = Self::default();
        match key_at {
            Some(answer) => places.state(answer, 1),
            None => {
                // A prompt has a head at each boundary it reaches, and one
                // head where it reaches none: a prompt of more than one
                // head has no more heads than the rule holds boundaries.
                let most = rule.boundaries.len();
                rule.heads(tokens, text, |head| {
                    // A lender that places no head is asked nothing more.
                    if !places.unplaced {
                        places.state(ring.head_position(head), most);
                    }
                });
                places.turn();
            }
        }
        places
    }

    /// The lender's answer for one head, behind those stated so far, of a
    /// list that holds `most` places at the most once it holds a second.
    ///
    /// Built into its caller, where a place the list holds itself is one
    /// test and one write: `len` alone says the list holds it there.
    #[inline(always)]
    fn state(&mut self, answer: Option<u64>, most: usize) {
        let Some(place) = answer else {
            self.unplaced = true;
            return;
        };
        if self.len < HEADS_INLINE {
            self.inline[self.len] = place;
            self.len += 1;
            return;
        }
        if self.spilled.is_empty() {
            self.leave(most);
        }
        self.spilled.push(place);
    }

    /// The list leaves for the heap with the eight places it holds itself:
    /// once, at the size of the `most` places it can come to hold. One
    /// that left at the size of those eight would grow again at each
    /// doubling: three times more for a prompt of 64 heads.
    ///
    /// Out of line and cold: a prompt of eight heads and fewer runs none of
    /// it.
    #[cold]
    #[inline(never)]
    fn leave(&mut self, most: usize) {
        debug_assert!(most > HEADS_INLINE, "a ninth place of {most}");
        self.spilled.reserve_exact(most);
        self.spilled.extend_from_slice(&self.inline);
    }

    /// The list turned round: its heads were stated the shallowest first.
    fn turn(&mut self) {
        if self.spilled.is_empty() {
            self.inline[..self.len].reverse();
        } else {
            self.spilled.reverse();
        }
    }

    /// The places, and none where the lender places no head.
    fn as_slice(&self) -> &[u64] {
        if self.unplaced {
            &[]
        } else if self.spilled.is_empty() {
            &self.inline[..self.len]
        } else {
            &self.spilled
        }
    }
}

/// What a binding's match reads of `request` but for the headers a view
/// shows, in facts that hold nothing else: its model, its phase, its
/// tenant, its priority band and the prompt's size. Each is stated as the
/// request's making states it ([`RequestMaker::make`]): the size is the
/// count of the prompt's token ids, else its text's length in bytes. No
/// block is hashed and no character of a text is counted: no match reads
/// either.
///
/// The one statement of them. A request made states the view's headers
/// beside these ([`Made::matched`]), and a debug build holds its made
/// facts to the same binding ([`Made::found_alike`]). A draw ahead of a
/// making reads these alone, under a view that shows no header
/// ([`drawn_ahead`]), and so does a pick ahead of one
/// ([`picked_by_request`]). Neither stands under a document a binding of
/// which matches by a request's estimated uncached tokens: that fact is
/// stated of a hashed prompt, beside these ([`Made::estimated`]).
#[inline]
fn matched_of<'a>(request: &PlaceRequest<'a>) -> RequestFacts<'a> {
    let prompt = request.prompt;
    RequestFacts {
        model: request.model,
        phase: request.phase(),
        tenant: request
            .tenant
            .map_or_else(|| Identity::hashed(request.tenant_hash), Identity::plain),
        priority: request.priority,
        prompt_tokens: prompt_tokens_of(prompt.tokens),
        prompt_bytes: prompt_bytes_of(prompt.tokens, prompt.text),
        ..RequestFacts::default()
    }
}

/// What `request` states where one ask of its call finds it plain
/// ([`RequestMaker::plain`]), and `None` where it does not. `missed` are the
/// targets the call's earlier asks could not send to, and `places` the
/// places of its list the ask is held to ([`Call::admitted`]).
///
/// A first attempt that names nothing tried or missed, is held to no place
/// of its list, demands nothing, carries no encode item and asks no decode
/// again ([`PlaceRequest::asks_decode_again`]) is plain. Its size is the
/// one the request made would state.
///
/// The one test of it: the request made answers by it ([`Made`]), and so
/// does the ask that picks a place ahead of a making ([`place_ahead`]). A
/// request held ahead to the workers its route's rule takes is asked it
/// with no places: what it states but for them ([`Made::held`]).
#[inline]
fn plain_of(
    request: &PlaceRequest<'_>,
    missed: &[WorkerId],
    places: Option<&[u32]>,
) -> Option<Plain> {
    let first = request.attempt == 0 && request.tried.is_empty() && missed.is_empty();
    let first = first && places.is_none();
    let again = request.asks_decode_again();
    let asks_more = !request.demands.is_none() || request.encode.is_some() || again;
    (first && !asks_more).then(|| Plain {
        phase: request.phase(),
        wires: WireModes::NONE,
        prompt_tokens: prompt_tokens_of(request.prompt.tokens),
    })
}

/// The send a placement of `request` owes under no lease
/// ([`Placement::taken`]), behind the pointer of its encoders
/// ([`Encoders::owing`]): `engine`'s door, the `rank` of the target taken,
/// and what the request states of the send at `now`, the decision's
/// instant. That is the size a lease of the request's bare facts states
/// ([`Made::bare`]: its tokens, and its text's bytes where it states
/// none), and `now` on the engine's clock, the instant such a lease is
/// issued at: a count of sends is so handed what the lease's dispatch
/// would hand it. A lease of the request made would state the same two:
/// its facts take the size from the prompt and the instant from the
/// decision. It reads the request and nothing of its making: the walk
/// asks it while the call's record of its misses is lent. Out of line, in
/// one call: the ask of a request whose placement owes no send keeps its
/// body.
#[inline(never)]
fn owing(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    now: Instant,
    rank: (WorkerId, u16),
) -> Encoders {
    let prompt = request.prompt;
    let tokens = prompt_tokens_of(prompt.tokens);
    let stated = Unleased {
        size: SendSize::stating(tokens, prompt_bytes_of(prompt.tokens, prompt.text)),
        issued_micros: engine.clock.micros(now),
    };
    Encoders::owing(engine.object, rank, stated, now)
}

/// An ask's answer where the place `pick` names is its request's whole
/// answer ([`ask_seeded`]), under a document whose counts of sends take a
/// lease's dispatch
/// ([`InForce::owes_sends_unadmitted`](super::document::InForce)): the
/// placement on the worker at the place, which owes its send ([`owing`]).
/// The send names the worker as the lease of a noted pick names it
/// ([`single::noted`](super::single::noted)): by the id the list's records
/// hold for the place ([`named`]), at the rank its registration states
/// ([`worker_rank`]). It is dated at `dated`, the instant the pass read,
/// and at this call's own where the pass read none: a place dates nothing.
/// `key` is the routing value the placement names.
///
/// A worker its route's rule refuses joins the ones the call missed, the
/// rule is asked of the list, and the call's next ask answers, as that
/// ask's own arm has it for a pick whose record stands: the rule is asked
/// on of no list under a document that takes a word on a lease
/// ([`asks_on`]).
///
/// Out of line: a place of a document that counts no send pays one test of
/// that document's word, ahead of this call.
///
/// # Errors
///
/// [`Unplaced::NoWorkers`] where the list holds no worker at the place,
/// and what the call's next ask answers behind a worker the rule refuses.
#[inline(never)]
fn placed_owing<'a, const RULE: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
    pick: AlonePick,
    key: Option<&'a str>,
    dated: Option<Instant>,
) -> Result<Placement<'a>, Unplaced> {
    let worker = worker_picked(engine, list, pick).ok_or(Unplaced::NoWorkers)?;
    let id = named(engine, list, pick.place).ok_or(Unplaced::NoWorkers)?;
    if RULE && !admitted(request, worker.as_ref()) {
        call.missed.push(id);
        hold_to_rule(request, list, None, &mut call.admitted)?;
        return call.again(|call| ask::<RULE, false>(engine, request, list, call));
    }
    let now = dated.unwrap_or_else(Instant::now);
    let mut placement = Placement::alone(Arc::clone(worker), engine.label_at(pick.profile));
    placement.routing_key = key;
    placement.encoders = owing(engine, request, now, (id, worker_rank(worker.as_ref())));
    Ok(placement)
}

impl<'a> Made<'_, 'a> {
    /// [`RequestMaker::make`] behind what the request states of a lent
    /// ring (`stated`): the request's facts and its constraints. In line
    /// in its two callers: the making of a request that lends no ring, and
    /// of one that lends a ring.
    #[inline(always)]
    fn request_of<'w>(&'w self, spec: &'w AppliedSpec, stated: Stated<'a, 'w>) -> Request<'w> {
        let request = self.request;
        let (keys, ring, places, decode_places) = stated;
        let session_key = keys.session.map_or(Identity::NONE, |derived| derived.key);
        self.key.set(session_key.plain);
        // The headers the document's view shows a stage, each named by its
        // place in that list. A value that is not text is passed over. A
        // view that lists no header states none: no list is made for it,
        // and the request's keys are not asked.
        let headers: &[Header<'_>] = if spec.view_headers().next().is_none() {
            &[]
        } else {
            // The header the routing value came from was read for the key.
            // Where the key's text is that header's whole value, the text
            // states the header and the header is read no second time.
            let whole = keys.session.filter(|_| spec.hands_keys_whole());
            let own = whole.and_then(|derived| match derived.source {
                KeySource::Header(name) => derived.key.plain.map(|text| (name, text)),
                KeySource::Rid => None,
            });
            let made = match own {
                // Nothing of the key is handed to this list's maker: a
                // request with no key pays nothing for the other's road.
                None => self
                    .headers
                    .get_or_init(|| shown(spec, request.headers, |_| None)),
                Some((from, text)) => self.headers.get_or_init(move || {
                    shown(spec, request.headers, move |name| {
                        (from == name).then_some(text)
                    })
                }),
            };
            made.as_slice()
        };
        let mut facts = RequestFacts {
            model: request.model,
            // The partition's, with a prompt or with none: a plugin's view
            // states the seed of a request that carries no block too.
            namespace_seed: request.prompt.seeds.partition,
            phase: request.phase(),
            // The text where the host hands it, else the fingerprint it
            // states: zero is the absent key's.
            tenant: request
                .tenant
                .map_or_else(|| Identity::hashed(request.tenant_hash), Identity::plain),
            priority: request.priority,
            streaming: request.streaming,
            max_output_tokens: request.max_output_tokens,
            // A key that leaves in the clear is the one the placement names,
            // and its caller counts the request under it on its worker: the
            // count a capped sessions rule reads off the list's records.
            session_counted: session_key.plain.is_some(),
            session_key,
            // The one place the word is set: the prefix form of a ring
            // reads it, and places such a request by its prompt.
            session_key_from_rid: keys
                .session
                .is_some_and(|derived| !leads_a_prompt(derived.source)),
            client_key: keys.client_key,
            ring,
            ring_positions: places,
            decode_ring_positions: decode_places,
            attempt: request.attempt,
            tried: request.tried,
            budget_micros: self.budget_micros,
            headers,
            media: request.media,
            seed: fresh_seed(),
            ..RequestFacts::default()
        };
        let (tokens, text) = (request.prompt.tokens, request.prompt.text);
        if spec.reads_no_block() {
            // Nothing under the document reads a block of a request: no
            // hashes' value is made and no cell is filled, and no model's
            // block size is looked up. The prompt's sizes are written as
            // that value writes them.
            let (sized, seeds) = (spec.needs().prompt_size, request.prompt.seeds);
            PromptHashes::sizes_into(&mut facts, tokens, text, sized, seeds);
        } else if tokens.is_some() || text.is_some() {
            // Whether the request's caller's ring places it, under a
            // document whose prefix rings alone read the hashes. The
            // document's word is asked first: under any other document no
            // place is read. A pair whose sides are stated apart is placed
            // where each side states a place: a side that states none is
            // keyed by its blocks, on its stage's own ring. The answer is
            // one bit, made ahead of the cell: read by the cell's maker,
            // the ring and its places cost every made request 23 to 27
            // instructions.
            let placed = spec.hashes_keyed_on_rings_alone()
                && ring.is_some()
                && !places.is_empty()
                && decode_places.is_none_or(|places| !places.is_empty());
            // Under the decision's own document, as the keys are.
            let hashes = self.hashes_of_call(spec, placed);
            hashes.write_to(&mut facts);
            // Under a document a binding of which matches by a request's
            // estimated uncached tokens, what a worker holds of the hashes
            // just written is stated beside them, out of line: the call's
            // one count, taken here where no statement of the request took
            // it yet. A request hashed under any other document pays this
            // one test of the engine's word.
            if spec.engine().matches_by_estimate() {
                facts.held_blocks = self.held_blocks(spec, hashes);
            }
        }
        // The document's word, like the keys: read from the generation
        // that decides. A request over one list, or over none, states no
        // later decode whatever its caller says: the word is a pair's, as
        // the plain test reads it. An encode request whose decode is held
        // to the ones that take images, by its demand or by the preference
        // of references beside pixels, states none either: a decode asked
        // again reads no image fact. Nor does one that leaves a part of
        // its hard demand to its encoders: a decode asked again takes no
        // items and would hold the decode to the whole. A pair held to the
        // two workers it names states none, and neither does one whose
        // decision counts the number its decode is named by: a decode asked
        // again would be picked by the pair's routing value. The holds are
        // read last, so a request that asks no decode again reads none of
        // them.
        let later = request.asks_decode_again()
            && spec.decode_pick() == DecodePick::AfterPrefill
            && !self.of_call.is_some_and(|call| call.named == Named::Both)
            && self.named_decode.is_none()
            && !request.encode.is_some_and(|items| {
                items.holds_decode_to_images(request.media.holds_pixels())
                    || splits(&items, request.demands)
            });
        // A binding found ahead of a making is found by the facts stated
        // there, and the decision finds one by the facts made here.
        debug_assert!(
            self.found_alike(spec, &facts),
            "the facts stated with no request made find the binding the made request finds"
        );
        Request {
            id: request.request_id.map_or(&[], str::as_bytes),
            facts,
            constraints: Constraints {
                excluded: self.missed,
                places: self.places,
                decode_later: later,
                counted_on_decode: request.counted_on_decode,
                demands: request.demands,
                target_worker: self.named_decode,
                ..Constraints::default()
            },
        }
    }
}

impl RequestMaker for Made<'_, '_> {
    fn model(&self) -> &str {
        self.request.model
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        // The request's place is taken at the first making: a later one
        // asks the ring nothing, and nothing is hashed again. A request
        // that lends no ring states no place, and it is made apart from
        // one that lends a ring: no statement of a ring meets its making.
        match self.request.ring {
            None => self.request_of(spec, (self.keys(spec, |_, _| None), None, &[], None)),
            Some(ring) => self.request_of(spec, self.stated(spec, ring)),
        }
    }

    fn shadow_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        shadow: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        let ring = self.request.ring?;
        // The shadow profile alone is asked what a deciding profile is.
        let (engine, profiles) = (spec.engine(), (Some(usize::from(shadow)), None));
        let (_, ring, places, _) = if engine.key_place_of(profiles) {
            self.stated_key::<true>(spec, ring)
        } else {
            let rule = engine.head_rule_of(profiles)?;
            // A pair's two sides' shadows may cut the request by two
            // rules: two sides, so two rules at most. The first to ask
            // fills `heads`; one of another rule fills the decode side's
            // list, which no live side fills where a shadow asks. A
            // routing value that leads the prompt is asked of the lender
            // once a rule.
            let first = usize::from(*self.shadow_heads.get_or_init(|| shadow));
            let heads = match engine.head_rule_of((Some(first), profiles.0)) {
                Some(_) => &self.heads,
                // A lender that placed no head under the first rule is
                // asked about none under the second.
                None if self.heads.get().is_some_and(|heads| heads.unplaced) => return None,
                None => &self.decode_heads,
            };
            self.stated_heads::<true>(spec, ring, rule, heads)
        };
        Some((ring?, places))
    }

    // What its ask finds the request to state ([`plain_of`]): the ask's
    // missed targets and its places are the ones this request is made
    // with.
    fn plain(&self) -> Option<Plain> {
        plain_of(self.request, self.missed, self.places)
    }

    // By the sources its binding names in the decision's document, read
    // as the making reads them ([`Self::keys`]): a request its call makes
    // with no key states none, and neither does one whose binding names no
    // source. What is derived here is kept for that making.
    fn states_session_key(&self, spec: &AppliedSpec) -> bool {
        let request = self.request;
        if self.of_call.is_some_and(|call| call.unkeyed) {
            return false;
        }
        let Some(sources) = spec.key_sources_by_lookup(request.model, request.phase()) else {
            return false;
        };
        let session = sources.session(&ByKeptName::of(request), request.request_id);
        self.said.set(session);
        self.said_under.set(Some(spec.generation()));
        session.is_some()
    }

    // By the client sources its binding names in the decision's document,
    // read as the making reads them ([`Self::keys`]): a request its call
    // makes with no key states none, and neither does one whose binding
    // names no source. The engine asks behind a first word that found no
    // routing value, under the same document, and what is found here is
    // kept for that making.
    //
    // Out of line: the short path asks it at a ring's place alone, and its
    // body stays out of every other pick's code.
    #[inline(never)]
    fn states_client_key(&self, spec: &AppliedSpec) -> bool {
        let request = self.request;
        if self.of_call.is_some_and(|call| call.unkeyed) {
            return false;
        }
        let Some(sources) = spec.key_sources_by_lookup(request.model, request.phase()) else {
            return false;
        };
        let client = sources.client(&ByKeptName::of(request));
        self.said_client.set(Some(client));
        client.is_some()
    }

    // The id the request made states, read where its caller stated it: no
    // request is made for it.
    fn request_id<'w>(&'w self, _: &'w AppliedSpec) -> &'w [u8] {
        self.request.request_id.map_or(&[], str::as_bytes)
    }

    // The id its host states for a kept decision alone: the word it
    // stated, or else the value of the header it named, read here and
    // nowhere ahead of the call.
    fn explain_id(&self) -> &[u8] {
        let request = self.request;
        match (request.explain_id, request.explain_id_header) {
            (Some(id), _) => id.as_bytes(),
            (None, Some(name)) => request.headers.header(name).unwrap_or(&[]),
            (None, None) => &[],
        }
    }

    // Asked where a plain request's pick is leased, ahead of its making:
    // the hashing counts the text of a request that is made, so a text is
    // passed over once. The lease is its decision's document's, and so is
    // the flag: the engine may hold another document in force by now.
    fn prompt_chars(&self) -> u32 {
        let prompt = self.request.prompt;
        prompt_chars_of(prompt.tokens, prompt.text, self.sized)
    }

    // The text's bytes, for the same lease: its length is at hand.
    fn prompt_bytes(&self) -> u32 {
        let prompt = self.request.prompt;
        prompt_bytes_of(prompt.tokens, prompt.text)
    }

    // The caller's own naming, handed on: nothing else reads the field.
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        self.request.prompt.entry?.token_key(page)
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        self.request.prompt.entry?.text_key()
    }

    // The walk's own read of a target, made ahead of the walk for the
    // write of where the prompt went, a lent tree's, a lent placement
    // map's or the record's: each worker of the target ready, and admitted
    // by the route's rule, which is asked of a worker that is ready and of
    // no other. A single request's target is its one worker, and a pair's
    // is its prefill and its decode, in a pair's two lists or an encode
    // request's.
    //
    // A rule that panics here panics inside a decision, where the engine's
    // own catch would answer it as a decision that faulted. It is the
    // caller's rule, and its panic is the caller's: the panic is kept, no
    // later target is asked or stored, and the call raises it again behind
    // the decision ([`raise`]). The walk catches the rule's panic the same
    // way where it asks ([`walk`]).
    //
    // Each answer is kept ([`Sent`]), a pair's by its side: the call's pick
    // takes it, so a worker is read and its rule asked once a decision. A
    // pair's targets share workers, their prefill first of all: one that
    // an earlier target was asked of answers as it did.
    fn sends_to(&self, target: &Target) -> bool {
        match self.request.lists {
            WorkerLists::None => true,
            WorkerLists::Single(list) => self.asks(list, target.position, &self.sent),
            WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                let side = |list: LentList<'_>, place: u32, kept: &Cell<Sent>| {
                    let held = kept.get().answer(place);
                    held.unwrap_or_else(|| self.asks(list, place, kept))
                };
                target.pair.is_some_and(|pair| {
                    (self.decode_alone || side(lists.prefill, target.position, &self.sent))
                        && side(lists.decode, pair.decode_position, &self.decodes)
                })
            }
        }
    }

    // The call's own read of an encoder a decision placed, made ahead of
    // that read for the write of where the prompt went: ready, on one read
    // of its state. The route's rule is asked of no encoder. The answer is
    // kept ([`Answered`]) and the call takes it, so an encoder is read once
    // a decision, however many the request's items are placed on.
    fn sends_to_encoder(&self, position: u32) -> bool {
        let WorkerLists::Encode(lists) = &self.request.lists else {
            return true;
        };
        let kept = self.encoders.borrow().answer(position);
        kept.unwrap_or_else(|| {
            let worker = lists.encoders.workers.get(position as usize);
            let sendable = worker.is_some_and(|worker| ready(worker.as_ref()));
            self.encoders.borrow_mut().0.push((position, sendable));
            sendable
        })
    }
}

impl LendsLists for Made<'_, '_> {
    // The lists the ask is lent: the request's own, but for an ask of a
    // pair or of an encode request that is held to its route's rule
    // ([`pair`]).
    fn workers(&self) -> WorkerLists<'_> {
        *self.lists
    }
}

impl Made<'_, '_> {
    /// The lists the ask is lent, where they stand
    /// ([`LendsLists::workers`] hands the same lists by value): the pass
    /// that decides a pair reads its two lists of them and copies none.
    pub(super) fn lists(&self) -> &WorkerLists<'_> {
        self.lists
    }

    /// The ticket the request's host hands back with it, at the ticket's
    /// turn ([`PlaceRequest::ticket`]).
    pub(super) fn ticket(&self) -> Option<Ticket> {
        self.request.ticket
    }

    /// Whether the call's first ask was its request's first: the request
    /// states neither a ticket ([`PlaceRequest::ticket`]) nor an ask made
    /// again ([`PlaceRequest::asked_again`]). Either says that another
    /// call asked the request first, under a document that this call
    /// cannot name.
    pub(super) fn arrived(&self) -> bool {
        self.request.ticket.is_none() && !self.request.asked_again
    }

    /// Writes `amount` in the cell that the call's request lends, as the
    /// amount that a limit's refusal of it names
    /// ([`PlaceRequest::refusal_amount_kept`]). The limits' step says it where
    /// it refuses a made request
    /// ([`admitted::charge`](super::admitted::charge)). A request that the
    /// step refuses ahead of a making takes the amount from the step's
    /// shed ([`names_amount`]).
    pub(super) fn refused_for(&self, amount: Option<LimitAmount>) {
        if let Some(kept) = self.request.refusal_amount_kept {
            kept.set(amount);
        }
    }

    /// Whether the call sends to the worker at `place` of `list`, one
    /// worker of a target ([`RequestMaker::sends_to`]). The answer is kept
    /// in `kept`.
    fn asks(&self, list: LentList<'_>, place: u32, kept: &Cell<Sent>) -> bool {
        let Some(worker) = list.workers.get(place as usize) else {
            return false;
        };
        let worker = worker.as_ref();
        if self.panicked.get().is_some() {
            return false;
        }
        let mut sent = kept.get();
        let sendable = ready(worker)
            && self.request.admits.is_none_or(|admits| {
                match catch_unwind(AssertUnwindSafe(|| admits(worker))) {
                    Ok(admitted) => admitted,
                    Err(panic) => {
                        drop(self.panicked.set(panic));
                        false
                    }
                }
            });
        sent.keep(place, sendable);
        kept.set(sent);
        sendable
    }
}

/// Why a call gave a controller's answer up: the answer picked, and the
/// call did not take what it picked. More words may be added.
///
/// - A placing call says it ([`InProcess::place_by`], and
///   `Asked::place_saying` under the feature `follower`): the host's own
///   engine decided the request all the same.
/// - A pair's decode call says it, under the feature `follower`
///   (`Placement::decode_placed_saying`, and the same on a pair's decode
///   side): what was given up is the side the call issued, and the first
///   decision's decode is sent. A call refused by name says no word,
///   though what its answer issued is given back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GivenUp {
    /// The answer was held past its lease's dispatch deadline at the
    /// call. Its lease was given up as abandoned. For a decode call the
    /// deadline is the one of the side the call issued, read at the
    /// second half, and that side was given up as abandoned.
    PastDeadline,
    /// None of the answer's targets held at the call, by the rule
    /// `Asked::place` reads: for a pair, both its workers and what its
    /// host states beside the lists; for an encode request, its encoders
    /// too. None holds for an encode request whose tables turned across
    /// the wait. A lease the answer carried was given up as a commit that
    /// failed. For a decode call, none of the answer's decodes held, by
    /// the rule `Placement::decode_placed` reads, and the side the call
    /// issued was given up as a commit that failed.
    NoTargetHeld,
}

/// A controller's answer to one request, on a build with no client of a
/// controller (the feature `follower` off). No call makes one there, and
/// the type has no value: it stands so that a host writes its placing
/// path once ([`InProcess::place_by`]). Where a client is built, this name
/// is the answer `InProcess::place_asked` waits for, and a build with one
/// holds everything this one declares.
#[cfg(not(feature = "follower"))]
pub struct Asked<'k, G> {
    /// No value of this type exists.
    never: Infallible,
    /// What the built type borrows of its host.
    borrows: PhantomData<&'k G>,
}

#[cfg(not(feature = "follower"))]
impl<G> fmt::Debug for Asked<'_, G> {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.never {}
    }
}

#[cfg(not(feature = "follower"))]
impl<G: Generation> Asked<'_, G> {
    /// Whether the controller's answer is its own refusal of the request.
    /// Never called: no answer stands on this build.
    #[must_use]
    pub fn refused(&self) -> bool {
        match self.never {}
    }
}

/// A held request's place in its admission's order. The engine issues it
/// with [`Unplaced::Held`], and its host hands it back: to wait for its
/// turn ([`InProcess::turn`]), to place the request at that turn
/// ([`PlaceRequest::ticket`]), or to give it up ([`InProcess::give_up`]).
/// The engine alone makes one: a host copies, compares and reads the one
/// it was handed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Ticket {
    /// The ticket's number in its engine: no two tickets a process issues
    /// bear one number.
    pub id: u64,
    /// The longest wait left to the ticket when it was issued, in
    /// microseconds.
    pub max_wait_micros: u32,
}

/// How a ticket's wait ended ([`InProcess::turn`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Turn {
    /// The ticket's turn came: its host places the request again, with
    /// the ticket.
    Now,
    /// The ticket's longest wait passed. Its host refuses the request,
    /// with the retry hint.
    Waited {
        /// The seconds after which a retry may find room.
        retry_after_secs: u16,
    },
    /// The step was closed, at the host's shutdown. The host refuses the
    /// request, with the retry hint.
    Closed {
        /// The seconds after which a retry may find room.
        retry_after_secs: u16,
    },
}

/// Why a request has no worker. The engine says why, and its caller answers
/// its client by it: a status and its words are the caller's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unplaced {
    /// The engine shed the request. A caller answers by `reason`: the
    /// model's workers are overloaded ([`ShedReason::Saturated`]), it has
    /// no worker for the request ([`ShedReason::NoEndpoints`]), a queue is
    /// at its limit or, under the name `admission-limit`, a rate limit's
    /// budget has no room for the request ([`ShedReason::FlowLimit`]), the
    /// decision's time passed ([`ShedReason::Deadline`]), or the policy
    /// declined the request ([`ShedReason::PolicyDeclined`]).
    Shed {
        /// Why.
        reason: ShedReason,
        /// The stage that left no worker, what of the request the engine
        /// does not decide, or what of the request ended its call: a
        /// route's rule that takes no worker of the list (`admits`), a
        /// budget the call's earlier decisions used up (`budget`), a
        /// worker the request names that cannot take it
        /// (`target-worker`). Under [`ShedReason::PolicyDeclined`] the
        /// name `binding` says that the spec in force binds no plan of
        /// the request's kind for its model: a caller answers that no
        /// retry changes it. Two sheds of a pair over whole lists name a
        /// stage by the list judged, which may be another than the one
        /// that ended a pass
        /// ([`Shed::emptied_by`](crate::engine::decision::Shed::emptied_by)).
        /// A caller answers by three of these names, each a constant of
        /// the crate: [`BINDING`], [`PROFILE_OVERRIDE`] for a named
        /// profile its binding cannot take, and [`TARGET_WORKER`], under
        /// which a shed is a decline whatever its reason: one method
        /// reads the three ([`Unplaced::declined`]). Three names are read
        /// as a type instead ([`Unplaced::refusal`]): a limit's refusal,
        /// a full hold's and a closed step's. A caller's refusal line can
        /// name it.
        emptied_by: &'static str,
        /// The seconds after which a retry may find room: a caller's
        /// retry hint. Under the name `admission-limit` the engine
        /// counts it from the limit's budget, and zero says that no
        /// retry helps: the request asks more than a whole budget
        /// ([`Shed::retry_after_secs`](crate::engine::decision::Shed::retry_after_secs)).
        retry_after_secs: u16,
        /// The side of a pair this refusal is for, by the one definition
        /// at the decision's field
        /// ([`Shed::side`](crate::engine::decision::Shed::side)): a
        /// pair's caller answers for that role. A decision's own side
        /// passes as it is. A pair shed under the worker it names
        /// (`target-worker`) names the side that worker was missed on:
        /// the side its number reached nobody on, or the side its
        /// decision was left with nobody on. Where no pair the call named
        /// could be sent to, that is the decode side where a target of
        /// the call's last ask lost its decode alone, its prefill being
        /// one that could be sent to, and the prefill side otherwise. An
        /// encode request shed under that name names none where its
        /// encode pass refused the place the number reached, nor where
        /// the pass is laid for it and no pair its call named could be
        /// sent to. A
        /// first decision's shed as saturated that stands behind a rule
        /// names the side of the list the gateway's own pair selection
        /// judges there.
        /// `None` for a single request, for a pair refused
        /// before either side was read, and for a refusal behind the
        /// route's rule that is made of no one list its caller holds: the
        /// shed under the rule's name (`admits`), and a first decision's
        /// shed with no endpoint that stands where the rule takes no
        /// worker of a list, since the rule narrowed the lists that
        /// decision judged. A pair held to its named prefill alone
        /// answers both under `target-worker`, on the side of the list
        /// the rule took no worker of: the prefill side where the rule
        /// refuses the named prefill, whatever it would say of the
        /// decodes, and the decode side where it takes that prefill and
        /// no decode. A first decision's shed with no endpoint made where
        /// no prefill of the lists pairs with a decode keeps its side: the
        /// rule is not asked behind it.
        /// `None` too under the budget, and for what the call does not
        /// place.
        side: Option<PairSide>,
    },
    /// The engine queued the request. A caller that holds no request
    /// answers as for overloaded workers.
    Queued,
    /// An admission of the spec in force holds the request, on the ticket
    /// it carries. A host that said it holds requests
    /// ([`StageRegistry::holding_requests`](crate::stages::StageRegistry::holding_requests))
    /// keeps the request and its connection, waits for the ticket's turn
    /// ([`InProcess::turn`]) and places the request again with the ticket
    /// ([`PlaceRequest::ticket`]). The ticket is this engine's own
    /// admission's, or its controller's where the host asks one
    /// (`InProcess::place_asked`): the same calls take both. A host that
    /// holds no request reads a controller's queue as [`Self::Queued`].
    Held(Ticket),
    /// The caller's admission limit alone left a pair's request no prefill
    /// ([`PairAdmission::has_capacity`](crate::engine::PairAdmission::has_capacity)):
    /// a prefill with an open partner stands but for its limit, and no
    /// such prefill is under its limit. A partner is open where the decode
    /// side's hard filters keep it, and where the binding's all-vetoed
    /// rule lifts the overload veto for a decode pool that is over its
    /// thresholds whole. The pair's default answers this too, where the
    /// one prefill it took by load is at its limit. The request is not
    /// refused: its caller waits for a prefill's room and places it again.
    /// A rule the request states is asked before the call answers this:
    /// at the count of a request that names its worker, and else behind
    /// the call's first decision.
    /// Outside that default, a prefill at its limit with no open partner
    /// makes no request wait: a request with no other prefill is answered
    /// its shed. A document with no capacity filter never answers this.
    PrefillsFull,
    /// The call's decisions named workers and none of their targets could
    /// be sent to when the call came to it: a target holds where its
    /// worker, and a pair's decode beside it, is ready, let through by its
    /// circuit breaker and admitted by its route's rule. A caller answers
    /// that it has no worker for the request.
    ///
    /// For a single request, for a pair and for an encode request's pair,
    /// a rule that answers each worker one way within a call is not the
    /// cause: a request whose rule takes no worker of a list is shed,
    /// under the rule's name (`admits`), by its first decision's shed
    /// where that stands, or by a pair's one decision more over the rule's
    /// prefills, and one whose rule takes some is decided among
    /// them. Under a profile that filters by health a list
    /// with no ready worker is shed by that filter. So this answer is left
    /// for a worker that stopped being ready between a decision's read of
    /// it and the send, for a profile that lists no such filter, and for a
    /// rule that refused as a pick a worker it took when it was asked of
    /// the list.
    ///
    /// An encode request has no worker also where each decision of its
    /// call named an encoder that could not be sent to.
    NoWorkers,
    /// The engine refused the call's last decision, for the reason it
    /// carries: it made none in its place. Where the call decided again,
    /// the decisions it gave up stand behind this one. The fault is the
    /// deciding side's own and not the fleet's state: a caller answers
    /// that the decision failed, and gives no retry hint.
    Refused(DecisionRefused),
}

/// What a caller answers by where the name a request was shed under says
/// more than its reason ([`Unplaced::refusal`]). A later name of the engine
/// joins here, and a caller that reads this type reads no name itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Refusal {
    /// A limit of the spec in force refused the request: the engine shed
    /// it under [`ADMISSION_LIMIT`]. A caller answers that the request is
    /// over a rate limit.
    Limit {
        /// The seconds after which a retry may pass the limit: a caller's
        /// retry hint. `None` where no retry helps, which the engine says
        /// as a hint of zero under this name.
        retry_after: Option<NonZeroU16>,
    },
    /// An admission of the spec in force holds its `queue_size` tickets,
    /// and the request would have taken one: the engine shed it under
    /// [`ADMISSION`]. A caller answers that the hold is full.
    Full {
        /// The seconds after which a retry may find a ticket: a caller's
        /// retry hint, and `None` where the engine stated none.
        retry_after: Option<NonZeroU16>,
    },
    /// The admission step is closed, at its host's shutdown
    /// ([`InProcess::close_admission`]): the engine shed the request under
    /// [`ADMISSION_CLOSED`]. A caller answers that it is shutting down.
    Closed {
        /// The seconds after which a retry may find the step open again:
        /// a caller's retry hint, and `None` where the engine stated none.
        retry_after: Option<NonZeroU16>,
    },
}

/// What the engine declined a request by name for ([`Unplaced::declined`]):
/// the answers a host gives where a decline is no shed of load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Declined {
    /// The policy spec in force binds no plan of the request's kind for
    /// its model: the engine's decline under [`BINDING`], for no side. No
    /// worker's state caused it and no retry changes it: a host answers
    /// that the model has no such plan, and gives no retry hint.
    Unbound,
    /// The request names a profile that its binding cannot take: the
    /// engine's decline under [`PROFILE_OVERRIDE`], for any side. The
    /// request's own fault and no state of the fleet: a host answers that
    /// it cannot take the name, and gives no retry hint.
    Profile,
    /// Any other decline, with the name the engine declined the request
    /// under: a stage, a picker or a rule that picked nobody, a part of
    /// the request the engine does not place, or the worker the request
    /// names that cannot take it ([`TARGET_WORKER`]). A host answers as
    /// it does where a policy of its own declines a request, and its
    /// refusal can name what declined.
    By(&'static str),
}

impl Unplaced {
    /// The engine's typed word of this refusal, where the name the request
    /// was shed under has one: a limit's, a full hold's or a closed step's.
    /// The name alone decides: a shed for the same reason under another
    /// name answers `None`, as every other answer does, and its caller
    /// answers by the reason.
    #[must_use]
    pub fn refusal(&self) -> Option<Refusal> {
        let Self::Shed {
            emptied_by,
            retry_after_secs,
            ..
        } = *self
        else {
            return None;
        };
        let retry_after = NonZeroU16::new(retry_after_secs);
        match emptied_by {
            ADMISSION_LIMIT => Some(Refusal::Limit { retry_after }),
            ADMISSION => Some(Refusal::Full { retry_after }),
            ADMISSION_CLOSED => Some(Refusal::Closed { retry_after }),
            _ => None,
        }
    }

    /// Whether the engine declined the request by name
    /// ([`ShedReason::PolicyDeclined`]), and under which name: the one
    /// read of the three names a host answers by ([`BINDING`],
    /// [`PROFILE_OVERRIDE`], [`TARGET_WORKER`]). `None` for a shed of
    /// another reason under any other name, and for an answer that is no
    /// shed.
    ///
    /// The engine declines an unbound request under `binding` ahead of
    /// either side, so that decline names no side ([`Declined::Unbound`]).
    /// No policy spec that names a stage of that name validates. A stage
    /// that answers the name all the same, which only a host's own code
    /// can put in a plan, reads as the engine's own where it declines for
    /// no side, and as any other decline where it names one. A request
    /// that names a profile its binding cannot take is declined under
    /// `profile-override`, whichever side it names
    /// ([`Declined::Profile`]). A shed under the worker the request names
    /// (`target-worker`) is a decline whatever its reason
    /// ([`Declined::By`]): a host's own pass answers a target that its
    /// policy finds nowhere as that policy's decline.
    ///
    /// The two typed reads share no shed. A shed the engine's typed word
    /// reads ([`Unplaced::refusal`]) is no decline here, whatever its
    /// reason: a closed admission step's bears this one. So a host asks
    /// the two in either order.
    #[must_use]
    pub fn declined(&self) -> Option<Declined> {
        if self.refusal().is_some() {
            return None;
        }
        match *self {
            Self::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: BINDING,
                side: None,
                ..
            } => Some(Declined::Unbound),
            Self::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: PROFILE_OVERRIDE,
                ..
            } => Some(Declined::Profile),
            Self::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by,
                ..
            }
            | Self::Shed {
                emptied_by: emptied_by @ TARGET_WORKER,
                ..
            } => Some(Declined::By(emptied_by)),
            _ => None,
        }
    }
}

/// Whether `worker` can be sent to now: ready, and let through by its
/// circuit breaker, on one read of its state. What a caller alone knows of
/// a worker at the instant of a send. The overload veto and the liveness
/// veto are the decision's own, and a pick that lifted one stands.
pub(super) fn ready(worker: &dyn Worker) -> bool {
    ready_by(worker.routing_state())
}

/// [`ready`] by a state its caller read: one read of a worker says its
/// vetoes too.
pub(super) const fn ready_by(state: RoutingState) -> bool {
    state.healthy && state.can_execute
}

/// Whether the route's own rule admits `worker` ([`PlaceRequest::admits`]):
/// every worker, for a request that states none.
fn admitted(request: &PlaceRequest<'_>, worker: &dyn Worker) -> bool {
    request.admits.is_none_or(|admits| admits(worker))
}

/// Whether `request` can be sent to `worker` now: the worker is ready
/// ([`ready`]) and its route's own rule admits it. The rule is asked of a
/// worker that is ready, and of no other.
pub(super) fn sendable(request: &PlaceRequest<'_>, worker: &dyn Worker) -> bool {
    ready(worker) && admitted(request, worker)
}

/// The refusal of a request this call does not place, by name: the shed a
/// decision answers for what no stage of it runs.
const fn declined(stated: &'static str) -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::PolicyDeclined,
        emptied_by: stated,
        retry_after_secs: 1,
        side: None,
    }
}

/// The engine's one decision for `made` ([`InProcess::decide_at`]): the
/// place it answers, or `None` with its whole decision written into
/// `whole`, the room its caller keeps ([`Loaded::decide_into`]); and the
/// instant it was dated at. A place dates nothing: no clock is read for
/// it, but for the record of one that is kept as a sample
/// ([`InProcess::explained`]). A single's ask and a pair's decide here,
/// three lists with no item
/// stated among the pairs. An encode request's items are decided with its
/// pair in one call ([`Loaded::decide_encode_into`]), and a decode decided
/// again is asked through its guard ([`decode_again`]).
///
/// `plain` is what the ask found the request to state ([`plain_of`]),
/// where the decision is to ask one pick for the request's place first.
/// `None` asks no such pick: the request is not plain, its ask picked for
/// the place ahead of this decision ([`place_ahead`]), or it is a pair's,
/// whose place no one pick decides. A request held ahead to the workers
/// its route's rule takes is not plain: the decision asks `made` of the
/// hold, and picks among those workers ([`Made::held`]).
///
/// The engine's catch is built into each ask of the call
/// ([`InProcess::caught`]), and the decision's pass stands behind it in
/// one function of its own ([`decide_pass`]), which takes its words as a
/// function's arguments. Where the catch held the pass as its closure,
/// the compiler's own count of the pass's size said where the pass
/// stood. Built into this function it kept the catch's words beside its
/// own: 11 to 18 instructions more on a decision the call placed. A pass
/// that grew past the count stood out of line as the closure and read its
/// words out of its ask's frame: 18 to 34 instructions more. Both are
/// counted with Callgrind.
#[inline]
pub(super) fn decide(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    plain: Option<Plain>,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> Result<(Option<AlonePick>, Option<Instant>), DecisionRefused> {
    let dated = Cell::new(None);
    let alone = engine.caught(|| decide_pass(engine, made, plain, &dated, whole))?;
    Ok((alone, dated.get()))
}

/// The pass of [`decide`] behind its catch ([`Loaded::placed_or`]), over
/// the request as the engine's own call made it. `dated` takes the instant
/// the decision is dated at, where the pass reads the clock.
///
/// Out of line, whatever its size: the one function the call's asks
/// share.
#[inline(never)]
fn decide_pass(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    plain: Option<Plain>,
    dated: &Cell<Option<Instant>>,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> Result<Option<AlonePick>, DecisionRefused> {
    let clock = || {
        let now = Instant::now();
        dated.set(Some(now));
        now
    };
    engine.placed_or(made, Some(made), || plain, clock, whole)
}

/// The pick of a whole decision, or why the decision placed nothing: its
/// shed, with the reason and the stage that left nobody, or its queue. A
/// queue is answered as queued whatever number it names. A controller's
/// answer is read here, and the asked call's second half reads its queue
/// again for a host that holds requests. A decision of this engine's own
/// is read by [`picked_own`].
pub(super) fn picked(decision: &Decision) -> Result<&Pick, Unplaced> {
    match decision {
        Decision::Pick(pick) => Ok(pick),
        Decision::Shed(shed) => Err(Unplaced::Shed {
            reason: shed.reason,
            emptied_by: shed.emptied_by,
            retry_after_secs: shed.retry_after_secs,
            side: shed.side,
        }),
        Decision::Queue(_) => Err(Unplaced::Queued),
    }
}

/// [`picked`] of a decision this engine made itself, as its own walk of a
/// decision's targets reads it. A queue there is the hold of an admission
/// of the engine's own spec: it hands the ticket on ([`Unplaced::Held`]),
/// and the engine's calls of a ticket know it.
fn picked_own(decision: &Decision) -> Result<&Pick, Unplaced> {
    match decision {
        Decision::Pick(pick) => Ok(pick),
        Decision::Queue(queue) => Err(Unplaced::Held(Ticket {
            id: queue.ticket,
            max_wait_micros: queue.max_wait_micros,
        })),
        Decision::Shed(_) => picked(decision),
    }
}

/// The workers of one target, as its caller's lists hold them: the worker
/// the request goes to, and a pair's decode.
pub(super) type Sides = (Arc<dyn Worker>, Option<Arc<dyn Worker>>);

/// One walk of a whole decision's targets, best first: the first target
/// that holds is taken. `sides` answers a target's workers where each can
/// be sent to, or the ids of those that cannot: a single request's worker,
/// or each side of a pair by its own id.
///
/// `None` where no target holds. The decision is then given up by name
/// ([`give_up`]), and the ids `sides` named join `missed`, each once: the
/// next decision is told to leave them out. A document's `not-tried`
/// filter does so while another worker is left, and steps aside where
/// none is.
///
/// What `sides` asks can panic, a route's own rule among it. A decision
/// that is leased is then given up by name, and the panic goes on to the
/// caller: a walk leaves no lease behind. A decision that is not leased
/// owes nothing, and its targets are asked with nothing between.
///
/// `owes` answers the placement's encoders for the rank of the target
/// taken ([`Placement::taken`]): the send it owes under no lease
/// ([`owing`]), and no encoder for a decision of which nothing is owed. It
/// is asked once, where a target is taken of a decision that is not
/// leased, and never of one that is: a leased walk pays nothing for it. A
/// walk that takes no target owes none: nothing was sent.
///
/// The decision is read in the room its call keeps it in. A walk writes it
/// nowhere but into a lease's guard: the placement's, or the one a
/// decision given up is released through.
///
/// # Errors
///
/// The decision's shed or its queue ([`picked`]).
#[inline]
pub(super) fn walk<'a>(
    engine: Loaded<'static, '_>,
    decided: &DecideOutcome,
    later: bool,
    now: Instant,
    missed: &mut Vec<WorkerId>,
    owes: impl FnOnce((WorkerId, u16)) -> Encoders,
    sides: impl Fn(&Target) -> Result<Sides, [Option<WorkerId>; 2]>,
) -> Result<Option<Placement<'a>>, Unplaced> {
    walk_naming_side(engine, decided, later, now, missed, None, owes, sides)
}

/// [`walk`], which names a side too. Where no target holds, `unsent` is
/// told the side the walk could not send to ([`Call::unsent`]): the decode
/// side where a target lost its decode alone, its prefill being one that
/// could be sent to, and the prefill side otherwise. A pair's ask hands
/// it. A walk that takes a target writes nothing, and a walk handed no
/// `unsent` names no side.
///
/// # Errors
///
/// The decision's shed or its queue ([`picked`]).
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "a decision as its call holds it, the call's records of a miss and what the placement owes under no lease"
)]
pub(super) fn walk_naming_side<'a>(
    engine: Loaded<'static, '_>,
    decided: &DecideOutcome,
    later: bool,
    now: Instant,
    missed: &mut Vec<WorkerId>,
    unsent: Option<&mut Option<PairSide>>,
    owes: impl FnOnce((WorkerId, u16)) -> Encoders,
    sides: impl Fn(&Target) -> Result<Sides, [Option<WorkerId>; 2]>,
) -> Result<Option<Placement<'a>>, Unplaced> {
    // The decision is the engine's own: the asked road places a
    // controller's pick by its own reads, and comes here for none.
    let pick = picked_own(&decided.decision)?;
    let mut failed = [[None; 2]; MAX_TARGETS];
    let mut ask = || {
        for (index, target) in pick.targets.iter().enumerate() {
            match sides(target) {
                Ok(sides) => return Some((index, sides)),
                Err(ids) => failed[index] = ids,
            }
        }
        None
    };
    let held = if decided.lease.is_some() {
        match catch_unwind(AssertUnwindSafe(ask)) {
            Ok(held) => held,
            Err(panic) => {
                give_up(engine.object, decided, later, now);
                resume_unwind(panic)
            }
        }
    } else {
        ask()
    };
    let Some((index, (worker, decode))) = held else {
        give_up(engine.object, decided, later, now);
        // A target that lost its decode alone had a prefill that could be
        // sent to. The rows are read once: for the side, and for the ids
        // the next decision is told.
        let mut decode_alone = false;
        for ids in failed {
            decode_alone |= matches!(ids, [None, Some(_)]);
            for id in ids.into_iter().flatten() {
                if !missed.contains(&id) {
                    missed.push(id);
                }
            }
        }
        if let Some(unsent) = unsent {
            *unsent = Some(if decode_alone {
                PairSide::Decode
            } else {
                PairSide::Prefill
            });
        }
        return Ok(None);
    };
    Ok(Placement::taken(
        engine, decided, later, now, index, worker, decode, owes,
    ))
}

/// Gives up a whole decision none of whose targets can be sent to. A lease
/// its pick was issued is released by name, and the stages that take a
/// release hear it. A decision that is not leased owes nothing.
pub(super) fn give_up(
    engine: &'static InProcess,
    decided: &DecideOutcome,
    later: bool,
    now: Instant,
) {
    if decided.lease.is_some() {
        DecisionGuard::holding(engine, GatewayId::LOCAL, decided.copied(), later, now)
            .released(ReleaseReason::CommitFailed, now);
    }
}

/// Holds the later asks of a call to the workers of `list` its route's
/// rule takes: a single request's one list, or one of a pair's two, a
/// list at a time. An encode request's pair is a pair here, with the items
/// the request carries or with none, and its encoders' list never comes
/// here. The rule is asked of every worker of `list`, ready or not, in the
/// list's order, among the places its caller states for the list
/// (`stated`, and every place for `None`). The places it takes are kept in
/// `held`, ascending, each once: a single request's in its call
/// ([`Call::admitted`]), and each of a pair's two beside the asks that are
/// lent them ([`pair`]). It is asked of a list once a call, while the call
/// holds no decision: behind the call's first decision none of whose
/// targets can be sent to, whether it refused them or they were not ready,
/// and behind a pair's or an encode request's first decision that sheds
/// the request: as saturated, or with no endpoint or for a wait where the
/// pair's own test sends it to the rule ([`pair::goes_to_the_rule`]). A
/// request that
/// states no rule keeps no places: its later asks are made over its lists
/// whole. A rule that panics here leaves no lease behind. Out of line: a
/// request whose first decision takes a target runs none of it. A single
/// request under a picker that takes turns is held ahead of its first
/// ask ([`hold_ahead`]): where that hold kept places, this one finds them
/// and asks nothing. Where it kept none and a decision named a worker,
/// the rule took every worker then, and this hold asks it of the list a
/// second time.
///
/// A worker that is not ready is asked too. A rule that takes no worker
/// is so told from a rule whose workers are not ready: the first is the
/// rule's own answer, and the second is the decision's, by the filter
/// that left nobody.
///
/// Here the rule's workers are found behind the call's first ask that
/// takes no target, so the two asks the call has left are made among
/// them ([`ASKS`]). A call held ahead of its first ask makes all three
/// among them ([`hold_ahead`]).
///
/// # Errors
///
/// The shed of a request whose rule takes no worker of the list
/// ([`ShedReason::NoEndpoints`], under `admits`): a single request is
/// asked no further decision. A pair's routine answers its first
/// decision's shed in its place where that shed stands, or the shed of
/// one decision more over the rule's prefills ([`pair::again`]).
#[cold]
#[inline(never)]
fn hold_to_rule(
    request: &PlaceRequest<'_>,
    list: Option<LentList<'_>>,
    stated: Option<&[u32]>,
    held: &mut Option<Vec<u32>>,
) -> Result<(), Unplaced> {
    if held.is_some() || request.admits.is_none() {
        return Ok(());
    }
    let workers = list.map_or(&[][..], |list| &list.workers[..]);
    let takes = |worker: &Arc<dyn Worker>| admitted(request, worker.as_ref());
    let places: Vec<u32> = match stated {
        None => (0..)
            .zip(workers)
            .filter_map(|(place, worker)| takes(worker).then_some(place))
            .collect(),
        // A place past the list's end names no worker: the caller's
        // places may be those of an older list.
        Some(stated) => stated
            .iter()
            .copied()
            .filter(|&place| workers.get(place as usize).is_some_and(takes))
            .collect(),
    };
    if places.is_empty() {
        return Err(shed_under_admits());
    }
    *held = Some(places);
    Ok(())
}

/// The shed of a request whose route's rule takes no worker of its list:
/// with no endpoint, under `admits`.
const fn shed_under_admits() -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: ADMITS,
        retry_after_secs: 1,
        side: None,
    }
}

/// Whether the rule that refused a pick is asked on of the pick's list
/// ([`asked_on`]): under the crate's own `passthrough`
/// ([`Engine::picks_in_order`](crate::engine::framework::Engine::picks_in_order)),
/// under a document that keeps no sample and takes no word on a lease, and
/// for a call that holds no places. The call goes on as before under any
/// other picker, under a host's own picker in an engine built in code,
/// under a document that keeps a sample or takes a word on a lease, whose
/// record of the pick stands, and for a call that holds places already. In
/// line: a pick refused under another picker pays this test and no call.
///
/// A pick among the workers that carry a binding's labels is not asked
/// on: the walk reads the list in its order and no label, so it would
/// pass on to a worker the labels leave out. The call goes on as before
/// for it, held to the rule's workers, and its next decision meets them
/// with the labels. A model's pick is such a pick where the binding that
/// takes its requests lists a label
/// ([`Engine::holds_labels_for`](crate::engine::framework::Engine::holds_labels_for)),
/// one read under a document that lists none.
#[inline]
fn asks_on(engine: Loaded<'static, '_>, model: &str, pick: AlonePick, call: &Call) -> bool {
    let document = engine.document;
    let rules = document.spec.engine();
    rules.picks_in_order(pick.profile)
        && !document.leases_or_samples
        && call.admitted.is_none()
        && !rules.holds_labels_for(model, Phase::Single)
}

/// Behind a pick its route's rule refused ([`ask`]), where the rule is
/// asked on ([`asks_on`]): the rule asked on of `list` in its order, from
/// the place behind the pick. The first worker it takes whose read is
/// eligible is the request's place. It is the worker the call's next
/// decision would name: held to the rule's workers, that decision takes
/// the first row of the list's order that its filters keep, and a place
/// one pick decides has no filter but a worker's own test of its health.
/// No hold is kept for such a request, and no decision is made again.
///
/// The rule is asked ahead of a worker's read, of a worker ready or not,
/// as the hold asks it ([`hold_to_rule`]). Where it takes no worker that
/// is eligible, what it answered here is that hold: the places it took are
/// kept in the call ([`Call::admitted`]) behind the ones ahead of the
/// pick, which are asked then, and the call decides again among them as
/// before. So the rule is asked of each worker of the list once.
///
/// `None` where the rule takes no worker that is eligible: the call holds
/// the places it took and goes on as before.
///
/// A rule that panics here leaves no lease behind: a place holds none. Out
/// of line: a request whose pick its rule admits runs none of it.
///
/// The time the rule takes is the request's. A request that states a
/// budget has it counted where a worker is found, as the call's next ask
/// counted it ([`Call::left`]).
///
/// # Errors
///
/// The shed of a request whose rule takes no worker of the list
/// ([`shed_under_admits`]), as [`hold_to_rule`] answers it. The shed of a
/// request none of whose budget is left behind the rule
/// ([`ShedReason::Deadline`], under `budget`).
#[cold]
#[inline(never)]
fn asked_on<'l>(
    request: &PlaceRequest<'_>,
    list: LentList<'l>,
    pick: AlonePick,
    call: &mut Call,
) -> Result<Option<&'l Arc<dyn Worker>>, Unplaced> {
    let workers = &list.workers[..];
    let refused = pick.place as usize;
    let takes = |worker: &Arc<dyn Worker>| admitted(request, worker.as_ref());
    // The places behind the pick whose worker the rule takes and the read
    // does not: the hold's, where the walk finds nobody.
    let mut behind = Vec::new();
    for (place, worker) in (pick.place + 1..).zip(workers.iter().skip(refused + 1)) {
        if takes(worker) {
            if worker.routing_state().eligible() {
                // The time the rule took is the request's, as it was the
                // call's next ask's to count.
                call.left(request)?;
                return Ok(Some(worker));
            }
            behind.push(place);
        }
    }
    let ahead = (0..).zip(workers.iter().take(refused));
    let mut places: Vec<u32> = ahead
        .filter_map(|(place, worker)| takes(worker).then_some(place))
        .collect();
    places.append(&mut behind);
    if places.is_empty() {
        return Err(shed_under_admits());
    }
    call.admitted = Some(places);
    Ok(None)
}

/// [`hold_to_rule`] ahead of a single request's first ask ([`ruled`]):
/// the places of `list` whose worker the request's rule takes, kept in
/// `call` where the rule refuses a worker of the list. The rule is asked
/// of every worker, ready or not, in the list's order, each once. A rule
/// that takes every worker keeps no places and allocates nothing: its
/// request takes its list's turn, as one with no rule does, and the rule
/// is asked of its pick. A rule that refuses a worker and takes another
/// has its places kept in a list of their own, sized once for the list
/// less the worker refused and filled as the rule answers. `rotation`
/// says whether the picker that holds is the crate's own rotation
/// ([`Engine::turns_for`](crate::engine::framework::Engine::turns_for)):
/// the call is marked with it ([`Call::held_by_rotation`]). A list of no
/// worker has none to refuse: its request goes on to a decision.
///
/// # Errors
///
/// What [`taken_by_none`] answers for a request whose rule takes no
/// worker of a list that holds one: its shed under the rule's name, or a
/// fault of the read of the list's records.
fn hold_ahead(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    call: &mut Call,
    rotation: bool,
) -> Result<(), Unplaced> {
    let Some(places) = taken_ahead(request, list, None) else {
        return Ok(());
    };
    if places.is_empty() {
        return taken_by_none(engine, request, list);
    }
    call.admitted = Some(places);
    call.held_by_rotation = rotation;
    Ok(())
}

/// The places of `list` whose worker `request`'s rule takes, where the
/// rule refuses a worker: the one read of a list ahead of a call's first
/// ask, for a single request ([`hold_ahead`]) and for each of a pair's two
/// lists ([`pair::Ahead`]). The rule is asked among the places `stated`
/// for the list, in their order, and of every place for `None`: of each
/// worker once, ready or not. `None` where it refuses none of them:
/// nothing is allocated, and the list stands as it is lent. The places it
/// takes are else kept in a list of their own, sized once for the places
/// asked less the one refused and filled as the rule answers, and a list
/// of no place says a rule that takes none. A stated place past the
/// list's end names no worker: the rule is not asked of it, and it is no
/// place the rule takes, as behind a first decision ([`hold_to_rule`]).
///
/// Inlined into each caller: a single request's hold then runs the scan
/// as its own lines, with no stated place to test.
#[inline(always)]
fn taken_ahead(
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    stated: Option<&[u32]>,
) -> Option<Vec<u32>> {
    let takes = |worker: &Arc<dyn Worker>| admitted(request, worker.as_ref());
    let Some(stated) = stated else {
        let mut asked = (0..).zip(&list.workers[..]);
        // The first place the rule refuses: every place ahead of it is
        // one the rule took.
        let (refused, _) = asked.by_ref().find(|(_, worker)| !takes(worker))?;
        // One worker is refused: the list less that one holds every place
        // the rule can take, so no place kept grows it.
        let mut places = Vec::with_capacity(list.workers.len() - 1);
        places.extend(0..refused);
        places.extend(asked.filter_map(|(place, worker)| takes(worker).then_some(place)));
        return Some(places);
    };
    let takes = |place: &&u32| list.workers.get(**place as usize).is_some_and(takes);
    let mut asked = stated.iter();
    let refused = asked.by_ref().position(|place| !takes(&place))?;
    // The same bound over the places stated: one of them is refused.
    let mut places = Vec::with_capacity(stated.len() - 1);
    places.extend(stated.iter().take(refused));
    places.extend(asked.filter(takes));
    Some(places)
}

/// The answer of [`hold_ahead`] for a request whose rule takes no worker
/// of a list that holds one: its shed ahead of a decision, under the
/// rule's name, as [`hold_to_rule`] answers it. The request is asked no
/// decision. So a list lent with a fault, which a decision would report,
/// is not reported for a request that states no demand: no record of the
/// list is read for it. For one that states a demand the records are
/// read, and their fault is reported (below).
///
/// A request whose hard demands no worker of the list meets is the
/// exception, and is not shed here. A host's rule is its whole test of a
/// worker, so it refuses every worker for such a request, and the cause
/// is the demand: the request goes on to its first decision, which
/// refuses it by its own word, as it refuses one with no rule. The
/// demands are judged by the decision's own judgement, over the list
/// whole
/// ([`PoolRecords::meeting`](crate::engine::records::PoolRecords::meeting)):
/// a single request's list is held to them as they are stated. A request
/// that states none reads no record. Neither road reaches a pick, so the
/// request takes no turn.
///
/// The read may be the list's first, and so the fill of its cell: it
/// stands under the engine's catch, as a decision's does. Out of line: a
/// request whose rule takes a worker runs none of it.
///
/// # Errors
///
/// The shed under the rule's name ([`shed_under_admits`]). A fault
/// ([`DecisionRefused::Faulted`]), counted as a decision's is, where the
/// read of the list's records panicked.
#[cold]
#[inline(never)]
fn taken_by_none(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
) -> Result<(), Unplaced> {
    let demands = request.demands;
    if !demands.is_none() {
        let spec = &engine.document.spec;
        let none_meets = engine
            .caught(|| {
                let records = engine.members_of(list).records(spec, &engine.clock);
                let mut meeting = Vec::new();
                let unmet = records.meeting(demands, None, &mut meeting);
                Ok(unmet.is_some() && meeting.is_empty())
            })
            .map_err(Unplaced::Refused)?;
        if none_meets {
            return Ok(());
        }
    }
    Err(shed_under_admits())
}

/// The asks of one call: the first, and two more that leave out the
/// workers the call could not send to. An ask is one decision of the call
/// and the walk of its targets. The two later asks of a request that
/// states a rule are made among the workers the rule takes
/// ([`hold_to_rule`]). A first ask that was named fewer than four targets
/// under its request's word is none of them: three asks follow the workers
/// it names ([`Call::alone`]).
const ASKS: usize = 3;

/// The bit of [`Call::spent`] that says the call has asked again
/// ([`Call::again`]): the highest, above every count of asks. A write of
/// the whole field clears the word. The two that stand are made ahead of
/// a call's first ask, for a request that names its worker ([`target`]):
/// the word is clear there.
///
/// A charged pick that kept nobody sets it too ([`behind_pick`],
/// [`charged_then`]), and so does one that the pass could not note
/// ([`unnoted`]): the decision behind that pick charges nothing more
/// ([`first_ask`]). So that decision is not read as its call's first, and
/// it names four targets where a first ask may be named fewer
/// ([`Made::reads_first_target_alone`]).
const ASKED_AGAIN: usize = 1 << (usize::BITS - 1);

/// The workers of its pair a call is held to ahead of its first ask: at
/// the places its request's number reached ([`target::pair`], and an
/// encode request's pair by [`target::encode`]), or the workers its
/// route's rule takes of both lists ([`pair::Ahead`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Named {
    /// Neither worker: the call of a request that names no worker and is
    /// held to none by its rule, of a single request, and of a pair that
    /// names its decode alone ([`Call::named_decode`]).
    #[default]
    Neither,
    /// Its prefill alone: the decode is each decision's pick. The pair is
    /// held to that worker's place, and its call asks again as any pair's
    /// does. Where the route's rule then takes no worker of a list, the
    /// call's shed names that list's side, the named prefill's first
    /// ([`pair::again`]).
    Prefill,
    /// Both workers. Such a pair stands on one pair of places: a decision
    /// of it books the decode with its prefill under every document, and
    /// no ask follows one a side of the pair could not be sent to
    /// ([`pair`]). The workers a request names are that pair's, so no
    /// later decision moves them. An encode request's call asks again
    /// behind an encoder alone ([`Call::past_encoder`]), held to the same
    /// two workers.
    Both,
    /// The workers its route's rule takes of both lists: the call of a
    /// pair or of an encode request that names no worker, where a picker
    /// that may decide a side of its pair takes turns, whose rule was asked
    /// of each list ahead of its first ask and takes a worker of each
    /// ([`pair::Ahead`]). Every decision of such a call judges the rule's
    /// workers alone. So an ask's shed or wait answers the call: the
    /// routine behind an ask returns a shed as it is, and asks the rule
    /// of no list again ([`pair::again`]).
    ByRule,
}

/// What one ask of a call hands on to the next.
#[derive(Default)]
pub(super) struct Call {
    /// The workers the call's asks named that could not be sent to, each
    /// once, by the id the list's records name it by: a single request's
    /// targets, and each side of a pair's by its own. The next ask's
    /// decision excludes them ([`Constraints::excluded`]): the profile's
    /// `not-tried` filter passes them over while another worker remains.
    pub(super) missed: Vec<WorkerId>,
    /// What the call's first making states of the prompt's blocks: their
    /// hashes, or their count alone where the making left the list to the
    /// lookup (`whole`) or no stage reads the list
    /// ([`Made::keyed_by_no_block`]). A prompt is hashed once a call at
    /// most, however many asks the call takes.
    hashes: OnceCell<PromptHashes>,
    /// The side of a pair that the call's last walk with no target could
    /// not send to, written by that walk ([`walk_naming_side`]): the
    /// decode side where a target of the walk lost its decode alone, its
    /// prefill being one that could be sent to, and the prefill side
    /// otherwise. A pair that names its worker and ends with no worker
    /// for its asks is shed on it ([`target`]).
    ///
    /// The order is that of the gateway's own pair selection, which asks
    /// the prefill first. Its hash policy reads the health of the worker
    /// at a named place once more at its pick, and one that is not
    /// healthy and eligible then is that policy's miss: the pair is
    /// declined for the prefill's role, and no decode is picked
    /// (`target_among` in
    /// `model_gateway/src/policies/consistent_hashing.rs`, and the prefill
    /// policy's decline in `pair_pass`,
    /// `model_gateway/src/routers/common/placement.rs`). Behind the
    /// prefill's pick that selection reads the pick's partners a second
    /// time: nobody open there is the decode's role, and so is a number
    /// that reaches none of them (`pair_pass`: its read of the pick's
    /// open partners, and the decode policy's decline behind it).
    ///
    /// `None` ahead of such a walk, and for the call of a single request
    /// and of an encode request that carries items: their walks write
    /// none.
    unsent: Option<PairSide>,
    /// The prompt's whole list of block hashes, where the call's making
    /// left the list to the lookup that reads it ([`Made::hashed_whole`]):
    /// made where that lookup first asks, once a call, and `None` under a
    /// document that reads no block.
    whole: OnceCell<Option<PromptHashes>>,
    /// The asks of the call that took no target, and above their count
    /// the word that the call has asked again ([`ASKED_AGAIN`], set by
    /// [`Self::again`]). An ask behind the first decides the same
    /// request, and a request is judged against its admission once a
    /// call ([`first_ask`]). The count does not say it: a request that
    /// names its worker spends asks ahead of its one decision
    /// ([`target`]), and is judged at that one. The word stands in this
    /// field, which a call's start writes already: as a field of its own
    /// it cost every placing call one instruction, counted with
    /// Callgrind. A charged pick that kept nobody sets the word too
    /// ([`behind_pick`]). The field is a cell for the one that stands
    /// inside the decision's pass, which holds the call as its request
    /// lends it ([`charged_then`]).
    spent: Cell<usize>,
    /// Whether the call's first ask may be named fewer targets than four:
    /// written by that ask's request, where a ring's walk is named its
    /// first target alone and where a rank may leave rows in front, down
    /// to one ([`Made::names_first_target_alone`]). Where that ask took no
    /// target and named fewer than four workers, it is none of the call's
    /// asks ([`Self::again`]): the call reaches no fewer workers than
    /// three asks of four do.
    alone: Cell<bool>,
    /// The places of the list whose worker the route's rule takes
    /// ([`PlaceRequest::admits`]), ascending, each once: from the first
    /// decision none of whose targets could be sent to
    /// ([`hold_to_rule`]), or from ahead of the first ask, as below. The
    /// call's asks behind them are held to them
    /// ([`Constraints::places`]). `None` until then, and for a
    /// request with no rule. For a request that names its worker they are
    /// that worker's one place, from ahead of the call's first ask
    /// ([`target`]), and the rule is not asked of the list again. Under a
    /// picker that takes turns they stand from ahead of the first ask too,
    /// where the rule refuses a worker of the list and takes another
    /// ([`hold_ahead`]). A
    /// single request's alone: the places of a pair's two lists stand
    /// beside its later asks ([`pair`]).
    admitted: Option<Vec<u32>>,
    /// Whether [`Self::admitted`] stands by the hold of the crate's own
    /// rotation, ahead of the call's first ask ([`hold_ahead`]). That
    /// ask's request is then picked among those places by the short path,
    /// where it is plain but for them ([`Made::held`]). Under a host's own
    /// picker that takes turns the places stand the same and this mark
    /// does not: every ask of its call is a whole decision among them.
    held_by_rotation: bool,
    /// Whether the call's requests are made with no routing value and no
    /// client's value: a request that names its worker over a list none of
    /// whose workers can be sent to ([`target`]). The worker a request
    /// names outranks its routing value, so that value keeps no worker
    /// over a veto.
    unkeyed: bool,
    /// The workers of its pair the call is held to ([`Named`]): one word
    /// of four, written once. A pair that names its worker is held at the
    /// places its request's number reached, where its call is made
    /// ([`target`]). One that names none is held to the workers its
    /// route's rule takes of both lists, by the hold ahead of its first
    /// ask ([`pair::Ahead`]). A decode named alone is
    /// [`Self::named_decode`]'s to say.
    named: Named,
    /// Whether the call's last ask was given up for an encoder alone: a
    /// target's two sides could be sent to, and an item's encoder could
    /// not. An encode request's ask says it ([`encode::ask`]), and the call
    /// of a pair held on both sides reads it: the number names no encoder,
    /// so that call asks again past one, and what it answers for its
    /// encoders is no miss of the pair ([`target::encode`]).
    past_encoder: bool,
    /// The number the call's pair names its decode by, where the decode's
    /// side alone reads the request's target source ([`target`]): the
    /// prefill is each decision's own pick, so each ask of the call states
    /// the number beside the decodes' places, and its decision counts it
    /// behind the prefill it picks ([`Constraints::target_worker`]). A text
    /// that is no number is stated as one that reaches no decode. `None`
    /// for every other call. Each of its decisions books the decode with
    /// its prefill under every document, as a pair held on both sides
    /// does: a decode asked again would count no number.
    named_decode: Option<u32>,
    /// The instant of the call's first ask, or of the hold ahead of it
    /// ([`Call::begin`]), for a request that states a budget: the budget
    /// is counted from it ([`Call::left`]). `None` for a request that
    /// states no budget: no clock is read for its budget.
    began: Option<Instant>,
}

/// Whether the decision of `late` is its call's first ask, or a decision
/// a host asks by itself: the one a request is judged against its
/// admission at. `late` is the request as the engine's own call made it,
/// which names its call, and the call says where it asks again
/// ([`ASKED_AGAIN`]), off the road of a first ask. A single's decision
/// and a pair's are each handed that request. A host's own maker hands
/// none: its decision is judged.
///
/// The word is the call's own, and no thread's. A stage may place a
/// request, or ask a decision, from inside a decision of its thread:
/// that request is judged at the first ask of its own call, inside
/// another call's later ask too.
///
/// An ask that the request's host states as made again at one attempt
/// ([`PlaceRequest::asked_again`]) is no first ask either: the request
/// was judged at the ask before it. The word counts where the request
/// states no ticket. A ticket handed back is the hold's to take at its
/// turn, so its request is asked as every ticket's is.
///
/// Nor is the decision behind a charged pick that kept nobody, or that
/// the pass could not note, whose road set the call's word
/// ([`behind_pick`], [`charged_then`], [`unnoted`]): its request was
/// charged ahead of that pick, at a place whose admission states no line
/// to judge it against.
pub(super) fn first_ask(late: Option<&Made<'_, '_>>) -> bool {
    let again = |call: &Call| call.spent.get() & ASKED_AGAIN != 0;
    let stated = |request: &PlaceRequest<'_>| request.asked_again && request.ticket.is_none();
    !late.is_some_and(|made| stated(made.request) || made.of_call.is_some_and(again))
}

/// The size of its body that the request of `late` states
/// ([`PlaceRequest::body_tokens`]): what a limit of tokens charges it
/// ([`admitted::charge`](super::admitted::charge)), and no other reader's.
/// Zero where the request states none, and where a host asks a decision
/// by itself: its maker states no such word.
pub(super) fn body_tokens(late: Option<&Made<'_, '_>>) -> u32 {
    late.map_or(0, |made| made.request.body_tokens)
}

impl Call {
    /// Starts the count of the request's budget ahead of the call's first
    /// decision, for what the call does ahead of it: a rule asked of the
    /// list there spends the request's time ([`hold_ahead`]), and so does
    /// one asked of a pair's two lists ([`pair::Ahead::of`]). The first
    /// decision is then given what is left ([`Self::left`]). No clock is
    /// read for a request that states no budget.
    fn begin(&mut self, request: &PlaceRequest<'_>) {
        if request.budget_micros != 0 && self.began.is_none() {
            self.began = Some(Instant::now());
        }
    }

    /// What the call's next decision is given of the request's budget, in
    /// microseconds: all of it for the first decision, whose instant is
    /// kept, and the budget less the time since that instant for a later
    /// one, and for a first one behind a hold ([`Self::begin`]). A
    /// request that states no budget (`0`) is given none, and no clock is
    /// read for its budget.
    ///
    /// # Errors
    ///
    /// The shed of a request none of whose budget is left
    /// ([`ShedReason::Deadline`], under `budget`): no further decision is
    /// made.
    fn left(&mut self, request: &PlaceRequest<'_>) -> Result<u32, Unplaced> {
        let budget = request.budget_micros;
        if budget == 0 {
            return Ok(0);
        }
        let Some(began) = self.began else {
            self.began = Some(Instant::now());
            return Ok(budget);
        };
        let spent = u32::try_from(began.elapsed().as_micros()).unwrap_or(u32::MAX);
        match budget.saturating_sub(spent) {
            0 => Err(Unplaced::Shed {
                reason: ShedReason::Deadline,
                emptied_by: BUDGET,
                retry_after_secs: 1,
                side: None,
            }),
            left => Ok(left),
        }
    }

    /// The count the call took for its request's estimated uncached tokens
    /// ([`Made::held_blocks`]), as the call's value of the prompt's hashes
    /// keeps it: zero where no statement of the request took one. A pair's
    /// ask reads it for the pair's lease ([`pair::ask`]). Out of line and
    /// cold: a call under a document no binding of which matches by the
    /// estimate runs none of it.
    #[cold]
    #[inline(never)]
    fn held_taken(&self) -> u16 {
        let taken = self.hashes.get().and_then(PromptHashes::held_blocks);
        taken.unwrap_or(0)
    }

    /// What an ask answers where no target of its decision can be sent to:
    /// the answer of `ask`, the call's next ask, while the call has an ask
    /// left, and no worker for the request ([`Unplaced::NoWorkers`]) behind
    /// its last: [`ASKS`] asks a call. The next ask answers in this one's
    /// place, and a request whose first ask takes a target pays for no
    /// other.
    ///
    /// A first ask that was named fewer than four targets under its
    /// request's word ([`Self::alone`]) is none of those asks: [`ASKS`]
    /// asks follow the workers it named, a ring's first or the one to
    /// three a rank left in front. That is one ask more, and fifteen
    /// workers a call at most. Where the walk so named left its request
    /// to the whole decision, or a rank left four rows in front or none,
    /// that decision named four, and the ask is one of the call's. A
    /// whole decision that named fewer than four workers, every row it
    /// had, is none of them either: the asks behind it have no other
    /// worker to name.
    #[cold]
    pub(super) fn again<'a>(
        &mut self,
        ask: impl FnOnce(&mut Self) -> Result<Placement<'a>, Unplaced>,
    ) -> Result<Placement<'a>, Unplaced> {
        // Behind its first ask a call has missed the targets that ask
        // named, and no other worker.
        if self.spent.get() == 0 && self.missed.len() >= MAX_TARGETS {
            self.alone.set(false);
        }
        let spent = self.spent.get() + 1;
        self.spent.set(spent);
        if (spent & !ASKED_AGAIN) < ASKS + usize::from(self.alone.get()) {
            self.spent.set(spent | ASKED_AGAIN);
            ask(self)
        } else {
            Err(Unplaced::NoWorkers)
        }
    }
}

/// The id the list's records name the worker at `place` by: the id a
/// decision's filters compare. The engine's value of the list holds the
/// records, and the ask's decision filled the list's cell, so this ask of
/// the cell fills nothing.
fn named(engine: Loaded<'_, '_>, list: Option<LentList<'_>>, place: u32) -> Option<WorkerId> {
    let records = engine
        .members_of(list?)
        .records(&engine.document.spec, &engine.clock);
    records.ids().get(place as usize).copied()
}

/// Raises again the panic of a route's rule that was asked inside a
/// decision ([`RequestMaker::sends_to`]), behind the decision that asked
/// it. That decision stored the prompt for no worker. A lease it was
/// issued is given up by name first, as the walk gives one up behind a
/// rule that panics there. Out of line: a rule that panics is no request's
/// path.
#[cold]
#[inline(never)]
fn raise(
    engine: &'static InProcess,
    panic: Box<dyn Any + Send>,
    whole: Option<(DecideOutcome, bool)>,
    decided: Result<(Option<AlonePick>, Option<Instant>), DecisionRefused>,
) -> ! {
    if let (Some((outcome, later)), Ok((_, dated))) = (whole, decided) {
        give_up(engine, &outcome, later, dated.unwrap_or_else(Instant::now));
    }
    resume_unwind(panic)
}

/// The worker at the place `pick` names in `list`, the list its ask was
/// lent: `None` where the list holds no worker there. The engine picked
/// the place on the read of the worker that found it eligible: the worker
/// is not read again here, under any document.
#[inline]
fn worker_picked<'l>(
    engine: Loaded<'_, '_>,
    list: Option<LentList<'l>>,
    pick: AlonePick,
) -> Option<&'l Arc<dyn Worker>> {
    let worker = list?.workers.get(pick.place as usize)?;
    // A caller of this call states no worker id of its own: where its
    // list's records stand, they name the worker by its address, as the
    // placement of a place does. The pick filled the list's cell, so a
    // debug build's ask fills nothing.
    debug_assert!(
        list.and_then(|list| engine.members_of(list).records.get())
            .is_none_or(|rows| rows.ids()[pick.place as usize] == worker_id(&**worker)),
        "a caller of `place` states no worker id of its own"
    );
    Some(worker)
}

/// The first ask of a call for a single request over `list`, under a
/// document that asks such a request's place first
/// ([`SingleFirst::Place`]). The place of a plain request that states no
/// route's rule ([`plain_of`], [`PlaceRequest::admits`]) is picked ahead
/// of the request's maker ([`Made`]), which is not built for it. The pick
/// is the request's whole answer: no decision is made, and no clock read
/// but a budget's.
///
/// The pick runs under the engine's catch, as a decision does: a picker
/// that panics costs its request alone, and so does a list lent with
/// facts of another count than its workers
/// ([`DecisionRefused::Faulted`]).
///
/// Every other request is asked as under any document. One that is not
/// plain is asked a decision at once ([`single`]). One that states a rule
/// is asked its decision ahead of this ask, by the call's own test
/// ([`placed_under`]), and never comes here: where its rule is asked is
/// its call's asks' to say. One whose pick keeps nobody is asked its
/// first decision behind the pick ([`behind_pick`]), which asks no pick
/// again: a rotation hands a request one turn of its list. The pick names
/// no place of a model whose place is a charged one: such a request is
/// charged and picked behind it ([`charged_ahead`]).
///
/// A model whose requests find their bindings by their own facts has no
/// word of its list, so its request is named no pick here. Under a
/// document that picks each of its single places but for its binding's
/// match, such a request is picked under the binding it finds
/// ([`picked_by_request`]). No place of such a document is a charged
/// one.
///
/// A request that states a budget has the budget's instant read ahead of
/// the pick, where its first ask reads it under any document
/// ([`Call::left`]): the asks behind the pick count the budget from there.
///
/// Out of line, as the read of a worker a request names is
/// ([`target::single`]): a request that is asked a decision first pays
/// nothing for this function.
#[inline(never)]
fn place_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(request.admits.is_none(), "a rule is asked of a decision");
    let Some(plain) = plain_of(request, &[], None) else {
        return single(engine, request, Some(list), &mut Call::default());
    };
    let began = (request.budget_micros != 0).then(Instant::now);
    let pick = engine.caught(|| {
        let members = engine.members_of(list);
        // No place of such a document asks a key: the word is not asked.
        Ok(super::single::alone_by(
            engine,
            request.model,
            plain,
            members,
            |_, _, _| true,
        ))
    });
    let pick = match pick.map_err(Unplaced::Refused)? {
        Ahead::Place(pick) => pick,
        // No pick by the list's word. Under a document that picks each
        // single place but for its match, the binding the request's own
        // facts find names the pick. Under any other, and where that
        // pick keeps nobody too, the request is asked its decision. A
        // charged place is charged and picked on that road.
        // Each answers the request whole and is called last: the frame
        // of a pick the word names holds nothing of either. With the
        // other pick's answer in this frame, the word's pick paid six
        // instructions more, counted with Callgrind.
        Ahead::Bare | Ahead::Charged | Ahead::Made => {
            return if engine.document.picked_by_request {
                picked_by_request(engine, request, list, began)
            } else {
                behind_pick(engine, request, list, began, None)
            };
        }
    };
    let worker = worker_picked(engine, Some(list), pick).ok_or(Unplaced::NoWorkers)?;
    let label = engine.label_at(pick.profile);
    Ok(Placement::alone(Arc::clone(worker), label))
}

/// The first ask of a call for a single request over `list`, under a
/// document that asks first for a place that owes its send
/// ([`SingleFirst::Owing`]): the counts of sends take a lease's dispatch,
/// one pick decides some single place for every request, and the request
/// of every other single place is made.
///
/// It reads the list's value where that stands
/// ([`Loaded::members_kept`]) and the kind of the word the value keeps
/// ([`super::PoolMembers::keeps_no_pick`]), and nothing else. Nothing is
/// compared and nothing is called, so this ask builds no frame: it hands
/// the request on as it took it. A list whose word names no pick is the
/// list of a place no pick decides, and its request is asked its decision
/// behind that word ([`behind_word`]), which makes sure of the word by
/// the request's model. Every other request is asked its pick
/// ([`owing_pick`]): its list keeps the word of a place one pick decides,
/// or no word yet.
///
/// Out of line, behind [`first_ahead`].
#[inline(never)]
fn owing_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    let kept = engine.members_kept(list);
    match kept {
        Some(members) if members.keeps_no_pick() => behind_word(engine, request, list, members),
        _ => owing_pick(engine, request, list, kept),
    }
}

/// The first decision of a call's single request whose list keeps a word
/// that names no pick ([`owing_ahead`]): no pick decides the place of the
/// list's model, so the request is made. Its decision asks no pick and no
/// word of the list again, and is given all of the request's budget,
/// counted from the instant this ask read, as the decision behind a pick
/// that kept nobody is ([`behind_pick`], [`ask`]).
///
/// The word is the request's where the list keeps it for the request's
/// model: a gateway's list is one model's, and the two names are compared
/// here, inside the frame the decision builds anyway
/// ([`super::PoolMembers::alone_kept`]). A request of another model than
/// the word's is asked as the document's every request ([`owing_pick`]),
/// which asks the document that model's word. So is a request that states
/// a route's rule.
///
/// No charge stands ahead of this decision, as one stands behind a pick
/// ([`charged_ahead`]). The document's counts of sends take a lease's
/// dispatch, and under a lease's event no place is charged ahead of its
/// pick here
/// ([`InForce::picks_charged`](super::document::InForce::picks_charged)).
/// A charged place's pick stands inside a decision's pass there
/// ([`InForce::notes_charged`](super::document::InForce::notes_charged)),
/// and this decision asks its pass no pick: it charges its own request.
///
/// Out of line, behind [`owing_ahead`].
#[inline(never)]
fn behind_word<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    members: &super::PoolMembers,
) -> Result<Placement<'a>, Unplaced> {
    let word = members.alone_kept(request.model);
    let unpicked = word.is_some_and(|word| !super::picks_alone(word));
    if request.admits.is_some() || !unpicked {
        return owing_pick(engine, request, list, Some(members));
    }
    debug_assert!(!engine.document.picks_charged, "no charge ahead");
    let mut call = Call {
        began: (request.budget_micros != 0).then(Instant::now),
        ..Call::default()
    };
    ask::<false, true>(engine, request, Some(list), &mut call)
}

/// The pick of a call's single request ahead of the request's maker
/// ([`Made`]), under a document that asks first for a place that owes its
/// send ([`owing_ahead`]). The place of a plain request that states no
/// route's rule is picked as under a document that asks a place first
/// ([`place_ahead`]), and the placement owes its send ([`placed_owing`]).
/// The send is dated at the instant this ask read for a budget, and at its
/// own where it read none. The pick asked no key, so the placement names
/// none, as the pick of a decision's pass names none for a request that
/// is not made.
///
/// The list's word is read first, ahead of whether the request is plain:
/// a request of a place no pick decides is told so with nothing of it
/// read, and its first decision is asked behind that word
/// ([`behind_pick`]), which asks no pick and no word again. So is the
/// decision of a request that is not plain, which that pass asks no pick
/// for either, and of one whose pick keeps nobody. A request that states a
/// rule is asked as under any document ([`single`]): where its rule is
/// asked is its call's asks' to say.
///
/// `kept` is the list's value where it stood at the call's ask
/// ([`Loaded::members_kept`]). Where it keeps the word of the request's
/// model, the word is read with no catch around it
/// ([`super::PoolMembers::alone_kept`]): that read asks no stage and
/// fills nothing. The pick runs under the engine's catch, as a decision
/// does. So do the list's first fill and the word of another model than
/// the list's, which ask the document. A request that states a budget has
/// the budget's instant read ahead of them ([`Call::left`]): the asks
/// behind count the budget from there.
///
/// Out of line, behind [`owing_ahead`].
#[inline(never)]
fn owing_pick<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    kept: Option<&super::PoolMembers>,
) -> Result<Placement<'a>, Unplaced> {
    if request.admits.is_some() {
        return single(engine, request, Some(list), &mut Call::default());
    }
    let began = (request.budget_micros != 0).then(Instant::now);
    // The profile whose pick decides the place of a plain request: the
    // word `Nothing`, and no other.
    let picks = |word: Option<super::AloneWord>| match word {
        Some((profile, AloneAsks::Nothing)) => plain_of(request, &[], None).map(|_| profile),
        _ => None,
    };
    let picked = |profile: super::AloneProfile, members: &super::PoolMembers| {
        let eligible = |state: RoutingState| state.eligible();
        let position = engine.pick_ahead(profile, members, eligible);
        let place = position.and_then(|position| u32::try_from(position).ok());
        place.map(|place| AlonePick {
            place,
            profile: profile.0,
            generation: engine.document.spec.generation(),
        })
    };
    let kept = kept.and_then(|members| Some((members, members.alone_kept(request.model)?)));
    let pick = match kept {
        Some((members, word)) => match picks(word) {
            Some(profile) => engine.caught(|| Ok(picked(profile, members))),
            None => Ok(None),
        },
        None => engine.caught(|| {
            let members = engine.members_of(list);
            let word = members.alone(&engine.document.spec, request.model);
            Ok(picks(word).and_then(|profile| picked(profile, members)))
        }),
    };
    let Some(pick) = pick.map_err(Unplaced::Refused)? else {
        // No binding was looked up ahead: the decision finds its own.
        return behind_pick(engine, request, list, began, None);
    };
    let call = &mut Call::default();
    placed_owing::<false>(engine, request, Some(list), call, pick, None, began)
}

/// The pick of a plain single request over `list` whose list's word
/// named none ([`place_ahead`]), under a document that picks each of its
/// single places but for its binding's match
/// ([`InForce::picked_by_request`](super::document::InForce::picked_by_request)).
/// A model whose requests find their bindings by their own facts has no
/// word of its list. The binding is found by what a match reads of the
/// request, with no request made ([`matched_of`]), by the one lookup a
/// decision of those facts runs, and one pick of that binding's profile
/// is the request's whole answer, as the pick of a list's word is
/// ([`Loaded::pick_ahead`]). The pick is placed here, where and as
/// [`place_ahead`] places the word's.
///
/// No pick where the list's word stands: the pick it named kept nobody,
/// and the request is asked its first decision behind that pick
/// ([`behind_pick`]), as under any document. None too for a request no
/// binding takes, and for one whose pick here keeps nobody: that
/// decision asks no pick again. It is asked from here, with `began`,
/// the instant the ask ahead read for a budget. Behind the lookup it is
/// lent what the lookup answered ([`ByRequest::Fell`]), and finds its
/// binding, or that none takes its request, with no second lookup.
///
/// The lookup and the pick run under the engine's catch, as the pick of
/// a list's word does. Out of line, and its caller's last call: that
/// pick holds none of this.
#[inline(never)]
fn picked_by_request<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    began: Option<Instant>,
) -> Result<Placement<'a>, Unplaced> {
    let found = engine.caught(|| {
        let members = engine.members_of(list);
        let spec = &engine.document.spec;
        if members.alone(spec, request.model).is_some() {
            return Ok(ByRequest::Fell(None));
        }
        let facts = matched_of(request);
        let (profile, lent) = spec.engine().drawn_profile_of(&facts);
        let Some(profile) = profile else {
            return Ok(ByRequest::Fell(lent));
        };
        let eligible = |state: RoutingState| state.eligible();
        let position = engine.pick_ahead(profile, members, eligible);
        let place = position.and_then(|position| u32::try_from(position).ok());
        Ok(place.map_or(ByRequest::Fell(lent), |place| {
            ByRequest::Picked(AlonePick {
                place,
                profile: profile.0,
                generation: spec.generation(),
            })
        }))
    });
    match found.map_err(Unplaced::Refused)? {
        ByRequest::Picked(pick) => {
            let worker = worker_picked(engine, Some(list), pick).ok_or(Unplaced::NoWorkers)?;
            let label = engine.label_at(pick.profile);
            Ok(Placement::alone(Arc::clone(worker), label))
        }
        ByRequest::Fell(lent) => behind_pick(engine, request, list, began, lent),
    }
}

/// What the lookup and the pick of [`picked_by_request`] answer of a
/// call's plain request.
enum ByRequest {
    /// The pick of the profile of the binding the request's facts found.
    Picked(AlonePick),
    /// No pick: the request is asked its decision behind this ask
    /// ([`behind_pick`]). With the place the engine's lookup lends that
    /// decision, where the lookup ran: the binding's, or the one that says
    /// no binding takes the request
    /// ([`Engine::lend_of`](crate::engine::framework::Engine::lend_of)).
    /// None where the list's word stood and no lookup ran.
    Fell(Option<usize>),
}

/// The first decision of a call whose pick ahead of it kept nobody
/// ([`place_ahead`], [`owing_pick`]), over `list`. The call's budget is
/// counted from `began`, the instant that pick's ask read. The decision is
/// given all of the budget and asks no pick for the request's place again
/// ([`ask`]). Out of line: a pick that keeps nobody is no request's first
/// path.
///
/// Under a document that names a charged place
/// ([`InForce::picks_charged`](super::document::InForce::picks_charged))
/// the pick ahead named no place of such a model, and its charge and its
/// pick stand here ([`charged_ahead`]): one test of the document's word,
/// which a request of any other document pays on this road alone. A
/// request that was charged there and whose pick kept nobody is asked its
/// decision as no first ask ([`first_ask`]): it is charged once.
///
/// `lent` is what the engine's lookup answered where the ask ahead ran
/// it for the request's own facts ([`ByRequest::Fell`]). The making is
/// handed it, as the making behind a key's word is handed that key
/// ([`behind_key`]), and the decision is stated it over the facts made
/// ([`Made::lent`]): it runs no lookup of its own.
#[cold]
#[inline(never)]
fn behind_pick<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    began: Option<Instant>,
    lent: Option<usize>,
) -> Result<Placement<'a>, Unplaced> {
    let mut call = Call {
        began,
        ..Call::default()
    };
    if engine.document.picks_charged {
        match charged_ahead(engine, request, list)? {
            Charged::Picked(pick) => {
                let worker = worker_picked(engine, Some(list), pick).ok_or(Unplaced::NoWorkers)?;
                let label = engine.label_at(pick.profile);
                return Ok(Placement::alone(Arc::clone(worker), label));
            }
            Charged::Nobody => call.spent.set(ASKED_AGAIN),
            Charged::No => {}
        }
    }
    let seed = |made: &Made<'_, 'a>| made.lent.set(lent);
    ask_seeded::<false, true, _>(engine, request, Some(list), &mut call, seed)
}

/// [`charged_ahead`] for a request the call made: the charge and the pick
/// of a plain request at a charged place, inside the decision's pass and
/// under its catch ([`Loaded::placed_or`]). That road is a spec's that
/// mixes such a place with a place of another kind. The list's word named
/// the place, and it is read again here for the profile.
///
/// `Some` is the pass's answer: the request's pick, with none made, or no
/// place behind the shed of a limit in `enforce`, which is written into
/// `whole` and takes no turn of the list. The charge is the step's own,
/// under its own rules ([`admitted::charge`](super::admitted::charge)).
///
/// `None` leaves the request to its making. Its pick kept nobody, and
/// its call is marked as one that asked again ([`ASKED_AGAIN`]): the
/// whole decision charges nothing more. Or it carries a ticket, or no
/// call made it: nothing was charged.
///
/// Under a document that takes a word on a lease and keeps no sample
/// ([`InForce::notes_charged`](super::document::InForce::notes_charged))
/// the pass asks it too, and answers the pick as it answers a pick of no
/// limit there: its place, or the pick noted with its lease.
///
/// Out of line and cold: a request of any other place runs none of it.
#[cold]
#[inline(never)]
pub(super) fn charged_made(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    members: &super::PoolMembers,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> Option<Option<AlonePick>> {
    let word = members.alone(&engine.document.spec, made.request.model);
    let Some((profile, AloneAsks::Charged)) = word else {
        return None;
    };
    charged_then(engine, made, whole, || {
        super::single::charged(engine, profile, members)
    })
}

/// [`charged_made`] at a labelled place under a limit: the charge, and
/// then the pick among the workers that carry the binding's labels, by
/// the labelled pick's own body
/// ([`single::labelled_charged`](super::single::labelled_charged)).
/// The decision's pass asks it behind a labelled pick that named nobody,
/// under a document that names such a place, and the list's word of such
/// a place says whether this is one. The word is read once: the pick
/// takes it from here.
///
/// `None` charges nothing where the word names no such place, and for a
/// request that states a wire a worker of the list is not dialed on: the
/// whole pass declines such a list by name.
///
/// Out of line and cold: a request of any other place runs none of it.
#[cold]
#[inline(never)]
pub(super) fn labelled_made(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    plain: Plain,
    members: &super::PoolMembers,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> Option<Option<AlonePick>> {
    if !plain.wires.is_empty() && !plain.wires.contains(members.wires()) {
        return None;
    }
    let word = members.labelled_charged(&engine.document.spec, made.request.model)?;
    charged_then(engine, made, whole, || {
        super::single::labelled_charged(engine, word, members)
    })
}

/// The one body of [`charged_made`] and [`labelled_made`]: the charge of
/// a request the call made, and then `pick`.
#[inline]
fn charged_then(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    whole: &mut Option<(DecideOutcome, bool)>,
    pick: impl FnOnce() -> Option<AlonePick>,
) -> Option<Option<AlonePick>> {
    let (request, call) = (made.request, made.of_call?);
    if request.ticket.is_some() {
        return None;
    }
    let (facts, size) = (matched_of(request), request.body_tokens);
    let now = Instant::now();
    // The call's own request: no asker's word.
    let refused = super::admitted::charge(engine, &facts, size, FIRST, Some(made), None, now);
    if let Some(refused) = refused {
        // The limit's shed, as a whole decision answers it.
        super::single::unleased(refused, false, whole);
        return Some(None);
    }
    let pick = pick();
    if pick.is_none() {
        call.spent.set(call.spent.get() | ASKED_AGAIN);
    }
    pick.map(Some)
}

/// A charged pick that the pass could not note ([`Loaded::placed_or`]):
/// the list holds no worker at the place picked, and the request is made.
/// It was charged ahead of the pick ([`charged_made`]), so its call is
/// marked as one that asked again ([`ASKED_AGAIN`]), as behind a charged
/// pick that kept nobody: the whole decision charges nothing more. The
/// list's word says whether the place is a charged one, and a pick of any
/// other place marks nothing.
///
/// Out of line and cold: a pick that is noted runs none of it.
#[cold]
#[inline(never)]
pub(super) fn unnoted(engine: Loaded<'_, '_>, made: &Made<'_, '_>, members: &super::PoolMembers) {
    let word = members.alone(&engine.document.spec, made.request.model);
    if let (Some((_, AloneAsks::Charged)), Some(call)) = (word, made.of_call) {
        call.spent.set(call.spent.get() | ASKED_AGAIN);
    }
}

/// What [`charged_ahead`] answers of a call's plain request.
enum Charged {
    /// The request's place is a charged one: it passed the charge, and
    /// this is its pick.
    Picked(AlonePick),
    /// The request's place is a charged one and the pick kept nobody: the
    /// charge stands, and the whole decision behind it is the call's
    /// later ask.
    Nobody,
    /// Nothing was charged and nothing picked: the place is no charged
    /// one, or the request carries a ticket.
    No,
}

/// The charge and the pick of a call's plain request at a charged place,
/// behind the pick ahead that named none ([`behind_pick`]). The request
/// is charged first, by the step that charges a whole decision
/// ([`admitted::charge`](super::admitted::charge)), over the facts that
/// find its binding ([`matched_of`]) and the size it states of its body.
/// A request that its host says it asks again
/// is charged nothing ([`PlaceRequest::asked_again`]). One that a limit in
/// `enforce` refuses is answered that limit's shed here, and takes no
/// turn of its list. One pick of the place's profile then names the
/// worker ([`single::charged`](super::single::charged)), and is the
/// request's whole answer, as [`place_ahead`]'s is: no request is made
/// and no decision.
///
/// Nothing is charged and nothing picked where the place of the
/// request's model is no charged place, and for a request that carries a
/// ticket: the call's first decision answers, and charges by its own
/// rules.
///
/// The list's value, its word, the charge and the pick run under the
/// engine's catch, as a whole decision's do ([`decide`]): a failure in
/// any of them costs its request alone and is counted
/// ([`DecisionRefused::Faulted`]).
#[inline(never)]
fn charged_ahead(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
) -> Result<Charged, Unplaced> {
    if request.ticket.is_some() {
        return Ok(Charged::No);
    }
    let charged = engine.caught(|| {
        let members = engine.members_of(list);
        let word = members.alone(&engine.document.spec, request.model);
        let Some((profile, AloneAsks::Charged)) = word else {
            return Ok(Ok(Charged::No));
        };
        if !request.asked_again {
            let (facts, size) = (matched_of(request), request.body_tokens);
            let now = Instant::now();
            // A host's own request: no call's request and no asker's word.
            let refused = super::admitted::charge(engine, &facts, size, FIRST, None, None, now);
            if let Some(refused) = refused {
                // The limit's shed, as a whole decision answers it.
                names_amount(request, &refused);
                return Ok(picked(&refused).map(|_| Charged::Nobody));
            }
        }
        let pick = super::single::charged(engine, profile, members);
        Ok(Ok(pick.map_or(Charged::Nobody, Charged::Picked)))
    });
    charged.map_err(Unplaced::Refused)?
}

/// Writes in the cell that `request` lends the amount that `refused`
/// names, a limit's shed ([`PlaceRequest::refusal_amount_kept`]): the word of a
/// request that the limits' step refused ahead of a making, and of one
/// that a controller's limit refused. No made request stood under this
/// engine's own step there to write the amount by
/// ([`Made::refused_for`]), and the shed that answered carries it.
fn names_amount(request: &PlaceRequest<'_>, refused: &Decision) {
    if let (Some(kept), Decision::Shed(shed)) = (request.refusal_amount_kept, refused) {
        kept.set(shed.amount);
    }
}

/// The charge of a call's plain request at a place whose draw is charged,
/// ahead of that draw ([`drawn_ahead`]): behind a list's bare word that
/// named no profile, under a document that names such a place
/// ([`InForce::draws_charged`](super::document::InForce::draws_charged)).
/// `facts` are the ones that find the request's binding ([`matched_of`]),
/// and they are given the budget and the seed a draw's facts state. The
/// request is charged by the step that charges a whole decision
/// ([`admitted::charge`](super::admitted::charge)), at the draw's own
/// instant, over those facts and the size it states of its body: a limit
/// by tenant reads the tenant there. A request that its host says it asks
/// again is charged nothing ([`PlaceRequest::asked_again`]).
///
/// The answer ([`ChargedDraw`]) names the place's profile and the instant
/// for its caller's draw. For a request that a limit in `enforce` refuses
/// it is the draw's whole answer, which holds that limit's shed: no row
/// is drawn for it. Any other request is drawn by its caller over
/// `facts`, as a request of a place that is charged nothing is
/// ([`Loaded::place_drawn`]). Where that draw is not asked of the list,
/// or names no worker, the decision that `facts` are given answers at
/// that seed and instant. That decision stands behind the step that
/// charges, so the request is charged once.
///
/// The draw is called by the caller alone. A second call of it here stood
/// the draw out of line in a build, and every drawn request, charged or
/// not, then paid a call for it: about 29 instructions.
///
/// Its caller runs it under the engine's catch, the charge with the draw.
/// Out of line: a request of a place that is charged nothing runs none of
/// it.
#[inline(never)]
fn charge_ahead_of_draw(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    members: &super::PoolMembers,
    facts: &mut RequestFacts<'_>,
) -> ChargedDraw {
    if request.ticket.is_some() {
        return ChargedDraw::No;
    }
    let word = members.drawn_charged(&engine.document.spec, request.model);
    let Some(profile) = word else {
        return ChargedDraw::No;
    };
    facts.budget_micros = super::budget::shown(request.budget_micros);
    facts.seed = fresh_seed();
    let now = Instant::now();
    if !request.asked_again {
        let size = request.body_tokens;
        // A host's own request: no call's request and no asker's word.
        let refused = super::admitted::charge(engine, facts, size, FIRST, None, None, now);
        if let Some(refused) = refused {
            // The limit's shed, as a whole decision answers it.
            names_amount(request, &refused);
            if let Err(shed) = picked(&refused) {
                return ChargedDraw::Refused((Err(shed), profile, now));
            }
        }
    }
    ChargedDraw::Draw(profile, now)
}

/// What the draw ahead of a making answers of a request it took
/// ([`drawn_ahead`]): its place, or what its decision said where it named
/// no worker, with the place's profile and the draw's instant.
type Drawn = (Result<Target, Unplaced>, super::AloneProfile, Instant);

/// What [`charge_ahead_of_draw`] answers of a call's plain request.
enum ChargedDraw {
    /// Nothing was charged: the place of the request's model is no place
    /// whose draw is charged, or the request carries a ticket. The call's
    /// first decision answers, and charges by its own rules.
    No,
    /// The request passed the charge, or is charged nothing: its caller
    /// draws its place under this profile, at this instant.
    Draw(super::AloneProfile, Instant),
    /// A limit in `enforce` refused the request. This is the draw's whole
    /// answer of it, handed as its caller answers it.
    Refused(Drawn),
}

/// The first ask of a call for a single request over `list`, under a
/// document that asks such a request's draw first ([`SingleFirst::Drawn`]).
/// The place of a plain request that states no route's rule is drawn
/// ahead of the request's maker ([`Made`]), which is not built for it:
/// under a seed drawn as a making draws one, the two rows the seed's
/// stream draws, their scores and the picker's order name the place, which
/// is the first target of the decision the request's bare facts are given
/// at that seed and instant ([`Loaded::place_drawn`]). The placement holds
/// no decision and no lease, and it owes its send as a decision issued no
/// lease does ([`owing`]).
///
/// The bare facts are the ones a making states of such a request
/// ([`Made::bare`]), with its budget whole as a call's first decision is
/// given it, but for the two lengths of its text: they are a lease's to
/// state, and none is issued.
///
/// The draw runs under the engine's catch, as a decision does. Where it is
/// not asked of the list, or names no worker, the decision the bare facts
/// are given answers at that same seed and instant, and its first target is
/// the place: no list pays for an ask its decision does not take. A
/// decision that names no worker answers its shed or its queue. Every
/// other request is asked as under any document ([`single`]): one that is
/// not plain, one that states a rule, and one of a model the document
/// names no place for.
///
/// A model whose requests find their bindings by their own facts has no
/// word of its list. Under a document that draws each of its single
/// places but for its binding's match
/// ([`InForce::drawn_by_request`](super::document::InForce::drawn_by_request)),
/// such a request is drawn under the binding it finds. The binding is
/// found by what a match reads of the request, with no request made
/// ([`matched_of`]), by the one lookup a decision of those facts runs.
/// Those facts are handed to the draw, with the seed and the budget a
/// bare request's are given. So where the draw is not asked of the list,
/// or names no worker, the whole decision finds the same binding by them.
/// A request no binding takes is asked its decision, as before.
///
/// A model whose place is charged ahead of its draw has no bare word of
/// its list either: a decision over bare facts charges none. Under a
/// document that names such a place, its request is charged behind that
/// word's `None` ([`charge_ahead_of_draw`]) and then drawn here.
///
/// Out of line, behind [`first_ahead`]: that test holds no frame of this
/// ask, so a request that names its worker pays the test alone.
#[inline(never)]
fn drawn_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    let unruled = request.admits.is_none();
    let Some(plain) = plain_of(request, &[], None).filter(|_| unruled) else {
        return single(engine, request, Some(list), &mut Call::default());
    };
    let drawn = engine.caught(|| {
        let members = engine.members_of(list);
        // Every single place of such a document is drawn and none names a
        // source of a routing value, so a list's word is the bare one
        // wherever it has one ([`PoolMembers::alone`]): a model no binding
        // names has none, and neither has a model whose requests find
        // their bindings by their own facts, nor one whose place is
        // charged ahead of its draw.
        let word = members.alone(&engine.document.spec, request.model);
        let now;
        let mut facts;
        let profile = if let Some((profile, _)) = word {
            now = Instant::now();
            facts = RequestFacts {
                model: request.model,
                phase: plain.phase,
                budget_micros: super::budget::shown(request.budget_micros),
                seed: fresh_seed(),
                prompt_tokens: plain.prompt_tokens,
                ..RequestFacts::default()
            };
            profile
        } else if engine.document.drawn_by_request {
            // Behind a word that says none, and there alone, the binding
            // the request's own facts find names the profile. A request
            // no binding takes draws no seed and reads no clock here.
            facts = matched_of(request);
            let (found, _) = engine.document.spec.engine().drawn_profile_of(&facts);
            let Some(profile) = found else {
                return Ok(None);
            };
            facts.budget_micros = super::budget::shown(request.budget_micros);
            facts.seed = fresh_seed();
            now = Instant::now();
            profile
        } else if engine.document.draws_charged {
            // Behind a word that says none under a document that names a
            // place whose draw is charged: the request is charged over
            // the facts that find its binding, and drawn over them.
            facts = matched_of(request);
            match charge_ahead_of_draw(engine, request, members, &mut facts) {
                ChargedDraw::No => return Ok(None),
                // The limit's shed: no row is drawn for the request.
                ChargedDraw::Refused(answer) => return Ok(Some(answer)),
                ChargedDraw::Draw(profile, at) => {
                    now = at;
                    profile
                }
            }
        } else {
            return Ok(None);
        };
        let first = engine.place_drawn(members, profile, &mut facts, now);
        Ok(Some((first, profile, now)))
    });
    let Some((first, profile, now)) = drawn.map_err(Unplaced::Refused)? else {
        return single(engine, request, Some(list), &mut Call::default());
    };
    let target = first?;
    let worker = list.workers.get(target.position as usize);
    let worker = worker.ok_or(Unplaced::NoWorkers)?;
    let mut placement = Placement::alone(Arc::clone(worker), engine.label_at(profile.0));
    placement.encoders = owing(engine, request, now, (target.id, target.dp_rank));
    Ok(placement)
}

/// What a call's first ask found where it asked, ahead of the request's
/// maker, whether its request states a key of its place's sessions rule
/// ([`key_ahead`]): the key as the binding's sources hold it, with its
/// text, and the inner `None` where no source holds one. The outer `None`:
/// the word was not asked. The making behind that ask takes it as the
/// maker's own word ([`Made::said`]), and derives no key again.
type KeyAhead<'a> = Option<Option<(DerivedKey<'a>, &'a str)>>;

/// What the ask of [`key_ahead`] answered under the engine's catch.
enum KeyAnswer {
    /// The short path's own answer ([`super::single::alone_by`]).
    Ahead(Ahead),
    /// The place of the pin a request that states a key follows with no
    /// request made, behind a short path that left the request to its rule
    /// ([`Loaded::follow_ahead`](super::Loaded::follow_ahead)), and what
    /// the request's send tells the session table of it.
    Followed(AlonePick, Followed),
}

/// The first ask of a call for a single request over `list`, under a
/// document that asks first whether such a request states a key
/// ([`SingleFirst::Key`]). The place of a plain request that states no
/// route's rule and no key of its place's sessions rule is picked ahead of
/// the request's maker ([`Made`]), which is not built for it, as under a
/// document that asks a place first ([`place_ahead`]). The pick is the
/// request's whole answer: the session table has no word for a request
/// that states no key, nothing else of the document takes a word of a
/// lease, and the worker is handed on the pick's one read of it.
///
/// The key is asked as a making asks it: by the sources the request's
/// binding names, over the request's headers and its id
/// ([`KeySources::session`]). The binding is the one the list keeps for
/// its model: a making finds it by the model at each request, and the
/// list found it once. A request of another model than the list's finds
/// it by the model, as a making does. The short path asks at a place
/// under a sessions rule and nowhere else ([`super::single::alone_by`]):
/// a request of a binding that states no rule pays no read of a header.
///
/// A request that states a key is its rule's. Under a document that names
/// a place whose rule lets a key's pin be followed
/// ([`InForce::follows_settled`](super::document::InForce::follows_settled)),
/// it follows its key's pin behind the short path's answer, while the key
/// stands settled and the pin's worker reads eligible
/// ([`Loaded::follow_ahead`](super::Loaded::follow_ahead)): the worker its
/// decision would follow. No request is made and no lease is issued. The
/// placement owes its send all the same, as under a lease: that send tells
/// the session table the request's dispatch ([`Encoders::following`]),
/// which writes nothing while the key stands settled and puts the pin back
/// where a claim took its place since the follow. The placement names the
/// routing value the key leaves in the clear, as a request made names it
/// ([`Made::key`]).
///
/// Any other request that states a key has its first decision asked
/// behind the word ([`behind_key`]), made with the key the word derived:
/// no source is read a second time. So is the decision of a request whose
/// pick keeps nobody, and it asks no pick again. Every other request is
/// asked as under any document ([`single`]): one that is not plain, and
/// one that states a rule.
///
/// The pick runs under the engine's catch, as a decision does, and so does
/// the follow. A request that states a budget has the budget's instant
/// read ahead of the pick ([`Call::left`]): the decision behind the word
/// counts the budget from there.
///
/// Out of line, behind [`first_ahead`].
#[inline(never)]
fn key_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    let unruled = request.admits.is_none();
    let Some(plain) = plain_of(request, &[], None).filter(|_| unruled) else {
        return single(engine, request, Some(list), &mut Call::default());
    };
    let began = (request.budget_micros != 0).then(Instant::now);
    let mut said: KeyAhead<'a> = None;
    let asked = engine.caught(|| {
        let members = engine.members_of(list);
        let states_key = |spec: &AppliedSpec, at: Option<u32>, _| {
            let sources = match at {
                Some(at) => spec.key_sources_at(at),
                None => spec.key_sources_for(request.model, Phase::Single),
            };
            let headers = ByKeptName::of(request);
            let session = sources.and_then(|sources| sources.session(&headers, request.request_id));
            said = Some(session);
            session.is_some()
        };
        let ahead = super::single::alone_by(engine, request.model, plain, members, states_key);
        // A request left to its rule follows its key's settled pin, under
        // a document that names a place whose rule lets it.
        if matches!(ahead, Ahead::Made) && engine.document.follows_settled {
            let follow = || {
                let (derived, _) = said??;
                engine.follow_ahead(request.model, derived.key, members)
            };
            if let Some((pick, sent)) = follow() {
                return Ok(KeyAnswer::Followed(pick, sent));
            }
        }
        Ok(KeyAnswer::Ahead(ahead))
    });
    let placed = |pick: AlonePick| {
        let worker = worker_picked(engine, Some(list), pick).ok_or(Unplaced::NoWorkers)?;
        let label = engine.label_at(pick.profile);
        Ok(Placement::alone(Arc::clone(worker), label))
    };
    match asked.map_err(Unplaced::Refused)? {
        KeyAnswer::Ahead(Ahead::Place(pick)) => placed(pick),
        KeyAnswer::Followed(pick, sent) => {
            let mut placement = placed(pick)?;
            // The table is owed the request's dispatch, under no lease.
            placement.encoders = Encoders::following(engine.object, sent);
            let key = said.flatten();
            placement.routing_key = key.and_then(|(derived, _)| derived.key.plain);
            Ok(placement)
        }
        KeyAnswer::Ahead(_) => behind_key(engine, request, list, began, said),
    }
}

/// The first decision of a call behind the word [`key_ahead`] asked, over
/// `list`: the request states a key of its place's rule, or its pick kept
/// nobody. The call's budget is counted from `began`, the instant that
/// word's ask read. The decision is given all of the budget and asks no
/// pick for the request's place again ([`ask`]). Its request is made with
/// what the word found (`said`): the making derives no key again.
///
/// Out of line: a request that states no key and whose pick names its
/// worker runs none of it.
#[inline(never)]
fn behind_key<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    began: Option<Instant>,
    said: KeyAhead<'a>,
) -> Result<Placement<'a>, Unplaced> {
    let mut call = Call {
        began,
        ..Call::default()
    };
    let generation = engine.document.spec.generation();
    let seed = |made: &Made<'_, 'a>| {
        if let Some(session) = said {
            made.said.set(session);
            made.said_under.set(Some(generation));
        }
    };
    ask_seeded::<false, true, _>(engine, request, Some(list), &mut call, seed)
}

/// The first ask of a call for a single request over `list`, under a
/// document that asks neither a decision first nor a pick: the worker the
/// request names ([`SingleFirst::Target`], [`target::single`]), the
/// request's draw ([`SingleFirst::Drawn`], [`drawn_ahead`]), or whether
/// the request states a key ([`SingleFirst::Key`], [`key_ahead`]), or the
/// place that owes its send ([`SingleFirst::Owing`], [`owing_ahead`]).
/// `first` is the document's word, one of those four
/// ([`asked_out_of_line`]).
///
/// The word is compared with the key's, the second of the four in the
/// order the words are declared in, and that comparison is read three
/// ways: a named target stands below it, the key's ask is it, and the
/// two last words stand above it. A named target pays what three words
/// cost it, and the key's ask no more than they cost it. The draw and the
/// place that owes its send are told apart by one comparison more, which
/// a draw pays for: four instructions. A match of the words is built as
/// a table of jumps, which costs a named target more than these
/// comparisons. The order is held where the crate is built, by the
/// assertion behind this function.
///
/// Out of line, behind one arm of the call's test of that word: a request
/// that is asked a decision first, or its place, pays nothing for any.
#[inline(never)]
fn first_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    first: SingleFirst,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(asked_out_of_line(first), "one of the four words");
    let (word, key) = (first as u8, SingleFirst::Key as u8);
    if word < key {
        return target::single(engine, request, list);
    }
    if word != key {
        // The two words above the key's, behind one comparison more.
        if word == SingleFirst::Drawn as u8 {
            return drawn_ahead(engine, request, list);
        }
        return owing_ahead(engine, request, list);
    }
    key_ahead(engine, request, list)
}

/// Whether the call's test of what a document asks first hands `first` to
/// [`first_ahead`]: the four words behind its last arm. Every word is
/// named here, so one added later builds only once it is said where the
/// call asks it. A debug build's assertion reads it, and no request.
const fn asked_out_of_line(first: SingleFirst) -> bool {
    match first {
        SingleFirst::Decision | SingleFirst::Place => false,
        SingleFirst::Target | SingleFirst::Drawn | SingleFirst::Key | SingleFirst::Owing => true,
    }
}

// The four words `first_ahead` is handed stand in the order it reads them
// by: the named target, the key, the draw, the place that owes its send. A
// word moved among them builds only where this holds.
const _: () = assert!(
    (SingleFirst::Target as u8) < (SingleFirst::Key as u8)
        && (SingleFirst::Key as u8) < (SingleFirst::Drawn as u8)
        && (SingleFirst::Drawn as u8) < (SingleFirst::Owing as u8)
);

/// One ask for a single request over `list`, the list its caller lent:
/// one decision, and the first of its targets that can be sent to
/// ([`walk`]): ready ([`ready`]) and admitted by its route's rule. At a
/// pick the rule is asked of a worker that is ready, and of no other. A
/// target the decision asked is taken by the answer it was given there
/// ([`Sent`]): it is read once a decision, and its rule asked once.
/// Where none can be sent to, the decision is given up by name, its
/// targets join the ones the call's next ask leaves out
/// ([`Call::missed`]), and the call's next ask answers ([`Call::again`]).
/// The later asks of a request that states a rule are held to the
/// workers the rule takes ([`hold_to_rule`]). A place the rule refuses
/// under the crate's own `passthrough` is answered here, by the next
/// worker of the list's order that the rule takes and that is eligible
/// ([`asked_on`]): the call asks no second time for it.
///
/// `RULE` says whether the request may state a rule. The call's first
/// ask of a request that states none is the instance that asks no rule
/// ([`single`]): such a request pays no test for a rule at its pick or
/// at a target of its walk. A walk that takes no target tests once
/// whether a rule is stated ([`hold_to_rule`]), in both instances.
///
/// `ASKED_AHEAD` is set for the call's first decision behind an ask that
/// stood ahead of it: the pick that [`place_ahead`] or [`owing_pick`]
/// asked for the request's place and that kept nobody ([`behind_pick`]),
/// the word [`key_ahead`] asked ([`behind_key`]), and the word a list
/// keeps that names no pick ([`behind_word`]). That ask is given all of
/// the request's budget, and its decision asks no pick for the place
/// again ([`decide`]). Every other ask leaves it unset.
///
/// `seed` is handed the request's maker ahead of its decision: the ask
/// behind [`key_ahead`] writes there what that word found, and the ask
/// behind a pick that kept nobody writes the place its lookup lends
/// ([`behind_pick`]). Every other ask hands one that writes nothing
/// ([`ask`]), and its instance holds no code of it.
fn ask_seeded<'a, const RULE: bool, const ASKED_AHEAD: bool, S>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
    seed: S,
) -> Result<Placement<'a>, Unplaced>
where
    S: FnOnce(&Made<'_, 'a>),
{
    let mut made = Made {
        budget_micros: if ASKED_AHEAD {
            request.budget_micros
        } else {
            call.left(request)?
        },
        ..Made::asked(engine, request, call)
    };
    seed(&made);
    let mut whole = None;
    let plain = if ASKED_AHEAD { None } else { made.plain() };
    let decided = decide(engine, &made, plain, &mut whole);
    if let Some(panic) = made.panicked.take() {
        raise(engine.object, panic, whole, decided);
    }
    let (alone, dated) = decided.map_err(Unplaced::Refused)?;
    let at = |place: u32| list?.workers.get(place as usize);
    // Each arm answers its own placement: a place's holds no decision, and
    // is written without the room of one.
    match alone {
        // The engine picked the place on the read of the worker that
        // found it eligible: the worker is not read again here, and its
        // route's rule is asked of it.
        Some(pick) => {
            // A place under a document whose counts of sends take a
            // lease's dispatch owes them its send, as a decision issued no
            // lease does: its whole answer stands out of line
            // ([`placed_owing`]). One test of the document's word for a
            // place of any other document: nothing of it takes that
            // dispatch.
            if engine.document.owes_sends_unadmitted {
                let key = made.key();
                return placed_owing::<RULE>(engine, request, list, call, pick, key, dated);
            }
            let worker = worker_picked(engine, list, pick).ok_or(Unplaced::NoWorkers)?;
            if RULE && !admitted(request, worker.as_ref()) {
                // Under the crate's own `passthrough` the rule is asked on
                // of the list in its order: the first worker it takes
                // that is eligible is the request's place, as the call's
                // next decision would name it. The request's key is read
                // ahead of it: the walk writes in the call.
                let on = match list {
                    Some(list) if asks_on(engine, request.model, pick, call) => {
                        let key = made.key();
                        asked_on(request, list, pick, call)?.map(|next| (next, key))
                    }
                    _ => None,
                };
                let Some((next, key)) = on else {
                    let id = named(engine, list, pick.place).ok_or(Unplaced::NoWorkers)?;
                    call.missed.push(id);
                    // The pick read the worker ready, and a place holds no
                    // decision: the rule is asked of the list at once.
                    hold_to_rule(request, list, None, &mut call.admitted)?;
                    return call.again(|call| ask::<RULE, false>(engine, request, list, call));
                };
                let mut placement =
                    Placement::alone(Arc::clone(next), engine.label_at(pick.profile));
                placement.routing_key = key;
                return Ok(placement);
            }
            let mut placement = Placement::alone(Arc::clone(worker), engine.label_at(pick.profile));
            placement.routing_key = made.key();
            Ok(placement)
        }
        None => {
            // The pass writes its decision ahead of every answer but a
            // place. The walk reads it in this room: taken out of it, the
            // decision was copied once more on every road. The walk makes
            // the one guard of it ([`DecideOutcome::copied`]): nothing
            // behind the walk makes another of this room.
            let Some((decided, later)) = &whole else {
                return Err(Unplaced::Refused(DecisionRefused::Faulted));
            };
            let (key, sent) = (made.key(), made.sent.get());
            let now = dated.unwrap_or_else(Instant::now);
            // A pick that was issued no lease under a document whose counts
            // of sends take a lease's dispatch owes them its send, beside
            // the lines of an admission too: a decision over a request's
            // bare facts holds none there. The walk asks behind its own
            // test of the lease: a leased decision reads nothing here.
            let owes = |rank| {
                if engine.document.owes_sends_unadmitted {
                    owing(engine, request, now, rank)
                } else {
                    Encoders::default()
                }
            };
            let missed = &mut call.missed;
            let taken = walk(engine, decided, *later, now, missed, owes, |target| {
                let worker = at(target.position);
                // The lookup's answer stands for a target it asked.
                let sendable = sent.answer(target.position).unwrap_or_else(|| {
                    worker.is_some_and(|worker| {
                        // A request with no rule is sent to a worker that
                        // is ready.
                        if RULE {
                            sendable(request, worker.as_ref())
                        } else {
                            ready(worker.as_ref())
                        }
                    })
                });
                match worker {
                    Some(worker) if sendable => Ok((Arc::clone(worker), None)),
                    _ => Err([Some(target.id), None]),
                }
            });
            // One match takes the placement out of the walk's answer. A
            // `?` ahead of a `let else` takes it out in two steps, and a
            // build copies it at each.
            match taken {
                Ok(Some(mut placement)) => {
                    placement.routing_key = key;
                    Ok(placement)
                }
                Ok(None) => {
                    // The walk gave the decision up: a rule is asked of
                    // the list while the call holds none.
                    hold_to_rule(request, list, None, &mut call.admitted)?;
                    call.again(|call| ask::<RULE, false>(engine, request, list, call))
                }
                Err(unplaced) => Err(unplaced),
            }
        }
    }
}

/// [`ask_seeded`] with nothing found ahead of the request's maker: every
/// ask of a call but the one behind [`key_ahead`]. Built into its callers:
/// each instance is the one it was, and the seed is no code in it.
#[inline(always)]
fn ask<'a, const RULE: bool, const ASKED_AHEAD: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    ask_seeded::<RULE, ASKED_AHEAD, _>(engine, request, list, call, |_| ())
}

/// The first ask of a call for a single request over `list` ([`ask`]),
/// behind one test of whether the request states a route's rule
/// ([`PlaceRequest::admits`]). A request that states none is asked by the
/// instance that asks no rule: this test stands in place of the one its
/// pick ran, and of the one each ready target of its walk ran. One that
/// states a rule opens its call out of line ([`ruled`]), under a document
/// one of whose pickers takes turns
/// ([`Engine::some_take_turns`](crate::engine::framework::Engine::some_take_turns)).
/// Under any other no call is held ahead, and the request is asked at
/// once by the instance that asks its rule: of its pick, and of each
/// ready target of its walk.
fn single<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if request.admits.is_some() {
        // Under a document none of whose pickers takes turns no call is
        // held ahead: one read of the build's mark, and the ask at once.
        // The rule is asked of the pick there, as behind a hold.
        if engine.document.spec.engine().some_take_turns() {
            return ruled(engine, request, list, call);
        }
        return ask::<true, false>(engine, request, list, call);
    }
    ask::<false, false>(engine, request, list, call)
}

/// The first ask of a call for a single request that states a route's
/// rule ([`PlaceRequest::admits`]): [`ask`], behind the hold of a picker
/// that takes turns.
///
/// Under a profile whose picker takes turns
/// ([`Picker::takes_turns`](crate::engine::Picker::takes_turns)), the
/// rule is asked of every worker of the list ahead of the call's first
/// ask ([`hold_ahead`]). Where it refuses one and takes another, every
/// ask of the call is held to the workers it takes: the request's turn
/// goes among them, by their own rotation, and it takes no turn of the
/// whole list. A turn of the list is a request's that may be sent to
/// every worker of it. The first ask's request is one pick among them
/// where it is plain but for the hold ([`Made::held`]) and its picker is
/// the crate's own rotation: the engine's short path reads each of them
/// once, and makes no whole decision. A later ask, a retry, a request
/// that states a demand and every request under a host's own picker are
/// decided whole among them. Where the rule takes every worker, the request
/// takes the list's turn, as one with no rule does. Where it takes none,
/// the request is shed there, or left to the decision that refuses it
/// for a demand no worker meets ([`taken_by_none`]). Under a picker that
/// keeps no order the rule is asked of a decision's targets in their
/// order, and of the list where none of them can be sent to
/// ([`hold_to_rule`]). So it is, whatever its picker, for a request of a
/// model whose first binding asks a fact of the request: the picker's
/// word is read by the model alone, and no one profile is such a
/// model's.
///
/// A call that holds places already keeps them: a request that names its
/// worker is held to that worker's one place ([`target`]). A request with
/// no list lent has no worker to ask the rule of.
///
/// The hold is none of the call's asks ([`ASKS`]), and its time is the
/// request's: the count of the budget starts ahead of it
/// ([`Call::begin`]). The rule is asked of a pick all the same, and its
/// answer there decides.
///
/// Out of line: a request with no rule runs none of it.
#[inline(never)]
fn ruled<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if let Some(list) = list {
        let spec = engine.document.spec.engine();
        if call.admitted.is_none() {
            if let Some(rotation) = spec.turns_for(request.model, request.phase()) {
                call.begin(request);
                hold_ahead(engine, request, list, call, rotation)?;
            }
        }
    }
    ask::<true, false>(engine, request, list, call)
}

impl InProcess {
    /// Places one request: decides it, and answers the worker it goes to
    /// as a [`Placement`] its caller keeps with the request.
    ///
    /// The engine makes the request of what `request` states, decides it,
    /// and takes the first target of the decision that can be sent to:
    /// ready, let through by its circuit breaker, and admitted by its
    /// route's own rule ([`PlaceRequest::admits`]). A request a place
    /// answers is placed on the worker at that place, which the pick itself
    /// read: the rule alone is asked of it.
    /// The placement names the request's routing value where the document
    /// derived one that leaves in the clear, and none for a request a place
    /// answers: no fact of such a request is made.
    ///
    /// Where no target of a decision can be sent to, the engine decides
    /// again with their workers excluded ([`Constraints::excluded`], which
    /// a profile's `not-tried` filter honours while another worker
    /// remains), three decisions a call. A first decision that names one
    /// worker alone, the first a routing key reaches on its ring, is none
    /// of the three: three follow it. The first is given the request's
    /// whole budget ([`PlaceRequest::budget_micros`]), less the time of a
    /// rule that a picker that takes turns had asked of the list ahead
    /// of it, and each later one
    /// what the call has left of it: a request none of whose budget is
    /// left when a decision is due is shed ([`ShedReason::Deadline`],
    /// under `budget`). Once the excluded workers and the tried ones cover
    /// the list, the filter keeps them all, and a later decision can name
    /// an excluded worker again.
    ///
    /// A worker the rule refuses is left out like one that is not ready.
    /// Under a picker that keeps no order the rule is asked of a
    /// decision's picks first: a request whose first pick it admits pays
    /// one call of it, inside the decision where that stores the prompt
    /// for a worker. Under a picker that takes turns a single request's
    /// rule is asked of its whole list first, but for the one exception
    /// the rule's own doc names ([`PlaceRequest::admits`]). Behind the
    /// first decision
    /// none of whose picks can be sent to, whether the rule refused them
    /// or they were not ready, it is given up and the rule is asked of
    /// every worker of the list, ready or not, once a call: of a single
    /// request's list, and of each of a pair's two, among the places its
    /// caller states for that side. The call's later decisions are held
    /// to the places of the workers it takes ([`Constraints::places`], and
    /// a pair's a side each,
    /// [`PairLists::prefill_places`](crate::engine::PairLists::prefill_places)
    /// and [`PairLists::decode_places`](crate::engine::PairLists::decode_places)):
    /// the one such worker of a long list is
    /// found, one over its overload thresholds is answered by the
    /// binding's rule for a list wholly over them, and one an earlier
    /// attempt tried is handed again where no other is left. The call's
    /// two later decisions are made among them: three decisions a call.
    /// Under the crate's own `passthrough` a single request whose one
    /// pick the rule refuses is not decided again: the rule is asked on
    /// of the list in its order, and the first worker it takes that is
    /// eligible is the request's place, the worker that second decision
    /// would name. Where it takes none that is eligible, the call goes
    /// on as above, among the workers the rule took.
    /// A request whose rule takes no worker of a list is shed
    /// with no endpoint, under `admits`. A pair whose first decision shed
    /// it with no endpoint keeps that shed there but in the last case
    /// below, under the stage that
    /// decision named and with no side. A pair held to its named prefill
    /// alone is shed under `target-worker` in both, on that list's side
    /// ([`Unplaced::Shed::side`]). Where no prefill of its lists
    /// pairs with a decode, or the pair states a hard demand, that shed
    /// answers with its side and the rule is not asked behind it. Behind
    /// a hard demand a pair's decision is handed the workers that meet
    /// it, a part of each list, and its shed is not judged by the count
    /// of a list: it is saturated where the overload veto left a pass
    /// nobody, and else has no endpoint. A pair that states no hard demand,
    /// and whose host states no places of the prefills or the decodes
    /// ([`PairLists::prefill_places`](crate::engine::PairLists::prefill_places),
    /// [`PairLists::decode_places`](crate::engine::PairLists::decode_places)),
    /// is answered otherwise in three cases, under a document that sheds
    /// a list wholly over its thresholds. Two stand behind a first
    /// decision that shed it as saturated and said the list it shed over.
    /// That shed is its answer where the rule takes no prefill
    /// and the decision shed over the prefills. It is its answer too where
    /// the rule takes a prefill and no decode: where one of its prefills
    /// can take the request and the decision shed over the decodes, and
    /// where none can, one is ready and every ready one is over its
    /// thresholds. In the third the rule takes a prefill and no decode,
    /// and no such shed stands: one decision more is held to the rule's
    /// prefills, with no decode lent, and its shed as saturated over
    /// those of them that pair with a decode is the answer, for the
    /// prefill side. One whose rule takes workers
    /// none of which is ready, or
    /// workers of a pair's two lists no two of which pair, is answered by
    /// the decision held to them, which names what left nobody. Behind a
    /// shed made over the prefills, a rule whose every prefill pairs with
    /// no decode is answered as one that takes no prefill. An encode
    /// request is held so over its pair's two lists, with the items it
    /// carries or with none: the rule is asked of no encoder, and the
    /// encoders' list is decided as its caller lent it. One that states an
    /// item, or holds its decode to the ones that take images, is not
    /// answered so behind a rule whose every prefill pairs with no decode:
    /// its decodes are asked too, and where the rule takes one a decision
    /// among the rule's workers answers. Nor is the third case's decision
    /// made for it: with no such shed standing it keeps the answer it had,
    /// under `admits` or by its first decision's shed with no endpoint.
    ///
    /// A decision that is given up has written what its stages write as
    /// they decide, and its release takes none of that back: the tokens a
    /// `bucket` profile books on a worker a prefill decision listed, a new
    /// session's claim of its worker, the move of a session's pin at its
    /// cap. A decision whose later target is taken has written for its
    /// first target all the same.
    ///
    /// Where a prompt went is written otherwise, in the record of sent
    /// prefixes a `cache_aware` profile keeps and in a tree or a placement
    /// map the caller lends ([`Prompt::entry`]). A decision that writes one
    /// asks, ahead of the write, which of its targets this call can send
    /// to ([`RequestMaker::sends_to`]): ready, and admitted by the route's
    /// rule. The prompt is stored for the first such target, and the call
    /// takes that target by the same answer: a worker is read, and its
    /// rule asked, once a decision. Where there is none the prompt is
    /// stored for no worker: a decision that is given up leaves no holder
    /// behind.
    ///
    /// A request with a pair's two lists is placed over both, a target at
    /// a time. The first target both of whose workers can be sent to is
    /// taken, the rule asked of each of the two: the placement names the
    /// prefill as its worker and the decode beside it. Where no target
    /// holds, the sides that could not be sent to are excluded, each by
    /// its own id, and a side that held stays a candidate of the next
    /// decision, which is given what the call has left of the request's
    /// budget, as a single request's is. Behind the first decision no
    /// target of which holds, or that sheds the request as
    /// saturated, the later decisions of a pair that states a rule are
    /// held to the workers the rule takes on each of its two lists, as a
    /// single request's are to those of its one: three decisions a call.
    /// Which workers pair is the caller's word, in the classes its lists
    /// carry: no pair is tested here again. Where the prefill side's
    /// filters leave its run nobody and a prefill with an open partner
    /// stands but for the caller's limit, the answer is
    /// [`Unplaced::PrefillsFull`], on which the caller waits for room and
    /// places the request again: another call, for which its caller
    /// states the request's budget anew. So it is where the pair's
    /// default takes a prefill at that limit, under a profile that lists
    /// it as a hard filter. Behind a first decision that answers so, a
    /// pair that names no worker has its rule asked before the call
    /// waits, and its
    /// later decisions are held to the rule's workers too. A call none
    /// of whose budget is left behind the rule's calls does not wait:
    /// its request is shed under `budget`.
    ///
    /// A request with an encode request's three lists is decided over the
    /// three ([`InProcess::decide_encode_at`]), with the items it
    /// carries. Its pair's targets are tried as a pair's are, and the
    /// placement names each item's encoder beside the pair
    /// ([`Placement::encoders`]). An item has one encoder: where it cannot
    /// be sent to, the decision is given up and the engine decides again
    /// with that encoder excluded, and with each side of the pair that
    /// could not be sent to either. Behind a decision given up its call
    /// makes three decisions at most, each later one given what the call
    /// has left of the request's budget. Behind the first of them, and
    /// behind a first decision that
    /// sheds the request as saturated over a list of its pair, the rule
    /// is asked of the pair's two lists, and the later decisions are
    /// made among the workers it takes on each, as a pair's are. Its
    /// first shed with no endpoint for a side of its pair goes to the
    /// rule as a pair's does, with an item and with none, and so does
    /// the wait its first decision says. A shed made for the encoders
    /// stands, and no rule is asked behind it: the rule narrows nothing of
    /// them. An encoder is read by its state alone:
    /// the route's rule is asked of the pair's two workers and of its two
    /// lists. With no item the three lists are placed as their pair.
    ///
    /// Where a picker that may decide a side of its pair takes turns, a
    /// pair or an encode request that states a rule and names no worker
    /// is held ahead of its first decision ([`PlaceRequest::admits`]).
    /// Where the rule refuses a worker of a list and takes another,
    /// every decision of the call is made among the workers it takes on
    /// that list, the first too: three decisions a call still. The first
    /// then judges the lists among the rule's workers for every such
    /// request. A first decision's shed with no endpoint answers a
    /// request that states a hard demand, as under every document. For
    /// a held request that decision judged the rule's workers alone.
    ///
    /// A single request may name its worker. Under a document whose
    /// binding names a target source
    /// ([`KeySourceSpec::target`](crate::document::spec::KeySourceSpec::target)),
    /// the header's number counts, from 0 and in the list's order, the
    /// workers of the request's list it can be sent to when the call reads
    /// them: available by the worker's own test, and taken by the route's
    /// rule, which is asked of each available worker up to the one the
    /// number reaches. So a number names another worker while one ahead of
    /// it is down, and a worker over its overload thresholds is not
    /// counted. The call's one decision is held to the place of the worker
    /// the number reaches ([`Constraints::places`]), ahead of the
    /// request's routing value and of every other rule of the document:
    /// its filters read the worker, and a retry is handed the worker it
    /// tried. The request goes to that worker or to none. It is shed with
    /// no endpoint, under `target-worker`, where the header's text is no
    /// number, fewer workers can be sent to, the decision names no worker
    /// because of the worker, or the worker cannot be sent to after all.
    /// Where no worker of the list can be sent to, there is none to count:
    /// the request is placed as one that names no worker, by the binding's
    /// rule for workers that are all vetoed, and with no routing value,
    /// which a named worker outranks. A header that is absent, empty or
    /// not text names no worker.
    ///
    /// A pair may name its worker too, a side at a time. A pair's binding
    /// names one list of sources for its two sides, and its target source
    /// is the side's whose profile is the hash ring keyed by no prefix.
    /// The prefill's number counts, in the prefill list's order, the
    /// prefills that can be sent to and have a partner that can, at the
    /// places the caller states for each side: those with such a partner
    /// among their first partners alone, where there is one. Where the
    /// decode's side is the ring's too, its number counts those partners
    /// of the prefill reached, and the call's one decision is held to the
    /// two places
    /// ([`PairLists::prefill_places`](crate::engine::PairLists::prefill_places),
    /// [`PairLists::decode_places`](crate::engine::PairLists::decode_places)).
    /// Where it is not, the decision is
    /// held to the prefill's place and the decode is its own profile's
    /// pick. A named prefill at the caller's admission limit is waited
    /// for where that decision says so ([`Unplaced::PrefillsFull`]), a
    /// named decode with no free room is taken, and a retry is handed
    /// the pair again. A number that
    /// reaches no worker on a side, and a pair the held decision cannot
    /// place, shed the request under `target-worker`. Where no decode can
    /// be sent to and the binding steers decodes that are all over their
    /// thresholds, one over them alone counts as a partner, and the decode
    /// goes by load. Under a binding that sheds them no decode counts so.
    /// Where no prefill is counted, the pair is placed as one that names
    /// no worker, with its routing value. A pair held to the two workers
    /// it names books its decode with its prefill under every document
    /// ([`PlaceRequest::decode_again`]): a decode asked again behind its
    /// prefill ([`Placement::decode_again`]) is refused as one that never
    /// stood chosen, and that decode stands.
    ///
    /// Where the decode's side alone is such a ring, the prefill is its
    /// own profile's pick, which a decision alone knows. The call lends
    /// the places of the decodes that can be sent to, and each of its
    /// decisions counts the decode's number among the partners there of
    /// the prefill it picks: its first partners where the pair is made
    /// among those. A number that reaches none sheds the request under
    /// `target-worker`, and so does a decode the decision cannot name or
    /// the call cannot send to. Such a pair books its decode with its
    /// prefill too. Where no prefill opens the pair, the header is not
    /// read and the pair is placed as one that names no worker. A prefill
    /// opens it where a decode that can be sent to partners it, and it
    /// can be sent to itself or, under a profile that weighs load itself
    /// and a binding that steers, is over its thresholds alone.
    ///
    /// An encode request may name its worker too: the number names the
    /// workers of its pair, on each side that reads it, and no encoder.
    /// One that names no worker is placed as under any other document: a
    /// target source its binding names costs it one lookup of that
    /// header. One that names a worker and that the encode pass is not
    /// laid for, with no item and its decode held to no images, is
    /// answered as a pair that names that worker is, by the pair's own
    /// entry. For any other the pair is counted
    /// as a pair's is, by the same lines, and the call then asks as an
    /// encode request's does, lent its three lists with the pair held to
    /// the places the number reached. Each side is counted among the
    /// workers that meet its part of the request's hard demands: where
    /// the request carries an item, the media's part is its encoders' to
    /// meet. The count asks no encoder. The route's rule
    /// ([`PlaceRequest::admits`]) says which workers an encoder serves,
    /// and which decodes take the images a request holds its decode to.
    /// Under no rule the number can reach a worker the encode pass
    /// refuses beside one it takes: the decision held to its place names
    /// no worker, and the request is shed under `target-worker`. Where a
    /// prefill is counted, a number that reaches no worker is said so
    /// ahead of that decision, whatever it would answer. Where the count
    /// reaches a pair, what the call answers for its encoders stands as
    /// it is: a shed made for them or over the lists whole, and its answer
    /// of no worker where its last ask was given up for an encoder alone.
    /// A pair held on its prefill alone asks again as any pair's does:
    /// the rule is asked of the named worker's place behind the first ask
    /// given up. Its refusal there is the pair's, and the request is shed
    /// under `target-worker`. A pair held on both sides is asked again
    /// behind an ask given up for an encoder alone, held as it was: the
    /// rule is asked of no list there. It books its decode with
    /// its prefill, as a pair's own does. Under a binding whose decode
    /// side alone is such a ring, a request the pass is laid for that
    /// names a worker is shed under `target-worker` for the decode's
    /// side: an encode request's decision counts no number.
    ///
    /// Declined by name ([`ShedReason::PolicyDeclined`]): a request that
    /// carries encode items over other lists than an encode request's
    /// three (`encode-items`). A request that states a demand is held to
    /// the workers of each list that meet it ([`PlaceRequest::demands`]):
    /// a list the demand leaves nobody sheds it with no endpoint
    /// ([`ShedReason::NoEndpoints`]), under that demand's stage.
    ///
    /// Its caller counts each request it sends under the placement's
    /// routing value on the request's worker, as that worker's load guard
    /// does. The decision is told that the count stands
    /// ([`RequestFacts::session_counted`]), so a sessions rule with an
    /// in-flight cap keeps a session on its worker below the cap. A stage
    /// is shown the headers of the document's view that the request
    /// carries ([`AppliedSpec::view_headers`]), each named by its place in
    /// that list.
    ///
    /// Its caller lends each list with the cell beside it and asks the
    /// engine for no value of a list. It lends no load snapshot: a
    /// decision that reads load reports reads the newest snapshot the
    /// engine's own task keeps at hand ([`InProcess::run`]), of the
    /// channel its host handed ([`InProcess::set_loads`]), and no report
    /// until its host has done both.
    ///
    /// The overload test is the engine's. The decision leaves out a worker
    /// over its overload thresholds (the `not-overloaded` filter), and the
    /// binding's own rule answers a list whose every worker is over them.
    /// This call asks it of no worker a decision picked again, so a caller
    /// that asks this call for every request keeps no overload test of its
    /// own. Behind a pair's saturated shed the call reads the rule's own
    /// prefills once more, to say which shed is its answer.
    ///
    /// A program that asks this call states no worker id of its own
    /// ([`FixedFacts::id`](crate::engine::FixedFacts::id)): a placement
    /// names its worker by the fingerprint of the worker's address
    /// ([`Placement::id`]), the id a next attempt states as tried. A debug
    /// build fails a request placed on a worker its list's records name
    /// otherwise.
    ///
    /// A placement holds the lease of its decision where one was issued,
    /// and says what its host still owes of it
    /// ([`Placement::owes_events`]). Under a document where a count of
    /// sends is all that takes a word of a lease, and no sample is kept, a
    /// single request the call decides is issued no lease: one decided
    /// with no request made, and one the call made. Its placement owes
    /// its send, and counts it where the send is said
    /// ([`Placement::sent`]). A count that credits a send's remainder
    /// (`spill.uncached_credit`) takes that send less what its decision
    /// said the worker holds.
    ///
    /// Every decision of one call runs under the document in force where
    /// the call began. A document put in force during the call decides
    /// the next call ([`InProcess::apply`]).
    ///
    /// # Errors
    ///
    /// [`Unplaced`]: why the request has no worker. Where a decision
    /// named workers and none can be sent to, a lease it was issued is
    /// given up at once, and the stages that take a release hear it, once
    /// a decision. A route's rule that panics passes its panic to the
    /// caller, behind the same release.
    pub fn place<'a>(&'static self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
        if request.encode.is_some() && !matches!(request.lists, WorkerLists::Encode(_)) {
            return Err(declined(ENCODE_ITEMS));
        }
        let document = self.in_force();
        placed_under(self.under(&document), request)
    }

    /// Waits for `ticket`'s turn. It ends at the turn, at the ticket's
    /// longest wait or at the close of the step
    /// ([`Self::close_admission`]). Dropped before it ends, it gives the
    /// ticket up, as a host does whose client left. The wait stands from
    /// this call: one dropped before its first poll gives the ticket up
    /// too. A ticket whose turn is never asked ends five seconds behind
    /// its turn or, with no turn, behind its longest wait. Until then a
    /// waiting ticket counts toward `queue_size`, and a turned one keeps
    /// the part its turn booked: [`Self::give_up`] is the host's word for
    /// it.
    ///
    /// The wait arms one timer, for the ticket's longest wait: a host
    /// polls it on a runtime that has one, and arms none of its own. A
    /// ticket that is on file no more has its turn at once: the request
    /// asked again with it is a new arrival.
    ///
    /// A ticket a controller issued waits here too. Its controller tells
    /// the turn on the host's session, and its longest wait runs on the
    /// host's clock, from the request's first answer. Where that wait
    /// passes the ticket is given up at its controller by name. Its wait
    /// ends as a turn does, with no turn told, where its host is to ask
    /// again: where a session stands on the host's link, and behind the
    /// pause of an ask that had no answer (`Asked::place`, under the
    /// feature `follower`).
    ///
    /// A ticket the host took for a request its controller gave no
    /// answer (`Asked::place`) waits here as well. No controller tells
    /// its turn: its wait ends for an ask to make again, at the
    /// admission's longest wait, or at the close.
    pub fn turn(&'static self, ticket: Ticket) -> impl Future<Output = Turn> {
        self.turn_of(ticket.id)
    }

    /// Gives `ticket` up, by `reason`: its client left
    /// ([`ReleaseReason::ClientGone`]), or its host's wait was dropped
    /// ([`ReleaseReason::Abandoned`]). The ticket ends, a turn it held
    /// frees what it booked, and the tickets behind it move up. Its end
    /// is counted as `client`, whatever `reason` says
    /// ([`Self::render_series`]): a ticket holds no lease, and no count
    /// reads the reason. A ticket that is on file no more gives nothing
    /// up: a second call is safe. So is a call behind the close, which
    /// counted the ticket as `closed`. A ticket a controller issued is
    /// given up at that controller by name (`Released.ticket`): as its
    /// client's leaving under that reason, and as abandoned under any
    /// other.
    pub fn give_up(&self, ticket: Ticket, reason: ReleaseReason) {
        #[cfg(feature = "follower")]
        {
            let said = match reason {
                ReleaseReason::ClientGone => reason,
                _ => ReleaseReason::Abandoned,
            };
            if self.asked_ended(ticket.id, Some(said)) {
                return;
            }
        }
        let _ = reason;
        self.given_up(ticket.id);
    }

    /// Ends every ticket and holds no new one: the first step of a host's
    /// shutdown. Behind it [`Self::place`] sheds a request that would take
    /// a ticket, under [`ADMISSION_CLOSED`].
    /// A ticket whose turn came stands: its host places its request, or
    /// gives it up. It is counted as `closed` all the same, as every
    /// ticket on file is ([`Self::render_series`]). A second close ends
    /// nothing, and any thread may call it. A ticket a controller issued
    /// ends here too, and is given up at that controller by name. A queue
    /// a controller answers behind the close is given up at once: the
    /// asked call sheds its request under the same name.
    /// The close that closes the step writes one line of information to
    /// the log, with the tickets it ended: the requests their host
    /// refuses. It is written under a document that turns an admission
    /// on, and wherever the close ended a ticket. A close that ended none
    /// under a document with no admission is silent. The line counts a
    /// controller's tickets with the engine's own, and the tickets of
    /// requests whose ask got no answer.
    pub fn close_admission(&self) {
        self.close_tickets();
    }

    /// Places `request` by the controller's answer its host holds for it,
    /// and by this engine where it holds none: one placing call for a host
    /// that may run under a controller.
    ///
    /// With an answer it is the asked call's second half with its word,
    /// `Asked::place_saying`, to the letter: the placement by the answer,
    /// or the engine's own where the answer is given up, and why an answer
    /// that picked was given up ([`GivenUp`]). An answer keeps the engine
    /// it was asked of, and that engine decides where the answer is given
    /// up: a host asks and places by one engine. With `None` it is
    /// [`Self::place`], and it says no word.
    ///
    /// The answer's type is declared on every build of this engine. Where
    /// no client of a controller is built (the feature `follower` off) it
    /// has no value, so a host writes its placing path once and hands
    /// `None` there. A `None` written by hand names the answer's type,
    /// since the call is generic over the host's lists: a host that holds
    /// no such type calls [`Self::place`].
    ///
    /// # Errors
    ///
    /// [`Unplaced`], as [`Self::place`] answers it, or as the asked call's
    /// second half does where an answer is held.
    #[inline]
    pub fn place_by<'a, G: Generation>(
        &'static self,
        request: &PlaceRequest<'a>,
        answer: Option<Asked<'_, G>>,
    ) -> (Result<Placement<'a>, Unplaced>, Option<GivenUp>) {
        match answer {
            #[cfg(feature = "follower")]
            Some(asked) => asked.place_saying(request),
            #[cfg(not(feature = "follower"))]
            Some(asked) => match asked.never {},
            None => (self.place(request), None),
        }
    }
}

/// [`InProcess::place`] under the document `own` reads: the one in force,
/// or the one that document holds for the profile a request names
/// ([`InProcess::place_overriding`]).
#[inline(always)]
fn placed_under<'a>(
    own: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
) -> Result<Placement<'a>, Unplaced> {
    match request.lists {
        // Whether a binding names a target source was decided when the
        // document was applied: under one that names none, a request
        // pays this test and no read of a header.
        WorkerLists::Pair(ref lists) if own.document.spec.names_target() => {
            target::pair(own, request, lists, None)
        }
        WorkerLists::Pair(ref lists) => pair::place(own, request, lists, &mut Call::default()),
        // What a single request over a list is asked first was decided
        // where the document was put in force: a request pays this one
        // test of it. A document held for a profile a request names says
        // its own.
        WorkerLists::Single(list) => match own.document.single_first {
            SingleFirst::Decision => single(own, request, Some(list), &mut Call::default()),
            // A request that states a rule of its route is asked a decision
            // under a document that asks a place first too: where its rule
            // is asked is its call's asks' to say. It pays this test of its
            // rule, which it paid inside that ask, and no frame of the ask.
            // The arm names the place's word alone: each ask that stands
            // out of line tests its own request's rule.
            SingleFirst::Place if request.admits.is_some() => {
                single(own, request, Some(list), &mut Call::default())
            }
            SingleFirst::Place => place_ahead(own, request, list),
            // The four other firsts stand out of line behind one arm: a
            // request that is asked a decision first, or its place, pays
            // the two tests of the word it paid. The arm names no word: one
            // that names its words is built as a test of their range ahead
            // of those two, three instructions more on every request asked
            // a decision first. `asked_out_of_line` names each of the four.
            first => first_ahead(own, request, list, first),
        },
        WorkerLists::None => single(own, request, None, &mut Call::default()),
        // A pair's lists and an encode request's are read where the
        // request holds them: a copy of either here costs every request
        // a larger frame.
        WorkerLists::Encode(ref lists) if own.document.spec.names_target() => {
            target::encode(own, request, lists)
        }
        WorkerLists::Encode(ref lists) => encode::three(own, request, lists),
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/place/tests/mod.rs"]
mod tests;
