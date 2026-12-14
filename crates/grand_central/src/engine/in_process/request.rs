//! What a caller states of one request: its headers ([`HeaderRead`]), its
//! prompt ([`Prompt`]), the rule of its route ([`WorkerRule`]) and the
//! request itself ([`PlaceRequest`]). Beside them stand the session id a
//! host issues to a request that brings none ([`issued`]), the ticket a
//! held request's host hands back ([`Ticket`]) and the cell beside a
//! route's rule ([`RuleCell`]).
//!
//! The engine makes its own request of these and decides it in the placing
//! call ([`InProcess::place`]). The making stands with that call, since it
//! reads the lists the deciders keep. Two reads that need no request made
//! stand here: the facts a binding's match reads ([`matched_of`]) and the
//! test of a plain request ([`plain_of`]).
//!
//! What the engine reads of a request beyond its public names is open to
//! its modules beside this one. The placing call reads it, and so does the
//! request the call makes ([`super::made`]).
//!
//! [`InProcess::place`]: super::InProcess::place

pub(crate) mod issued;

use std::{cell::Cell, fmt, sync::OnceLock};

use smg_worker::identity::basic::Worker;

use self::issued::IssuedSession;
use super::{refusal::RefusalBlock, WorkerLists};
use crate::{
    document::spec::{
        routing_key::{issued_under, KeptName, SourceRead},
        AppliedSpec,
    },
    engine::{
        decision::{LiftedVeto, LimitAmount},
        decision_engine::{Plain, TextKey, TokenKey},
        demands::Demands,
        framework::EncodeItems,
        prompt_hashes::{prompt_bytes_of, prompt_tokens_of, HashSeeds},
        view::{Header, Identity, MediaCounts, Phase, RequestFacts, WireModes, WorkerId},
    },
    policies::consistent_hashing::LentRing,
};

/// A request's headers, as its caller holds them.
///
/// The engine reads the headers the document names: the sources of a
/// request's routing value and of its client's value, the header a
/// request names its worker by, the header that states a request's
/// priority (`view.priority`), and the headers its view shows a stage
/// ([`AppliedSpec::view_headers`]). It reads two more where the request's
/// host names them: one for the id a kept decision is found by
/// ([`PlaceRequest::explain_id_header`]), and one for the profile a
/// request names, by the host's own call ([`InProcess::named_profile`]).
/// It reads no other.
///
/// [`InProcess::named_profile`]: super::InProcess::named_profile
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
pub(super) struct ByKeptName<'a>(&'a dyn HeaderRead, Option<&'a IssuedSession<'a>>);

impl<'a> ByKeptName<'a> {
    /// The reader of `request`: its headers, and the value its host lends
    /// it for an issued id.
    pub(super) const fn of(request: &PlaceRequest<'a>) -> Self {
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
pub(super) fn shown<'a>(
    spec: &AppliedSpec,
    read: &'a dyn HeaderRead,
    own: impl Fn(&str) -> Option<&'a str>,
) -> ShownHeaders<'a> {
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

/// How many of a request's [`shown`] headers are kept without an allocation.
const HEADERS_KEPT_INLINE: usize = 4;

/// The headers [`shown`] finds, in the view's order: up to
/// [`HEADERS_KEPT_INLINE`] kept in place, and all of them on the heap past
/// that, in one allocation for up to twice as many.
#[derive(Debug)]
pub(super) enum ShownHeaders<'a> {
    Inline {
        len: usize,
        headers: [Header<'a>; HEADERS_KEPT_INLINE],
    },
    Spilled(Vec<Header<'a>>),
}

impl<'a> ShownHeaders<'a> {
    pub(super) fn as_slice(&self) -> &[Header<'a>] {
        match self {
            Self::Inline { len, headers } => &headers[..*len],
            Self::Spilled(headers) => headers,
        }
    }
}

impl<'a> FromIterator<Header<'a>> for ShownHeaders<'a> {
    fn from_iter<I: IntoIterator<Item = Header<'a>>>(found: I) -> Self {
        let mut found = found.into_iter();
        let mut headers = [Header::default(); HEADERS_KEPT_INLINE];
        for (len, slot) in headers.iter_mut().enumerate() {
            match found.next() {
                Some(header) => *slot = header,
                None => return Self::Inline { len, headers },
            }
        }
        let Some(past_inline) = found.next() else {
            let len = HEADERS_KEPT_INLINE;
            return Self::Inline { len, headers };
        };
        let mut spilled = Vec::with_capacity(2 * HEADERS_KEPT_INLINE);
        spilled.extend_from_slice(&headers);
        spilled.push(past_inline);
        spilled.extend(found);
        Self::Spilled(spilled)
    }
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
/// [`InProcess::place`]: super::InProcess::place
/// [`RequestMaker::text_key`]: crate::engine::decision_engine::RequestMaker::text_key
/// [`RequestMaker::token_key`]: crate::engine::decision_engine::RequestMaker::token_key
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
    ///
    /// [`InProcess::explained`]: super::InProcess::explained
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
    /// alone: where the rule of the request's binding says
    /// `issue_session_id` and no source of its key holds a value. The id is
    /// then the request's routing key. `None` lends none: there the request
    /// is issued no id and stays keyless, as under a rule that issues none.
    pub issued_session: Option<&'a IssuedSession<'a>>,
    /// The tenant the request is of.
    pub tenant: Option<&'a str>,
    /// The fingerprint of the request's tenant
    /// ([`fingerprint`](crate::engine::fingerprint) of its id), for a host
    /// that hands the engine no text of the tenant. Zero states none, and
    /// `tenant` wins where both are stated.
    pub tenant_hash: u64,
    /// The priority band that the request's host states for it. Zero
    /// states none.
    ///
    /// Under a document that states a priority or reads one the engine
    /// makes the request's band itself. It is the first that is stated of
    /// four: the value of the document's priority header (`view.priority`)
    /// through its table, this number, the tenant's own priority
    /// (`tenants`), the table's default. The band is then cut to the
    /// tenant's cap. Under any other document nothing reads a band, and a
    /// plugin's view shows this number.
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
    ///
    /// [`RequestFacts::prompt_size`]: crate::engine::view::RequestFacts::prompt_size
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
    /// a budget and for no other. Where the call asks the rule of a
    /// single request that names no worker of its list ahead of that
    /// decision, under a picker that takes turns or a scorer that orders
    /// by its rows ([`Self::admits`]), the clock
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
    ///
    /// [`Unplaced::PrefillsFull`]: super::unplaced::Unplaced::PrefillsFull
    pub budget_micros: u32,
    /// Whether the request's host asks it again at one [`Self::attempt`]
    /// with no [`Self::ticket`], as behind a wait of its own for a
    /// prefill's room: the engine then charges no limit, judges and
    /// counts the request against no admission, and holds it nowhere.
    pub asked_again: bool,
    /// The miss of the host's asked call this ask follows: a placement it
    /// answers counts under it where its request is sent
    /// ([`WithoutController`](super::series::WithoutController)).
    #[cfg(feature = "follower")]
    pub without_controller: Option<super::series::ByHost>,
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
    ///
    /// [`Constraints::counted_on_decode`]: crate::engine::view::Constraints::counted_on_decode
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
    /// engine picked: under a profile that holds no request to its rule
    /// ahead of a decision (below), a request whose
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
    /// A retry whose place one pick decides is picked among the workers
    /// the rule takes: the rule is asked of each worker the pick lands on
    /// that is eligible and that the retry did not try, and of the pick
    /// once more. It is asked there of as many workers as a decision
    /// names targets, at the most
    /// ([`MAX_TARGETS`](crate::engine::MAX_TARGETS)): where it refuses
    /// them all, the pick keeps nobody and the retry is decided as above.
    /// At that pick the rule is asked as inside a decision: it asks the
    /// engine nothing, and its panic reaches the caller.
    /// Where it refuses the pick at that second call, the retry goes on
    /// as a first attempt whose pick it refuses, above. Under
    /// `passthrough` the rule is then asked on of the workers behind the
    /// pick. So a retry that is held off the workers it tried is picked
    /// there only where each of them stands ahead of the pick, and it is
    /// handed none of them while another worker can be sent to.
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
    /// ([`Picker::takes_turns`](crate::engine::Picker::takes_turns)), or
    /// one of whose scorers orders a single request's rows by a figure it
    /// takes over them
    /// ([`Scorer::orders_by_its_rows`](crate::engine::Scorer::orders_by_its_rows)),
    /// the rule of a single request that names no worker is asked of every
    /// worker of its list ahead of the call's first decision, on the
    /// request's wire or off it, and of its pick behind that. Where it
    /// refuses a worker and takes another, every decision of the call is
    /// held to the workers it takes: such a scorer's figure counts no
    /// worker the rule refuses. Under a picker that takes turns the
    /// request's turn goes among them,
    /// and it takes no turn of the whole list. Where a request with no
    /// rule is one pick, such a request is one pick among those workers
    /// under the crate's own `round-robin`: each of them is read once,
    /// and no whole decision is made for it. Over a list every worker
    /// of which publishes its state available, none of them is read
    /// where the rule takes a third of the list's workers or more.
    /// A retry, a request that
    /// states a demand, every such request under a host's own picker,
    /// and every request such a scorer holds
    /// are decided whole among them. Where it takes every
    /// worker, the request takes its list's turn, and the rule is asked
    /// of the list a second time behind a first decision none of whose
    /// picks can be sent to. Where it takes none, the request is shed
    /// ahead of a decision, under the rule's name. A request whose
    /// demands no worker of the list meets is the exception: its first
    /// decision refuses it by its own word, as it refuses one with no
    /// rule. The time those calls take is counted in the request's
    /// budget ([`Self::budget_micros`]). A request of a model whose first
    /// binding asks a fact of the request is held by the word of its own
    /// binding's profile, and is decided whole among its rule's workers.
    ///
    /// One request that such a scorer holds is asked its rule of no list:
    /// a first attempt that states no demand and no budget, under a
    /// document whose every single place is a draw of two workers, over a
    /// list of sixteen workers or more that holds no worker of several
    /// ranks. Its place is drawn among the workers the
    /// rule takes, with no decision made, as the place of a request with
    /// no rule is drawn there. The rule is asked of each worker a draw
    /// lands on, ready or not, and of no other: of two workers where it
    /// takes both, and a worker it refuses is drawn past. It is not asked
    /// of the pick again. Where the draws name no place within their
    /// bound of refused workers, as under a rule that takes few, the rule
    /// is asked of the list and the request is held as above. The list's
    /// next such requests are then asked their rule of the list with no
    /// draw tried: one behind a draw that named no place, and up to
    /// fifteen behind four in a row, until a draw names a place again. A
    /// list of 64 workers or more waits later and for fewer requests, and
    /// one of 4,096 or more not at all. A request that states a budget is
    /// not drawn: its rule is asked of the list as above, and the time of
    /// those calls is counted in its budget.
    ///
    /// A list keeps for a while that a rule which takes few of its
    /// workers sent a request to it: one worker in eight or fewer of a
    /// list of sixteen, and a smaller share of a longer list. A request
    /// that states a rule then has the rule asked of two workers drawn at
    /// random ahead of its draw, and of a third where the two differ.
    /// Where the rule refuses most of them, no draw is tried and the rule
    /// is asked of the list at once. So on a list whose requests state
    /// two rules, the one that takes few workers pays those calls and
    /// not a draw at each of its requests, and the other pays them ahead
    /// of its draws. The list forgets such a rule behind a few thousand
    /// draws that named a place with no request of its kind. The counts
    /// and sizes named here are the engine's own tuning: they may change
    /// with no word of a break.
    ///
    /// Where a profile that may decide a side of its pair holds it, the
    /// rule of a pair or of an encode request that names no worker is
    /// asked of both of the pair's lists ahead of the call's first
    /// decision. A profile holds it where its picker takes turns, or where
    /// a scorer orders that side by its rows
    /// ([`Scorer::orders_by_its_rows`](crate::engine::Scorer::orders_by_its_rows))
    /// under a picker that draws no two rows. Such a profile is either
    /// profile of a pair binding the model's requests can take, or of
    /// that binding's canary. The rule
    /// is asked of every prefill and then of every decode,
    /// among the places the caller states for each, ready or not, and of
    /// each pick's two workers behind that. A list of which it refuses a
    /// worker and takes another is decided among the workers it takes, at
    /// every decision of the call: the request's turn of that list goes
    /// among them, and such a scorer's figure counts them alone. A list of
    /// which it refuses no worker takes the turn a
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
    /// places the caller states for the list and, but for the decodes where
    /// the prefill's side alone reads the name, does not mask. Where both
    /// sides read the name, they are the available workers of the two
    /// lists and, where the rule takes no available decode under a binding
    /// that steers a pool all over its thresholds, the decodes that pass
    /// every veto but the overload one. Where the prefill's side alone
    /// reads it, they are the available prefills and every decode at the
    /// places the caller states, masked or not and in any state, each asked
    /// once. Where the decode's side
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
    ///
    /// [`InProcess::place`]: super::InProcess::place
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
    ///
    /// [`InProcess::turn`]: super::InProcess::turn
    /// [`Unplaced::Held`]: super::unplaced::Unplaced::Held
    pub ticket: Option<Ticket>,
    /// Whether the call that asks a controller hands the request to its
    /// host's own engine with no answer: no later ask would mend the
    /// missing answer, or the host keeps the request on no ticket of its
    /// own. No controller judged such a request. The engine charges and
    /// judges it as an arrival, and holds it under no load limit that
    /// reads a report: a host under a controller hears none. A request
    /// that states a ticket of the engine's own file bears no such word:
    /// the engine takes it at that ticket's turn. The crate's own word:
    /// a caller states none, and [`Self::of`] leaves it unset.
    pub(crate) unjudged: bool,
    /// A host may lend a fresh cell to read the veto lifted for the accepted
    /// target. A later decode reports only a new fallback.
    pub lifted_veto_kept: Option<&'a Cell<LiftedVeto>>,
    /// The cell the host lends for the amount that a limit's refusal of
    /// the request's placing call names ([`Self::refusal_amount`]). The
    /// call writes there at such a refusal alone, so a request that no
    /// limit refuses pays nothing for it. `None`, as a request is made:
    /// the call then writes the amount nowhere, and the host reads none.
    pub refusal_amount_kept: Option<&'a Cell<Option<LimitAmount>>>,
    /// The cell the host lends for the amount that a rate limit under
    /// `count-only` had no room for. Such a limit refuses nothing: the
    /// request goes on, and the call writes the amount there, so a request
    /// that each limit has room for pays nothing for it. Where more than
    /// one such limit lacks, the cell holds the first amount in the order
    /// a refusal names them ([`LimitAmount`]). The call clears no cell: a
    /// host lends one that holds none. A load limit under `count-only`
    /// writes nothing there. `None`, as a request is made: the call then
    /// writes the amount nowhere.
    pub would_refuse_kept: Option<&'a Cell<Option<LimitAmount>>>,
    /// The cell the host lends for the `refusal` block that answers the
    /// request where a place of the spec in force refuses it
    /// ([`Self::refusal_block`]): a rate limit, or an admission's
    /// scheduler. The call writes there at such a refusal, and where an
    /// admission holds the request, so that a wait that runs out is
    /// answered by the block of the scheduler that held it. It writes
    /// there at no other answer, and it clears no cell: a host lends one
    /// that holds none. A request that is placed pays nothing for it.
    /// `None`, as a request is made: the call then writes the block
    /// nowhere, and the host reads none.
    pub refusal_block_kept: Option<&'a Cell<Option<RefusalBlock>>>,
    /// The band that a call of the engine made of the request: the band
    /// it asks by the document's table, cut to its tenant's cap. The
    /// engine's own word. A placing call under a document that states a
    /// priority or reads one writes it here once, where it takes the
    /// request (`Loaded::make_band`), and takes it back out at its end.
    /// Each reader of the call reads it ([`Self::band`]), and a caller's
    /// request states none between two calls. `None`: no call made the
    /// band, and [`Self::priority`] is the number that the host states.
    ///
    /// A cell is no `Copy`. So a second request that is written from one
    /// which stays in use names this field beside its base. Inside a call
    /// it writes `made: request.made.clone()`: the copy goes on in the
    /// band made. For a request that no call holds it writes
    /// `made: Default::default()`.
    pub(crate) made: Cell<Option<i32>>,
    /// Whether the call that asks a controller hands the request to this
    /// engine behind a pick that it gave up ([`InProcess::place_asked`]):
    /// its controller judged that request, passed it and charged it. The
    /// engine keeps no word of a charge for it, so no limit of tokens
    /// takes anything of it at its end
    /// ([`charge_keeping`](super::admitted::charge_keeping)). The crate's
    /// own word: a host states none.
    ///
    /// [`InProcess::place_asked`]: super::InProcess::place_asked
    pub(crate) passed: bool,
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
            #[cfg(feature = "follower")]
            without_controller: None,
            decode_again: false,
            counted_on_decode: false,
            ring: None,
            admits: None,
            admits_kept: None,
            ticket: None,
            unjudged: false,
            lifted_veto_kept: None,
            refusal_amount_kept: None,
            would_refuse_kept: None,
            refusal_block_kept: None,
            made: Cell::new(None),
            passed: false,
        }
    }

    /// The `refusal` block that answers this request's refusal, read in
    /// the cell the host lent ([`Self::refusal_block_kept`]): the status
    /// and the headers that the place which refused it states, a rate
    /// limit or an admission's scheduler. `None` where the host lent no
    /// cell, and where no such place refused or held the request by a
    /// call that the cell was lent to.
    ///
    /// A caller reads it beside the call's refusal: a limit's
    /// ([`Refusal::Limit`]), a full hold's ([`Refusal::Full`]), and,
    /// kept from the call that held the request ([`Unplaced::Held`]), a
    /// wait that ran out ([`Turn::Waited`]). The block is the one of the
    /// request's admission under the document in force at that call, and
    /// a limit's is found by the amount that its refusal names
    /// ([`Self::refusal_amount`]). A request that is held again under a
    /// later document reads that document's block.
    ///
    /// The host's own engine names the block. A call that asks a
    /// controller (`InProcess::place_asked`) writes none of its
    /// controller's answer, a refusal or a ticket that the request keeps.
    /// Where its controller gives no answer, the host answers the request
    /// itself, by a ticket of its own or by a shed at the admission's cap,
    /// and that call names the scheduler's block.
    ///
    /// No other answer writes in the cell, and no call clears it, as the
    /// cell of a refusal's amount is left ([`Self::refusal_amount_kept`]).
    /// So a host lends each call a cell that holds none, and reads the
    /// block beside a refusal that one answers: a cell that an earlier
    /// call wrote in keeps that block behind any other answer. The read
    /// leaves the block in the cell.
    ///
    /// [`Refusal::Full`]: super::unplaced::Refusal::Full
    /// [`Refusal::Limit`]: super::unplaced::Refusal::Limit
    /// [`Turn::Waited`]: super::unplaced::Turn::Waited
    /// [`Unplaced::Held`]: super::unplaced::Unplaced::Held
    #[must_use]
    pub fn refusal_block(&self) -> Option<RefusalBlock> {
        let kept = self.refusal_block_kept?;
        let block = kept.take();
        kept.set(block.clone());
        block
    }

    /// The band the request is decided in: the one that the call under
    /// way made of it ([`Self::made`]), else the number it states.
    #[inline]
    pub(crate) fn band(&self) -> i32 {
        self.made.get().unwrap_or(self.priority)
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
    ///
    /// [`Unplaced::refusal`]: super::unplaced::Unplaced::refusal
    /// [`Refusal::Limit`]: super::unplaced::Refusal::Limit
    #[must_use]
    pub fn refusal_amount(&self) -> Option<LimitAmount> {
        self.refusal_amount_kept.and_then(Cell::get)
    }

    /// The accepted placement's fallback, if the host lent a cell for it.
    #[must_use]
    pub fn lifted_veto(&self) -> LiftedVeto {
        self.lifted_veto_kept.map_or(LiftedVeto::None, Cell::get)
    }

    #[inline]
    pub(super) fn note_lifted(&self, lifted: LiftedVeto) {
        if lifted != LiftedVeto::None {
            if let Some(kept) = self.lifted_veto_kept {
                kept.set(lifted);
            }
        }
    }

    pub(super) fn note_decode(&self, first: LiftedVeto, decode: LiftedVeto) {
        if decode != first {
            self.note_lifted(decode);
        }
    }

    /// Writes in the cell the host lends ([`Self::would_refuse_kept`]) that
    /// a rate limit under `count-only` had no room for `amount`, by the
    /// rule of each cell that keeps that word ([`would_refuse_into`]).
    /// Nothing where the host lent no cell.
    ///
    /// The limits' teller writes it for a request that the host's own
    /// engine charges ([`admitted::charge`](super::admitted::charge)), and
    /// the call that asks a controller writes what that controller's
    /// answer states.
    #[inline]
    pub(super) fn would_refuse(&self, amount: LimitAmount) {
        if let Some(kept) = self.would_refuse_kept {
            would_refuse_into(kept, amount);
        }
    }

    /// The phase the request is decided at: a pair is asked at its
    /// prefill, over its two lists or an encode request's three, and every
    /// other request is single.
    pub(super) const fn phase(&self) -> Phase {
        match self.lists {
            WorkerLists::Pair(_) | WorkerLists::Encode(_) => Phase::Prefill,
            WorkerLists::None | WorkerLists::Single(_) => Phase::Single,
        }
    }

    /// Whether the request is a retry: it states a retry number
    /// ([`Self::attempt`]) or names a worker it tried ([`Self::tried`]).
    pub(super) const fn is_retry(&self) -> bool {
        self.attempt != 0 || !self.tried.is_empty()
    }

    /// Whether the request asks a pair's decode again
    /// ([`Self::decode_again`]). The word is a pair's, over its two lists
    /// or an encode request's three: over one list, and over none, it asks
    /// nothing. The request made and its plain test both read this.
    pub(super) const fn asks_decode_again(&self) -> bool {
        self.decode_again && matches!(self.lists, WorkerLists::Pair(_) | WorkerLists::Encode(_))
    }

    #[inline]
    fn plain_facts(&self) -> Plain {
        Plain {
            phase: self.phase(),
            wires: WireModes::NONE,
            prompt_tokens: prompt_tokens_of(self.prompt.tokens),
        }
    }

    /// What a retry without an encode item or another decode states for one pick.
    #[inline]
    pub(super) fn retry_facts(&self) -> Option<(Plain, Retried<'a>)> {
        if self.encode.is_some() || self.asks_decode_again() {
            return None;
        }
        Some((
            self.plain_facts(),
            Retried {
                tried: self.tried,
                demands: self.demands,
                admits: self.admits,
            },
        ))
    }
}

/// Writes in `kept` that a rate limit under `count-only` had no room for
/// `amount`: the one rule of each cell that keeps that word. Where the
/// cell holds an amount already, another such limit's of the same request,
/// the first of the two stands, in the order a refusal names them
/// ([`LimitAmount`]).
///
/// Two cells keep the word: the one a request lends its host's own engine
/// ([`PlaceRequest::would_refuse_kept`]), and the one that waits with a
/// controller's deciding thread
/// ([`would_refuse_unfiled`](super::hold::would_refuse_unfiled)). So one
/// spec and one request give one word in a host's own process and under
/// a controller.
#[inline(always)]
pub(super) fn would_refuse_into(kept: &Cell<Option<LimitAmount>>, amount: LimitAmount) {
    let first = kept.get().map_or(amount, |first| first.min(amount));
    kept.set(Some(first));
}

/// The tenant `request` is of, as its facts state it: the text where its
/// caller hands it, else the fingerprint it states. Zero is the absent
/// key's.
pub(super) fn tenant_of<'a>(request: &PlaceRequest<'a>) -> Identity<'a> {
    let hashed = || Identity::hashed(request.tenant_hash);
    request.tenant.map_or_else(hashed, Identity::plain)
}

impl PlaceRequest<'_> {
    /// The band that facts made of this request state under `spec`. Under a
    /// document that holds no table of priorities it is the request's own
    /// number. Under one that holds a table it is the band that the call
    /// under way made of the request ([`PlaceRequest::made`]). For a request
    /// whose band no call made it is the band the request asks by the table
    /// (`TenantBands::asked`), ahead of the cut to its tenant's cap: a frame
    /// that asks a controller states that one.
    ///
    /// Every statement of a request's facts that a decision, a binding's match
    /// or a frame may read takes its band here, so each of them reads the one
    /// band whatever road the request came by. One test of the document's
    /// word under a document that holds no table: the read stands out of
    /// line.
    #[inline(always)]
    pub(super) fn stated_band(&self, spec: &AppliedSpec) -> i32 {
        let engine = spec.engine();
        if !engine.cuts_bands() {
            return self.priority;
        }
        match self.made.get() {
            Some(band) => band,
            None => engine.asked_band(tenant_of(self), self.priority, &self.headers),
        }
    }

    /// The band this request asks under `spec` ([`Self::stated_band`]) and the band
    /// it is decided in, by one read of the table's header and one lookup of
    /// its tenant: what a call writes into the request it takes
    /// (`Loaded::make_band`). Its caller asks for a request whose band no
    /// call made. In line there: that call stands out of line and cold.
    #[inline]
    pub(super) fn made_band(&self, spec: &AppliedSpec) -> (i32, i32) {
        let tenant = tenant_of(self);
        spec.engine()
            .asked_and_cut_band(tenant, self.priority, &self.headers)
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
/// (`drawn_ahead`), and so does a pick ahead of one
/// (`picked_by_request`). Neither stands under a document a binding of
/// which matches by a request's estimated uncached tokens: that fact is
/// stated of a hashed prompt, beside these ([`Made::estimated`]).
///
/// The band is the one that the call under way made of the request, else
/// its number as it stands ([`PlaceRequest::band`]). Under a document
/// that states a priority or reads one, a statement of a request whose
/// band no call made writes the band it asks over this one
/// ([`PlaceRequest::stated_band`]). A binding's match cuts the band it reads of any
/// facts, these too (`ByModel::walked`).
///
/// [`RequestMaker::make`]: crate::engine::decision_engine::RequestMaker::make
/// [`Made::matched`]: super::made::Made::matched
/// [`Made::found_alike`]: super::made::Made::found_alike
/// [`Made::estimated`]: super::made::Made::estimated
#[inline]
pub(super) fn matched_of<'a>(request: &PlaceRequest<'a>) -> RequestFacts<'a> {
    let prompt = request.prompt;
    RequestFacts {
        model: request.model,
        phase: request.phase(),
        tenant: request
            .tenant
            .map_or_else(|| Identity::hashed(request.tenant_hash), Identity::plain),
        priority: request.band(),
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
/// does the ask that picks a place ahead of a making (`place_ahead`). A
/// request held ahead to the workers its route's rule takes is asked it
/// with no places: what it states but for them ([`Made::held`]).
///
/// [`RequestMaker::plain`]: crate::engine::decision_engine::RequestMaker::plain
/// [`Call::admitted`]: super::call::Call::admitted
/// [`Made`]: super::made::Made
/// [`Made::held`]: super::made::Made::held
#[inline]
pub(super) fn plain_of(
    request: &PlaceRequest<'_>,
    missed: &[WorkerId],
    places: Option<&[u32]>,
) -> Option<Plain> {
    let first = request.attempt == 0 && request.tried.is_empty() && missed.is_empty();
    let first = first && places.is_none();
    let again = request.asks_decode_again();
    let asks_more = !request.demands.is_none() || request.encode.is_some() || again;
    (first && !asks_more).then(|| request.plain_facts())
}

/// What holds a retry's one pick beside the plain request facts ([`PlaceRequest::retry_facts`]).
#[derive(Clone, Copy)]
pub(super) struct Retried<'a> {
    /// The workers the retry's failed attempts were sent to
    /// ([`PlaceRequest::tried`]).
    pub(super) tried: &'a [WorkerId],
    /// What the retry demands of its worker ([`PlaceRequest::demands`]).
    pub(super) demands: Demands,
    /// The retry's route's rule ([`PlaceRequest::admits`]), where it
    /// states one.
    pub(super) admits: Option<WorkerRule<'a>>,
}

/// A held request's place in its admission's order. The engine issues it
/// with [`Unplaced::Held`], and its host hands it back: to wait for its
/// turn ([`InProcess::turn`]), to place the request at that turn
/// ([`PlaceRequest::ticket`]), or to give it up ([`InProcess::give_up`]).
/// The engine alone makes one: a host copies, compares and reads the one
/// it was handed.
///
/// [`InProcess::turn`]: super::InProcess::turn
/// [`InProcess::give_up`]: super::InProcess::give_up
/// [`Unplaced::Held`]: super::unplaced::Unplaced::Held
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

/// The places of a list a rule takes, as `taken_ahead` answers them:
/// `None` where it refuses no worker of the list.
pub(super) type Taken = Option<Box<[u32]>>;

/// The cell beside a route's rule ([`PlaceRequest::admits_kept`]): empty
/// where its host makes it, and from the rule's first ask over a pair's
/// lists on, the places of each list the rule takes.
///
/// A host keeps one for each rule it states so, in its value of a
/// membership generation, beside the two lists the rule is asked of, as
/// it keeps a list's cell ([`ListCell`](crate::engine::ListCell)). What
/// the cell holds falls with that value: a membership change publishes
/// the next lists beside an empty cell.
///
/// The cell is read for a pair and for an encode request that names no
/// worker, under a pair binding either of whose profiles holds a pair
/// ([`PlaceRequest::admits`]),
/// where the caller states no place of either list
/// ([`PairLists::prefill_places`], [`PairLists::decode_places`]): there
/// the rule is asked of both lists ahead of the call's first decision
/// ([`PlaceRequest::admits`]). The first request that lends the cell
/// asks the rule of each list, as every such request does with no cell,
/// and the cell keeps the places it takes. A later request asks the rule
/// of neither list ahead: it is held to the kept places, and a list of
/// which the rule refused no worker costs it nothing. The rule is asked
/// of each pick's two workers all the same, and of the kept places again
/// behind a first decision none of whose picks can be sent to. A first
/// decision that sheds such a request or says its wait answers the call,
/// as it does with no cell ([`PlaceRequest::admits`]). Where the kept
/// places leave no prefill that pairs with a decode, or no decode, the
/// request's first decision takes no turn of a list, as with no cell.
///
/// # The host's promise
///
/// Every request that lends one cell states one rule, over the two lists
/// of one generation, and that rule answers of a worker's construction
/// alone: of nothing of the request, of the hour or of the worker's
/// state. The engine cannot hold a host to it. A rule that turns under
/// its cell is still asked of each pick's two workers, so no request is
/// sent to a worker it refuses then. Where it still takes a kept place,
/// the host loses the evenness of its turns. Where it takes none, the
/// request is shed with no endpoint, though the rule takes a worker the
/// cell does not keep. A build with debug assertions asks the rule of
/// the two lists again at every request, and panics where it takes other
/// places than the cell keeps.
///
/// Two requests that fill a cell at once both ask the rule, and one
/// answer stays: no request waits for another's asks.
///
/// [`PairLists::decode_places`]: crate::engine::PairLists::decode_places
/// [`PairLists::prefill_places`]: crate::engine::PairLists::prefill_places
#[derive(Default)]
pub struct RuleCell {
    /// The places of the prefills the rule takes, once it was asked.
    pub(super) prefills: OnceLock<Taken>,
    /// The places of the decodes the rule takes, once it was asked.
    pub(super) decodes: OnceLock<Taken>,
}

impl RuleCell {
    /// An empty cell.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            prefills: OnceLock::new(),
            decodes: OnceLock::new(),
        }
    }
}

impl fmt::Debug for RuleCell {
    /// How many places the cell keeps of each list: `None` for a list
    /// the rule was not asked of yet, and `Some(None)` for one of which
    /// it refused no worker.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kept =
            |side: &OnceLock<Taken>| side.get().map(|taken| taken.as_deref().map(<[u32]>::len));
        f.debug_struct("RuleCell")
            .field("prefills", &kept(&self.prefills))
            .field("decodes", &kept(&self.decodes))
            .finish()
    }
}
