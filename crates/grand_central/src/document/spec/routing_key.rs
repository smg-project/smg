//! A request's routing key from the sources its spec names (design 3.1).
//!
//! A spec lists once, under `view.routing_key`, where the key comes from,
//! in order: request headers and the request's own id. A spec that writes
//! no such block leaves the sources to each binding's sessions rule: the
//! headers the rule names. The host reads them and the engine reads one
//! key and no raw header ([`RequestFacts::session_key`]). The derivation
//! is one function, [`KeySources::derive`], for a host in process and for
//! a gateway that asks a controller under an address.
//!
//! A source can also tell one client from another: a header a proxy or a
//! browser sets. Its key is a second fact, read by
//! [`KeySources::derive_client`]: a ring places by it where the request
//! carries no session key, and nothing else reads it
//! ([`RequestFacts::client_key`]).
//!
//! A caller that lends its hash ring to a decision says where the request
//! stands on it ([`RequestFacts::ring_positions`]). The key's text is read
//! here and leaves in no other form, so its position is taken here, with
//! the two keys, by one read of the sources ([`KeySources::derive_keys`]).
//!
//! A source can name the one worker a request goes to, by a number that
//! counts the workers of the request's list. It hands no key: its number
//! is read apart ([`KeySources::target`]), by the one call that places a
//! request in process.
//!
//! A sessions rule can have a request that brings no key issued one
//! (`issue_session_id`). The id is one more source of that rule's
//! binding, read behind the others under a name no request header bears
//! ([`ISSUED_SESSION`]). A host that issues ids answers that name, and a
//! request that brings a key is never asked it.
//!
//! [`RequestFacts::client_key`]: crate::engine::RequestFacts::client_key
//! [`RequestFacts::ring_positions`]: crate::engine::RequestFacts::ring_positions
//! [`RequestFacts::session_key`]: crate::engine::RequestFacts::session_key

use std::{collections::BTreeMap, sync::Arc};

use crate::{
    document::spec::{BindingSpec, PolicySpec, RoutingKeySpec, SessionsSpec, ViewSpec, KEY_BYTES},
    engine::view::{fingerprint, Identity},
    names::intern,
    policies::consistent_hashing::LentRing,
};

/// The first part of the name an issued session id is asked under: the
/// one source of a key that is no request header and not the request's
/// own id. The whole name is this part, a colon and the name of the header
/// the id comes back under: `:session:x-session-id`. A header's name holds
/// no colon, so no request bears such a name and no document can write it.
///
/// A binding whose sessions rule says `issue_session_id` reads it behind
/// its own sources ([`KeySources::issues`]). The value is a key as the
/// header the id comes back under would hand it. So the request that
/// brings the id back keys as the one that was issued it. The key's source
/// reads so: [`KeySource::Header`] of the whole name.
pub const ISSUED_SESSION: &str = ":session";

/// The header an issued id comes back under, as the name `asked` says it:
/// what stands behind [`ISSUED_SESSION`] and its colon. `None` for a
/// name of any other form, a request header's among them.
#[cfg(feature = "in-process")]
pub(crate) fn issued_under(asked: &str) -> Option<&str> {
    asked.strip_prefix(ISSUED_SESSION)?.strip_prefix(':')
}

/// Whether `name` is an issued id's source and no request header: it
/// begins with [`ISSUED_SESSION`]. Every test of a source's name asks it
/// here, by that first part alone.
fn is_issued(name: &str) -> bool {
    name.starts_with(ISSUED_SESSION)
}

/// The bytes of an id the engine's own issuer draws: the header an issued
/// id comes back under takes that many.
pub(crate) const ISSUED_BYTES: usize = 32;

/// The sources a binding's requests take their routing key from, as a host
/// reads them ([`AppliedSpec::key_sources_for`]): in order, and the first
/// that holds a value is the key.
///
/// [`AppliedSpec::key_sources_for`]: crate::document::AppliedSpec::key_sources_for
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeySources {
    /// The sources in the order they are read. The bindings that read one
    /// sessions rule's own headers share one list.
    sources: Arc<[Source]>,
    strip_lineage: bool,
    /// The header of the block's target source, where it names one
    /// ([`Self::target`]): no source of a key. The bindings that read one
    /// form of the block share the one text, as they share its list.
    target: Option<Arc<str>>,
    /// That header's name as a map of headers finds it.
    target_kept: KeptName,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Source {
    /// The header's name, kept for the life of the process: a key names
    /// its source past the document it was derived under. `None` for the
    /// request's own id.
    header: Option<&'static str>,
    /// The header's name as a map of headers finds it: none for the
    /// request's own id.
    kept: KeptName,
    /// The most bytes of a value this source hands.
    max_bytes: usize,
    /// Whether the key leaves in the clear: the document lets a stage read
    /// the header, or the source is the request's own id.
    plain: bool,
    /// Whether the source tells one client from another: it hands the
    /// client's key and never the session's.
    client: bool,
}

/// What a source finds of a request.
enum Found<'a> {
    /// The source is the request's own id.
    Rid,
    /// The source's header, by its name, and the value under it as sent.
    Header(&'static str, &'a [u8]),
}

impl Source {
    /// What the source finds of a request whose headers `read` holds:
    /// `None` where the request carries no such header. The kept form is
    /// asked first, so a request with no such header is passed over on
    /// one test.
    #[inline(always)]
    fn find<'a>(&self, read: &impl SourceRead<'a>) -> Option<Found<'a>> {
        #[cfg(feature = "in-process")]
        if let Some(parsed) = &self.kept.parsed {
            // A kept form is a header's: the name stands beside it.
            debug_assert!(self.header.is_some(), "a kept form is a header's");
            let value = read.by_parsed(parsed)?;
            return Some(Found::Header(self.header.unwrap_or_default(), value));
        }
        match self.header {
            Some(name) => Some(Found::Header(name, read.by_name(name)?)),
            None => Some(Found::Rid),
        }
    }
}

/// Where a derived key came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeySource<'a> {
    /// The request header of this name.
    Header(&'a str),
    /// The request's own id.
    Rid,
}

/// A request's routing key and the source it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DerivedKey<'a> {
    /// The key as a decision takes it. It carries its plain form only where
    /// the document lets a stage read its source: a header `view.headers`
    /// lists, or the request's own id. A key from any other header is its
    /// fingerprint alone, so its text reaches no view, no plugin and no
    /// record.
    pub key: Identity<'a>,
    pub source: KeySource<'a>,
}

/// A request's keys by the sources its binding reads
/// ([`KeySources::derive_keys`]). The default holds none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DerivedKeys<'a> {
    /// Its routing key ([`KeySources::derive`]), `None` where it carries
    /// none.
    pub session: Option<DerivedKey<'a>>,
    /// Its client's key ([`KeySources::derive_client`]), read where it
    /// carries no routing key: `0` under a routing key, which a ring places
    /// by ahead of it, and where it carries none.
    pub client_key: u64,
    /// Where the key a ring places the request by stands on the ring its
    /// caller lends: that ring's own hash ([`LentRing::position`]) of the
    /// routing key's text as its source handed it, and of the client's
    /// value where the request carries no routing key. Under the plain
    /// ring it is the one entry the caller states as the request's place
    /// on the ring
    /// ([`RequestFacts::ring_positions`](crate::engine::RequestFacts::ring_positions)).
    /// A caller whose own policy asks its ring for another text than the
    /// key's states that text's position itself: under the gateway's
    /// `prefix_hash` the text is sixteen hex digits of a hash of the key's
    /// bytes, which the one call leaves to the lender
    /// ([`LentRing::head_position`]).
    ///
    /// `None` where the request carries neither key, and where no ring is
    /// lent: nothing is hashed for such a request.
    pub ring_position: Option<u64>,
}

impl<'a> DerivedKeys<'a> {
    /// The keys of a request that carries the routing key `key`: no
    /// client's key is read beside one. `ring_position` is where the key's
    /// text stands on the ring its caller lends, none where none is lent.
    pub(crate) const fn keyed(key: DerivedKey<'a>, ring_position: Option<u64>) -> Self {
        Self {
            session: Some(key),
            client_key: 0,
            ring_position,
        }
    }

    /// The keys of a request that carries no routing key, by `client`,
    /// its client's value as [`KeySources::client`] answered it: none for
    /// a request that carries neither. `place` is asked where that
    /// value's text stands on the ring the request's caller lends, and is
    /// not asked for a request with no such value.
    pub(crate) fn of_client(
        client: Option<&'a str>,
        place: impl FnOnce(&str, Option<KeySource<'a>>) -> Option<u64>,
    ) -> Self {
        Self {
            session: None,
            client_key: client.map_or(0, |value| fingerprint(value.as_bytes())),
            ring_position: client.and_then(|value| place(value, None)),
        }
    }
}

/// A header's name in the form an HTTP server's map of headers finds it
/// by, parsed once where a document is applied: a reader that holds such a
/// map finds the header by it, and no name is parsed at a request
/// ([`SourceRead::by_parsed`]).
///
/// It holds no such form for a name the map would write another way than
/// the document does, and none in a build that holds no such map: the
/// header is then read by its text, as the document writes it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct KeptName {
    #[cfg(feature = "in-process")]
    parsed: Option<http::HeaderName>,
}

impl KeptName {
    /// The kept form of `name`, a header's name as a document writes it.
    pub(crate) fn of(name: &str) -> Self {
        #[cfg(feature = "in-process")]
        {
            let parsed = http::HeaderName::from_bytes(name.as_bytes()).ok();
            Self {
                parsed: parsed.filter(|parsed| parsed.as_str() == name),
            }
        }
        #[cfg(not(feature = "in-process"))]
        {
            let _ = name;
            Self {}
        }
    }

    /// The value of the header `name`, whose kept form this is, as `read`
    /// finds it: by the kept form where there is one.
    #[inline]
    #[cfg_attr(
        not(feature = "in-process"),
        expect(
            clippy::unused_self,
            reason = "a build with no map of headers keeps no parsed form"
        )
    )]
    pub(crate) fn read<'a>(&self, name: &str, read: &impl SourceRead<'a>) -> Option<&'a [u8]> {
        #[cfg(feature = "in-process")]
        if let Some(parsed) = &self.parsed {
            return read.by_parsed(parsed);
        }
        read.by_name(name)
    }
}

/// How a request's headers are read for the names a document writes: by a
/// header's lowercase name. A function of a name is such a reader.
pub(crate) trait SourceRead<'a> {
    /// The value of the header `name`, where the request carries it.
    fn by_name(&self, name: &str) -> Option<&'a [u8]>;

    /// [`Self::by_name`] for a name in its kept form ([`KeptName`]). A
    /// reader that does not say reads by the name's text, which is the
    /// name the document writes.
    #[cfg(feature = "in-process")]
    fn by_parsed(&self, name: &http::HeaderName) -> Option<&'a [u8]> {
        self.by_name(name.as_str())
    }
}

impl<'a, F: Fn(&str) -> Option<&'a [u8]>> SourceRead<'a> for F {
    fn by_name(&self, name: &str) -> Option<&'a [u8]> {
        self(name)
    }
}

/// The sources of a document's bindings, each built when it is asked
/// ([`KeySources::of_binding`]). Under the view's block a binding's sources
/// follow one word of the binding alone, whether its sessions rule issues
/// a session id: the block is built twice at most, and every binding
/// shares one of the two lists. Under no block the bindings that read one
/// sessions rule's own headers share the rule's one list: it is built
/// once, however many bindings name the rule. A binding that is never asked
/// builds nothing, so a check that refuses a document keeps no name of a
/// binding that it did not reach.
pub(crate) struct BindingSources<'a> {
    document: &'a PolicySpec,
    /// The view's block as a binding reads it: with no issued id's source
    /// behind it, and with one.
    by_view: [Option<Option<KeySources>>; 2],
    by_rule: BTreeMap<&'a str, Option<KeySources>>,
}

impl<'a> BindingSources<'a> {
    pub(crate) fn of(document: &'a PolicySpec) -> Self {
        let (by_view, by_rule) = ([None, None], BTreeMap::new());
        Self {
            document,
            by_view,
            by_rule,
        }
    }

    /// The sources of `binding`, a binding of the document.
    pub(crate) fn of_binding(&mut self, binding: &'a BindingSpec) -> Option<KeySources> {
        let document = self.document;
        let built = || KeySources::of_binding(binding, document);
        if document.view.routing_key.is_some() {
            let rule = document.sessions_of(binding);
            let issues = rule.is_some_and(|rule| rule.issue_session_id);
            return self.by_view[usize::from(issues)]
                .get_or_insert_with(built)
                .clone();
        }
        let rule = binding.sessions.as_ref()?;
        self.by_rule
            .entry(rule.as_str())
            .or_insert_with(built)
            .clone()
    }
}

impl KeySources {
    /// The sources of each binding of `document`, place for place
    /// ([`BindingSources`]): what an applied spec holds, and what a check
    /// that reads every binding asks. A document that writes no binding is
    /// decided under one binding of its one profile: that binding's
    /// requests read the spec's block as a written binding's do, so the
    /// answer holds its one place.
    pub(crate) fn of_bindings(document: &PolicySpec) -> Box<[Option<Self>]> {
        if document.bindings.is_empty() {
            return Box::new([Self::of_binding(&BindingSpec::default(), document)]);
        }
        let mut sources = BindingSources::of(document);
        let bindings = document.bindings.iter();
        bindings
            .map(|binding| sources.of_binding(binding))
            .collect()
    }

    /// The sources of `binding`'s requests, a binding of `document`: the
    /// spec's one block (`view.routing_key`), or the headers of the sessions
    /// rule the binding names where the spec writes no block and the rule
    /// names them. `None` where neither stands: the binding's requests carry
    /// no key. A rule's name that the document does not list reads as no
    /// rule: the validator refuses that binding.
    pub(crate) fn of_binding(binding: &BindingSpec, document: &PolicySpec) -> Option<Self> {
        let (rule, view) = (document.sessions_of(binding), &document.view);
        let sources = match (&view.routing_key, rule) {
            (Some(block), _) => Self::of_block(block, view),
            (None, Some(rule)) if !rule.sticky_header.is_empty() => Self::of_rule(rule),
            _ => return None,
        };
        let issues = rule.is_some_and(|rule| rule.issue_session_id);
        Some(if issues { sources.issuing() } else { sources })
    }

    /// These sources with the issued id's behind them. Its name says the
    /// header the id comes back under ([`ISSUED_SESSION`]): so the value
    /// that answers the name learns that header from the ask itself, of
    /// the binding and the spec that decide. The source takes the bytes
    /// that header takes, and its key leaves in the clear where that
    /// header's does. Its name is no header's, so it keeps no parsed form
    /// and is asked by its text. Sources with no such header stay as they
    /// are: the validator refuses the rule over them.
    fn issuing(mut self) -> Self {
        let Some(under) = self.returned() else {
            return self;
        };
        let name = under.header.unwrap_or_default();
        let issued = Source {
            header: Some(intern(&format!("{ISSUED_SESSION}:{name}"))),
            kept: KeptName::default(),
            ..under.clone()
        };
        let mut sources = self.sources.to_vec();
        sources.push(issued);
        self.sources = sources.into();
        self
    }

    /// The source an issued id comes back under: the first header that
    /// hands a session's key and takes an id's bytes. The target's header
    /// is passed over where it hands a session's key too: a request names
    /// a worker by the number under it ([`Self::target`]), and an id is no
    /// number.
    fn returned(&self) -> Option<&Source> {
        let target = self.target.as_deref();
        let mut session = self.sources.iter().filter(|source| !source.client);
        session.find(|source| {
            let takes = |name| !is_issued(name) && Some(name) != target;
            source.header.is_some_and(takes) && source.max_bytes >= ISSUED_BYTES
        })
    }

    /// The header a request brings an issued id back under, where the
    /// binding's rule issues one. It is the first header these sources
    /// read a session's key from that takes an id's thirty-two bytes and
    /// is not the target's. A host hands the id out under it. `None`
    /// where the rule issues none.
    pub fn issues(&self) -> Option<&str> {
        let last = self.sources.last()?;
        let issues = last.header.is_some_and(is_issued);
        self.returned().filter(|_| issues)?.header
    }

    fn of_block(block: &RoutingKeySpec, view: &ViewSpec) -> Self {
        let mut target = block.sources.iter().filter(|source| source.target);
        let target = target.find_map(|source| source.header.as_deref());
        let sources = block
            .sources
            .iter()
            .filter(|source| !source.target)
            .map(|source| Source {
                plain: source
                    .header
                    .as_ref()
                    .is_none_or(|name| view.headers.contains(name)),
                header: source.header.as_deref().map(intern),
                kept: source
                    .header
                    .as_deref()
                    .map(KeptName::of)
                    .unwrap_or_default(),
                max_bytes: bytes(source.max_bytes.unwrap_or(KEY_BYTES)),
                client: source.client,
            })
            .collect();
        Self {
            sources,
            strip_lineage: block.strip_lineage,
            target: target.map(Arc::from),
            target_kept: target.map(KeptName::of).unwrap_or_default(),
        }
    }

    /// A sessions rule's own headers: each is listed in `view.headers`, so
    /// its key leaves in the clear.
    fn of_rule(rule: &SessionsSpec) -> Self {
        let named = if rule.headers.is_empty() {
            std::slice::from_ref(&rule.sticky_header)
        } else {
            rule.headers.as_slice()
        };
        let sources = named
            .iter()
            .map(|name| Source {
                header: Some(intern(name)),
                kept: KeptName::of(name),
                max_bytes: bytes(KEY_BYTES),
                plain: true,
                client: false,
            })
            .collect();
        Self {
            sources,
            strip_lineage: false,
            target: None,
            target_kept: KeptName::default(),
        }
    }

    /// The headers these sources read, in order: what a host keeps of a
    /// request for [`Self::derive`]. An issued id's name is no header and
    /// is not among them.
    pub fn headers(&self) -> impl Iterator<Item = &str> {
        let named = self.sources.iter().filter_map(|source| source.header);
        named.filter(|name| !is_issued(name))
    }

    /// Whether a source is the request's own id: a host that reads it keeps
    /// the request's body readable.
    pub fn reads_rid(&self) -> bool {
        self.sources.iter().any(|source| source.header.is_none())
    }

    /// The request's key: the first source that holds a value, with the
    /// source it came from. `header` hands a request header's value by its
    /// lowercase name, and `rid` is the request's own id.
    ///
    /// A source holds a value where it is present, not empty, UTF-8 and
    /// within the source's byte cap. Any other is passed over, never an
    /// error, and the next source is read. Under `strip_lineage` the turn
    /// and retry suffixes leave the key ([`strip_lineage`]): a header is
    /// measured as sent, and the request's id without them. `None` where no
    /// source holds a value: the request carries no key.
    ///
    /// Under a rule that issues a session id `header` is asked the issued
    /// id's name too, behind every other source ([`ISSUED_SESSION`]). A
    /// reader that issues none answers nothing under it.
    pub fn derive<'a>(
        &self,
        header: impl Fn(&str) -> Option<&'a [u8]>,
        rid: Option<&'a str>,
    ) -> Option<DerivedKey<'a>> {
        self.session(&header, rid).map(|(key, _)| key)
    }

    /// [`Self::derive`], with the key's text as its source handed it: the
    /// text a lent ring places the request by. A maker that is asked ahead
    /// of its request's making whether the request states a key asks it
    /// here, and keeps what it was answered for that making
    /// ([`Self::derive_keys_from`], [`DerivedKeys::keyed`]): the one rule
    /// says the key both times.
    ///
    /// Built into each caller, by a mark that takes the compiler's size
    /// bound off, and written as one loop: the engine's own call asks it
    /// at two places by one reader's type. One copy with two callers stays
    /// a call, and so does an iterator's pass over the sources. A request
    /// that carries no key pays for either.
    #[inline(always)]
    pub(crate) fn session<'a>(
        &self,
        header: &impl SourceRead<'a>,
        rid: Option<&'a str>,
    ) -> Option<(DerivedKey<'a>, &'a str)> {
        for source in self.sources.iter() {
            if source.client {
                continue;
            }
            let (key, from) = match source.find(header) {
                Some(Found::Header(name, value)) => {
                    if value.is_empty() || value.len() > source.max_bytes {
                        continue;
                    }
                    let Ok(value) = std::str::from_utf8(value) else {
                        continue;
                    };
                    (self.lineage(value), KeySource::Header(name))
                }
                // The suffixes are the gateway's own marks on an id: the id
                // is measured as the key it hands.
                Some(Found::Rid) => {
                    let Some(rid) = rid else {
                        continue;
                    };
                    let key = self.lineage(rid);
                    if key.is_empty() || key.len() > source.max_bytes {
                        continue;
                    }
                    (key, KeySource::Rid)
                }
                None => continue,
            };
            let derived = DerivedKey {
                key: if source.plain {
                    Identity::plain(key)
                } else {
                    Identity::hashed(fingerprint(key.as_bytes()))
                },
                source: from,
            };
            return Some((derived, key));
        }
        None
    }

    /// `key` as the sources hand it: without its turn and retry suffixes
    /// under `strip_lineage` ([`strip_lineage`]), and whole otherwise.
    #[inline]
    fn lineage<'k>(&self, key: &'k str) -> &'k str {
        if self.strip_lineage {
            strip_lineage(key)
        } else {
            key
        }
    }

    /// The request's client key: the fingerprint of the value under the
    /// first client source's header the request carries, `0` where it
    /// carries none of them or that value cannot be handed. A value is
    /// handed where it is not empty and is visible ASCII, as a header's
    /// text is. It is read whole, with any suffix, and no source behind it
    /// is read. Its text leaves in no form.
    pub fn derive_client<'a>(&self, header: impl Fn(&str) -> Option<&'a [u8]>) -> u64 {
        self.client(&header)
            .map_or(0, |value| fingerprint(value.as_bytes()))
    }

    /// The value [`Self::derive_client`] takes the client's key of, where
    /// it can be handed: visible ASCII, and so text. A maker that is
    /// asked ahead of its request's making whether the request states a
    /// client's value asks it here, and keeps what it was answered for
    /// that making ([`DerivedKeys::of_client`]): the one rule says the
    /// value both times. Built into each caller as one loop, as
    /// [`Self::session`] is.
    #[inline(always)]
    pub(crate) fn client<'a>(&self, header: &impl SourceRead<'a>) -> Option<&'a str> {
        for source in self.sources.iter() {
            if !source.client {
                continue;
            }
            if let Some(Found::Header(_, value)) = source.find(header) {
                return text(value);
            }
        }
        None
    }

    /// Whether a routing key a header hands is that header's whole value:
    /// no lineage suffix leaves it ([`strip_lineage`]). The header's text
    /// is then the key's own, where the key leaves in the clear.
    pub(crate) const fn hands_values_whole(&self) -> bool {
        !self.strip_lineage
    }

    /// Whether the block names a target source: a host reads
    /// [`Self::target`] for its requests where it does.
    pub fn names_target(&self) -> bool {
        self.target.is_some()
    }

    /// The number a request carries under the block's target source:
    /// `Some(None)` where its text is no number, so it reaches no worker of
    /// any list. `None` where the block has no target source, or the
    /// request carries no text under its header, a value that is empty or
    /// not visible ASCII among them. A number is decimal digits, with one
    /// `+` ahead of them or none. Which workers it counts, and so which
    /// worker it reaches, is its reader's to say. So is whether it holds
    /// the request: the engine's own call names a worker by it only where
    /// the profile that decides the request is the hash ring keyed by no
    /// prefix.
    pub fn target<'a>(&self, header: impl Fn(&str) -> Option<&'a [u8]>) -> Option<Option<u32>> {
        self.target_by(&header)
    }

    /// [`Self::target`] by a reader of a document's names
    /// ([`SourceRead`]): the engine's own placing call reads the header by
    /// its kept name.
    pub(crate) fn target_by<'a>(&self, header: &impl SourceRead<'a>) -> Option<Option<u32>> {
        let name = self.target.as_deref()?;
        let named = text(self.target_kept.read(name, header)?)?;
        Some(named.parse().ok())
    }

    /// The request's keys, by one read of the sources: its routing key
    /// ([`Self::derive`]), its client's key where it carries no routing
    /// key ([`Self::derive_client`]), and where the key a ring places it by
    /// stands on `ring` ([`DerivedKeys::ring_position`]).
    ///
    /// `ring` is the ring the request's caller lends to its decision
    /// ([`RequestFacts::ring`](crate::engine::RequestFacts::ring)): the
    /// position is that ring's own hash of the key's text, so the key has
    /// the owner the caller's own walk finds where that walk starts from
    /// the key's text too. A caller hands it for a request a ring places,
    /// where
    /// [`Engine::states_key_place`](crate::engine::Engine::states_key_place)
    /// answers `true` for the request's model and phase, and `None` for any
    /// other: the ring is asked nothing then.
    pub fn derive_keys<'a>(
        &self,
        header: impl Fn(&str) -> Option<&'a [u8]>,
        rid: Option<&'a str>,
        ring: Option<&dyn LentRing>,
    ) -> DerivedKeys<'a> {
        self.derive_keys_by(header, rid, |text, _| ring.map(|ring| ring.position(text)))
    }

    /// [`Self::derive_keys`] with the place asked of `place`: it is handed
    /// the text of the value a ring places the request by, once, with the
    /// source of a routing value and `None` for the client's value, and is
    /// not asked where the request carries neither value. The prefix form
    /// of a ring is asked where a routing value's text stands as a head
    /// does where a header handed it, and nothing of a client's value or
    /// of one the request's own id handed.
    pub(crate) fn derive_keys_by<'a>(
        &self,
        header: impl Fn(&str) -> Option<&'a [u8]>,
        rid: Option<&'a str>,
        place: impl FnOnce(&str, Option<KeySource<'a>>) -> Option<u64>,
    ) -> DerivedKeys<'a> {
        let session = self.session(&header, rid);
        self.derive_keys_from(session, header, place)
    }

    /// [`Self::derive_keys_by`] behind the request's routing key, which
    /// `session` hands as [`Self::session`] answered it for the same
    /// request: the sources of the key are read no second time. The
    /// client's sources are read here, where the request carries no
    /// routing key.
    pub(crate) fn derive_keys_from<'a>(
        &self,
        session: Option<(DerivedKey<'a>, &'a str)>,
        header: impl SourceRead<'a>,
        place: impl FnOnce(&str, Option<KeySource<'a>>) -> Option<u64>,
    ) -> DerivedKeys<'a> {
        match session {
            Some((key, text)) => DerivedKeys::keyed(key, place(text, Some(key.source))),
            None => DerivedKeys::of_client(self.client(&header), place),
        }
    }
}

/// A header's value as its text, where it can be handed: not empty, and
/// visible ASCII.
fn text(value: &[u8]) -> Option<&str> {
    let visible = |&byte: &u8| matches!(byte, b'\t' | b' '..=b'~');
    let value = Some(value).filter(|value| !value.is_empty() && value.iter().all(visible))?;
    std::str::from_utf8(value).ok()
}

/// A document's byte count as a length.
fn bytes(count: u32) -> usize {
    usize::try_from(count).unwrap_or(usize::MAX)
}

/// A key without its lineage: one trailing `_r<n>` retry suffix leaves, then
/// one trailing `_t<n>` turn suffix, so every turn and retry of a
/// conversation shares one key (`conv_t2_r1` keys as `conv`). A key that is
/// nothing but suffix keys as itself. A suffix's counter has any number of
/// digits, as the gateway's own strip takes it.
pub fn strip_lineage(key: &str) -> &str {
    let stripped = strip_suffix(strip_suffix(key, b'r'), b't');
    if stripped.is_empty() {
        key
    } else {
        stripped
    }
}

/// `key` without one trailing `_<tag><digits>`.
fn strip_suffix(key: &str, tag: u8) -> &str {
    let Some((head, tail)) = key.rsplit_once('_') else {
        return key;
    };
    match tail.as_bytes() {
        [first, digits @ ..]
            if *first == tag && !digits.is_empty() && digits.iter().all(u8::is_ascii_digit) =>
        {
            head
        }
        _ => key,
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/document/spec/routing_key/tests.rs"]
mod tests;
