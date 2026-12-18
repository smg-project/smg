//! In-process hosts and gateways calling a controller share the rules in [`KeySources::derive`].
//! The engine receives the [session key](crate::engine::RequestFacts::session_key) without raw
//! headers. A proxy or browser header can supply a
//! [client key](crate::engine::RequestFacts::client_key) for ring placement alone, used only
//! when there is no session key.
//!
//! Use [`KeySources::derive_keys`] to compute a position on a lent ring while the key text is
//! available. A target source names a worker by number and supplies no key. In-process
//! placement reads the target separately (see [`KeySources::target`]).

use std::{collections::BTreeMap, sync::Arc};

use crate::{
    document::spec::{BindingSpec, PolicySpec, RoutingKeySpec, SessionsSpec, ViewSpec, KEY_BYTES},
    engine::view::{fingerprint, Identity},
    names::intern,
    policies::consistent_hashing::LentRing,
};

/// Prefix for an issued ID lookup, e.g. `:session:x-session-id`. The suffix names the return
/// header. Colons keep the lookup name distinct from any request or spec header.
pub const ISSUED_SESSION: &str = ":session";

/// Return the suffix after [`ISSUED_SESSION`] and a colon, or `None` without that prefix.
#[cfg(feature = "in-process")]
pub(crate) fn issued_under(asked: &str) -> Option<&str> {
    asked.strip_prefix(ISSUED_SESSION)?.strip_prefix(':')
}

/// Classify by prefix alone, even without the separator that `issued_under` requires.
fn is_issued(name: &str) -> bool {
    name.starts_with(ISSUED_SESSION)
}

/// The return header must accept this many bytes from the engine's ID issuer.
pub(crate) const ISSUED_BYTES: usize = 32;

/// A binding's ordered key sources (see
/// [`AppliedSpec::key_sources_for`](crate::document::AppliedSpec::key_sources_for)). All bindings
/// use `view.routing_key` when present. Otherwise each uses its sessions rule's headers, if any.
/// Client sources never supply session keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeySources {
    sources: Arc<[Source]>,
    strip_lineage: bool,
    target: Option<Arc<str>>,
    target_kept: KeptName,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Source {
    /// Intern header names because a key can outlive its spec. `None` denotes the request ID.
    header: Option<&'static str>,
    kept: KeptName,
    max_bytes: usize,
    plain: bool,
    client: bool,
}

enum Found<'a> {
    Rid,
    Header(&'static str, &'a [u8]),
}

impl Source {
    /// A miss by parsed name is final. Retrying by text would look up an absent header twice.
    #[inline(always)]
    fn find<'a>(&self, read: &impl SourceRead<'a>) -> Option<Found<'a>> {
        #[cfg(feature = "in-process")]
        if let Some(parsed) = &self.kept.parsed {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeySource<'a> {
    /// The request header name or the full lookup name beginning with [`ISSUED_SESSION`].
    Header(&'a str),
    /// The request's own id.
    Rid,
}

/// The request ID and headers listed in `view.headers` can supply plain keys. Other request
/// headers yield only fingerprints, keeping their text out of views, plugins and records.
/// An issued ID inherits the visibility of its return header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DerivedKey<'a> {
    pub key: Identity<'a>,
    pub source: KeySource<'a>,
}

/// [`KeySources::derive_keys`] returns these together. The default has neither key nor position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DerivedKeys<'a> {
    /// The routing key from [`KeySources::derive`], if any.
    pub session: Option<DerivedKey<'a>>,
    /// [`KeySources::derive_client`] if there is no session key. Zero with a session key.
    pub client_key: u64,
    /// For a plain ring, supply this position, if present, as the sole entry in
    /// [`RequestFacts::ring_positions`](crate::engine::RequestFacts::ring_positions).
    pub ring_position: Option<u64>,
}

impl<'a> DerivedKeys<'a> {
    /// Pass the position of the session key's text, or `None` without a lent ring.
    pub(crate) const fn keyed(key: DerivedKey<'a>, ring_position: Option<u64>) -> Self {
        Self {
            session: Some(key),
            client_key: 0,
            ring_position,
        }
    }

    /// For a request without a session key, pass the result of [`KeySources::client`].
    /// `place` receives the client's text only if present.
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

/// Parse once at spec application to avoid parsing on each request. Use the spec's exact text
/// if parsing fails, the HTTP map would spell the name differently, or the build lacks the map.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct KeptName {
    #[cfg(feature = "in-process")]
    parsed: Option<http::HeaderName>,
}

impl KeptName {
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

    /// `name` must be the spelling used to construct this [`KeptName`].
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

/// Read request headers by lowercase name. A function of the name suffices.
pub(crate) trait SourceRead<'a> {
    fn by_name(&self, name: &str) -> Option<&'a [u8]>;

    /// Read by parsed name. The default calls [`Self::by_name`] with the spec's spelling.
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

/// Cache sources for bindings of this spec only. Build on demand so a failed check needn't
/// intern header names for bindings it never reaches. With `view.routing_key`, bindings share
/// the list and target name by `issue_session_id` (at most two forms). Without it, bindings
/// that use a sessions rule's headers share one list per rule.
pub(crate) struct BindingSources<'a> {
    document: &'a PolicySpec,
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
    /// Match binding order, including one slot for the implicit binding of a spec with a single
    /// profile and no explicit bindings. It reads `view.routing_key` like an explicit binding.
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

    /// Without `view.routing_key`, return `None` unless the binding's sessions rule names a
    /// sticky header. An unknown rule counts as absent here but fails validation.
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

    /// Give the issued ID the return header's byte limit so it yields the same key on return.
    /// Read the synthetic name by text. Without an eligible header, leave the sources unchanged
    /// and let validation reject the rule.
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

    /// Skip the target header even if it also supplies a session key. Targets require numbers.
    fn returned(&self) -> Option<&Source> {
        let target = self.target.as_deref();
        let mut session = self.sources.iter().filter(|source| !source.client);
        session.find(|source| {
            let takes = |name| !is_issued(name) && Some(name) != target;
            source.header.is_some_and(takes) && source.max_bytes >= ISSUED_BYTES
        })
    }

    /// The host sends an issued ID under the first non-target session header that accepts
    /// 32 bytes. Use the same header to return it. `None` if the rule issues no IDs.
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

    /// Validation requires a rule's own headers in `view.headers`, so their keys are plain.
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

    /// Key headers to retain in order, excluding the synthetic [`ISSUED_SESSION`] name.
    pub fn headers(&self) -> impl Iterator<Item = &str> {
        let named = self.sources.iter().filter_map(|source| source.header);
        named.filter(|name| !is_issued(name))
    }

    /// The single non-client header source when no other session source exists.
    #[cfg(feature = "in-process")]
    pub(crate) fn sole_session_header(&self) -> Option<&str> {
        let mut session = self.sources.iter().filter(|source| !source.client);
        let first = session.next()?;
        session.next().is_none().then_some(first)?;
        first.header.filter(|name| !is_issued(name))
    }

    /// If true, the host must keep the body readable for the request ID.
    pub fn reads_rid(&self) -> bool {
        self.sources.iter().any(|source| source.header.is_none())
    }

    /// Take the first usable session source, or `None` if all fail. Supply headers by lowercase
    /// name and the request's own ID as `rid`. Skip absent, empty, non-UTF-8 or oversized values
    /// without error. With [`strip_lineage`], check each header's byte cap before stripping turn
    /// and retry suffixes. Check the request ID's cap after stripping the gateway's suffixes.
    ///
    /// With `issue_session_id`, try [`ISSUED_SESSION`] only if no earlier session source yielded
    /// a key. `header` receives the prefix, a colon and the name from [`Self::issues`] together.
    /// Return the issued ID for that lookup, or `None` if no ID is issued.
    pub fn derive<'a>(
        &self,
        header: impl Fn(&str) -> Option<&'a [u8]>,
        rid: Option<&'a str>,
    ) -> Option<DerivedKey<'a>> {
        self.session(&header, rid).map(|(key, _)| key)
    }

    /// [`Self::derive`] plus the key text for a lent ring. Reuse an early lookup for the same
    /// request and spec generation via [`Self::derive_keys_from`] or [`DerivedKeys::keyed`].
    /// Keep one inline loop to avoid a shared function or iterator call even on a miss.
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

    #[inline]
    fn lineage<'k>(&self, key: &'k str) -> &'k str {
        if self.strip_lineage {
            strip_lineage(key)
        } else {
            key
        }
    }

    /// Fingerprint the first present client header in full, including suffixes. Return `0` if
    /// none is present or the first is empty or contains anything outside printable ASCII and
    /// tab. Even an invalid value ends the search. The result exposes no client text.
    pub fn derive_client<'a>(&self, header: impl Fn(&str) -> Option<&'a [u8]>) -> u64 {
        self.client(&header)
            .map_or(0, |value| fingerprint(value.as_bytes()))
    }

    /// For the same request and spec generation, reuse the text selected for
    /// [`Self::derive_client`] via [`DerivedKeys::of_client`]. Inline as in [`Self::session`].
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

    /// If true, a plain header key matches the full header text.
    pub(crate) const fn hands_values_whole(&self) -> bool {
        !self.strip_lineage
    }

    /// If true, the host reads [`Self::target`] for its requests.
    pub fn names_target(&self) -> bool {
        self.target.is_some()
    }

    /// Target header name configured on `view.routing_key`, if any.
    #[cfg(all(feature = "in-process", debug_assertions))]
    pub(crate) fn target_name(&self) -> Option<&str> {
        self.target.as_deref()
    }

    /// The caller decides which workers to count and whether to honor the target. In-process
    /// placement uses it only for a hash ring without prefix keys.
    /// - `None` if the source or header is missing, or the value is empty or contains a byte
    ///   outside printable ASCII and tab.
    /// - `Some(Some(n))` for decimal digits with an optional leading `+` that fit in a `u32`.
    /// - `Some(None)` for other text, which names no worker on any list.
    pub fn target<'a>(&self, header: impl Fn(&str) -> Option<&'a [u8]>) -> Option<Option<u32>> {
        self.target_by(&header)
    }

    pub(crate) fn target_by<'a>(&self, header: &impl SourceRead<'a>) -> Option<Option<u32>> {
        let name = self.target.as_deref()?;
        let named = text(self.target_kept.read(name, header)?)?;
        Some(named.parse().ok())
    }

    /// Read sources once for [`Self::derive`], falling back to [`Self::derive_client`] on a miss.
    /// Pass the [lent ring](crate::engine::RequestFacts::ring) only for requests it places when
    /// [`Engine::states_key_place`](crate::engine::Engine::states_key_place) is true for the
    /// request's model and phase. Otherwise pass `None`.
    ///
    /// [`LentRing::position`] hashes the session key text or, in its absence, the client value.
    /// A walk from the same text finds the same owner. With no ring or neither key, the position
    /// is `None` without a ring lookup. Callers placing by different text must supply its position
    /// themselves. For the gateway's `prefix_hash`, the lender places the 16-digit hex hash of
    /// the key bytes via [`LentRing::head_position`].
    pub fn derive_keys<'a>(
        &self,
        header: impl Fn(&str) -> Option<&'a [u8]>,
        rid: Option<&'a str>,
        ring: Option<&dyn LentRing>,
    ) -> DerivedKeys<'a> {
        self.derive_keys_by(header, rid, |text, _| ring.map(|ring| ring.position(text)))
    }

    /// Like [`Self::derive_keys`], calling `place` once with session text and source, or client
    /// text and `None`. With neither value, skip `place`. For prefix placement, ask the ring for
    /// a head position only for a header's session key, never for a client value or request ID.
    pub(crate) fn derive_keys_by<'a>(
        &self,
        header: impl Fn(&str) -> Option<&'a [u8]>,
        rid: Option<&'a str>,
        place: impl FnOnce(&str, Option<KeySource<'a>>) -> Option<u64>,
    ) -> DerivedKeys<'a> {
        let session = self.session(&header, rid);
        self.derive_keys_from(session, header, place)
    }

    /// Pass [`Self::session`]'s result for this request to avoid rereading session sources.
    /// As in [`Self::derive_keys_by`], read client sources only if the session key is absent.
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

fn text(value: &[u8]) -> Option<&str> {
    let visible = |&byte: &u8| matches!(byte, b'\t' | b' '..=b'~');
    let value = Some(value).filter(|value| !value.is_empty() && value.iter().all(visible))?;
    std::str::from_utf8(value).ok()
}

fn bytes(count: u32) -> usize {
    usize::try_from(count).unwrap_or(usize::MAX)
}

/// Match the gateway by stripping one trailing `_r<n>` retry, then one `_t<n>` turn, so
/// `conv_t2_r1` shares the key `conv`. Counters accept any nonempty run of ASCII digits.
/// Keep the original key if stripping would leave it empty.
pub fn strip_lineage(key: &str) -> &str {
    let stripped = strip_suffix(strip_suffix(key, b'r'), b't');
    if stripped.is_empty() {
        key
    } else {
        stripped
    }
}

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
