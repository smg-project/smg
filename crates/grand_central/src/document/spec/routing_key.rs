//! Hosts and gateways share the rules in [`KeySources::derive`]; a client key serves ring placement
//! alone, only when there is no session key.

use std::sync::Arc;

use crate::{
    document::spec::{BindingSpec, PolicySpec, RoutingKeySpec, ViewSpec, KEY_BYTES},
    engine::view::{fingerprint, Identity},
    policies::consistent_hashing::LentRing,
};

/// Prefix for an issued ID lookup, e.g. `:session:x-session-id`. The suffix names the return
/// header. Colons keep the lookup name distinct from any request or spec header.
pub const ISSUED_SESSION: &str = ":session";

#[cfg(feature = "in-process")]
pub(crate) fn issued_under(asked: &str) -> Option<&str> {
    asked.strip_prefix(ISSUED_SESSION)?.strip_prefix(':')
}

/// Classify by prefix alone, even without the separator that `issued_under` requires.
fn is_issued(name: &str) -> bool {
    name.starts_with(ISSUED_SESSION)
}

pub(crate) const ISSUED_BYTES: usize = 32;

/// All bindings derive keys from `view.routing_key`.
/// Client sources never supply session keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeySources {
    sources: Arc<[Source]>,
    strip_lineage: bool,
    target: Option<Arc<str>>,
    target_kept: KeptName,
}

#[derive(Clone, Debug)]
struct Source {
    header: Option<Arc<str>>,
    kept: KeptName,
    max_bytes: usize,
    plain: bool,
    #[cfg(feature = "in-process")]
    view_header: Option<u8>,
    client: bool,
}

impl PartialEq for Source {
    fn eq(&self, other: &Self) -> bool {
        self.header == other.header
            && self.kept == other.kept
            && self.max_bytes == other.max_bytes
            && self.plain == other.plain
            && self.client == other.client
    }
}

impl Eq for Source {}

enum Found<'a> {
    Rid,
    Header(&'a [u8]),
}

impl Source {
    /// A miss by parsed name is final. Retrying by text would look up an absent header twice.
    #[inline(always)]
    fn find<'a>(&self, read: &impl SourceRead<'a>) -> Option<Found<'a>> {
        #[cfg(feature = "in-process")]
        if let Some(parsed) = &self.kept.parsed {
            debug_assert!(self.header.is_some(), "a kept form is a header's");
            return Some(Found::Header(read.by_parsed(parsed)?));
        }
        match self.header.as_deref() {
            Some(name) => Some(Found::Header(read.by_name(name)?)),
            None => Some(Found::Rid),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeySource<'a> {
    Header(&'a str),
    Rid,
}

/// Only the request ID and headers in `view.headers` give plain keys; other headers yield only
/// fingerprints, keeping their text out of views, plugins and records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DerivedKey<'a> {
    pub key: Identity<'a>,
    pub source: KeySource<'a>,
}

/// A request's session key, client-header fingerprint and ring position, as
/// [`KeySources::derive_keys`] returns them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DerivedKeys<'a> {
    pub session: Option<DerivedKey<'a>>,
    pub client_key: u64,
    /// For a plain ring, supply this position, if present, as the sole entry in
    /// [`RequestFacts::ring_positions`](crate::engine::RequestFacts::ring_positions).
    pub ring_position: Option<u64>,
}

impl<'a> DerivedKeys<'a> {
    pub(crate) const fn keyed(key: DerivedKey<'a>, ring_position: Option<u64>) -> Self {
        Self {
            session: Some(key),
            client_key: 0,
            ring_position,
        }
    }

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

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SessionSource {
    Header(Option<u8>),
    Rid,
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SessionKey<'a> {
    pub(crate) key: Identity<'a>,
    pub(crate) source: SessionSource,
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FoundKeys<'a> {
    pub(crate) session: Option<SessionKey<'a>>,
    pub(crate) client_key: u64,
    pub(crate) ring_position: Option<u64>,
}

#[cfg(feature = "in-process")]
impl<'a> FoundKeys<'a> {
    pub(crate) fn of(
        session: Option<(SessionKey<'a>, &'a str)>,
        client: impl FnOnce() -> Option<&'a str>,
        place: impl FnOnce(&str, Option<SessionSource>) -> Option<u64>,
    ) -> Self {
        if let Some((key, text)) = session {
            let ring_position = place(text, Some(key.source));
            return Self {
                session: Some(key),
                client_key: 0,
                ring_position,
            };
        }
        let value = client();
        let client_key = value.map_or(0, |v| fingerprint(v.as_bytes()));
        let ring_position = value.and_then(|v| place(v, None));
        Self {
            session: None,
            client_key,
            ring_position,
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

pub(crate) trait SourceRead<'a> {
    fn by_name(&self, name: &str) -> Option<&'a [u8]>;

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

pub(crate) struct BindingSources<'a> {
    document: &'a PolicySpec,
    by_view: [Option<Option<KeySources>>; 2],
}

impl<'a> BindingSources<'a> {
    pub(crate) fn of(document: &'a PolicySpec) -> Self {
        Self {
            document,
            by_view: [None, None],
        }
    }

    pub(crate) fn of_binding(&mut self, binding: &'a BindingSpec) -> Option<KeySources> {
        let document = self.document;
        document.view.routing_key.as_ref()?;
        let issues = document
            .sessions_of(binding)
            .is_some_and(|rule| rule.issue_session_id);
        self.by_view[usize::from(issues)]
            .get_or_insert_with(|| KeySources::of_binding(binding, document))
            .clone()
    }
}

impl KeySources {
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

    pub(crate) fn of_binding(binding: &BindingSpec, document: &PolicySpec) -> Option<Self> {
        let block = document.view.routing_key.as_ref()?;
        let sources = Self::of_block(block, &document.view);
        let issues = document
            .sessions_of(binding)
            .is_some_and(|rule| rule.issue_session_id);
        Some(if issues { sources.issuing() } else { sources })
    }

    /// Give the issued ID the return header's byte limit so it yields the same key on return.
    fn issuing(mut self) -> Self {
        let Some(under) = self.returned() else {
            return self;
        };
        let name = under.header.as_deref().unwrap_or_default();
        let issued = Source {
            header: Some(Arc::from(format!("{ISSUED_SESSION}:{name}"))),
            kept: KeptName::default(),
            #[cfg(feature = "in-process")]
            view_header: None,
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
            let takes = |name: &str| !is_issued(name) && Some(name) != target;
            source.header.as_deref().is_some_and(takes) && source.max_bytes >= ISSUED_BYTES
        })
    }

    /// The header the host sends an issued ID under: the first non-target session header that
    /// accepts 32 bytes, if any.
    pub fn issues(&self) -> Option<&str> {
        let last = self.sources.last()?;
        let issues = last.header.as_deref().is_some_and(is_issued);
        self.returned().filter(|_| issues)?.header.as_deref()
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
                #[cfg(feature = "in-process")]
                view_header: source
                    .header
                    .as_deref()
                    .and_then(|n| view.headers.iter().position(|h| h == n)?.try_into().ok()),
                header: source.header.as_deref().map(Arc::from),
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

    /// Key headers to retain in order, excluding the synthetic [`ISSUED_SESSION`] name.
    pub fn headers(&self) -> impl Iterator<Item = &str> {
        let named = self.sources.iter().filter_map(|s| s.header.as_deref());
        named.filter(|name| !is_issued(name))
    }

    /// If true, the host must keep the body readable for the request ID.
    pub fn reads_rid(&self) -> bool {
        self.sources.iter().any(|source| source.header.is_none())
    }

    /// Take the first usable session source; skip absent, empty, non-UTF-8 or oversized values
    /// without error, and try [`ISSUED_SESSION`] only if no earlier source yielded a key.
    /// `header` is asked by lowercase name, and by the [`ISSUED_SESSION`] lookup for an issued ID.
    pub fn derive<'a>(
        &'a self,
        header: impl Fn(&str) -> Option<&'a [u8]>,
        rid: Option<&'a str>,
    ) -> Option<DerivedKey<'a>> {
        self.session(&header, rid).map(|(key, _)| key)
    }

    #[inline(always)]
    fn find_session<'s, 'a>(
        &'s self,
        header: &impl SourceRead<'a>,
        rid: Option<&'a str>,
    ) -> Option<(&'s Source, Identity<'a>, &'a str)> {
        for source in self.sources.iter() {
            if source.client {
                continue;
            }
            let key = match source.find(header) {
                Some(Found::Header(value)) => {
                    if value.is_empty() || value.len() > source.max_bytes {
                        continue;
                    }
                    let Ok(value) = std::str::from_utf8(value) else {
                        continue;
                    };
                    self.lineage(value)
                }
                Some(Found::Rid) => {
                    let Some(rid) = rid else {
                        continue;
                    };
                    let key = self.lineage(rid);
                    if key.is_empty() || key.len() > source.max_bytes {
                        continue;
                    }
                    key
                }
                None => continue,
            };
            let identity = if source.plain {
                Identity::plain(key)
            } else {
                Identity::hashed(fingerprint(key.as_bytes()))
            };
            return Some((source, identity, key));
        }
        None
    }

    #[inline(always)]
    pub(crate) fn session<'a>(
        &'a self,
        header: &impl SourceRead<'a>,
        rid: Option<&'a str>,
    ) -> Option<(DerivedKey<'a>, &'a str)> {
        let (found, key, text) = self.find_session(header, rid)?;
        let source = found
            .header
            .as_deref()
            .map_or(KeySource::Rid, KeySource::Header);
        Some((DerivedKey { key, source }, text))
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn session_found<'a>(
        &self,
        header: &impl SourceRead<'a>,
        rid: Option<&'a str>,
    ) -> Option<(SessionKey<'a>, &'a str)> {
        let (found, key, text) = self.find_session(header, rid)?;
        let source = match found.header {
            Some(_) => SessionSource::Header(found.view_header),
            None => SessionSource::Rid,
        };
        Some((SessionKey { key, source }, text))
    }

    #[inline]
    fn lineage<'k>(&self, key: &'k str) -> &'k str {
        if self.strip_lineage {
            strip_lineage(key)
        } else {
            key
        }
    }

    /// Fingerprints the first present client header in full, including suffixes; `0` when none is.
    pub fn derive_client<'a>(&self, header: impl Fn(&str) -> Option<&'a [u8]>) -> u64 {
        self.client(&header)
            .map_or(0, |value| fingerprint(value.as_bytes()))
    }

    #[inline(always)]
    pub(crate) fn client<'a>(&self, header: &impl SourceRead<'a>) -> Option<&'a str> {
        for source in self.sources.iter() {
            if !source.client {
                continue;
            }
            if let Some(Found::Header(value)) = source.find(header) {
                return text(value);
            }
        }
        None
    }

    pub(crate) const fn hands_values_whole(&self) -> bool {
        !self.strip_lineage
    }

    /// If true, the host reads [`Self::target`] for its requests.
    pub fn names_target(&self) -> bool {
        self.target.is_some()
    }

    #[cfg(all(feature = "in-process", debug_assertions))]
    pub(crate) fn target_name(&self) -> Option<&str> {
        self.target.as_deref()
    }

    /// `None` without a target header or with its value missing or invalid, `Some(Some(n))` for a
    /// decimal `u32` with optional `+`, `Some(None)` for other text, which names no worker.
    pub fn target<'a>(&self, header: impl Fn(&str) -> Option<&'a [u8]>) -> Option<Option<u32>> {
        self.target_by(&header)
    }

    pub(crate) fn target_by<'a>(&self, header: &impl SourceRead<'a>) -> Option<Option<u32>> {
        let name = self.target.as_deref()?;
        let named = text(self.target_kept.read(name, header)?)?;
        Some(named.parse().ok())
    }

    /// Read sources once for [`Self::derive`], falling back to [`Self::derive_client`] on a miss.
    pub fn derive_keys<'a>(
        &'a self,
        header: impl Fn(&str) -> Option<&'a [u8]>,
        rid: Option<&'a str>,
        ring: Option<&dyn LentRing>,
    ) -> DerivedKeys<'a> {
        self.derive_keys_by(header, rid, |text, _| ring.map(|ring| ring.position(text)))
    }

    pub(crate) fn derive_keys_by<'a>(
        &'a self,
        header: impl Fn(&str) -> Option<&'a [u8]>,
        rid: Option<&'a str>,
        place: impl FnOnce(&str, Option<KeySource<'a>>) -> Option<u64>,
    ) -> DerivedKeys<'a> {
        let session = self.session(&header, rid);
        self.derive_keys_from(session, header, place)
    }

    pub(crate) fn derive_keys_from<'a>(
        &'a self,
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

/// Matches the gateway: strip one trailing `_r<n>`, then one `_t<n>`; keep the original key if
/// stripping would leave it empty.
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
