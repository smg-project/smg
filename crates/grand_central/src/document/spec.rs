//! `PolicySpec` (design 3): the one versioned document. The view says what
//! the host builds into every decision, the index map what the prefix index
//! keeps per model, profiles name stages with their parameters, plans carry
//! their rules, bindings match requests to profiles or plans, and explain
//! sets the decision sampling rate. Validation answers what the host must
//! feed before any request exists.
//!
//! The document has an `apiVersion` and no `kind`: its forms are a file and
//! the API. An unknown field is refused by name, never ignored. The one
//! exception is the parameters of a scorer, a filter or a picker a host
//! registers, which its factory's own type reads
//! ([`crate::stages::StageBuild::params`]). A field this
//! build cannot honour yet (a stage, a plan, a matcher or a binding rule of a
//! later step) is checked in shape like every other field and then refused
//! by name as not in this build, so a document written against the published
//! schema validates the day its stage lands. [`PolicySpec::schema`] is that
//! schema; the field documentation of its types is its descriptions.

use std::{
    borrow::Cow,
    cmp::Ordering,
    collections::{btree_map, BTreeMap},
    fmt,
    marker::PhantomData,
    sync::LazyLock,
};

use schemars::{json_schema, JsonSchema, Schema, SchemaGenerator};
use serde::{
    de::{self, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer, Serialize, Serializer,
};

pub(crate) use crate::document::applied::AppliedSpec;
use crate::{
    document::spec::routing_key::BindingSources,
    engine::view::{Phase, MAX_LOAD_REPORT_AGE_MS},
    stages::{registry::StageRegistry, scorers::LeastCost},
};

mod digest;
mod presets;
mod rate_limit;
mod refusal;
pub(crate) mod routing_key;
mod stages;
mod validate;
mod view_lists;

pub use self::{
    digest::Digest,
    presets::{MANUAL_SESSION_HEADER, PRESETS},
    rate_limit::{RateLimitBy, TenantRateLimit},
    refusal::RefusalSpec,
    stages::{
        AffinitySource, BestParams, BestWithTemperatureParams, BoundedLoadParams, BucketParams,
        Capacity, CapacityLimit, ConsistentHashParams, CostMargin, FilterSpec, FilterStage,
        HasCapacityParams, HasRoomParams, KvPressureParams, LeastCostParams, LeastLoadParams,
        PickSpec, PickStage, PrefixAffinityParams, ResidentWorkParams, ScoreSpec, ScoreStage,
        SpillParams, Unreported, WarmupSliceParams, Weight,
    },
    view_lists::{ViewListPositions, ViewLists},
};

pub const API_VERSION: &str = "smg.policy/v1";

/// Header names no allow-list may carry (`docs/policy-spec.md`, "The view"). A
/// host adds the tenant header it is configured with through
/// [`PolicySpec::validate_with`].
pub const DENIED_HEADERS: [&str; 7] = [
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
];

/// The most headers `view.headers` may list: a view names an allow-listed
/// header by its position in one byte.
pub const MAX_HEADERS: usize = 256;

/// The header of `view.priority` in a document that writes none.
const PRIORITY_HEADER: &str = "x-smg-priority";

/// The values of `view.priority` in a document that writes none, each with
/// the priority it states.
const PRIORITY_VALUES: [(&str, i32); 4] = [
    ("system", 200),
    ("interactive", 100),
    ("default", 0),
    ("bulk", -100),
];

/// The most values `view.priority.values` may list: the bound of
/// `view.runtimes`.
const MAX_PRIORITY_VALUES: usize = MAX_ENGINES;

/// Header names no routing key source may carry: the credentials of
/// [`DENIED_HEADERS`]. `cookie` may be a source, and stays off every
/// allow-list: a key read from it leaves as its fingerprint alone
/// ([`DerivedKey`](crate::document::DerivedKey)). A host's tenant header is refused
/// here as there.
pub(crate) const DENIED_KEY_HEADERS: [&str; 6] = [
    "authorization",
    "proxy-authorization",
    "set-cookie",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
];

/// The most bytes of a value a routing key source hands where its entry
/// names no `max_bytes`: the gateway's cap on a routing key header.
pub const KEY_BYTES: u32 = 128;

/// The most bytes an entry's `max_bytes` may ask for.
pub(crate) const MAX_KEY_BYTES: u32 = 8192;

/// The most sources one `routing_key` block lists, its client sources not
/// counted.
pub(crate) const MAX_KEY_SOURCES: usize = 8;

/// The most client sources one `routing_key` block lists.
pub(crate) const MAX_CLIENT_SOURCES: usize = 4;

/// The highest `view.max_block_hashes`: the hashes a `DecideRequest` at
/// the contract's bound of 64 KiB carries beside an id of one byte, at
/// eight bytes a hash and ten of tags and lengths. A higher cap would
/// bind on no frame the call accepts.
pub const MAX_BLOCK_HASHES: u32 = 8_190;

/// The most label selectors `view.labels` may list: a row holds its labels
/// as one bit a selector, in 64 bits.
pub const MAX_LABELS: usize = 64;

/// The most zones `view.zones` may list. A row's position is wider: the cap
/// is the document's own, so a list never meets the width by accident.
pub const MAX_ZONES: usize = 256;

/// The most runtime families `view.runtimes` may list, capped as the zones
/// are.
pub const MAX_ENGINES: usize = 64;

/// The filters this build carries.
pub const FILTERS: [&str; 5] = [
    "healthy",
    "not-overloaded",
    "has-capacity",
    "has-room",
    "not-tried",
];

/// The scorers of v1. Each has a parameter struct; the ones
/// this build lacks parse and are refused as not in this build.
pub const SCORERS: &[&str] = &[
    "least-load",
    "least-requests",
    "fewest-sessions",
    "session-affinity",
    "prefix-affinity",
    "kv-pressure",
    "warmup-slice",
    "bucket",
    "consistent-hash",
    "resident-work",
    LeastCost::NAME,
];

/// The pickers of v1; `count-first` and `power-of-two-count-first` compare
/// the requests in flight before the score; `manual` leaves the placement
/// to the binding's sessions rule, by its assignment; `best-with-temperature`
/// draws by score under its temperature and is written in the parameter
/// form, as `best` is when it takes a sample.
pub const PICKERS: [&str; 9] = [
    "best",
    "round-robin",
    "random",
    "power-of-two",
    "count-first",
    "power-of-two-count-first",
    "passthrough",
    "manual",
    "best-with-temperature",
];

/// The stock build's catalog: what [`PolicySpec::validate`] resolves a
/// stage name in.
pub(super) static STOCK: LazyLock<StageRegistry> = LazyLock::new(StageRegistry::builtin);

/// A sampling picker compares its draws by the profile's scorers, so it
/// needs at least one.
const SAMPLING_PICKERS: [&str; 2] = ["power-of-two", "power-of-two-count-first"];

/// The most rows the `best` picker's sample may hold: a row joins the
/// sample after a search of the rows already in it.
pub(crate) const MAX_SAMPLE: u32 = 64;

/// The side names of the three plans. A binding's `profile` map names a
/// side of its own plan by one of them, and any other key is unknown.
const SIDES: [&str; 4] = ["single", "prefill", "decode", "encode"];

/// What the host must feed for the spec's stages to mean anything, per
/// deployment. Read at apply, never per request.
///
/// The record gains flags. Code outside this crate writes its needs as one
/// chain from [`Needs::NONE`], a call a flag
/// (`Needs::NONE.with_loads().with_prompt_size()`), or assigns a flag that
/// follows a value (`needs.signal_cells = keeps`). It reads a field, and
/// matches the record with `..`: a literal of it does not build there.
///
/// ```
/// use smg_grand_central::document::Needs;
/// let needs = Needs::NONE.with_loads().with_prompt_size();
/// assert!(needs.loads && needs.prompt_size && !needs.events);
/// ```
///
/// ```compile_fail
/// use smg_grand_central::document::Needs;
/// let _ = Needs { loads: true, ..Needs::NONE };
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Needs {
    /// The request's text itself, for a controller that hashes it into
    /// windows for a foreign host. No stage of this build declares it: a
    /// host that holds the text hashes its windows itself
    /// ([`Self::text_hashes`]).
    pub text: bool,
    /// The request's prefix block hashes over its token ids. A decision is
    /// handed the hashes as deep as the stages that declare them read
    /// ([`AppliedSpec::block_hashes_read`]), so a stage that reads the list
    /// declares one of the two kinds: under a generation where no stage
    /// does, it is handed none. A plugin is shown the list where its own
    /// row declares one of the two, and none of it otherwise.
    pub token_hashes: bool,
    /// The request's prefix block hashes over fixed windows of its text's
    /// bytes, which a host with no token ids feeds in the token hashes'
    /// place. A stage that reads a prefix by either kind sets this beside
    /// `token_hashes`.
    pub text_hashes: bool,
    /// The request's size
    /// ([`RequestFacts::prompt_tokens`](crate::engine::RequestFacts::prompt_tokens)).
    /// A stage that places by it declares this, and so does a stage that
    /// prices what was sent to a worker by its size, as a `sent.tokens`
    /// term does: a send of text alone is counted by its text's bytes. A
    /// host that reads every request's prompt counts it and states it
    /// always. A host that can send a request on without reading its
    /// prompt reads the prompt where this is declared, and may state zero
    /// where it is not: a stage that read the size undeclared there would
    /// place every request as an empty one, with no error. Where a request
    /// states its prompt's token ids ahead of its body, their count stands
    /// for the size, up to the host's cap on such a list. A plugin is
    /// shown the size where its own row declares this, and zero otherwise,
    /// whatever the host read.
    #[serde(default)]
    pub prompt_size: bool,
    /// Load reports per worker.
    pub loads: bool,
    /// KV events into an index. A stage that declares this beside
    /// `token_hashes` reads the request's holders from the index. For its
    /// profile a host names a single request of token ids by the index
    /// alone where the model's index holds a block, and every other
    /// request's holders in the index ahead of the record's. Neither
    /// holds for a request decided inside a placement map its host lends
    /// under a hash index: that map alone names it, and no index is read.
    /// A stage that reads the events for another fact of a row, as a
    /// warm-up does, declares no hashes beside it.
    pub events: bool,
    /// The stage reads the prefixes sent to each worker. Beside a stage of
    /// its profile that reads a request's holders from the index, it is
    /// named none for a single request of token ids under a model whose
    /// index holds a block: the index names that request alone, unless
    /// its host lends a placement map under a hash index. That map then
    /// names it alone.
    #[serde(default)]
    pub sent_prefixes: bool,
    /// A consistent-hash ring per model. A host that keeps one lends it with
    /// a request ([`RequestFacts::ring`](crate::engine::RequestFacts::ring)).
    pub ring: bool,
    /// Allow-listed headers in the view.
    pub headers: bool,
    pub media: bool,
    /// The count of session keys with a request in flight, per worker (the
    /// `min_group` assignment and the `fewest-sessions` scorer).
    pub active_sessions: bool,
    /// The request's own key's in-flight count per worker (a sessions rule
    /// with an in-flight cap). A host that writes it says so on the request
    /// ([`RequestFacts::session_counted`](crate::engine::RequestFacts::session_counted)).
    pub session_in_flight: bool,
    /// The affinity column
    /// ([`RequestFacts::affinity`](crate::engine::RequestFacts::affinity)): one
    /// [`AffinityFacts`](crate::engine::AffinityFacts) a candidate. A stage that
    /// reads any of the five declares this, whatever feeds them: `events`
    /// asks for the index and the hash fields for the request's hashes, and
    /// neither stands for the column. A host fills the column where this is
    /// declared and may hand an empty column elsewhere. Rows it names in
    /// the column's place ([`AffinityRows`](crate::engine::AffinityRows))
    /// answer the crate's own affinity stages and no other reader: a named row
    /// says its two depths and nothing of its age, growth or index size, so a
    /// host fills the column for a profile with a stage that reads those, a
    /// guest's among them. The engine checks the column's shape, never its
    /// presence: an unfilled column reads as nothing held for every candidate
    /// and nothing is refused. What holds a host to the need is the builder of
    /// its view, by a case of its own.
    pub affinity: bool,
    /// The sample of a picker that decides a large pool by a draw of this
    /// many rows and the rows the host names; `0` for none. A host that can
    /// name the request's holders and the pool's warming rows
    /// ([`AffinityRows`](crate::engine::AffinityRows)) hands those in the
    /// column's place, each list capped at the decision's cap: the holders
    /// by depth, whole depth groups from the deepest while they fit and the
    /// group at the cap's edge by a uniform draw from the decision's seed;
    /// the warming rows by that draw over their whole list. For an affinity
    /// profile whose host cannot name rows, it fills the column and the pool
    /// is read whole; a profile with no affinity stage draws its sample on
    /// every request. The cap of a decision is its own profile's, which
    /// [`Engine::affinity_rows_cap`](crate::engine::Engine::affinity_rows_cap)
    /// says, and it is not always this sample: a profile under a scorer
    /// that weighs every holder keeps its sample and is named every row,
    /// so a host that capped its lists at the sample would hide holders
    /// from that scorer. The sample of a decision is its profile's too
    /// ([`Engine::sample_for`](crate::engine::Engine::sample_for)): the
    /// engine's summary holds the largest sample of every profile, and a
    /// decode worker's needs the larger of its two profiles'.
    pub sample: u32,
    /// The signal cells beside the rows
    /// ([`RequestFacts::signal_cells`](crate::engine::RequestFacts::signal_cells)).
    /// A stage that keeps a signal's column declares this, and no other
    /// stage does: the validator holds every stage a catalog adds to both.
    /// One a factory builds under a build context resolves its column
    /// there
    /// ([`StageBuild::signal_column`](crate::stages::StageBuild::signal_column)).
    /// One built with no context resolves none, so it declares none.
    /// A host hands the cells where this is declared and none elsewhere.
    pub signal_cells: bool,
}

/// Writes one call a flag of [`Needs`]: the needs with that flag declared.
/// The flags are listed once, below.
macro_rules! declares {
    ($($call:ident => $flag:ident),+ $(,)?) => {
        impl Needs {
            $(
                #[doc = concat!("These needs with [`Self::", stringify!($flag), "`] declared.")]
                #[must_use]
                pub const fn $call(mut self) -> Self {
                    self.$flag = true;
                    self
                }
            )+
        }

        // Never run: the pattern names every field, so a flag the list lacks stops the build.
        const _: () = {
            let Needs { $($flag: _,)+ sample: _ } = Needs::NONE;
        };
    };
}

declares! {
    with_text => text,
    with_token_hashes => token_hashes,
    with_text_hashes => text_hashes,
    with_prompt_size => prompt_size,
    with_loads => loads,
    with_events => events,
    with_sent_prefixes => sent_prefixes,
    with_ring => ring,
    with_headers => headers,
    with_media => media,
    with_active_sessions => active_sessions,
    with_session_in_flight => session_in_flight,
    with_affinity => affinity,
    with_signal_cells => signal_cells,
}

impl Needs {
    /// No need: what a stage that reads nothing the host feeds declares,
    /// and where every other stage's chain starts. The default, as a
    /// constant.
    pub const NONE: Self = Self {
        text: false,
        token_hashes: false,
        text_hashes: false,
        prompt_size: false,
        loads: false,
        events: false,
        sent_prefixes: false,
        ring: false,
        headers: false,
        media: false,
        active_sessions: false,
        session_in_flight: false,
        affinity: false,
        sample: 0,
        signal_cells: false,
    };

    /// These needs with a sample of `rows` rows ([`Self::sample`]).
    #[must_use]
    pub const fn with_sample(mut self, rows: u32) -> Self {
        self.sample = rows;
        self
    }

    /// Whether these declare a request's block hashes, in the token form or
    /// the text form. A stage that declares neither reads none of them.
    pub(crate) fn request_hashes(self) -> bool {
        self.token_hashes || self.text_hashes
    }

    /// Whether a host that feeds `fed` feeds everything these declare. The
    /// sample is no feed: a host that names no rows fills the column.
    #[must_use]
    pub fn within(self, fed: Self) -> bool {
        let declared = [
            (self.text, fed.text),
            (self.token_hashes, fed.token_hashes),
            (self.text_hashes, fed.text_hashes),
            (self.prompt_size, fed.prompt_size),
            (self.loads, fed.loads),
            (self.events, fed.events),
            (self.sent_prefixes, fed.sent_prefixes),
            (self.ring, fed.ring),
            (self.headers, fed.headers),
            (self.media, fed.media),
            (self.active_sessions, fed.active_sessions),
            (self.session_in_flight, fed.session_in_flight),
            (self.affinity, fed.affinity),
            (self.signal_cells, fed.signal_cells),
        ];
        declared.iter().all(|&(need, feed)| feed || !need)
    }

    /// Both sides' needs: what a host feeding either of two stage sets must
    /// feed.
    pub(crate) fn or(self, other: Self) -> Self {
        Self {
            text: self.text || other.text,
            token_hashes: self.token_hashes || other.token_hashes,
            text_hashes: self.text_hashes || other.text_hashes,
            prompt_size: self.prompt_size || other.prompt_size,
            loads: self.loads || other.loads,
            events: self.events || other.events,
            sent_prefixes: self.sent_prefixes || other.sent_prefixes,
            ring: self.ring || other.ring,
            headers: self.headers || other.headers,
            media: self.media || other.media,
            active_sessions: self.active_sessions || other.active_sessions,
            session_in_flight: self.session_in_flight || other.session_in_flight,
            affinity: self.affinity || other.affinity,
            sample: self.sample.max(other.sample),
            signal_cells: self.signal_cells || other.signal_cells,
        }
    }
}

fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

/// What the host builds into every decision's view beyond the facts it
/// derives itself: the request headers a stage may read, the hashing
/// inputs a host keeps until it learns them from its engines, and the
/// lists a worker's row names its labels, its zone and its runtime family
/// by.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[schemars(transform = first_runtimes_key)]
#[non_exhaustive]
pub struct ViewSpec {
    /// The request headers a stage may read, lowercase, in the order their
    /// positions take on the wire. A name on the deny-list (`authorization`,
    /// `proxy-authorization`, `cookie`, `set-cookie`, `x-api-key`, `api-key`,
    /// `x-goog-api-key`, the host's tenant header) is refused. Every header a
    /// binding's `canary` or `match.header` names must be listed here. At most
    /// 256: a view names a header by its position in one byte.
    #[schemars(length(max = 256), inner(regex(pattern = HEADER_NAME_PATTERN)))]
    #[schemars(extend("uniqueItems" = true))]
    pub headers: Vec<String>,
    /// How a request states its priority: a header, and the table of the
    /// header's values.
    #[serde(skip_serializing_if = "PrioritySpec::is_default")]
    pub priority: PrioritySpec,
    /// The token block size the host hashes prefixes by when no engine has
    /// published one; absent, the host's own default. The block size of
    /// record learned from an engine's events wins at run time.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub block_size: Option<u32>,
    /// Ascending token positions, each above zero, that the hash index and
    /// the prefix-hash ring key on; empty for none. A hash index needs at
    /// least one.
    #[schemars(inner(range(min = 1)))]
    pub boundaries: Vec<u32>,
    /// How many prefix block hashes a request carries into the view, 8,190
    /// at most: one frame of the Decide call carries no more.
    #[schemars(range(min = 1, max = 8190))]
    pub max_block_hashes: u32,
    /// The worker labels a stage may read, each a selector of one label
    /// key: `key` (the worker carries the label, whatever its value) or
    /// `key=value` (it carries the label with that value), split at the
    /// first `=`. A worker's row holds one bit for each selector it meets,
    /// in this order. At most 64; empty for none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 64), inner(regex(pattern = LABEL_SELECTOR_PATTERN)))]
    #[schemars(extend("uniqueItems" = true))]
    pub labels: Vec<String>,
    /// The zones a stage may tell apart. A worker's row names its zone by
    /// its position in this list, from 1; a worker with no zone reads 0,
    /// and so does one whose zone this list does not name. At most 256;
    /// empty for none, where every row reads 0.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 256), inner(length(min = 1)))]
    #[schemars(extend("uniqueItems" = true))]
    pub zones: Vec<String>,
    /// The runtime families a stage may tell apart, each named as the host
    /// names a worker's family. A host that keeps worker objects names a
    /// family as the worker crate names the worker's runtime, in whatever
    /// spelling it registered. A worker's row names its family by its
    /// position in this list, from 1; a worker whose family this list does
    /// not name reads 0. At most 64; empty for none, where every row reads
    /// 0. A document writes the list under `runtimes`. The key's first
    /// name, `engines`, is still read for one release, as this list; a
    /// document that writes both keys is refused.
    #[serde(rename = "runtimes", alias = "engines")]
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 64), inner(length(min = 1)))]
    #[schemars(extend("uniqueItems" = true))]
    pub engines: Vec<String>,
    /// Where a request's routing key is read from: one definition for the
    /// spec, and every binding's requests read their key by it. Absent, no
    /// request carries a key and no binding may name a sessions rule.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routing_key: Option<RoutingKeySpec>,
}

/// Lists the runtime list's first key, `engines`, in the view's schema
/// beside `runtimes`: the same list, marked as deprecated, and never beside
/// the key that took its place. The reader takes either key and refuses
/// both, and the schema says so.
fn first_runtimes_key(schema: &mut Schema) {
    let properties = schema.get_mut("properties");
    let Some(properties) = properties.and_then(serde_json::Value::as_object_mut) else {
        return;
    };
    let Some(mut first) = properties.get("runtimes").cloned() else {
        return;
    };
    if let Some(first) = first.as_object_mut() {
        let says = "The first name of `runtimes`, still read for one release, as that list. \
                    A document writes the list under one of the two keys.";
        first.insert("description".to_owned(), says.into());
        first.insert("deprecated".to_owned(), true.into());
    }
    properties.insert("engines".to_owned(), first);
    let both = serde_json::json!({ "required": ["runtimes", "engines"] });
    schema.insert("not".to_owned(), both);
}

impl Default for ViewSpec {
    fn default() -> Self {
        Self {
            headers: Vec::new(),
            priority: PrioritySpec::default(),
            block_size: None,
            boundaries: Vec::new(),
            max_block_hashes: 4_096,
            labels: Vec::new(),
            zones: Vec::new(),
            engines: Vec::new(),
            routing_key: None,
        }
    }
}

impl ViewSpec {
    /// Compares a prefix depth of `depth` tokens with the block hashes a
    /// request carries into this view, each over `block_size` tokens:
    /// `Less` where the depth holds no whole block, `Greater` where a
    /// request carries no block that deep, and `Equal` between the two,
    /// where a key ends with the depth's last whole block.
    pub(in crate::document) fn compare_depth(&self, depth: u32, block_size: u32) -> Ordering {
        match depth.checked_div(block_size) {
            None | Some(0) => Ordering::Less,
            Some(blocks) if blocks > self.max_block_hashes => Ordering::Greater,
            Some(_) => Ordering::Equal,
        }
    }

    /// Whether this view and `other` are equal but for what no stage is
    /// built from: their header lists, their priority tables and their
    /// routing keys. A host or the engine reads each of a request, and a
    /// stage reads what was made of them. Two equal views are such a pair.
    #[cfg(feature = "in-process")]
    pub(crate) fn same_for_stages(&self, other: &Self) -> bool {
        // Every field is named with no `..`, so a field added to the view does not build until this
        // function compares it or names it as left out.
        let Self {
            headers: _,
            priority: _,
            block_size,
            boundaries,
            max_block_hashes,
            labels,
            zones,
            engines,
            routing_key: _,
        } = self;
        *block_size == other.block_size
            && *boundaries == other.boundaries
            && *max_block_hashes == other.max_block_hashes
            && *labels == other.labels
            && *zones == other.zones
            && *engines == other.engines
    }
}

/// How a request states its priority: `view.priority`. A request's
/// priority is the first that is stated of three: its header's value
/// through the table, its tenant's `priority`, the table's `default`. A
/// host of the engine that states a number of its own for a request, as
/// the gateway does not, is read behind the header and ahead of the
/// tenant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct PrioritySpec {
    /// The request header that states a priority, by the rules of a name
    /// in `view.headers`. Unwritten: `x-smg-priority`.
    #[schemars(extend("pattern" = HEADER_NAME_PATTERN))]
    pub header: String,
    /// The header's values, each with the priority it states. A value is
    /// read trimmed and with no regard to ASCII case, and a value the
    /// table lacks states nothing. At most 64, none empty, each once as it
    /// is read. Unwritten: `system` 200, `interactive` 100, `default` 0
    /// and `bulk` -100.
    #[serde(deserialize_with = "keyed_once")]
    #[schemars(extend(
        "maxProperties" = MAX_PRIORITY_VALUES,
        "propertyNames" = { "minLength": 1 }
    ))]
    pub values: BTreeMap<String, i32>,
    /// The priority of a request that states none: no listed value in its
    /// header, no number other than 0 from its host, and none under its
    /// tenant. Unwritten: 0.
    pub default: i32,
}

impl Default for PrioritySpec {
    fn default() -> Self {
        Self {
            header: PRIORITY_HEADER.to_owned(),
            values: PRIORITY_VALUES
                .into_iter()
                .map(|(value, priority)| (value.to_owned(), priority))
                .collect(),
            default: 0,
        }
    }
}

impl PrioritySpec {
    /// Equal to `Self::default()`, read in place: building one allocates its header and values.
    fn is_default(&self) -> bool {
        let Self {
            header,
            values,
            default,
        } = self;
        header == PRIORITY_HEADER
            && *default == 0
            && values.len() == PRIORITY_VALUES.len()
            && values
                .iter()
                .all(|(value, priority)| PRIORITY_VALUES.contains(&(value.as_str(), *priority)))
    }
}

/// The under-layer of a model's prefix index.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum IndexKind {
    /// Radix trees over the prefixes seen.
    #[default]
    Tree,
    /// The record of sent prefixes keyed by the request's head at
    /// `view.boundaries` alone, as the classic hash index keys it. The
    /// crate's engine keys the record at the last whole block under each
    /// boundary that holds one, where the request carries a block hash
    /// for each block under the boundary. A request that carries
    /// fewer block hashes than the first such boundary has whole
    /// blocks, or one hashed by its text, has no key: the record
    /// names no worker for it and takes no placement for it. A
    /// boundary of more whole blocks than `view.max_block_hashes`
    /// keys nothing either, for a request that carries no more
    /// hashes than that. A holder's depth is its boundary's, so a
    /// `prefix-affinity` stage counts it only where that share of the
    /// request clears the stage's `threshold`. The settings of the classic
    /// hash index translate to a threshold of zero, which counts a holder
    /// at any boundary; a document written by hand writes `threshold: 0`
    /// for the same. No placement of the engine's record expires: the
    /// index's `max_size` bounds the record instead.
    ///
    /// A host of the in-process engine may lend its own placement map for
    /// a model in the record's place. A single request whose host names
    /// its token ids is then decided inside that map: by the ids
    /// themselves at every boundary the prompt reaches, each holder living
    /// `ttl_s`. The record is not read there.
    Hash,
}

/// A model's prefix-index settings. They are per model, never per profile,
/// so two profiles bound to one model never carry two settings.
/// Two keys matching one model resolve by specificity, see
/// [`PolicySpec::index_for`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct IndexSpec {
    pub kind: IndexKind,
    /// The seconds a placement in a lent hash map, or an unused prefix in a
    /// lent tree, stays routable: 180 under `hash` and 86400 under `tree` if
    /// left out. A tree drops it at a sweep, never at `4294967295`, and a
    /// changed value starts new trees. The engine's own record holds hashes,
    /// not prompts, and no placement of it expires.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub ttl_s: Option<u32>,
    /// The size bound of a tree index, summed over the workers: on a text
    /// host the characters of the nodes each worker stands on plus 1024 for
    /// each such node, otherwise the tokens each worker holds, so a prefix
    /// that several workers hold counts once for each of them.
    /// The crate's engine reads it for a pool whose profile reads sent
    /// prefixes: the model's record is bound to `max_size` over the block
    /// size placements, never under one. A placement is a block a worker
    /// was sent, and under a hash index a boundary a worker was sent. A
    /// lowered bound is met by sweeps, at the record's next writes and at
    /// the engine's upkeep.
    #[schemars(range(min = 1))]
    pub max_size: u64,
    /// The index's sweep cadence, in seconds. At each sweep the gateway trims
    /// each tree of a model, by itself, toward `max_size`, and writes take a
    /// tree past it until the next. At `4294967295` it starts no sweep: a tree
    /// under such an entry is held to no size and no lifetime. The engine's
    /// record keeps its bound at any cadence. Under a hash index each sweep
    /// takes the placements past `ttl_s` out of the gateway's map, and with no
    /// sweep the map is held to no size.
    #[schemars(range(min = 1))]
    pub sweep_s: u32,
    /// How a request names the worker that its own worker reads the rest of a
    /// cached prefix from. A host that names none refuses the block.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peer_reads: Option<PeerReadSpec>,
}

impl Default for IndexSpec {
    fn default() -> Self {
        Self {
            kind: IndexKind::Tree,
            ttl_s: None,
            max_size: 67_108_864,
            sweep_s: 120,
            peer_reads: None,
        }
    }
}

impl IndexSpec {
    /// [`Self::ttl_s`], or its kind's default.
    pub fn ttl_seconds(&self) -> u32 {
        self.ttl_s
            .unwrap_or_else(|| self.kind.default_ttl_seconds())
    }
}

impl IndexKind {
    /// The [`IndexSpec::ttl_s`] of an entry that states none.
    pub fn default_ttl_seconds(self) -> u32 {
        match self {
            Self::Tree => 24 * 60 * 60,
            Self::Hash => 180,
        }
    }
}

impl PolicySpec {
    /// A supplied document may state the lifetime that the settings leave to the default.
    pub(in crate::document) fn match_index_ttl_defaults(&mut self, given: &Self) {
        // The settings write no entry that is all defaults.
        if given.index.contains_key("*") {
            self.index.entry("*".to_owned()).or_default();
        }
        for (model, entry) in &mut self.index {
            if let Some(stated) = given.index.get(model) {
                if entry.ttl_seconds() == stated.ttl_seconds() {
                    entry.ttl_s = stated.ttl_s;
                }
            }
        }
    }
}

/// A request names the worker that holds the most of its prompt, of those its
/// own worker can read from. A worker takes part where it states an endpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct PeerReadSpec {
    /// `false` names no peer, so no worker streams cache events for one.
    pub enabled: bool,
    /// The fewest tokens a peer must hold past the worker's own share.
    #[schemars(range(min = 1))]
    pub min_tokens: u32,
    /// A worker label: only workers of one value of it read from each other.
    /// Absent, workers with a `pairing_protocol` read within their own protocol,
    /// and workers without one share a group.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub domain_label: Option<String>,
}

impl PeerReadSpec {
    pub(crate) const DEFAULT: Self = Self {
        enabled: true,
        min_tokens: 2048,
        domain_label: None,
    };
}

impl Default for PeerReadSpec {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// How strictly a prefill pairs with a decode on their KV-transfer
/// descriptor. A descriptor component an engine does not report is unknown.
/// A prepared-input contract is no such component and is judged in every
/// mode: two workers pair only where both state the same contract or
/// neither states one, under `off` too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
#[expect(clippy::exhaustive_enums, reason = "a caller answers every case")]
pub enum Pairing {
    /// Compare nothing of the KV handoff, as if no worker reported any of
    /// it. Two workers still do not pair where they state different
    /// prepared-input contracts, or where one alone states a contract.
    Off,
    /// A known difference in runtime, transport or KV layout refuses the
    /// pair; unknown components pair with anything.
    #[default]
    Lenient,
    /// Runtime, transport and KV layout are known on both sides and agree,
    /// and reported engine versions match.
    Strict,
}

/// When a pair's decode side is picked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum DecodePick {
    /// With the prefill, in the pair's one decision.
    #[default]
    WithPrefill,
    /// After the prefill has run, on a route that sends the decode then.
    /// The pair's first decision books the prefill alone and names the
    /// decode's targets. The host asks the decode again when the prefill
    /// has answered, and that decision reads the rows of its own instant.
    /// A route that sends both sides at once keeps the first decision's
    /// decode.
    AfterPrefill,
}

/// Bidirectional local overflow (`P↔D`) thresholds under `plans.pd-pair`.
/// Validation requires `decode_kv_ceiling_permille < decode_surge_kv_threshold_permille`
/// so both directions stay mutually exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct PdOverflowSpec {
    /// Minimum per-worker load across alive prefills for `P→D` overflow.
    #[schemars(range(min = 1))]
    pub prefill_load_threshold: u32,
    /// Maximum prompt size in tokens eligible for `P→D` local overflow.
    #[schemars(range(min = 1))]
    pub max_overflow_prompt_tokens: u32,
    /// Maximum KV usage permille (`0..=1000`) on a decode target; strictly below surge threshold.
    #[schemars(range(min = 0, max = 1000))]
    pub decode_kv_ceiling_permille: u16,
    /// Minimum KV usage permille (`1..=1000`) across alive decodes for `D→P` surge overflow.
    #[schemars(range(min = 1, max = 1000))]
    pub decode_surge_kv_threshold_permille: u16,
    /// Maximum KV usage permille (`0..=1000`) on a prefill target for `D→P` overflow.
    #[schemars(range(min = 0, max = 1000))]
    pub prefill_kv_ceiling_permille: u16,
}

impl PdOverflowSpec {
    pub(crate) const DEFAULT: Self = Self {
        prefill_load_threshold: 4,
        max_overflow_prompt_tokens: 12_288,
        decode_kv_ceiling_permille: 450,
        decode_surge_kv_threshold_permille: 680,
        prefill_kv_ceiling_permille: 650,
    };
}

impl Default for PdOverflowSpec {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The `pd-pair` plan's rules.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct PdPairPlanSpec {
    pub pairing: Pairing,
    /// When a pair's decode side is picked: `with-prefill` (the default)
    /// or `after-prefill`.
    pub decode: DecodePick,
    /// Optional bidirectional local overflow rules; absent keeps paired routing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overflow: Option<Box<PdOverflowSpec>>,
}

/// The plans' rules, by plan name.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct PlansSpec {
    #[serde(rename = "pd-pair")]
    pub pd_pair: PdPairPlanSpec,
}

/// The largest magnitude of a cost rule's parameter. A signal's value is
/// held to the same bound where its cell is written.
pub(crate) const COST_PARAMETER_LIMIT: f64 = 1e15;

/// The most one worker's limit states under a load limit, written or read from a signal: a
/// role's ceiling sums it over at most 2^32 workers, under 2^72.
pub(crate) const LOAD_LIMIT_MAX: f64 = 1e12;
/// The least, likewise: the engine sums a role's ceiling in steps under 2^-55 of it.
pub(crate) const LOAD_LIMIT_MIN: f64 = 1e-12;
const RELATIVE_MARGIN_LIMIT: f64 = 1e6;

/// One of the document's maps, each key once: a key written twice is refused
/// by name, in whatever form the document came. The map of the standard
/// library keeps the last value and says nothing, so a JSON document that
/// wrote one profile's name twice ran the second.
fn keyed_once<'de, D, V>(deserializer: D) -> Result<BTreeMap<String, V>, D::Error>
where
    D: Deserializer<'de>,
    V: Deserialize<'de>,
{
    deserializer.deserialize_map(Once(None, PhantomData))
}

/// [`keyed_once`] for `load_limits`: a list, the form before the map by
/// role, is refused in words that say how the map is written.
fn by_role<'de, D, V>(deserializer: D) -> Result<BTreeMap<String, V>, D::Error>
where
    D: Deserializer<'de>,
    V: Deserialize<'de>,
{
    deserializer.deserialize_any(Once(Some(LOAD_LIMITS_LISTED), PhantomData))
}

/// What a list of load limits is told.
pub(crate) const LOAD_LIMITS_LISTED: &str = "a map by role, not a list: each load limit stands under `single`, `prefill`, `decode` or `encode` in place of its `pool`, and writes `limit` and `metrics`";

/// The visitor of [`keyed_once`], with what a list in the map's place is told.
struct Once<V>(Option<&'static str>, PhantomData<V>);

impl<'de, V: Deserialize<'de>> Visitor<'de> for Once<V> {
    type Value = BTreeMap<String, V>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a map")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        match self.0 {
            Some(listed) => Err(de::Error::custom(listed)),
            None => Err(de::Error::invalid_type(de::Unexpected::Seq, &self)),
        }
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut read = BTreeMap::new();
        while let Some(key) = map.next_key::<String>()? {
            match read.entry(key) {
                btree_map::Entry::Vacant(place) => {
                    place.insert(map.next_value()?);
                }
                btree_map::Entry::Occupied(first) => {
                    return Err(de::Error::custom(format_args!(
                        "the key `{}` is written twice",
                        first.key()
                    )));
                }
            }
        }
        Ok(read)
    }
}

/// The size bound of a document in bytes, 128 KiB. The operator's reader
/// publishes it as `MAX_DOCUMENT_BYTES` and says what sets it. It stands
/// here because a document's type is built where no reader is.
pub(crate) const DOCUMENT_BYTES: u64 = 128 << 10;

/// The most bindings a document of the size bound writes: the shortest
/// binding a file writes takes three bytes, `{},` or an alias as `*b,`.
const BINDINGS_A_DOCUMENT: usize = DOCUMENT_BYTES as usize / 3;

/// The first block the library's own read of a list takes for bindings: a
/// mebibyte of them.
const BINDINGS_FIRST: usize = (1 << 20) / size_of::<BindingSpec>();

/// The document's bindings, read into a block of the length their list
/// states. The library's own read takes its first block and doubles it as
/// the list grows, so a long list ends in a block of up to twice its
/// length, and a binding is wide.
///
/// The first block here is the library's too, whatever length the list
/// states. In the moment that block is full, one reserve takes the rest of
/// the stated length, held to [`BINDINGS_A_DOCUMENT`]. So a stated length
/// alone takes no more than the library takes. The values a file is read
/// into state their length exactly, and their list ends in one block of
/// it. A list that ends short of that reserve gives the rest back. One
/// longer than it stated, or than the bound, grows as any list does: no
/// list is refused here for its length. A list that states no length is
/// read as the library reads it.
fn bindings_by_their_length<'de, D>(deserializer: D) -> Result<Vec<BindingSpec>, D::Error>
where
    D: Deserializer<'de>,
{
    struct Bindings;

    impl<'de> Visitor<'de> for Bindings {
        type Value = Vec<BindingSpec>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a sequence")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let stated = seq.size_hint().unwrap_or(0).min(BINDINGS_A_DOCUMENT);
            let mut read = Vec::with_capacity(stated.min(BINDINGS_FIRST));
            let mut reserved = false;
            while let Some(binding) = seq.next_element()? {
                if !reserved && read.len() == read.capacity() && read.len() < stated {
                    reserved = true;
                    read.reserve_exact(stated - read.len());
                }
                read.push(binding);
            }
            if reserved && read.len() < read.capacity() {
                read.shrink_to_fit();
            }
            Ok(read)
        }
    }

    deserializer.deserialize_seq(Bindings)
}

/// The built-in pickers a document writes with parameters: the keys the
/// reader reads into [`PickStage`].
const TYPED_PICKERS: [&str; 2] = ["best", "best-with-temperature"];

/// One profile: an ordered set of filters, weighted scorers and exactly one
/// picker.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct ProfileSpec {
    /// The hard filters, in order: each a name, or the name of a filter the
    /// catalog adds mapped to its parameters. Which workers the hard
    /// filters keep does not turn on their order; a shed's reason does: a
    /// shed names the first filter, in this order, that left nobody.
    #[serde(default)]
    pub filter: Vec<FilterSpec>,
    /// The scorers, each a name or a name with its weight and parameters.
    #[serde(default)]
    pub score: Vec<ScoreSpec>,
    /// The picker: a name, a built-in mapped to its parameters, or the name
    /// of a picker the catalog adds mapped to its parameters.
    pub pick: PickSpec,
    /// The number of milliseconds a send counts for. An unset limit keeps
    /// sends from expiring by age. A profile whose stages do not read its
    /// count of sends is refused if it sets a limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub sent_ttl_ms: Option<u32>,
    /// The least number of milliseconds between a send and the sample of a
    /// load report that ends it: a report sampled less than that long after
    /// a send leaves the send counted. Unset, a report sampled at or after
    /// a send ends it. A written zero is refused, as a zero limit is. A
    /// profile whose stages do not read its count of sends is refused if it
    /// sets a delay. The limit ends a send whatever the delay. The
    /// profiles of a document that set the same limit and the same delay
    /// read one count. A new document's count takes over the sends of the
    /// standing count under the same limit and delay, whichever profiles
    /// read that one, and the two counts share them. Where none stands
    /// under them, it takes a copy of the sends the standing counts hold,
    /// for each rank of a worker those of the count that holds the most,
    /// and counts each under its own limit and delay from there. A send
    /// that every standing count has ended is in no copy. A count starts
    /// empty where no count stands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub sent_report_delay_ms: Option<u32>,
}

impl ProfileSpec {
    /// A profile of `pick` alone: what a document that writes its picker and
    /// nothing else gives. It takes the one field a document must write.
    /// The filters and the scorers start empty and the two limits of a send
    /// unset, each as the field's own read leaves it where a document
    /// leaves it out. It checks nothing: a document's validation does. Code
    /// outside this crate starts here and assigns what it states otherwise:
    /// the record gains fields, so no literal of it builds there, and a
    /// pattern of it ends with `..`.
    #[must_use]
    pub const fn of(pick: PickSpec) -> Self {
        Self {
            filter: Vec::new(),
            score: Vec::new(),
            pick,
            sent_ttl_ms: None,
            sent_report_delay_ms: None,
        }
    }
}

/// A closed range with one or both bounds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "Bounds_for_{T}")]
#[non_exhaustive]
pub struct Bounds<T> {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<T>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<T>,
}

/// A request header among `view.headers`: present, or holding one of the
/// values.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct HeaderMatch {
    /// The header's name, lowercase, listed in `view.headers`.
    #[schemars(extend("pattern" = HEADER_NAME_PATTERN))]
    pub name: String,
    /// The values that match; empty matches the header's presence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("uniqueItems" = true))]
    pub values: Vec<String>,
}

/// What a binding matches on. Bindings are ordered; the first match wins.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct Match {
    /// The model id after aliasing: an exact id, `prefix*`, `*suffix` or
    /// `*`.
    #[schemars(extend("pattern" = MODEL_GLOB_PATTERN))]
    pub model: String,
    /// The tenant the request resolved to: an id the document lists under
    /// `tenants`. Under an SMG gateway, an id has one of four forms:
    /// `auth:<id>`, `header:<value>`, `ip:<address>` or `anonymous`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub tenant: Option<String>,
    /// The priority band the request carries, as a closed range, after its
    /// tenant cap. With `view.priority.header` and `view.priority.values`
    /// unwritten, the request header `x-smg-priority` maps `bulk` to -100,
    /// `default` to 0, `interactive` to 100 and `system` to 200.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub priority: Option<Bounds<i32>>,
    /// A request header, present or holding one of the values.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub header: Option<HeaderMatch>,
    /// The request's prompt size, as a closed range: the count of its
    /// token ids, and for a request of text alone its text's bytes over
    /// four.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<Bounds<u32>>,
    /// The request's estimated uncached tokens, as a closed range: its
    /// prompt size less the deepest prefix of the prompt that a worker of
    /// the request's list holds by the model's index of cache events. A
    /// pair's list is its prefill list. The whole prompt where the index
    /// names no worker of the list for it. The index is read as deep as a
    /// request's block hashes (`view.max_block_hashes`): what lies deeper
    /// counts as uncached. An estimate, taken once a call, ahead of the
    /// request's binding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uncached_tokens: Option<Bounds<u32>>,
}

impl Default for Match {
    fn default() -> Self {
        Self {
            model: "*".to_string(),
            tenant: None,
            priority: None,
            header: None,
            prompt_tokens: None,
            uncached_tokens: None,
        }
    }
}

impl Match {
    /// Whether the binding takes every request that its plan can serve: it
    /// names every model and states no fact of the request. Such a request
    /// is handed to no binding behind it.
    fn takes_every_request(&self) -> bool {
        // Every field by its name and no rest: a field added later does
        // not build until this test reads it.
        let Self {
            model,
            tenant,
            priority,
            header,
            prompt_tokens,
            uncached_tokens,
        } = self;
        model == "*"
            && tenant.is_none()
            && priority.is_none()
            && header.is_none()
            && prompt_tokens.is_none()
            && uncached_tokens.is_none()
    }
}

/// The default queued-request threshold, summed over an engine's ranks.
pub const OVERLOAD_WAITING_REQUESTS: u32 = 8;
pub(crate) const OVERLOAD_TOKEN_USAGE: f64 = 0.8;

/// How the binding handles an overloaded pool. The gateway uses the admission's
/// role load limits. When loading a supplied spec, it requires bindings to agree
/// on `shed_when_all_vetoed`. A standalone controller also reads `enabled`
/// to set its workers' default thresholds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct OverloadSpec {
    /// Enables the standalone controller's default thresholds. Its bindings must
    /// agree. A worker's own thresholds still apply on that controller.
    /// The gateway ignores this switch and warns once with its paths in a supplied spec.
    pub enabled: bool,
    /// Only null is accepted. Set a queue threshold with a `load.queued` limit.
    /// The field lets the validator name the path of a misplaced threshold.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub waiting_requests: Option<u32>,
    /// Only null is accepted. Set a KV usage threshold with a
    /// `load.active_kv_permille` limit. The validator names this path for a number.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub token_usage: Option<f32>,
    /// Return HTTP 503 when the overload filter excludes every usable worker.
    /// With shedding off, the binding steers instead. Under the `single` plan
    /// over regular workers, `session_key_keeps_overloaded_owner` can then
    /// keep a session on its overloaded owner even if another worker is
    /// free. If the binding has a sessions rule, it must delegate to the
    /// ring. A routable pin takes precedence. If the rule caps requests in
    /// flight, the host must count them per key, as the controller does.
    /// A rule with `inflight_cap: 65535` has no cap. With shedding on, an
    /// overloaded owner yields to the next routable pin or eligible ring
    /// member. This setting affects only the overload veto. A worker the
    /// liveness check doubts still takes a request no other worker can,
    /// unless it is overloaded too.
    pub shed_when_all_vetoed: bool,
}

impl Default for OverloadSpec {
    fn default() -> Self {
        Self {
            enabled: true,
            waiting_requests: None,
            token_usage: None,
            shed_when_all_vetoed: false,
        }
    }
}

/// Binding-level `overload.enabled` summary; controllers and followers read the
/// role-scoped [`AppliedSpec::overload_roles`] derived from it. A binding with no block says on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum OverloadSwitch {
    /// Every binding says on, or the document has no binding.
    #[default]
    On,
    /// Every binding says off.
    Off,
    /// The bindings differ. What becomes of the default then is the rule
    /// of the host that reads the word: a controller refuses the document
    /// where it is handed one, by the first binding that differs.
    Differ,
}

impl OverloadSwitch {
    /// The word `bindings` say, taken together.
    pub(super) fn of(bindings: &[BindingSpec]) -> Self {
        match (Self::differs(bindings), bindings.first().map(Self::says)) {
            (Some(_), _) => Self::Differ,
            (None, Some(false)) => Self::Off,
            (None, _) => Self::On,
        }
    }

    /// Whether `binding` says on, by its block or by the block's default.
    fn says(binding: &BindingSpec) -> bool {
        binding.overload.as_ref().is_none_or(|block| block.enabled)
    }

    /// The first of `bindings` that says another word than the first one
    /// does: its place and its word. None where they say one word. The
    /// one reading of the bindings' words: [`OverloadSwitch::Differ`] is
    /// the word of the bindings this names a place in.
    pub(crate) fn differs(bindings: &[BindingSpec]) -> Option<(usize, bool)> {
        first_that_differs(bindings, Self::says)
    }
}

/// The first binding of a document that says another shed word than the
/// first one does ([`PolicySpec::shed_word`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ShedWordDiffers {
    /// Its place among the document's bindings, counted from zero.
    pub at: usize,
    /// The shed word it says, by its block or by the block's default.
    pub word: bool,
}

/// One of the two words of an `overload` block that a host reads once for
/// its process ([`PolicySpec::overload_words`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OverloadWord {
    /// The switch ([`OverloadSpec::enabled`]).
    Enabled,
    /// The shed word ([`OverloadSpec::shed_when_all_vetoed`]).
    ShedWhenAllVetoed,
}

impl OverloadWord {
    /// The word's name, as a document spells the block's field.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Enabled => "enabled",
            Self::ShedWhenAllVetoed => "shed_when_all_vetoed",
        }
    }
}

/// The first binding of a document that says another word of its
/// `overload` block than the first one does
/// ([`PolicySpec::overload_words`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct OverloadWordDiffers {
    /// Its place among the document's bindings, counted from zero.
    pub at: usize,
    /// The word it differs on. A binding that differs on both is named by
    /// [`OverloadWord::Enabled`].
    pub field: OverloadWord,
    /// The word it says there, by its block or by the block's default.
    pub word: bool,
}

/// The first of `bindings` whose word, as `says` reads it, is another than
/// the first one's: its place and its word. None where they say one word,
/// and under no binding. The one walk of the two words of an `overload`
/// block that a host reads once for its process
/// ([`OverloadSwitch::differs`], [`PolicySpec::shed_word`]).
fn first_that_differs(
    bindings: &[BindingSpec],
    says: fn(&BindingSpec) -> bool,
) -> Option<(usize, bool)> {
    let first = says(bindings.first()?);
    let mut words = bindings.iter().map(says).enumerate();
    words.find(|&(_, word)| word != first)
}

/// The shed word `binding` says, by its block or by the block's default
/// ([`OverloadSpec::shed_when_all_vetoed`]). No binding says the default.
fn sheds(binding: Option<&BindingSpec>) -> bool {
    let block = binding.and_then(|binding| binding.overload.as_ref());
    block.map_or_else(
        || OverloadSpec::default().shed_when_all_vetoed,
        |block| block.shed_when_all_vetoed,
    )
}

/// How a session key seen for the first time picks its worker. Under the
/// `manual` picker the same assignment places a request with no key, which
/// is not pinned, and a `manual` profile bound with no sessions rule places
/// every request by `min_load`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Assignment {
    /// A random worker.
    Random,
    /// The worker with the fewest running requests.
    MinLoad,
    /// The worker with the fewest active keys.
    MinGroup,
    /// The profile's own pick, then pinned. The `manual` picker, having no
    /// profile to delegate to, takes `min_load`.
    #[default]
    Delegate,
}

/// Which of a key's two pins leads once both are routable again: the first
/// worker the key was placed on (the manual policy's order) or the latest
/// one it was dispatched to (the sticky override's under `delegate`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Recovery {
    #[default]
    Original,
    Latest,
}

/// Whether a request a sessions rule placed alone is the profile's own: a
/// pin of the request's key followed, or the rule's own assignment. No
/// stage of the profile placed such a request. A single request is such a
/// request, and so is a side of a pair, each side by its own decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RulePlaced {
    /// The profile's own: its stages hear the request's issue and its
    /// dispatch, it counts among the profile's sends, and its prompt is
    /// recorded as behind any pick.
    #[default]
    Told,
    /// Kept from the profile, as a gateway's sticky map keeps a request it
    /// places from the gateway's policy.
    Untold,
}

/// A sticky rule, written under a name in the document's `sessions` block:
/// a keyed request of a binding that names the rule stays on the worker its
/// key was first placed on. The key comes from `view.routing_key`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct SessionsSpec {
    /// How long an idle key stays pinned, in seconds, before the rule's
    /// next sweep forgets it; above zero (default 14400), `4294967295` for
    /// ever.
    #[serde(default = "default_ttl_s")]
    #[schemars(range(min = 1))]
    pub ttl_s: u32,
    /// The sweep cadence of idle keys, in seconds: a key idle for `ttl_s`
    /// is forgotten at the next sweep, and one used again ahead of it stays
    /// pinned. Above zero (default 120), `4294967295` for never, allowed
    /// under a `ttl_s` for ever alone.
    #[serde(default = "default_sweep_s")]
    #[schemars(range(min = 1))]
    pub sweep_s: u32,
    /// How a first-seen key picks its worker (default `delegate`); under
    /// the `manual` picker, a request with no key as well.
    #[serde(default)]
    pub assignment: Assignment,
    /// How many requests of one key a worker carries before the next is
    /// placed again; above zero (default 2), `65535` for no cap. At the cap
    /// the stages place the request over every usable worker, and the pin
    /// moves only to another worker under the cap.
    #[serde(default = "default_inflight_cap")]
    #[schemars(range(min = 1))]
    pub inflight_cap: u16,
    /// Whether a request that brings no key is issued a session id
    /// (default false). The id is the request's key. The request that
    /// brings it back, in a header the binding reads its key from, follows
    /// the pin. The word runs in a host that issues ids, and any other
    /// refuses it. It is refused too where no header of the key takes an
    /// id's 32 bytes, and beside a `ttl_s` of `4294967295`: the pin of an
    /// id that never comes back would never leave.
    #[serde(default)]
    pub issue_session_id: bool,
    /// Which pin leads once both of a key's pins are routable (default
    /// `original`).
    #[serde(default)]
    pub recovery: Recovery,
    /// Whether a request this rule placed alone is the profile's own
    /// (default `told`). Under `untold` no stage hears that request's
    /// issue or its dispatch, it is none of the profile's sends, and
    /// nothing takes its prompt: not the engine's record of sent
    /// prefixes, not a lent tree, not a lent placement map. The
    /// session table still hears its dispatch,
    /// and the stages its completion and its release. Under the `pd-pair`
    /// plan each side of a pair follows the word on its own: a side the
    /// rule placed alone is kept from that side's profile, beside a side
    /// the stages placed, which is told. A controller keeps the word on
    /// the lease it files, a single request's and each side's of a pair,
    /// and tells such a request off its file by it all the same.
    #[serde(default, skip_serializing_if = "is_default")]
    pub rule_placed: RulePlaced,
    /// The sides of a pair the rule covers: `prefill` or `decode`, or both,
    /// each named once. Left out, the rule covers both sides. Stated under
    /// the `pd-pair` plan, and under `epd` for the plan's pair.
    ///
    /// A side the rule does not name is its profile's alone. The rule reads,
    /// claims and writes no pin of that side's session. A side whose picker
    /// leaves the placement to the rule is not left out. A gateway leaves a
    /// role out of its sticky override where the role's policy keeps a
    /// routing key's handling to itself, as its `manual` and its
    /// `consistent_hashing` do.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        length(min = 1, max = 2),
        extend("uniqueItems" = true),
        extend("items" = { "type": "string", "enum": ["prefill", "decode"] })
    )]
    pub sides: Option<Vec<String>>,
}

fn default_ttl_s() -> u32 {
    14_400
}

fn default_sweep_s() -> u32 {
    120
}

fn default_inflight_cap() -> u16 {
    2
}

/// Where a spec's requests take their routing key from, written once under
/// `view.routing_key`: the sources a host reads in order, and the first
/// that holds a value is the key. A ring places by the key and a sessions
/// rule pins it. In a gateway's own process a ring's prefix form places by
/// a header's key alone. No value enters a view, so the list is not held
/// to `view.headers`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct RoutingKeySpec {
    /// The sources, read in order: one to eight, each named once, with up
    /// to four client sources and one target source beside them.
    #[schemars(length(min = 1, max = 13))]
    #[schemars(extend("uniqueItems" = true))]
    pub sources: Vec<KeySourceSpec>,
    /// Take the turn and retry suffixes off a key, so every turn of a
    /// conversation shares one (`conv_t2_r1` keys as `conv`); default
    /// false.
    #[serde(default, skip_serializing_if = "is_default")]
    pub strip_lineage: bool,
}

impl RoutingKeySpec {
    /// A routing key read from `sources` alone: what a document that writes
    /// its sources and nothing else gives. It takes the one field a document
    /// must write. `strip_lineage` starts false, as the field's own read
    /// leaves it where a document leaves it out. It checks nothing: a
    /// document's validation does. Code outside this crate starts here and
    /// assigns what it states otherwise: the record gains fields, so no
    /// literal of it builds there, and a pattern of it ends with `..`.
    #[must_use]
    pub const fn of(sources: Vec<KeySourceSpec>) -> Self {
        Self {
            sources,
            strip_lineage: false,
        }
    }
}

/// One source of a routing key: exactly one of `header` and `rid`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct KeySourceSpec {
    /// A request header, lowercase. A credential header is refused, as on
    /// `view.headers`; `cookie` is not. A key from a header `view.headers`
    /// does not list leaves as its fingerprint alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(extend("pattern" = HEADER_NAME_PATTERN))]
    pub header: Option<String>,
    /// The request's own id, the `rid` of its body: `true` names it. Under
    /// a ring's prefix form (`prefix_tokens`) its key names the session
    /// alone: a sessions rule pins it, and the ring places the request by
    /// its prompt. The plain ring places by it, and so does a controller's
    /// prefix ring where its host's frame does not say the id handed it.
    #[serde(skip_serializing_if = "is_default")]
    pub rid: bool,
    /// The most bytes of a value this source hands, 8192 at most (default
    /// 128). A longer value is passed over and the next source is read. A
    /// header is measured as sent, and the request's own id after the
    /// block's `strip_lineage` took its suffixes off.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 8192))]
    pub max_bytes: Option<u32>,
    /// A source that tells one client from another, not one session: a
    /// header a proxy or a browser sets. Its key places a request that
    /// carries no session key on a ring. It lifts no overload veto, pins
    /// no session and is counted under no key. Of the block's client
    /// sources, the first whose header a request carries is the one read,
    /// and a value it cannot hand ends the read. The value is read whole
    /// and leaves as its fingerprint alone, so `rid` and `max_bytes` are
    /// refused beside it. A header may be named both ways: capped as a
    /// session's source, and whole as a client's where that read handed no
    /// key. Default false.
    #[serde(skip_serializing_if = "is_default")]
    pub client: bool,
    /// A source that names the one worker the request goes to, and hands
    /// no key. The header's value is a number that counts, from 0 and in
    /// the order of the request's list of workers, the workers that can
    /// take the request when it arrives: so a number names another worker
    /// while one ahead of it is down. A request that names a worker by it
    /// goes to that worker and to no other. Where the value is no number, or
    /// fewer workers can take the request, it is shed under
    /// `target-worker`. Where no worker at all can take it, it is placed
    /// as a request that names none: a single request then carries no
    /// key, and a pair keeps its own. A header that is absent, empty or
    /// not text names no worker. One entry a block,
    /// beside the eight and never without one of them: a header alone,
    /// so `rid`, `max_bytes` and `client` are refused beside it. It is
    /// read for a request a program places in process, where the profile
    /// that decides it scores by `consistent-hash` with no
    /// `prefix_tokens`: a single request, and a pair under the `pd-pair`
    /// plan on each side whose profile scores so. Under any other
    /// profile the header is carried for nothing. A pair's
    /// prefill is counted among the prefills that have a decode to pair
    /// with. Its decode is counted among the partners of its prefill: the
    /// one the request names, or the one the prefill's own profile picks.
    /// A request under the `epd` plan names the workers of its pair so,
    /// on each side that scores so, and no encoder. Where its decode's
    /// side alone scores so, a request that carries an item or needs a
    /// decode that takes images goes to the decode at its number, behind
    /// the prefill its profile picks.
    /// Default false.
    #[serde(skip_serializing_if = "is_default")]
    pub target: bool,
}

/// A second profile deciding a share of the binding's requests, the
/// deciding profile named in the decision's trace. Exactly one of
/// `percent`, `tenants` and `header` chooses the share. Its profile is
/// named as its binding's own is: by one name under the `single` plan, and
/// by side under a plan of several sides. This build decides the canary of
/// a binding of one profile, and a `pd-pair` binding's in a host's own
/// process, and refuses every other canary by its path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct CanarySpec {
    /// The profile deciding the canary's share, written as the binding's
    /// own `profile` is: one name under the `single` plan, and a map by
    /// side under a plan of several sides. A side the map leaves out is
    /// decided by the binding's profile for that side.
    pub profile: ProfileNames,
    /// A share in a hundred, 1 to 100: of the binding's routing keys, and
    /// of its requests that carry none. A key's requests all fall on one
    /// side while the share stands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 100))]
    pub percent: Option<u8>,
    /// The tenants whose requests the canary decides, each listed under
    /// `tenants`. A host that states no request's tenant refuses the field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(inner(length(min = 1)), extend("uniqueItems" = true))]
    pub tenants: Vec<String>,
    /// A request header that selects the canary: a header of the view's
    /// list, carried with one of the values, or carried at all where no
    /// value is named.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<HeaderMatch>,
}

/// Whether a request may name the profile that decides it, in place of the
/// binding's own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Override {
    /// A request that names a profile of the document is decided by it:
    /// on both sides of a pair, whose encode side stays the binding's.
    Allowed,
    /// The binding's profile decides every request: a name is ignored.
    #[default]
    Locked,
}

/// The most admissions a document lists.
pub const MAX_ADMISSIONS: usize = 16;

/// The most load limits an admission keeps.
pub(crate) const MAX_ADMISSION_LOAD_LIMITS: usize = 6;

/// The longest wait an admission may promise a ticket, in milliseconds:
/// under one hour.
const MAX_ADMISSION_WAIT_MS: u32 = 3_599_999;

/// The most limits an admission lists. The engine's word of a request's
/// charge names each limit of a list in one bit of four.
pub(crate) const MAX_ADMISSION_LIMITS: usize = 4;

/// The most queues an admission's scheduler lists.
const MAX_ADMISSION_QUEUES: usize = 8;

/// A word that left the layout, as a document still writes it: a scalar
/// by its text, a list by the count of its entries, a map by its fields.
/// The field that keeps one stands for one release, only so that such a
/// document is refused by the word's old path in a sentence that names
/// its new place. Its schema is `null` alone, and a spec that validates
/// never writes it. A spec that does write it is printed with the word,
/// as its text, so that it is refused wherever it is read again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Written(pub(crate) String);

impl Serialize for Written {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for Written {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct AsWritten;

        impl<'de> Visitor<'de> for AsWritten {
            type Value = Written;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a value")
            }

            fn visit_bool<E: de::Error>(self, value: bool) -> Result<Self::Value, E> {
                Ok(Written(value.to_string()))
            }

            fn visit_i64<E: de::Error>(self, value: i64) -> Result<Self::Value, E> {
                Ok(Written(value.to_string()))
            }

            fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
                Ok(Written(value.to_string()))
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> Result<Self::Value, E> {
                Ok(Written(value.to_string()))
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(Written(value.to_owned()))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(Written("null".to_owned()))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut count = 0_usize;
                while seq.next_element::<de::IgnoredAny>()?.is_some() {
                    count += 1;
                }
                let entries = if count == 1 { "entry" } else { "entries" };
                Ok(Written(format!("{count} {entries}")))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut fields = Vec::new();
                while let Some((Written(name), Written(value))) = map.next_entry()? {
                    fields.push(format!("{name}: {value}"));
                }
                if fields.is_empty() {
                    return Ok(Written("{}".to_owned()));
                }
                Ok(Written(format!("{{ {} }}", fields.join(", "))))
            }
        }

        deserializer.deserialize_any(AsWritten)
    }
}

/// How a rate limit treats a request over its budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum AdmissionMode {
    /// The limit judges each request and counts what it would refuse.
    #[default]
    CountOnly,
    /// The limit also refuses.
    Enforce,
}

/// One metric of a load limit: one value of a worker, and what one unit of
/// it counts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct LoadLimitMetric {
    /// The value's name: a field of a worker's load report (`load.`), a
    /// count of the engine's own sends (`sent.`), a signal the document
    /// declares (`signal.<name>`), or `request.prompt_tokens` / `request.max_output_tokens`.
    /// A load limit of the `single` or `prefill` role takes `candidate.in_flight`
    /// (every worker load guard the host holds on that worker, under a host
    /// that says `counting_worker_load`). `single` also takes
    /// `sent.uncached_tokens` (a send counts at the prompt left to prefill,
    /// and a request at its estimate of that). `prefill` and `decode` take
    /// `sent.uncached_tokens` where `pd-pair` and `epd` bindings alone name
    /// its admission. A decode worker prefills nothing, so
    /// `sent.uncached_tokens` reads whole tokens in that role.
    pub name: String,
    /// What one unit of the value counts: a number above zero, at most
    /// 1e15 (default 1).
    #[serde(
        default = "LoadLimitMetric::one",
        skip_serializing_if = "LoadLimitMetric::counts_one"
    )]
    #[schemars(extend("exclusiveMinimum" = 0, "maximum" = COST_PARAMETER_LIMIT))]
    pub multiplier: f64,
}

impl LoadLimitMetric {
    const fn one() -> f64 {
        1.0
    }

    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "the signature serde's `skip_serializing_if` calls"
    )]
    fn counts_one(multiplier: &f64) -> bool {
        multiplier.to_bits() == Self::one().to_bits()
    }
}

/// The schema of a load limit's `limit`.
enum CapacityOrWindow {}

impl JsonSchema for CapacityOrWindow {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        "CapacityOrWindow".into()
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let mut capacity = generator.subschema_for::<Capacity>();
        capacity.insert("minimum".to_owned(), LOAD_LIMIT_MIN.into());
        capacity.insert("maximum".to_owned(), LOAD_LIMIT_MAX.into());
        json_schema!({
            "anyOf": [
                capacity,
                { "const": AdmissionLoadLimit::RUNNING_WINDOW }
            ]
        })
    }
}

/// Marks `name` required in an object schema, dropping any `"default"` that
/// `#[serde(default)]` emitted on it. Used where serde keeps a default so
/// validation can refuse a missing key by path.
fn require_property(schema: &mut Schema, name: &str) {
    if let Some(property) = schema
        .get_mut("properties")
        .and_then(|properties| properties.get_mut(name))
        .and_then(serde_json::Value::as_object_mut)
    {
        property.remove("default");
    }
    if let Some(required) = schema
        .get_mut("required")
        .and_then(serde_json::Value::as_array_mut)
    {
        required.push(name.into());
    } else {
        schema.insert("required".to_owned(), serde_json::json!([name]));
    }
}

/// A load limit's schema writes `metrics` as required: the reader takes a
/// load limit without it only to refuse its old words by path.
fn metrics_required(schema: &mut Schema) {
    require_property(schema, "metrics");
}

/// A scheduler's schema writes `queues` as required: the reader takes an
/// omitted list as empty so the validator refuses it by path.
fn queues_required(schema: &mut Schema) {
    require_property(schema, "queues");
}

/// A binding's schema writes `profile` as required: struct-level
/// `#[serde(default)]` lets the validator refuse a missing profile by path.
fn profile_required(schema: &mut Schema) {
    require_property(schema, "profile");
}

/// A load limit applies separately to each worker of a role. Its load is the sum of its
/// metrics times their multipliers. It is overloaded when the load reaches its ceiling,
/// the limit less headroom. It has capacity again below that ceiling and at or below
/// `reopen_at_percent` of it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = metrics_required)]
#[non_exhaustive]
pub struct AdmissionLoadLimit {
    /// Each worker's limit in metric units. Use a number from 1e-12 to 1e12, a declared
    /// `signal.<name>` (positive values are clamped to that range), or `load.max_running`.
    /// The running window comes from the latest report or the registration label.
    /// A worker with neither has capacity under this limit. The engine warns once and
    /// counts it in `smg_policy_admission_load_limit_workers_without_window`. Required.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "CapacityOrWindow")]
    pub limit: Option<Capacity>,
    /// What is measured against the limit: one metric or more, summed as
    /// `has-room` sums its values, whatever the order of the list. Only
    /// `candidate.in_flight` of a candidate and `request.prompt_tokens` or
    /// `request.max_output_tokens` of a request are read, and no value is
    /// named twice.
    #[serde(default = "AdmissionLoadLimit::no_metrics")]
    #[schemars(extend("minItems" = 1))]
    pub metrics: Vec<LoadLimitMetric>,
    /// An overloaded worker reopens below its ceiling and at or below this percentage
    /// of it. A whole number from 1 to 100 (default 90).
    #[serde(
        default = "AdmissionLoadLimit::default_reopen",
        skip_serializing_if = "AdmissionLoadLimit::reopens_by_default"
    )]
    #[schemars(extend("minimum" = 1, "maximum" = 100, "multipleOf" = 1, "default" = 90))]
    pub reopen_at_percent: f64,
    /// The percentage kept free on each worker, a whole number from 0 to 99.
    #[serde(default, skip_serializing_if = "is_default")]
    #[schemars(extend("minimum" = 0, "maximum" = 99, "multipleOf" = 1))]
    pub headroom_percent: f64,
    /// The word left the layout: a load limit stands under its role's key. A load limit that
    /// still writes it is refused by this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) pool: Option<Written>,
    /// The word left the layout: it is written `metrics`. A load limit that still writes it is
    /// refused by this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) used: Option<Written>,
    /// The word left the layout: it is written `limit`. A load limit that still writes it is
    /// refused by this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) capacity_per_worker: Option<Written>,
    /// The word left the layout: it is written `limit`. A load limit that still writes it is
    /// refused by this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) capacity: Option<Written>,
    /// The word left the layout: it is written `headroom_percent`. A load limit that still
    /// writes it is refused by this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) headroom: Option<Written>,
    /// The word left the layout: it is written `reopen_at_percent`. A load limit that still
    /// writes it is refused by this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) reopen: Option<Written>,
}

impl AdmissionLoadLimit {
    /// The percent of its ceiling at which an overloaded worker has
    /// capacity again where the document writes none.
    const REOPEN_AT_PERCENT: f64 = 90.0;

    /// A flag's threshold keeps no headroom and uses the default reopen mark.
    pub(crate) fn for_threshold(name: &str, limit: f64) -> Self {
        Self {
            limit: Some(Capacity::Fixed(limit)),
            metrics: vec![LoadLimitMetric {
                name: name.to_owned(),
                multiplier: LoadLimitMetric::one(),
            }],
            reopen_at_percent: Self::REOPEN_AT_PERCENT,
            headroom_percent: 0.0,
            pool: None,
            used: None,
            capacity_per_worker: None,
            capacity: None,
            headroom: None,
            reopen: None,
        }
    }

    /// The one name of a load limit's metrics that no stage's rule takes:
    /// the prompt tokens of the role's sends that their workers still have
    /// to prefill. A send counts at its tokens less what its decision says
    /// its worker holds, never under the mean prefill of the profile that
    /// the role's first binding names and never over the whole prompt. A
    /// request of a held band is sized by the same rule, against the
    /// deepest holding its decision is named.
    pub(crate) const UNCACHED_TOKENS: &'static str = "sent.uncached_tokens";

    /// The requests in flight on a worker, as the host counts them on the
    /// worker object (`Worker::load`): one of a load limit's own metrics,
    /// read in the `single` and `prefill` roles under a host that says it counts
    /// worker load (`StageRegistry::counting_worker_load`). Unlike
    /// `sent.requests`, a load report does not clear it: each request
    /// counts from its guard's creation until that guard drops.
    pub(crate) const IN_FLIGHT: &'static str = "candidate.in_flight";

    /// The worker's own running window, as a load limit's `limit`.
    pub(crate) const RUNNING_WINDOW: &'static str = "load.max_running";

    pub(crate) const REQUEST_PROMPT_TOKENS: &'static str = "request.prompt_tokens";

    pub(crate) const REQUEST_MAX_OUTPUT_TOKENS: &'static str = "request.max_output_tokens";

    const fn default_reopen() -> f64 {
        Self::REOPEN_AT_PERCENT
    }

    /// None, so a load limit in the old words reaches the validator's refusal.
    const fn no_metrics() -> Vec<LoadLimitMetric> {
        Vec::new()
    }

    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "the signature serde's `skip_serializing_if` calls"
    )]
    fn reopens_by_default(percent: &f64) -> bool {
        percent.to_bits() == Self::REOPEN_AT_PERCENT.to_bits()
    }
}

/// One limit of an admission's `rate_limits`: a budget for a minute, in
/// requests, in tokens, in the tokens of one kind, or in several of them.
/// The validator holds its shape. The engine over worker lists runs a
/// limit of an admission that is on: it counts each request, and refuses
/// one over a budget in `enforce`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = rate_limit::scope_keys)]
#[non_exhaustive]
pub struct AdmissionRateLimit {
    /// Use `shared: false` for `tenant` and `shared: true` for `admission`.
    #[serde(
        default,
        rename(serialize = "shared"),
        serialize_with = "rate_limit::write_shared",
        skip_serializing_if = "is_default"
    )]
    #[schemars(extend("deprecated" = true))]
    pub by: RateLimitBy,
    /// The budget in requests a minute: from 1 to 4294967295. Left out,
    /// requests have no budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "rate_limit::RateLimitAmount")]
    pub requests_per_minute: Option<u32>,
    /// The budget in tokens a minute, of every kind together: from 1 to
    /// 4294967295. Left out, tokens have no budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "rate_limit::RateLimitAmount")]
    pub tokens_per_minute: Option<u32>,
    /// The budget in uncached input tokens a minute, the part of a prompt
    /// that its worker computes: from 1 to 4294967295. Left out, that
    /// kind has no budget of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "rate_limit::RateLimitAmount")]
    pub uncached_tokens_per_minute: Option<u32>,
    /// The budget in cached input tokens a minute, the part of a prompt
    /// that its worker takes from a cache: from 1 to 4294967295. Left
    /// out, that kind has no budget of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "rate_limit::RateLimitAmount")]
    pub cached_tokens_per_minute: Option<u32>,
    /// The budget in output tokens a minute, the tokens of an answer:
    /// from 1 to 4294967295. Left out, that kind has no budget of its
    /// own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "rate_limit::RateLimitAmount")]
    pub output_tokens_per_minute: Option<u32>,
    /// The budget in input tokens a minute, the whole prompt, cached or
    /// not: from 1 to 4294967295. Left out, that kind has no budget of its
    /// own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "rate_limit::RateLimitAmount")]
    pub input_tokens_per_minute: Option<u32>,
    /// The seconds of its rate that each budget's bucket holds: from 1 to
    /// 60 (default 60, a whole minute's amount). A wave of requests behind
    /// a quiet spell passes that part of a minute's amount and no more.
    /// A request that asks more than the bucket holds, and no more than a
    /// whole minute's amount, passes a full bucket.
    #[serde(
        default = "AdmissionRateLimit::default_burst",
        skip_serializing_if = "AdmissionRateLimit::bursts_by_default"
    )]
    #[schemars(extend("minimum" = 1, "maximum" = AdmissionRateLimit::MOST_BURST_SECONDS))]
    pub burst_s: u32,
    /// Whether the limit refuses a request over its budget, or judges and
    /// counts alone (default `count-only`).
    #[serde(default, skip_serializing_if = "is_default")]
    pub mode: AdmissionMode,
    /// Named tenants' own amounts, by tenant id: an entry's amount where it
    /// states one, and the limit's own where it states none. An entry states
    /// only amounts that the limit states. Each id is listed under the
    /// document's `tenants`. None under `shared: true`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    #[schemars(extend(
        "maxProperties" = MAX_TENANTS,
        "propertyNames" = { "minLength": 1, "not": { "const": EVERY_OTHER_TENANT } }
    ))]
    pub tenants: BTreeMap<String, TenantRateLimit>,
    /// How a request over a budget of the limit is answered: the status,
    /// 429 where none is written, and the headers added to the answer.
    /// The limits in `enforce` of one admission that state one amount
    /// answer alike: a refusal is answered by the amount it names.
    #[serde(default, skip_serializing_if = "is_default")]
    pub refusal: RefusalSpec,
}

impl AdmissionRateLimit {
    /// The word of a limit's seconds of burst, as a document writes it and
    /// a refusal names it.
    pub(crate) const BURST_SECONDS: &'static str = "burst_s";

    /// The most seconds of burst a limit states: a whole minute's amount.
    pub(crate) const MOST_BURST_SECONDS: u32 = 60;

    /// The seconds of burst of a limit that states none: the most, so each
    /// of its buckets holds a whole minute's amount.
    const BURST_SECONDS_UNSTATED: u32 = Self::MOST_BURST_SECONDS;

    const fn default_burst() -> u32 {
        Self::BURST_SECONDS_UNSTATED
    }

    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "the signature serde's `skip_serializing_if` calls"
    )]
    const fn bursts_by_default(seconds: &u32) -> bool {
        *seconds == Self::BURST_SECONDS_UNSTATED
    }

    /// The limit's six amounts by their names, in the order a refusal
    /// names them: the requests, the tokens of every kind together, then
    /// the output's, the uncached input's, the cached input's and the
    /// whole input's.
    pub(crate) const fn amounts(&self) -> [(&'static str, Option<u32>); 6] {
        [
            ("requests_per_minute", self.requests_per_minute),
            ("tokens_per_minute", self.tokens_per_minute),
            ("output_tokens_per_minute", self.output_tokens_per_minute),
            (
                "uncached_tokens_per_minute",
                self.uncached_tokens_per_minute,
            ),
            ("cached_tokens_per_minute", self.cached_tokens_per_minute),
            ("input_tokens_per_minute", self.input_tokens_per_minute),
        ]
    }

    /// Whether the limit states an amount of tokens: of every kind
    /// together, or of one kind.
    pub(crate) fn counts_tokens(&self) -> bool {
        let mut of_tokens = self.amounts().into_iter().skip(1);
        of_tokens.any(|(_, amount)| amount.is_some())
    }
}

/// Higher queues go first unless a ticket has starved. Under every order but `fifo`, a ticket
/// stops being passed once it waited half of `timeout_ms`, rounded up to a whole millisecond.
/// Within a queue, `first-fit` and `best-fit` require a ticket to fit one worker in each required role.
/// That worker must have room under each limit that counts sends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum QueueOrder {
    /// The earliest ticket goes, and no ticket passes it.
    #[default]
    Fifo,
    /// The earliest of the queue's first 32 tickets whose part fits goes.
    FirstFit,
    /// Of the candidates in the first 32 tickets, choose the one leaving the least room on
    /// the tightest load limit. Ties go to the earliest.
    BestFit,
    /// Take the smallest of the queue's 32 smallest tickets, by tokens left to prefill
    /// where a load limit counts them, otherwise by prompt tokens. Ties go to the earliest.
    SmallestFirst,
    /// Take the next tenant's earliest ticket. Requests without a tenant share a turn
    /// in the ring.
    TenantFair,
}

/// How far an eviction reaches into the placed requests of one queue of an
/// admission's scheduler, as that queue states it (`preemptible`). The
/// queue whose requests evict states `can_preempt`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum QueuePreemptible {
    /// No request of the queue is evicted.
    #[default]
    Never,
    /// A request may be evicted only before its first response byte.
    /// An embedded host can resume it at the front of its queue.
    BeforeFirstByte,
    /// As under `before_first_byte`, but a host that keeps watching for
    /// eviction can also end a stream with an error after its first byte.
    /// The SMG gateway treats this as `before_first_byte`.
    Always,
}

/// One queue of an admission's scheduler: the tickets of one priority and every
/// number under it down to the next queue, and the `limit_percent` of each load
/// limit they may fill. Priority picks the queue and plays no part inside it:
/// `order` picks the next ticket. Stating `size` and `timeout_ms` alone reads
/// every load limit whole, does not age, and is `fifo`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct AdmissionQueue {
    /// The queue's priority: one value, which no other queue of the
    /// scheduler states. The queue holds that priority and every number
    /// under it, down to the next queue: a number that is no queue's own
    /// goes to the queue above it, and a number over the highest queue is
    /// never held. Left out, on one queue at most, the queue is the top one
    /// and holds every number above the others: alone, every priority. With
    /// `view.priority.header` and `view.priority.values` unwritten, the
    /// request header `x-smg-priority` maps `bulk` to -100, `default` to 0,
    /// `interactive` to 100 and `system` to 200.
    #[serde(
        default,
        deserialize_with = "one_priority",
        skip_serializing_if = "Option::is_none"
    )]
    pub priority: Option<i32>,
    /// The most tickets of the queue's bands in one host: from 1 to 65535,
    /// and at most the scheduler's `size` where that is written. A queue
    /// that leaves it out is refused.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "u16", extend("minimum" = 1))]
    pub size: Option<u16>,
    /// The longest a ticket of the queue's bands waits, from its issue, in
    /// milliseconds: from 1 to 3599999. A queue that leaves it out is
    /// refused.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "u32", extend("minimum" = 1, "maximum" = MAX_ADMISSION_WAIT_MS))]
    pub timeout_ms: Option<u32>,
    /// The queue's own ceiling: the percent of each worker's ceiling under
    /// which requests of this queue pass, except for a starved ticket. Whole
    /// number from 1 to 100 (default 100), at most the queue above it.
    #[serde(
        default = "AdmissionQueue::whole_limit",
        skip_serializing_if = "AdmissionQueue::reads_the_whole_limit"
    )]
    #[schemars(extend("minimum" = 1, "maximum" = 100))]
    pub limit_percent: u8,
    /// After this many milliseconds, at most one ticket per interval goes ahead of higher
    /// bands when a worker has room. It can use the worker's whole ceiling,
    /// ignoring `limit_percent`. From 1 to under the queue's `timeout_ms`; optional on every order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("minimum" = 1, "maximum" = MAX_ADMISSION_WAIT_MS - 1))]
    pub starvation_threshold_ms: Option<u32>,
    /// The order of the queue's waiting tickets: `fifo`, `first-fit`, `best-fit`,
    /// `smallest-first` or `tenant-fair`. Left out, it is `fifo`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<QueueOrder>,
    /// Whether a request of the queue's bands that would wait may evict one
    /// placed request of a lower queue (default `false`). The lower queue
    /// says how far that reaches (`preemptible`). Written `true` only where
    /// a queue under it states a `preemptible` other than `never`: with
    /// none there, nobody could be evicted.
    #[serde(default, skip_serializing_if = "is_default")]
    pub can_preempt: bool,
    /// When a higher queue may evict this queue's placed requests.
    /// `never` (the default) protects every request. Under `before_first_byte`
    /// or `always`, an embedded host can stop a request evicted before its
    /// first response byte and put it back at the front of this queue.
    /// A request put back cannot be evicted again. Under `always`, a host
    /// that keeps watching for eviction can also end a stream with an error
    /// after its first byte.
    /// The standalone SMG gateway and the controller both treat `always`
    /// as `before_first_byte`. On eviction before the first byte, a standalone
    /// gateway re-queues via `put_back` on a `single` binding over gRPC (when
    /// accepted and not carrying a client `rid`); other paths return HTTP 503.
    /// Enabling eviction in a bound admission without a higher queue that
    /// sets `can_preempt: true` gives a startup warning. The spec still loads.
    #[serde(default, skip_serializing_if = "is_default")]
    pub preemptible: QueuePreemptible,
    /// Removed: a queue states its own ceiling as `limit_percent`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) reserved_share: Option<Written>,
}

impl AdmissionQueue {
    pub(crate) const LIMIT_PERCENT: &'static str = "limit_percent";

    pub(crate) const WHOLE_LIMIT: u8 = 100;

    const fn whole_limit() -> u8 {
        Self::WHOLE_LIMIT
    }

    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "the signature serde's `skip_serializing_if` calls"
    )]
    const fn reads_the_whole_limit(percent: &u8) -> bool {
        *percent == Self::WHOLE_LIMIT
    }
}

/// What a queue's `priority` takes, as its read says where it refuses.
const ONE_PRIORITY: &str = "one priority, as `priority: -1`, and no range: a queue holds its priority and every number under it, down to the next queue";

/// What a queue holds, and how a top queue with no ceiling is written.
const HOLDS: &str = "a queue holds its priority and every number under it, down to the next queue";
const OPEN_TOP: &str = "a top queue with no ceiling leaves `priority` out, and holds every number above the other queues";
const NO_MIN: &str =
    "the lowest queue holds every number under its own, so a `min` has no replacement";

/// Reads a queue's `priority`: one whole number, or none.
fn one_priority<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<i32>, D::Error> {
    struct OnePriority;

    impl<'de> Visitor<'de> for OnePriority {
        type Value = Option<i32>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(ONE_PRIORITY)
        }

        fn visit_i64<E: de::Error>(self, number: i64) -> Result<Self::Value, E> {
            let refused = |_| E::invalid_value(de::Unexpected::Signed(number), &self);
            i32::try_from(number).map(Some).map_err(refused)
        }

        fn visit_u64<E: de::Error>(self, number: u64) -> Result<Self::Value, E> {
            let refused = |_| E::invalid_value(de::Unexpected::Unsigned(number), &self);
            i32::try_from(number).map(Some).map_err(refused)
        }

        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D: Deserializer<'de>>(self, written: D) -> Result<Self::Value, D::Error> {
            written.deserialize_any(self)
        }

        fn visit_map<A: MapAccess<'de>>(self, range: A) -> Result<Self::Value, A::Error> {
            let range = Bounds::<i32>::deserialize(de::value::MapAccessDeserializer::new(range))?;
            let form = match range.max {
                Some(max) => format!("one priority, as `priority: {max}`, and no range: {HOLDS}"),
                None => format!("one priority and no range: {OPEN_TOP}"),
            };
            Err(de::Error::custom(match range.min {
                Some(_) => format!("{form}; {NO_MIN}"),
                None => form,
            }))
        }
    }

    deserializer.deserialize_option(OnePriority)
}

/// A scheduler sets the queues, their combined size and the retry hint.
/// Only a limit that counts sends can hold a request. A request outside
/// the queues' priority bands never waits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = queues_required)]
#[non_exhaustive]
pub struct AdmissionScheduler {
    /// The range a refusal's retry hint is drawn from, in seconds: `min`
    /// and `max`, each from 1 to 65535, `min` at or under `max`. A
    /// scheduler that leaves it out is refused.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Bounds<u16>")]
    pub retry_after_s: Option<Bounds<u16>>,
    /// The most tickets the admission holds in one host, over all its
    /// queues: from 1 to 65535. Left out, it is the sum of the queues'
    /// sizes, which is then 65535 at the most. Written, it bounds each
    /// queue's `size`, and the sizes may sum over it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("minimum" = 1))]
    pub size: Option<u16>,
    /// The queues: from 1 to 8. Among them the list's order says nothing:
    /// the queue of the higher priority goes first, but for a starved
    /// ticket.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("minItems" = 1, "maxItems" = MAX_ADMISSION_QUEUES))]
    pub queues: Vec<AdmissionQueue>,
    /// How a request is answered that a full queue refuses, or that waited
    /// its queue's `timeout_ms`: the status, 429 where none is written,
    /// and the headers added to the answer.
    #[serde(default, skip_serializing_if = "is_default")]
    pub refusal: RefusalSpec,
}

impl AdmissionScheduler {
    /// The most tickets the scheduler holds in one host, over all its
    /// queues: its `size`, or the sum of the queues' sizes where it writes
    /// none. A queue that leaves its size out adds nothing: the validator
    /// refuses it.
    #[must_use]
    pub fn cap(&self) -> u32 {
        let sizes = self.queues.iter().filter_map(|queue| queue.size);
        self.size
            .map_or_else(|| sizes.map(u32::from).sum(), u32::from)
    }
}

/// A binding can name an admission with load limits, rate limits or both.
/// Load limits may stand without a scheduler. Each model has its own order
/// and worker counts. The queues share one cap per admission.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Admission {
    /// The host's share of each worker's room and each rate limit's budget. Use a number
    /// above 0 and at most 1, or `auto` (default) to divide by the number of hosts.
    /// Until the first count, a host that reports counts may pass one request under its
    /// load limits. Rate limits stay shut. `smg_policy_hosts_wait_seconds` records the wait.
    /// A host without `stating_hosts` takes the whole share.
    // The doc comment above is the schema's text; in Rust the field reads 0 under `auto`, a number
    // no document can write.
    #[serde(
        default,
        deserialize_with = "share_read",
        serialize_with = "share_written",
        skip_serializing_if = "share_follows"
    )]
    #[schemars(with = "AdmissionShare")]
    pub share: f64,
    /// The rate limits: at most 4, each a budget for a minute. A key with
    /// nothing under it, and an empty list, read as the key left out.
    #[serde(
        default,
        deserialize_with = "listed_or_nothing",
        skip_serializing_if = "Vec::is_empty"
    )]
    #[schemars(
        with = "Option<Vec<AdmissionRateLimit>>",
        extend("maxItems" = MAX_ADMISSION_LIMITS)
    )]
    pub rate_limits: Vec<AdmissionRateLimit>,
    /// List up to six limits across `single`, `prefill`, `decode` and `encode`.
    /// Each role listed has at least one limit. The schema bounds each list
    /// separately. A worker is overloaded if any limit of its role closes.
    /// A record lacking a required value closes the limit.
    /// A worker with no record, joining or withdrawn, is vetoed only by
    /// limits that read no report. Only limits counting sends can hold requests.
    #[serde(
        default,
        deserialize_with = "by_role",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    #[schemars(extend(
        "propertyNames" = { "enum": SIDES },
        "additionalProperties" = {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_ADMISSION_LOAD_LIMITS,
            "items": { "$ref": "#/$defs/AdmissionLoadLimit" }
        }
    ))]
    pub load_limits: BTreeMap<String, Vec<AdmissionLoadLimit>>,
    /// Optional queues for an admission with load limits; when written, each
    /// non-`encode` role under `load_limits` needs a `sent.` metric, or
    /// `candidate.in_flight` on `single` or `prefill`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<AdmissionScheduler>,
    /// Removed: a written scheduler always holds requests. An
    /// admission that still writes it is refused by this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) mode: Option<Written>,
    /// The word left the layout: each queue states its own priority,
    /// `scheduler.queues[N].priority`. An admission that still writes it
    /// is refused by this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) priority: Option<Written>,
    /// The word left the layout: a queue states its `size` under
    /// `scheduler.queues`, and the cap over all queues is
    /// `scheduler.size`. An admission that still writes it is refused by
    /// this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) queue_size: Option<Written>,
    /// The word left the layout: a queue states its `timeout_ms` under
    /// `scheduler.queues`. An admission that still writes it is refused by
    /// this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) queue_timeout_ms: Option<Written>,
    /// The word left the layout: it is written `scheduler.retry_after_s`.
    /// An admission that still writes it is refused by this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) retry_after_s: Option<Written>,
    /// The list left the layout: it is written `scheduler.queues`. An
    /// admission that still writes it is refused by this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) bands: Option<Written>,
}

/// A list a document may write with nothing under its key: the key then
/// reads as left out.
fn listed_or_nothing<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Option::<Vec<T>>::deserialize(deserializer)?.unwrap_or_default())
}

impl Admission {
    /// The admission's load limits in the engine's order, with role and
    /// place: the roles as `single`, `prefill`, `decode`, `encode`, each list
    /// as written. A key that names no role gives nothing.
    pub(crate) fn load_limits_listed(
        &self,
    ) -> impl Iterator<Item = (&'static str, usize, &AdmissionLoadLimit)> {
        SIDES.into_iter().flat_map(|role| {
            let listed = self.load_limits.get(role).map_or(&[][..], Vec::as_slice);
            let placed = listed.iter().enumerate();
            placed.map(move |(index, load_limit)| (role, index, load_limit))
        })
    }

    /// Whether the admission may hold a request: it writes a scheduler.
    /// An admission that no binding names holds none, whatever it states
    /// ([`PolicySpec::names_admission`]).
    #[must_use]
    pub const fn holds(&self) -> bool {
        self.scheduler.is_some()
    }

    /// Whether the admission's part follows the count of hosts that
    /// decide alone under the spec: the document writes `share: auto` or
    /// leaves `share` out, and the field `share` reads 0, which no
    /// document can write as a number. The part is then 1 over that
    /// count, of a load limit's room and of a rate limit's budget, as the
    /// host of each engine states it, and the whole in a host that states
    /// no count.
    ///
    /// A program that writes a number above 0 into the field states that
    /// number, and the part follows no count: 1 is the whole.
    #[must_use]
    pub fn share_is_auto(&self) -> bool {
        share_follows(&self.share)
    }

    /// The part that the admission states by a number: `None` under
    /// `auto` ([`Self::share_is_auto`]).
    pub(crate) fn share_stated(&self) -> Option<f64> {
        (!self.share_is_auto()).then_some(self.share)
    }
}

/// The word a document writes at an admission's `share` for a part that
/// follows the count of hosts ([`Admission::share_is_auto`]).
pub(crate) const AUTO_SHARE: &str = "auto";

/// What an admission's `share` takes, as the read of the key says it
/// where it refuses.
const SHARE_READ: &str = "a number above 0, at most 1, or the word `auto`";

/// Whether an admission's field `share` reads as the word `auto`
/// ([`Admission::share_is_auto`]): 0, which no document writes as a
/// number.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "the signature serde's `skip_serializing_if` calls"
)]
fn share_follows(share: &f64) -> bool {
    *share == 0.0
}

/// Reads an admission's `share`: a number as the document writes it, and
/// the word `auto` as 0 ([`Admission::share_is_auto`]). A written 0 is
/// refused here, where it would read as the word, and so is any other
/// word. Any other number goes on to the validator, which refuses one
/// that is no part of one.
fn share_read<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    struct AsWritten;

    impl Visitor<'_> for AsWritten {
        type Value = f64;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(SHARE_READ)
        }

        fn visit_f64<E: de::Error>(self, number: f64) -> Result<Self::Value, E> {
            if share_follows(&number) {
                return Err(E::invalid_value(de::Unexpected::Float(number), &self));
            }
            Ok(number)
        }

        fn visit_i64<E: de::Error>(self, number: i64) -> Result<Self::Value, E> {
            if number == 0 {
                return Err(E::invalid_value(de::Unexpected::Signed(number), &self));
            }
            Ok(number as f64)
        }

        fn visit_u64<E: de::Error>(self, number: u64) -> Result<Self::Value, E> {
            if number == 0 {
                return Err(E::invalid_value(de::Unexpected::Unsigned(number), &self));
            }
            Ok(number as f64)
        }

        fn visit_str<E: de::Error>(self, word: &str) -> Result<Self::Value, E> {
            if word == AUTO_SHARE {
                Ok(0.0)
            } else {
                Err(E::invalid_value(de::Unexpected::Str(word), &self))
            }
        }
    }

    deserializer.deserialize_any(AsWritten)
}

/// Writes an admission's `share`: the field's number, or the word `auto`
/// where the field reads as it. An admission leaves the key out under
/// `auto`, which is the default, so no write of a document reaches the
/// word: it stands so that every value of the field is written truly.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "the signature serde's `serialize_with` calls"
)]
fn share_written<S: Serializer>(share: &f64, serializer: S) -> Result<S::Ok, S::Error> {
    if share_follows(share) {
        serializer.serialize_str(AUTO_SHARE)
    } else {
        serializer.serialize_f64(*share)
    }
}

/// The schema of an admission's `share`: a number above 0, at most 1, or
/// the word `auto`.
struct AdmissionShare;

impl JsonSchema for AdmissionShare {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        "AdmissionShare".into()
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "anyOf": [
                {
                    "type": "number",
                    "format": "double",
                    "exclusiveMinimum": 0,
                    "maximum": 1
                },
                {
                    "type": "string",
                    "const": AUTO_SHARE
                }
            ]
        })
    }
}

/// The plan a binding runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum PlanName {
    /// One profile over one pool.
    #[default]
    Single,
    /// The prefill profile, then the decode profile over the chosen
    /// prefill's partners; both sides named.
    PdPair,
    /// The pair, then the encode profile over the encoders of the chosen
    /// prefill's class, once per encode item or once for the items taken
    /// as one; all three sides named. A request with items that no encoder
    /// is open to is refused ahead of the pair. The pair of a request with
    /// items is picked among the prefills whose class holds an open encoder
    /// that takes its media. A decode without the vision a request asks of
    /// it is no candidate of the pair either.
    Epd,
}

impl PlanName {
    /// The plan's name, as the document spells it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::PdPair => "pd-pair",
            Self::Epd => "epd",
        }
    }

    /// The sides the plan fills, in the plan's order: the keys of a
    /// binding's `profile` map under a plan of several sides.
    pub(crate) fn sides(self) -> &'static [&'static str] {
        match self {
            Self::Single => &["single"],
            Self::PdPair => &["prefill", "decode"],
            Self::Epd => &["encode", "prefill", "decode"],
        }
    }

    /// Whether a binding of this plan has a profile for a request at
    /// `phase`. The one profile of the `single` plan decides a request of
    /// any phase that one worker answers alone. A plan of several sides
    /// has a profile for each of its sides' phases, and none for another.
    /// A request passes over a binding whose plan has none for its phase,
    /// as the engine's lookup does.
    const fn serves(self, phase: Phase) -> bool {
        match self {
            Self::Single => true,
            Self::PdPair => matches!(phase, Phase::Prefill | Phase::Decode),
            Self::Epd => matches!(phase, Phase::Encode | Phase::Prefill | Phase::Decode),
        }
    }

    /// How a request of the family this plan is the narrowest one for is
    /// bound: the phase its binding is found by, and the side that
    /// binding's plan must name. A single request is found by its own
    /// phase and needs the `single` side. A pair is found by its prefill
    /// and needs that side. An encode request is found by its pair's
    /// prefill too, and needs the `encode` side.
    fn family(self) -> (Phase, &'static str) {
        match self {
            Self::Single => (Phase::Single, "single"),
            Self::PdPair => (Phase::Prefill, "prefill"),
            Self::Epd => (Phase::Prefill, "encode"),
        }
    }
}

/// A second profile for a binding of one profile, or a profile per side.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(untagged)]
#[schemars(rename = "CompareSpec")]
#[non_exhaustive]
pub enum ShadowSpec {
    /// The compare profile of a binding that names one live profile.
    Profile(String),
    /// A pair's compare profiles by side: `prefill`, `decode` or both.
    Sides(BTreeMap<String, String>),
}

/// A profile's name, or a map of sides to profile names: the two forms of
/// a binding's `profile`, of its `compare` and of its canary's `profile`.
/// Read by form, so a value that is neither is refused by what the field
/// takes, and a side written twice by its key. The two functions make the
/// field's own value of each form.
struct NameOrSides<T>(fn(String) -> T, fn(BTreeMap<String, String>) -> T);

impl<'de, T> Visitor<'de> for NameOrSides<T> {
    type Value = T;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a profile name, or a map of sides to profile names")
    }

    fn visit_str<E: de::Error>(self, name: &str) -> Result<T, E> {
        Ok((self.0)(name.to_string()))
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
        keyed_once(de::value::MapAccessDeserializer::new(map)).map(self.1)
    }
}

impl<'de> Deserialize<'de> for ShadowSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(NameOrSides(Self::Profile, Self::Sides))
    }
}

/// The profiles a binding and its canary name under `profile`. The
/// `single` plan takes one name. Under `pd-pair` the binding names a
/// profile for `prefill` and `decode`, and under `epd` for `encode` too.
/// Its canary names a profile for one or more of those sides. A document's
/// check refuses the form its plan does not take.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(untagged)]
#[non_exhaustive]
pub enum ProfileNames {
    /// One profile, by its name: the form of the `single` plan.
    One(String),
    /// Profile names by side under a plan of several sides.
    #[schemars(extend(
        "minProperties" = 1,
        "propertyNames" = { "enum": ["prefill", "decode", "encode"] }
    ))]
    Sides(BTreeMap<String, String>),
}

impl<'de> Deserialize<'de> for ProfileNames {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(NameOrSides(Self::One, Self::Sides))
    }
}

impl ProfileNames {
    /// The one name, where the key names one profile.
    #[must_use]
    pub fn one(&self) -> Option<&str> {
        match self {
            Self::One(name) => Some(name),
            Self::Sides(_) => None,
        }
    }

    /// The profile named for `side`: the one name for the side `single`,
    /// and a map's own for a side it names.
    #[must_use]
    pub(crate) fn of(&self, side: &str) -> Option<&str> {
        match self {
            Self::One(name) => (side == "single").then_some(name.as_str()),
            Self::Sides(sides) => sides.get(side).map(String::as_str),
        }
    }

    /// The sides a map names, each with its profile, in the order of the
    /// sides' names. One name names no side here.
    pub fn sides(&self) -> impl Iterator<Item = (&str, &str)> {
        let sides = match self {
            Self::One(_) => None,
            Self::Sides(sides) => Some(sides),
        };
        let named = sides.into_iter().flatten();
        named.map(|(side, name)| (side.as_str(), name.as_str()))
    }

    /// Every profile the key names, a map's in the order of its sides'
    /// names.
    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        let one = self.one();
        one.into_iter().chain(self.sides().map(|(_, name)| name))
    }
}

impl From<&str> for ProfileNames {
    fn from(name: &str) -> Self {
        Self::One(name.to_owned())
    }
}

/// A binding: the requests it matches, the profile or plan they resolve to,
/// and the rules around the decision.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[schemars(transform = profile_required)]
#[non_exhaustive]
pub struct BindingSpec {
    #[serde(rename = "match")]
    pub matcher: Match,
    /// The profile that decides the binding's requests: one profile's name
    /// under the `single` plan, and a map by side under a plan of several
    /// sides, which names every side of the plan (`prefill` and `decode`;
    /// `encode` too under `epd`).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "ProfileNames")]
    pub profile: Option<ProfileNames>,
    /// `single` (the default), `pd-pair` or `epd`: the sides that one
    /// decision fills. A request passes over a binding whose plan has no
    /// profile for its phase.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan: Option<PlanName>,
    /// The labels a worker must carry to serve the binding's requests,
    /// each one a selector of the view's `labels`. They choose workers and
    /// no request.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("uniqueItems" = true))]
    pub labels: Vec<String>,
    /// The overload settings of the first binding matching the model and phase.
    /// A `pd-pair` or `epd` binding that matches prefill also decides decode.
    /// Otherwise the decode phase has its own binding. The gateway applies
    /// the admission's load limits even when `overload.enabled` is false.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overload: Option<OverloadSpec>,
    /// The sticky rule the binding's requests follow: the name of a rule
    /// the document lists under `sessions`. Left out, no rule pins them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sessions: Option<String>,
    /// A second profile for comparison on the same view. Only the live
    /// profile's decision serves the request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare: Option<ShadowSpec>,
    /// A set of workers of its own that gets copies of the binding's requests,
    /// to try a second set-up on live traffic. The client gets the live answer
    /// alone. A host that sends no copies refuses the field.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shadow: Option<CopySpec>,
    /// A second profile deciding a share of the requests. Its decisions
    /// serve their requests, where a compare profile's are only counted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub canary: Option<CanarySpec>,
    /// Whether a request may name the profile that decides it (default
    /// `locked`). One name speaks for both sides of a pair.
    #[serde(rename = "override", skip_serializing_if = "is_default")]
    pub profile_override: Override,
    /// The admission the binding's requests are under, a hold, a list of
    /// limits or both: the name of an admission the document lists under
    /// `admissions`. The key takes a name alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub admission: Option<String>,
}

/// The workers that get a copy of a binding's requests, and of how many.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct CopySpec {
    /// The labels a worker must carry to get the copies, each one a selector
    /// of the view's `labels`. They and the `labels` of every binding give one
    /// key two different values, so that no worker serves both. Left out, the
    /// copies go to the workers registered with the label `smg.ai/shadow`: its
    /// value names a set of workers, and each set gets a copy of its own.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("uniqueItems" = true))]
    pub labels: Vec<String>,
    /// A share in a hundred, 1 to 100, drawn as a canary's is: the requests
    /// of one routing key are all copied or none is. Left out beside `labels`,
    /// every request is copied; without `labels` it or `live_workers` must be
    /// written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 100))]
    pub percent: Option<u8>,
    /// Every request of this many live workers of the model, in place of a
    /// `percent`. A hash of the workers' addresses picks them, so each gateway
    /// picks the same ones. A number over the model's workers means all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub live_workers: Option<u32>,
}

/// Which decisions a decider keeps for explain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct ExplainSpec {
    /// Each decider of a controller, and each calling thread in a host's
    /// own process, keeps every Nth pick or shed it counts. The count
    /// starts over under a new generation, and in a controller under a new
    /// lead. In a host's own process it also starts over under another
    /// engine, by the document's number. Zero keeps none. In a host's own
    /// process a request is counted only where an id names it.
    #[serde(default)]
    pub sample: u32,
}

/// One declared signal: a named value of a worker's report that the
/// document's stages read beside the rows.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct SignalSpec {
    /// The unit a source states for its value to be taken: 1 to 31 ASCII
    /// characters with no space. It is compared byte for byte with the
    /// unit a report states.
    #[schemars(length(min = 1, max = 31))]
    #[schemars(extend("pattern" = SIGNAL_UNIT_PATTERN))]
    pub unit: String,
    /// A value older than this reads as no value: 1 to 3,599,999.
    /// A store's clock keeps one hour, and a sample older than that stands
    /// at the clock's origin: under a longer limit it would read as fresh.
    /// Absent: a value does not end by its age.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = MAX_LOAD_REPORT_AGE_MS))]
    pub max_age_ms: Option<u32>,
    /// How one row's value is made where its report holds several ranks.
    /// Absent: the sum.
    #[serde(default, skip_serializing_if = "is_default")]
    pub across_ranks: AcrossRanks,
}

/// How one row's value is made where its report holds several ranks: a
/// worker of several data-parallel ranks that stands as one row. Where
/// each rank is a row of its own, nothing is reduced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum AcrossRanks {
    /// The ranks' values added: an amount each rank holds a part of.
    #[default]
    Sum,
    /// The largest of the ranks' values.
    Max,
    /// The smallest of the ranks' values.
    Min,
    /// The mean of the ranks' values.
    Mean,
}

/// The most signals one document declares.
pub const MAX_SIGNALS: usize = 64;

/// The most bytes a signal's name takes.
const MAX_SIGNAL_NAME: usize = 63;

/// A signal's name as the schema states it: what `validate::check_signals` takes.
const SIGNAL_NAME_PATTERN: &str = "^[a-z][a-z0-9_]{0,62}$";

/// The most bytes a signal's unit takes.
const MAX_SIGNAL_UNIT: usize = 31;

/// A unit's characters as the schema states them: visible ASCII, so no
/// space. One at either end of a unit would not be seen in a document and
/// would match no report. A unit's bytes are then its characters, so the
/// schema's length is the one `validate::check_signals` takes.
const SIGNAL_UNIT_PATTERN: &str = "^[!-~]*$";

/// What a stage does when its plugin cannot answer (a trap, an exhausted
/// budget, a decline without a fallback stage, an open breaker).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum PluginFailure {
    /// The stage steps aside: a filter keeps every row, a scorer writes a
    /// flat score, a picker ranks by the combined scores.
    #[default]
    Open,
    /// The decision sheds, naming the stage: a filter empties the pool, a
    /// picker declines. A scorer has no shed path and writes a flat score
    /// under either policy.
    Closed,
}

/// The most tenant ids a document's `tenants` lists. The key `"*"` stands
/// beside them and is not counted. The number follows the most tenants
/// that one rate limit counts (`limits::TENANTS`): a case holds the two
/// equal. A written document is bound sooner, by its own size.
const MAX_TENANTS: usize = 65_536;

/// The key of `tenants` that stands for every request no id of the section
/// names.
pub(crate) const EVERY_OTHER_TENANT: &str = "*";

/// What a document states of one tenant: an entry of `tenants`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct TenantSpec {
    /// The tenant's cap: the engine cuts the priority that a request of
    /// the tenant asks to it, ahead of every match. A request may lower
    /// its priority freely, and is raised no higher than the cap. Absent:
    /// that of the `"*"` entry, and with none there no cap.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_priority: Option<i32>,
    /// The priority of a request of the tenant that states none: no listed
    /// value in its header, and no number other than 0 from its host.
    /// One written above the tenant's cap is refused. The cap is the
    /// entry's `max_priority`, or that of the `"*"` entry where absent;
    /// with neither written there is no cap. An entry that writes none
    /// reads that of the `"*"` entry, which is cut to the entry's own cap
    /// and never refused by it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub priority: Option<i32>,
}

impl TenantSpec {
    /// The tenant's cap: the entry's own `max_priority`, or that of
    /// `every_other`, the `"*"` entry; `None` where neither writes one.
    /// The check of a written `priority` and the engine's table both read
    /// this one rule.
    pub(crate) fn cap(&self, every_other: &Self) -> Option<i32> {
        self.max_priority.or(every_other.max_priority)
    }

    /// Whether the entry states a priority: its own, or its cap. An entry
    /// that states neither only lists its tenant for the bindings that
    /// name it: it turns no table on, and its tenant's words are those of
    /// the `"*"` entry.
    pub(crate) fn states_priority(&self) -> bool {
        self.priority.is_some() || self.max_priority.is_some()
    }
}

/// One plugin the document names: a plugin its process holds loaded. The
/// entry states no source: a document loads no code and dials no address.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct NamedPlugin {
    /// What the plugin's stage does when the plugin cannot answer. Absent:
    /// `open`. `closed` holds for a filter or a picker: it is refused for a
    /// plugin that a profile names as a scorer.
    #[serde(skip_serializing_if = "is_default")]
    pub failure: PluginFailure,
}

/// The policy specification, version `smg.policy/v1`: what the host builds
/// into the view, the per-model index settings, the signals its stages
/// read, the plugins its profiles name, the profiles with their stages, the
/// plans' rules and the ordered bindings. An unknown field at any level is
/// refused by name. The JSON
/// schema generated from these types does not hold every rule of
/// validation: a binding can pass the schema while it names a profile the
/// document never declares, so a document the schema admits can still be
/// refused.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PolicySpec {
    /// `smg.policy/v1`.
    #[serde(rename = "apiVersion")]
    #[schemars(extend("const" = API_VERSION))]
    pub api_version: String,
    /// The document's generation: written by the operator, or by the apply
    /// that persisted it.
    #[serde(default)]
    pub generation: u64,
    /// A `kind` line is read only to refuse it by name: the document has
    /// no kind (its forms are a file and the API). A `kind` with no value
    /// reads as left out and is not refused. Never in the schema, whose
    /// closed top refuses the key with or without a value, and private so
    /// that no code writes one: a document is built by parsing, by a
    /// preset or by [`PolicySpec::new`].
    #[serde(default, skip_serializing)]
    #[schemars(skip)]
    kind: Option<String>,
    /// Set by [`PolicySpec::for_copies`] alone: no text states it or shows it.
    #[serde(skip)]
    for_copies: bool,
    /// What the host builds into every decision's view.
    #[serde(default, skip_serializing_if = "is_default")]
    pub view: ViewSpec,
    /// The prefix-index settings per model glob. Where two keys match one
    /// model the most specific wins: an exact id, then the longer of a
    /// `prefix*` and a `*suffix`, then `*`; a `prefix*` and a `*suffix` of
    /// one length are refused as a pair.
    #[serde(
        default,
        deserialize_with = "keyed_once",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    #[schemars(extend("propertyNames" = { "pattern": MODEL_GLOB_PATTERN }))]
    pub index: BTreeMap<String, IndexSpec>,
    /// The signals the document's stages read, by name: a lower-case
    /// letter, then lower-case letters, digits and underscores, at most 63
    /// bytes. At most 64. A signal's column is its place among the names,
    /// in name order.
    #[serde(
        default,
        deserialize_with = "keyed_once",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    #[schemars(extend(
        "maxProperties" = MAX_SIGNALS,
        "propertyNames" = { "pattern": SIGNAL_NAME_PATTERN }
    ))]
    pub signals: BTreeMap<String, SignalSpec>,
    /// The plugins the document's profiles name, by the name each was
    /// loaded under in this process. A profile names a plugin as it names
    /// a stage, at one place: under `filter`, `score` or `pick`, and the
    /// place says which stage the plugin serves. A name no loaded plugin
    /// bears is refused, and so is an entry no profile names.
    #[serde(
        default,
        deserialize_with = "keyed_once",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub plugins: BTreeMap<String, NamedPlugin>,
    /// From 1 to 65535 profiles by name, each name of at least one character.
    #[serde(deserialize_with = "keyed_once")]
    #[schemars(extend(
        "minProperties" = 1,
        "maxProperties" = u16::MAX,
        "propertyNames" = { "minLength": 1 }
    ))]
    pub profiles: BTreeMap<String, ProfileSpec>,
    /// The sticky rules the document's bindings name, by name: a name is
    /// written as a signal's. A binding follows the one rule it names. A
    /// rule that no binding names is checked for its shape and pins nothing.
    #[serde(
        default,
        deserialize_with = "keyed_once",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    #[schemars(extend("propertyNames" = { "pattern": SIGNAL_NAME_PATTERN }))]
    pub sessions: BTreeMap<String, SessionsSpec>,
    /// The admissions the document's bindings name, by name: a name is
    /// written as a signal's. At most 16. One name with a load limit is one
    /// hold.
    #[serde(
        default,
        deserialize_with = "keyed_once",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    #[schemars(extend(
        "maxProperties" = MAX_ADMISSIONS,
        "propertyNames" = { "pattern": SIGNAL_NAME_PATTERN }
    ))]
    pub admissions: BTreeMap<String, Admission>,
    /// What the document states of a tenant, by the tenant's id as
    /// `match.tenant` writes one: at least one character. Under an SMG
    /// gateway, an id has one of four forms: `auth:<id>`, `header:<value>`,
    /// `ip:<address>` or `anonymous`. At most 65,536 ids. The key `"*"`
    /// stands beside them, for every request that no id names: one of no
    /// tenant too.
    #[serde(
        default,
        deserialize_with = "keyed_once",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    #[schemars(extend(
        "maxProperties" = MAX_TENANTS + 1,
        "propertyNames" = { "minLength": 1 }
    ))]
    pub tenants: BTreeMap<String, TenantSpec>,
    /// The plans' rules.
    #[serde(default, skip_serializing_if = "is_default")]
    pub plans: PlansSpec,
    /// The bindings in order; the first match wins. Empty binds the spec's one
    /// profile to every request that takes one worker, and to no pair or
    /// encode request. A spec of several profiles needs bindings.
    #[serde(default, deserialize_with = "bindings_by_their_length")]
    pub bindings: Vec<BindingSpec>,
    /// The sampling rate for explain.
    #[serde(default, skip_serializing_if = "is_default")]
    pub explain: ExplainSpec,
}

/// The sentence of `fault`, a binding's refusal for the form of its
/// profiles, less the binding it names ("binding 2: "): a canary's
/// refusal for the same form says it behind the canary's path
/// ([`SpecError::CanaryProfiles`]).
fn sentence_of(fault: &SpecError) -> String {
    let said = fault.to_string();
    let sentence = said.trim_start_matches("binding ");
    let sentence = sentence.trim_start_matches(|c: char| c.is_ascii_digit());
    sentence.trim_start_matches([':', ' ']).to_owned()
}

/// The form of `profile` that the plan named `plan` takes, beside the one
/// it refuses: the end of the sentence of [`SpecError::ProfileUnderPlan`].
fn form_under(plan: &str) -> &'static str {
    if plan == PlanName::Single.name() {
        "one profile's name, not a map by side"
    } else {
        "a profile for each side, not one name"
    }
}

/// What a refusal names for the plan of a `single` binding behind a
/// binding of several sides that asks a fact of the request
/// ([`SpecError::NotAlikeInBuild`]). The `single` binding takes a pair's
/// phases too, so one request could be taken by both, and a fact of the
/// request would choose its plan.
const SINGLE_BEHIND_A_PLAN_BY_REQUEST: &str =
    "a single plan behind a plan chosen by a fact of the request";

/// The cure that the refusal of such a plan says behind its words, and
/// nothing behind any other refusal of that kind. A binding of the earlier
/// one's plan that names its models and asks nothing takes the rest of
/// their requests under that plan first, and the `single` binding behind
/// the two shares none with the one that asks. The words name the
/// `overload` block too: the binding written between the two shares a
/// request with the one that asks, so the check holds the two to one
/// block.
fn cure_behind(what: &str) -> &'static str {
    if what == SINGLE_BEHIND_A_PLAN_BY_REQUEST {
        ": behind that binding, write one of the same plan, overload block and models that asks no fact of the request"
    } else {
        ""
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum SpecError {
    #[error("the document carries kind {0:?}: a policy spec has no kind field; its forms are a file and the API, never a custom resource")]
    Kind(String),
    #[error("apiVersion {0:?} is not {API_VERSION}")]
    ApiVersion(String),
    #[error("profile {profile:?}: unknown filter {name:?}")]
    UnknownFilter { profile: String, name: String },
    #[error("profile {profile:?}: unknown scorer {name:?}")]
    UnknownScorer { profile: String, name: String },
    #[error("profile {profile:?}: unknown picker {name:?}")]
    UnknownPicker { profile: String, name: String },
    #[error("profile {profile:?}: picker {picker:?} needs a scorer to compare by")]
    PickerNeedsScorer { profile: String, picker: String },
    #[error("profile {profile:?}: picker {picker:?} leaves the placement to the binding's sessions rule and runs no scorer; remove `score`")]
    PickerRunsNoScorer { profile: String, picker: String },
    #[error("binding {index}: unknown profile {name:?}")]
    UnknownProfile { index: usize, name: String },
    #[error("binding {index} names no profile")]
    NoProfile { index: usize },
    #[error("binding {index}: the {plan} plan names no {side} profile")]
    SideUnnamed {
        index: usize,
        plan: &'static str,
        side: &'static str,
    },
    /// The form of `profile` that the binding's plan does not take: one
    /// profile's name under a plan of several sides, which takes a map by
    /// side, and a map by side under the `single` plan, which takes one
    /// name.
    #[error("binding {index}: the {plan} plan takes {}", form_under(.plan))]
    ProfileUnderPlan { index: usize, plan: &'static str },
    #[error("the document names {profiles} profiles and no bindings: with more than one profile the bindings name which serves what")]
    NoBindings { profiles: usize },
    #[error(
        "index keys {first:?} and {second:?} match the same models and neither is more specific"
    )]
    IndexOverlap { first: String, second: String },
    #[error("the document names {count} profiles; at most {max}")]
    TooManyProfiles { count: usize, max: u16 },
    #[error("view.headers names {count} headers; at most {max}")]
    TooManyHeaders { count: usize, max: usize },
    #[error("{path} lists {count} entries; at most {max}")]
    TooManyListed {
        path: &'static str,
        count: usize,
        max: usize,
    },
    #[error("binding {index}: profile names an unknown side {side:?}")]
    UnknownSide { index: usize, side: String },
    #[error("binding {index}: the {plan} plan has no {side:?} side")]
    SideNotInPlan {
        index: usize,
        plan: &'static str,
        side: String,
    },
    #[error("binding {index}: model {model:?} is not an id, `prefix*`, `*suffix` or `*`")]
    BadModelGlob { index: usize, model: String },
    #[error("{path} = {value} is not {reason}")]
    BadField {
        path: String,
        value: String,
        reason: &'static str,
    },
    /// A factory's refusal, a stage whose name differs from its
    /// registration, or a host's stage that the document names under a name
    /// the engine refuses under.
    #[error("{path}: {reason}")]
    BadStage { path: String, reason: String },
    #[error("{path}: {what} is not in this build")]
    NotInBuild { path: String, what: &'static str },
    /// A field this build takes where the bindings one model's requests can
    /// take state it alike. `other` is the place of an earlier binding that
    /// takes requests of the same model and states another. The refusal of
    /// a `single` binding's plan behind a binding of several sides that
    /// asks a fact of the request says its cure too.
    #[error("{path}: {what} is not in this build: it differs from that of bindings[{other}], which takes requests of the same model{}", cure_behind(.what))]
    NotAlikeInBuild {
        path: String,
        what: &'static str,
        other: usize,
    },
    #[error("{path}: header {name:?} is on the deny-list")]
    DeniedHeader { path: String, name: String },
    #[error("{path}: header {name:?} is not in view.headers")]
    HeaderNotAllowed { path: String, name: String },
    #[error("{path}: label {name:?} is not in view.labels")]
    LabelNotListed { path: String, name: String },
    /// A tenant that a binding's `match`, its canary or a rate limit names, and that the
    /// document's `tenants` does not list.
    #[error("{path}: tenant {name:?} is not in tenants")]
    TenantNotListed { path: String, name: String },
    #[error("{path}: {name:?} appears twice")]
    Duplicate { path: String, name: String },
    #[error("{path}: unknown profile {name:?}")]
    UnknownProfileAt { path: String, name: String },
    /// A binding whose overload block switches the veto on or sheds, and a
    /// profile its requests can be decided by that lists no `not-overloaded`.
    #[error("bindings[{index}].overload asks for the decision's overload veto, which only the `not-overloaded` filter applies, and profiles.{profile}.filter does not list it: add `not-overloaded` there, or set the block's `enabled` and `shed_when_all_vetoed` to false")]
    OverloadWithoutFilter { index: usize, profile: String },
    #[error("{path}: names {count} of percent, tenants and header; name exactly one")]
    CanaryForm { path: String, count: usize },
    /// A canary whose profiles are written in a form its binding's plan
    /// does not take. `fault` is the refusal a binding's own profiles get
    /// in that form, and the canary's says its sentence behind the canary's
    /// path.
    #[error("{path}: {}", sentence_of(.fault))]
    CanaryProfiles { path: String, fault: Box<SpecError> },
    #[error("index {model:?}: a hash index needs view.boundaries")]
    HashIndexNeedsBoundaries { model: String },
    #[error("{path}: {reason}")]
    Reserved { path: String, reason: &'static str },
    /// A refusal about one entry of the document's `plugins` block. `field`
    /// is empty where it is about the entry as a whole, and a field of the
    /// entry behind a dot otherwise.
    #[error("plugins.{name}{field}: {reason}")]
    Plugin {
        name: String,
        field: &'static str,
        reason: &'static str,
    },
    /// A sticky rule's field that its own words, or the binding that names
    /// the rule, do not take. `rule` is the rule's name under `sessions`,
    /// `name` its field, and `index` the place of the binding that names
    /// it.
    #[error("binding {index}: sessions rule {rule:?}: {name} is not {reason}")]
    BadSessions {
        index: usize,
        rule: String,
        name: &'static str,
        reason: &'static str,
    },
    #[error("no profiles")]
    Empty,
    #[error("unknown preset {0:?}")]
    UnknownPreset(String),
    #[error("the document has no canonical form to digest: {0}")]
    NoCanonicalForm(String),
}

impl SpecError {
    /// The field of the document the error is about, as a path from the
    /// document's root in the document's own names (`profiles.default.pick`,
    /// `bindings[2].match.model`): what a `SpecIssue` carries. It names the
    /// field to edit: an unknown stage is at the list that names it, a
    /// binding's error at the binding's field, and a path the validator
    /// built is handed back as it stands. Empty where the error is about no
    /// one field of a document.
    pub fn field_path(&self) -> String {
        match self {
            Self::Kind(_) => "kind".to_owned(),
            Self::ApiVersion(_) => "apiVersion".to_owned(),
            Self::UnknownFilter { profile, .. } => format!("profiles.{profile}.filter"),
            Self::UnknownScorer { profile, .. } | Self::PickerRunsNoScorer { profile, .. } => {
                format!("profiles.{profile}.score")
            }
            Self::UnknownPicker { profile, .. } | Self::PickerNeedsScorer { profile, .. } => {
                format!("profiles.{profile}.pick")
            }
            Self::UnknownProfile { index, .. } => format!("bindings[{index}]"),
            Self::NoProfile { index } | Self::ProfileUnderPlan { index, .. } => {
                format!("bindings[{index}].profile")
            }
            Self::SideUnnamed { index, side, .. } => format!("bindings[{index}].profile.{side}"),
            Self::UnknownSide { index, side } | Self::SideNotInPlan { index, side, .. } => {
                format!("bindings[{index}].profile.{side}")
            }
            Self::BadModelGlob { index, .. } => format!("bindings[{index}].match.model"),
            Self::OverloadWithoutFilter { index, .. } => format!("bindings[{index}].overload"),
            Self::BadSessions { rule, name, .. } => format!("sessions.{rule}.{name}"),
            Self::NoBindings { .. } => "bindings".to_owned(),
            Self::IndexOverlap { first, .. } => format!("index.{first}"),
            Self::HashIndexNeedsBoundaries { model } => format!("index.{model}.kind"),
            Self::TooManyProfiles { .. } | Self::Empty => "profiles".to_owned(),
            Self::TooManyHeaders { .. } => "view.headers".to_owned(),
            Self::TooManyListed { path, .. } => (*path).to_owned(),
            Self::BadField { path, .. }
            | Self::BadStage { path, .. }
            | Self::NotInBuild { path, .. }
            | Self::NotAlikeInBuild { path, .. }
            | Self::DeniedHeader { path, .. }
            | Self::HeaderNotAllowed { path, .. }
            | Self::LabelNotListed { path, .. }
            | Self::TenantNotListed { path, .. }
            | Self::Duplicate { path, .. }
            | Self::UnknownProfileAt { path, .. }
            | Self::CanaryForm { path, .. }
            | Self::Reserved { path, .. } => path.clone(),
            Self::CanaryProfiles { path, fault } => {
                let own = fault.field_path();
                let field = own.split_once(']').map_or("", |(_, field)| field);
                format!("{path}{field}")
            }
            Self::Plugin { name, field, .. } => format!("plugins.{name}{field}"),
            Self::UnknownPreset(_) | Self::NoCanonicalForm(_) => String::new(),
        }
    }

    /// The plugin the error is about, where it is about an entry of the
    /// document's `plugins` block: what a `SpecIssue` carries beside the
    /// path.
    pub fn plugin(&self) -> Option<&str> {
        match self {
            Self::Plugin { name, .. } => Some(name),
            _ => None,
        }
    }
}

/// A model glob as the schema states it: the forms `validate::glob_ok` takes.
const MODEL_GLOB_PATTERN: &str = r"^(\*[^*]*|[^*]+\*?)$";

/// A header name as the schema states it: one or more of the characters
/// `validate::check_header_outside` takes. The deny-lists have no form in a
/// pattern: a name on one passes the schema and validation refuses it.
const HEADER_NAME_PATTERN: &str = r"^[a-z0-9!#$%&'*+.^_`|~-]+$";

/// A label selector as the schema states it: `key`, or `key=value` split
/// at the first `=`, with no empty side, as `validate::check_view` takes it.
const LABEL_SELECTOR_PATTERN: &str = r"^[^=]+(=[\s\S]+)?$";

/// A label selector's two sides: the key, and the value after the first
/// `=` when it names one.
pub(in crate::document) fn selector(label: &str) -> (&str, Option<&str>) {
    label
        .split_once('=')
        .map_or((label, None), |(key, value)| (key, Some(value)))
}

/// Whether a model glob (`*`, `prefix*`, `*suffix` or an id) matches a model.
fn glob_matches(pattern: &str, model: &str) -> bool {
    match (pattern.strip_suffix('*'), pattern.strip_prefix('*')) {
        _ if pattern == "*" => true,
        (Some(prefix), _) => model.starts_with(prefix),
        (_, Some(suffix)) => model.ends_with(suffix),
        _ => pattern == model,
    }
}

/// How specific a glob is: an id, then a pattern by its literal length, then
/// `*`.
fn specificity(pattern: &str) -> (u8, usize) {
    if pattern == "*" {
        (0, 0)
    } else if pattern.contains('*') {
        (1, pattern.len() - 1)
    } else {
        (2, pattern.len())
    }
}

/// How deep the stages of one generation read a request's block hashes, in
/// the depths' own order: a deeper read holds every shallower one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum HashDepth {
    /// No stage reads them.
    #[default]
    Unread,
    /// The deepest prefix a stage keys at, in tokens.
    Tokens(u32),
    /// A stage reads the list whole, as far as the view's cap carries it.
    Whole,
}

impl HashDepth {
    /// What a stage that declares `needs` reads when it names no depth of
    /// its own: the list whole where it declares the request's hashes.
    fn of(needs: Needs) -> Self {
        if needs.request_hashes() {
            Self::Whole
        } else {
            Self::Unread
        }
    }

    /// What a built scorer reads: a consistent-hash stage keyed by a prefix
    /// reads as deep as its `prefix_tokens` or the deepest of the view's
    /// `boundaries`, where a request that reaches one is keyed, and any
    /// other stage as its `needs` declare.
    fn of_scorer(stage: &ScoreStage, boundaries: &[u32], needs: Needs) -> Self {
        match stage {
            ScoreStage::ConsistentHash(ConsistentHashParams {
                prefix_tokens: Some(tokens),
                ..
            }) => {
                let deepest = boundaries.iter().copied().max().unwrap_or(0);
                Self::Tokens(deepest.max(*tokens))
            }
            _ => Self::of(needs),
        }
    }

    /// This depth or `other`, the deeper.
    fn deepen(&mut self, other: Self) {
        *self = (*self).max(other);
    }
}

/// The two depths of one generation: how deep its stages read a request's
/// block hashes, and how deep a stage reads them itself. The
/// prefix-affinity stage declares the hashes and reads none of them: the
/// lookup that names a request's holders reads them for it. Of the list
/// the stage reads the length alone, where it sizes the request
/// (`Gates::whole`, `RequestFacts::blocks`), and only under a `max` with
/// the count the prompt's size gives. The list the engine's own call makes
/// of a prompt's token ids is never longer than that count: one hash for
/// each whole block, as deep as the document reads at most, one for a
/// shorter prompt, none for an empty one. The list it makes of a prompt's
/// text whose bytes a request's size counts is no longer either: one hash
/// for each whole window of its bytes, and a window is a whole number of
/// the bytes a token counts, or the most a size holds. So the engine sizes
/// such a request the same with its list and with none. Facts a host
/// states itself can hold more hashes than their size gives: those are
/// sized by the list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct HashDepths {
    /// The deepest read under the generation.
    pub(super) read: HashDepth,
    /// The deepest read a stage makes itself.
    pub(super) by_stage: HashDepth,
}

impl HashDepths {
    /// Deepens the generation's read to `other`, and its stages' own where
    /// the stage reads the hashes `itself`.
    fn deepen(&mut self, other: HashDepth, itself: bool) {
        self.read.deepen(other);
        if itself {
            self.by_stage.deepen(other);
        }
    }
}

/// What the name of each profile an audit adds begins with: `audit/` and
/// then the profile's name in the audited spec. No document an operator
/// hands over writes a profile under it
/// ([`PolicySpec::writes_no_audit_profile`]).
pub(crate) const AUDIT_PREFIX: &str = "audit/";

const KEPT_NAME: &str =
    "a profile name under `audit/` is kept for the profiles an audit adds: write another name";

impl PolicySpec {
    /// A document of this version with the given profiles and nothing else
    /// written: one profile binds to every request that takes one worker,
    /// more need bindings.
    #[must_use]
    pub fn new(profiles: BTreeMap<String, ProfileSpec>) -> Self {
        Self {
            api_version: API_VERSION.to_string(),
            generation: 0,
            kind: None,
            for_copies: false,
            view: ViewSpec::default(),
            index: BTreeMap::new(),
            signals: BTreeMap::new(),
            plugins: BTreeMap::new(),
            profiles,
            sessions: BTreeMap::new(),
            admissions: BTreeMap::new(),
            tenants: BTreeMap::new(),
            plans: PlansSpec::default(),
            bindings: Vec::new(),
            explain: ExplainSpec::default(),
        }
    }

    /// The index settings for a model: the most specific matching key, if
    /// any (an exact id, then the longer `prefix*` or `*suffix`, then `*`).
    #[must_use]
    pub fn index_for(&self, model: &str) -> Option<(&str, &IndexSpec)> {
        index_matching(&self.index, model)
    }

    /// The sticky rule `binding` names, where the document lists it under
    /// `sessions`. None for a binding that names no rule, and for a name
    /// the document does not list: the validator refuses that binding.
    pub(crate) fn sessions_of(&self, binding: &BindingSpec) -> Option<&SessionsSpec> {
        self.sessions.get(binding.sessions.as_ref()?)
    }

    #[cfg(feature = "in-process")]
    pub(in crate::document) const fn is_for_copies(&self) -> bool {
        self.for_copies
    }

    /// Whether a binding names the admission `name`. The validator checks
    /// unbound admissions for shape, but they stay inactive.
    #[must_use]
    pub fn names_admission(&self, name: &str) -> bool {
        let mut named = self.bindings.iter().flat_map(|binding| &binding.admission);
        named.any(|named| named == name)
    }

    /// The shed word the bindings say, taken together
    /// ([`OverloadSpec::shed_when_all_vetoed`]): for a host that reads one
    /// shed word for its process, as a gateway's routes do. A binding with
    /// no `overload` block says the block's default, and so does a
    /// document with no binding.
    ///
    /// # Errors
    ///
    /// The first binding that says another word than the first one does
    /// ([`ShedWordDiffers`]). What a host makes of such a document is the
    /// host's rule.
    pub fn shed_word(&self) -> Result<bool, ShedWordDiffers> {
        match first_that_differs(&self.bindings, |binding| sheds(Some(binding))) {
            Some((at, word)) => Err(ShedWordDiffers { at, word }),
            None => Ok(sheds(self.bindings.first())),
        }
    }

    /// The two words of the bindings' `overload` blocks that a host reads
    /// once for its process, in the block's own order: the switch
    /// ([`OverloadSpec::enabled`]), then the shed word
    /// ([`OverloadSpec::shed_when_all_vetoed`]). A binding with no
    /// `overload` block says the block's defaults, and so does a document
    /// with no binding.
    ///
    /// One walk of the bindings reads both words. Where a binding differs
    /// on the shed word alone ahead of one that differs on the switch, the
    /// earlier one is named.
    ///
    /// # Errors
    ///
    /// The first binding that says another word than the first one does
    /// ([`OverloadWordDiffers`]). It names one of the two words
    /// ([`OverloadWord`]): the switch where the binding differs on both.
    /// What a host makes of such a document is the host's rule.
    pub fn overload_words(&self) -> Result<(bool, bool), OverloadWordDiffers> {
        let stock = OverloadSpec::default();
        let mut blocks = self
            .bindings
            .iter()
            .map(|binding| binding.overload.as_ref().unwrap_or(&stock));
        let first = blocks.next().unwrap_or(&stock);
        for (at, block) in (1..).zip(blocks) {
            if block.enabled != first.enabled {
                let (field, word) = (OverloadWord::Enabled, block.enabled);
                return Err(OverloadWordDiffers { at, field, word });
            }
            if block.shed_when_all_vetoed != first.shed_when_all_vetoed {
                let field = OverloadWord::ShedWhenAllVetoed;
                let word = block.shed_when_all_vetoed;
                return Err(OverloadWordDiffers { at, field, word });
            }
        }
        Ok((first.enabled, first.shed_when_all_vetoed))
    }

    /// Whether this document writes no profile under the prefix an audit
    /// keeps for the profiles it adds (`audit/`). Every document an
    /// operator hands over passes here. At the operator's door that is a
    /// file's, an apply's in each mode and a dry run's. At a host that
    /// reads a document of its own it is that host's start. A document the
    /// door composed does not pass here, nor one a record states: a spec
    /// store's at a start, a rollback's, a followed generation's and a
    /// pushed one's.
    ///
    /// The validator does not ask it: an audit's composed document writes
    /// such profiles, and it passes the validator as every document does.
    ///
    /// # Errors
    ///
    /// [`SpecError::Reserved`], by the path of the first such profile.
    pub fn writes_no_audit_profile(&self) -> Result<(), SpecError> {
        let kept = self
            .profiles
            .keys()
            .find(|name| name.starts_with(AUDIT_PREFIX));
        match kept {
            Some(name) => Err(SpecError::Reserved {
                path: format!("profiles.{name}"),
                reason: KEPT_NAME,
            }),
            None => Ok(()),
        }
    }

    /// Each binding of this document whose sessions rule issues a session
    /// id, by the name of that rule, with the header its id comes back
    /// under ([`routing_key::KeySources::issues`]). A rule that two bindings
    /// name is answered once for each. The document is read as it is written,
    /// checked or not, so a host's judge asks it
    /// ([`StageRegistry::judged_by`]): it answers for every document that
    /// parses. A host that writes a header of its own on every response
    /// refuses a rule there: an id handed out under that header would not
    /// reach its client.
    pub fn issued_session_headers(&self) -> impl Iterator<Item = (&str, String)> + '_ {
        let mut sources = BindingSources::of(self);
        self.bindings.iter().filter_map(move |binding| {
            if !self.sessions_of(binding)?.issue_session_id {
                return None;
            }
            let sources = sources.of_binding(binding)?;
            Some((binding.sessions.as_deref()?, sources.issues()?.to_owned()))
        })
    }

    /// Whether the document binds a plan for a family of requests, named
    /// by the narrowest plan that binds it: a single request under
    /// `single`, a pair under `pd-pair`, an encode request under `epd`.
    ///
    /// It is the engine's rule, read off the document. A request is
    /// decided by the first binding whose plan serves the phase it is
    /// found by ([`PlanName::family`], [`PlanName::serves`]), and declined
    /// where that binding's plan has no side for it. So an `epd` binding
    /// binds a pair, and a binding of the single plan binds none: it takes
    /// a pair's prefill as a request that stands alone.
    ///
    /// No model is read. A binding with the side binds the family, for the
    /// requests it takes. One whose plan does not serve the family's phase
    /// is passed over, as a pair's binding is by a single request. Any
    /// other ends the walk where it takes every request
    /// ([`Match::takes_every_request`]): no binding behind it is reached.
    /// So the answer is no only where no request of the family is bound,
    /// whatever its model. No pattern is compared with another, so a yes
    /// can name a binding that a narrower pattern ahead of it covers whole.
    ///
    /// A document with no binding binds its one profile to every request
    /// under the `single` plan, so it binds that family alone.
    pub(crate) fn binds(&self, family: PlanName) -> bool {
        if self.bindings.is_empty() {
            return family == PlanName::Single;
        }
        let (phase, side) = family.family();
        for binding in &self.bindings {
            let plan = binding.plan.unwrap_or_default();
            if !plan.serves(phase) {
                continue;
            }
            if plan.sides().contains(&side) {
                return true;
            }
            if binding.matcher.takes_every_request() {
                return false;
            }
        }
        false
    }

    /// The JSON schema of the document, generated from these types: the
    /// published `policyspec.schema.json`.
    pub fn schema() -> Schema {
        schemars::schema_for!(PolicySpec)
    }

    /// The schema as the committed artifact's text: pretty JSON with one
    /// trailing newline.
    pub fn schema_json() -> Result<String, serde_json::Error> {
        let mut text = serde_json::to_string_pretty(&Self::schema())?;
        text.push('\n');
        Ok(text)
    }
}

pub(super) fn index_matching<'a>(
    index: &'a BTreeMap<String, IndexSpec>,
    model: &str,
) -> Option<(&'a str, &'a IndexSpec)> {
    index
        .iter()
        .filter(|(pattern, _)| glob_matches(pattern, model))
        .max_by_key(|(pattern, _)| specificity(pattern))
        .map(|(pattern, spec)| (pattern.as_str(), spec))
}

#[cfg(test)]
#[path = "../../tests/unit/document/spec/tests.rs"]
pub(in crate::document) mod tests;
