//! What the engine holds of one policy document, and the engine as one
//! decision reads it.
//!
//! - [`InForce`]: the document and what the engine holds of it. The engine
//!   keeps the one in force in one field and replaces it whole
//!   ([`InProcess::apply`]).
//! - [`AtEntry`]: one entry's read of that value ([`InProcess::in_force`]).
//!   The entry hands it to every step of its decision, so a decision reads
//!   one document whatever is put in force meanwhile.
//! - [`SpecHandle`]: the same value in a caller's hand ([`InProcess::spec`]).
//! - [`Loaded`], the engine with that value for one decision, stands in
//!   [`super::loaded`], with a decision's read of a list its request lends.

use std::{
    any::Any,
    cell::Cell,
    collections::HashSet,
    num::NonZeroU16,
    ops::Deref,
    rc::Rc,
    sync::{atomic::Ordering, Arc, OnceLock, Weak},
    time::Instant,
};

use parking_lot::Mutex;
use tracing::{info, warn};

use super::{first_ask::FirstAsk, labels, loaded::Loaded, next_applied, InProcess};
use crate::{
    document::spec::{AppliedSpec, Pairing},
    engine::{
        decision::{Decision, PairSide, ShadowKind},
        explain::{
            shadow::{ShadowCount, ShadowCounts, ShadowSide, Shadowed, ShadowsRead, SHADOW_ROWS},
            DecisionRecord, Samples,
        },
        framework::{ShadowRows, Stood, CANARIES, SHADOWS},
        sticky_sessions::SessionVerdict,
        view::fingerprint,
    },
    names::{numbered, ProfileCollapses},
    stages::Lifecycle,
    store::{GatewayId, StaleGeneration},
    tracking::{
        lease::{EventKind, EventSet, Membership},
        placement::Told,
    },
};

/// What a pair's entry does beside its decision
/// ([`InForce::pair_beside`]): one byte for a shadow and for an
/// admission, so that a document of neither pays one test for the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PairBeside {
    /// Nothing: the pair is decided and issued.
    Nothing,
    /// A binding names a shadow, and no admission is on: each side's
    /// shadow is asked and what it said is counted.
    Shadows,
    /// An admission is on, none keeps a booking: [`admitted::pair`](super::admitted::pair) judges
    /// a pair's first decision ahead of it; each side's shadow is asked where a binding names one.
    Judges,
    /// An admission keeps a booking
    /// ([`Hold::keeps`](crate::engine::framework::admission::Hold::keeps) says under which modes).
    /// # Invariants
    /// - A pair of a band one of them holds takes a road of its own, and so does the decode call of
    ///   a pair that booked its part.
    /// - Every pair's first decision is judged and its sides' shadows asked as under
    ///   [`Self::Judges`].
    /// - A document that holds requests is one with such an admission, `count-only` under a `share`
    ///   below 1 included: what this module says of it, it says of each.
    Holds,
}

/// What the engine holds of one policy document: the document, its number,
/// the shadow decisions counted and the decisions kept under it, and the
/// words below, each read of the document once: where the value is made
/// ([`Self::of`]), or, for the numbers a lease is told by, behind the
/// document it replaces ([`Self::behind`]).
#[derive(Debug)]
pub(in crate::engine) struct InForce {
    /// The validated document: its profiles, its bindings, and its stages
    /// with their state.
    pub(super) spec: AppliedSpec,
    /// The document's number, unique in the process ([`InProcess::applied`]). A list's value is
    /// made under it and read under it alone ([`Loaded::members_of`]).
    pub(in crate::engine) applied: u64,
    /// The event kinds the document takes as under no limit of tokens, as is each word read of them
    /// ([`hears_untrued`](crate::engine::Engine::hears_untrued)); ends go by [`Self::tells_ends`].
    hears: EventSet,
    /// [`Self::hears`] less the session table's own, for a pick the table has no word for.
    hears_beside_table: EventSet,
    /// Whether a place one pick decided may not be its request's whole answer. Where the session
    /// table alone takes a word ([`Self::hears_beside_table`]), it is whole all the same.
    pub(super) leases_or_samples: bool,
    /// Whether a count of sends is all that takes a word of a lease, and no sample is kept
    /// ([`Engine::owes_sends_alone`](crate::engine::Engine::owes_sends_alone) says what follows).
    pub(super) owes_sends_alone: bool,
    /// What the call for a request asks first of a single request over a list ([`SingleFirst`]);
    /// the call tests no other word of the document ahead of that first ask.
    pub(super) single_first: SingleFirst,
    /// What the document says of a single request's first ask, beside
    /// [`Self::single_first`] ([`FirstAsk`]).
    pub(super) first_ask: FirstAsk,
    /// One row a profile, by position ([`Self::label_at`]): its label ([`labels::of`]) and what a
    /// leased placement it decided is told ([`Loaded::told_at`]).
    labels: Box<[(&'static str, Told)]>,
    /// Whether a stage reads a named signal.
    pub(super) signals: bool,
    /// Whether a made single request asked a word ahead takes the labels' road
    /// ([`super::binding_labels::decide`]; an admission's arm: [`super::signals::decide`]).
    pub(super) labels_road: bool,
    /// Whether a binding holds its workers to labels: [`Self::labels_road`] less the admission's
    /// word. A pair's decision and an encode request's read it behind [`Self::asks_ahead`].
    pub(super) holds_labels: bool,
    /// Whether one pick decides a labelled place for a request the engine's call states; a place
    /// charged ahead of its pick is asked behind its `None` ([`FirstAsk::charges_labelled`]).
    pub(super) picks_labelled: bool,
    /// Whether one pick may decide a retry's place for a request the engine's call states
    /// ([`super::PoolMembers::pick_retry`]): a profile answers a retry by one
    /// pick ([`Engine::retries_alone`](crate::engine::Engine::retries_alone)), and the document
    /// takes no word on a lease and keeps no sample. A single request that is not plain and is held
    /// to no place pays one test of this word, a retry or not.
    pub(super) picks_retries: bool,
    /// Whether a made single request is asked a word ahead of its decision. Its decision tests
    /// this word, then its list's ([`PoolMembers::asks_ahead`](super::PoolMembers::asks_ahead)).
    pub(super) asks_ahead: bool,
    /// Whether a stage that keeps load reports keeps a signal's column too.
    pub(super) keepers_read_signals: bool,
    /// Whether a decision reads the load snapshot the engine's task keeps (a named signal's values
    /// stand in the load reports). A decision under any other document reads no such snapshot.
    pub(super) reads_loads: bool,
    /// Whether a binding of the document names a shadow profile
    /// ([`SHADOWS`]), read once, here.
    pub(super) any_shadow: bool,
    /// What a pair's entry does beside its decision ([`PairBeside`]).
    pub(super) pair_beside: PairBeside,
    /// The bands the admissions that keep a booking hold, as one inclusive range, empty where none
    /// does. Read behind [`Self::pair_beside`], and by [`Self::holds_band`].
    held_bands: (i32, i32),
    /// Whether the document states a priority or reads one (`Engine::cuts_bands`): each request's
    /// band is then made and cut to its tenant's cap, once, where it enters a call
    /// ([`Loaded::make_band`], [`Loaded::made`]).
    pub(super) cuts_bands: bool,
    /// The lowest cap of the document's priority table (`TenantBands::least_cap`): a made band at
    /// or under it needs no lookup ([`Loaded::cut_made`]). `i32::MAX` where no table is held.
    pub(super) least_cap: i32,
    /// Whether an admission that is on states a limit of tokens.
    pub(super) settles: bool,
    /// Whether an admission may put a placed request out.
    pub(super) lists: bool,
    /// [`Self::settles`] and not [`Self::lists`]: one that does both is told on the listing's road
    /// ([`InProcess::told_listed`](super::InProcess)), which tells the limits' part itself.
    pub(super) settles_alone: bool,
    /// Whether every leased placement tells its end: lease ends are taken ([`Self::takes`]), or the
    /// document states a limit of tokens, whose true-up takes the end of a request it charged.
    tells_ends: bool,
    /// The generation behind whose leases a pair's decode call issues its side in line; behind a
    /// lease of another number it issues the side on a road apart ([`Self::behind`] says why).
    tells_in_line: u64,
    /// The generation whose leases have their words told in line; a word of a lease of another
    /// number takes the door out of line ([`Self::behind`] says why).
    tells_own: u64,
    /// A number no document of the engine bears, where one is known: below the first document's,
    /// or strictly between two in a row, as each document's number is above the one before.
    unborne: Option<u64>,
    /// Whether a binding names a shadow or canary, or matches by a fact of the request beside a
    /// profile reading who holds a prompt ([`list_word_at`](crate::engine::Engine::list_word_at)).
    pub(super) any_second: bool,
    /// Whether a binding names an admission that is on, one that states a load or a rate limit.
    /// Read behind a single request's test of [`Self::asks_ahead`], which such a document sets.
    pub(super) admits: bool,
    /// Whether an admission that is on states a limit: a request is then charged ahead of its
    /// judge and of its hold ([`super::admitted::charge`]). Read behind [`Self::admits`].
    pub(super) charges: bool,
    /// Whether a limit of an admission that is on states the budget of a part of the input.
    pub(super) limits_estimate: bool,
    /// Whether a load limit of an admission that is on reads the tokens left to prefill. A pair's
    /// judge tests it once, in line ([`super::hold::pair_inside`]).
    pub(super) sizes: bool,
    /// Whether an `epd` binding sizes its requests ([`super::encode`]). An encode request runs
    /// no sized row under a document telling a model's bindings apart by a fact of the request.
    pub(super) sizes_encode: bool,
    /// Whether a load limit of an admission that is on reads the encoders' pool.
    pub(super) load_limits_encoders: bool,
    /// Whether the call's first ask may be answered the rows a rank left in front, however few; a
    /// request its binding's canary decides is answered up to four (`records::decide_by_request`).
    pub(super) fronts_first_asks: bool,
    /// Whether the document keeps a sample of its decisions (`explain.sample` is not zero). Tested
    /// by a whole decision ([`super::sample::whole`]) and by [`Self::reads_best_rows`].
    pub(super) samples: bool,
    /// The decisions kept under the document, newest last ([`super::sample`]), in one ring
    /// allocated at its first push ([`Self::keep_sample`]): one that keeps no sample holds none.
    kept: Mutex<Samples>,
    /// The shadow decisions counted, by binding, side and kind, allocated at the first count
    /// ([`Self::count_shadow`]): a document that names no shadow keeps none.
    shadow_tables: OnceLock<Box<ShadowCounts>>,
    /// The profiles a request may name under each binding that says `override: allowed`, by the
    /// binding's place and then by name ([`Self::named`]). Empty where no binding says so.
    named: Box<[Named]>,
    /// The number a thread keeps its sample count and its run of lease ids under: the document's
    /// own (a named profile's: its holder's), so plain and named requests in turn restart neither.
    pub(super) thread_keeps_under: u64,
    /// What a placement owing its send under no lease takes of the document counting it: zero (no
    /// end), or under an admission's load limit one above [`Self::applied`] while a `u32` holds it.
    pub(super) ends_unleased: u32,
}

/// One profile a request may name under a binding that says
/// `override: allowed` ([`InForce::named`]).
#[derive(Debug)]
struct Named {
    /// The binding's place in the document.
    binding: u32,
    /// The profile's name, as the document writes it.
    name: Box<str>,
    /// The name's number in this process ([`numbered`]), `None` where the process has none left: a
    /// pair naming the profile is declined, and one naming the binding's own profile keeps no name.
    number: Option<NonZeroU16>,
    /// What the engine holds of the document that decides a request which names the profile, as
    /// [`AppliedSpec::take_named`] builds it. `None` for the binding's own profile.
    document: Option<InForce>,
}

/// What [`InForce::named`] answers of a name its binding takes: the
/// document held for the name, none for the binding's own profile, beside
/// the name's number.
pub(super) type Nameable<'d> = (Option<&'d InForce>, Option<NonZeroU16>);

/// A request named a profile its binding cannot take ([`InForce::named`]).
#[derive(Debug)]
pub(super) struct NoSuchProfile;

/// What the one call for a request ([`InProcess::place`]) asks first for a
/// single request over a list, under one document. It is decided once,
/// where the document is put in force ([`InForce::of`]). A document held
/// for a profile a request names ([`InForce::named`]) says its own, which
/// the call for such a request reads ([`InProcess::place_overriding`]).
/// Under every word, a request that is not plain, or that states a route's rule, is asked a
/// decision; [`Self::Drawn`] names the one exception.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SingleFirst {
    /// A decision, handed the request as its maker; a plain request of a place one pick decides is
    /// answered that place inside it, ahead of its making.
    Decision,
    /// The request's place by one pick, ahead of the request's maker
    /// ([`Engine::singles_alone`](crate::engine::Engine::singles_alone)).
    /// # Invariants
    /// - One pick decides every single place, a charged one included, or each by a fact of the
    ///   request ([`FirstAsk::picked_by_request`]).
    /// - The pick is a plain request's whole answer ([`InForce::leases_or_samples`]), so nothing of
    ///   it is built.
    /// - A request whose pick keeps nobody is asked a decision behind that pick, as is one whose
    ///   charged place is under a limit of tokens ([`FirstAsk::picks_charged`]).
    Place,
    /// The worker the request names, its number read ahead of a decision: the spec names a target
    /// source ([`AppliedSpec::names_target`]).
    Target,
    /// Whether the request states a key of its place's sessions rule, asked ahead of its maker.
    /// # Invariants
    /// - One pick decides every single place for a request that states no key, and no sample is
    ///   kept ([`Engine::singles_alone_unkeyed`](crate::engine::Engine::singles_alone_unkeyed)).
    /// - The session table alone takes a word of a lease, so a keyless request's pick is its whole
    ///   answer ([`InForce::leases_or_samples`]) and nothing of that request is built.
    /// - A keyed request is its rule's: where [`FirstAsk::follows_settled`] holds it follows its
    ///   key's settled pin with no request made, owing the table the dispatch under no lease.
    /// - Else a keyed request is made with the key that test derived, and decided.
    Key,
    /// The request's place by its picker's draw of two rows, ahead of its maker; not where every
    /// single place is under a limit of tokens.
    /// # Invariants
    /// - The draw decides every single place, or each by a fact of the request
    ///   ([`FirstAsk::drawn_by_request`]).
    /// - A charged place counts, one under a limit of tokens too, but that one is not drawn: its
    ///   request is asked its whole decision ([`FirstAsk::draws_charged`]).
    /// - No binding reads a source of a routing value ([`AppliedSpec::names_key_source`]), so no
    ///   request states a key.
    /// - A count of sends is all that takes a word of a lease ([`InForce::owes_sends_alone`]), so
    ///   the place owes its send and nothing of a plain request is built for it.
    /// - Except a plain request with no budget, over sixteen workers or more, that a scorer holds
    ///   to its route's rule: its draw asks the rule of those it lands on, naming one it takes.
    Drawn,
    /// The request's place by one pick, ahead of its maker, where the place owes its send.
    /// # Invariants
    /// - The counts of sends, with an admission's load limits where a binding turns one on, are all
    ///   that take a word of a lease ([`FirstAsk::owes_sends_unadmitted`] says where none is owed).
    /// - One pick decides a single place for every request while every other single place's request
    ///   is made ([`Engine::singles_alone_or_made`](crate::engine::Engine::singles_alone_or_made)).
    /// - Nothing of a plain request of the first kind is built: its placement owes its send.
    Owing,
}

/// The bits of [`InForce::words`] that say the document's pairing: one of
/// [`OFF`], [`LENIENT`] and [`STRICT`].
const PAIRING: u8 = 0b11;
/// [`Pairing::Off`] in the bits of [`PAIRING`].
const OFF: u8 = 0;
/// [`Pairing::Lenient`] in the bits of [`PAIRING`].
const LENIENT: u8 = 1;
/// [`Pairing::Strict`] in the bits of [`PAIRING`].
const STRICT: u8 = 2;
/// The bit of [`InForce::words`] that is set where the document keeps a
/// sample of its decisions.
const SAMPLES: u8 = 0b100;
/// The bit of [`InForce::words`] that is set where a binding of the
/// document issues a session id.
const ISSUES: u8 = 0b1000;

/// The pairing the byte `words` says ([`InForce::words`]).
pub(super) const fn pairing_of(words: u8) -> Pairing {
    match words & PAIRING {
        OFF => Pairing::Off,
        STRICT => Pairing::Strict,
        _ => Pairing::Lenient,
    }
}

/// The bit of [`InForce::words`] that is set where a binding of the
/// document lets a request name the profile that decides it.
const NAMES: u8 = 0b1_0000;

/// Whether the byte `words` says that its document keeps a sample
/// ([`InForce::words`]).
pub(super) const fn samples_of(words: u8) -> bool {
    words & SAMPLES != 0
}

/// Whether the byte `words` says that a binding of its document issues a
/// session id ([`InForce::words`]).
pub(super) const fn issues_of(words: u8) -> bool {
    words & ISSUES != 0
}

/// Whether the byte `words` says that a binding of its document lets a
/// request name its profile ([`InForce::words`]).
pub(super) const fn names_of(words: u8) -> bool {
    words & NAMES != 0
}

/// The bit of [`InForce::words`] set where the document may keep a request on a ticket of its
/// host's own: its host holds requests, and an admission of it holds them under `enforce`.
#[cfg(feature = "follower")]
const HOLDS: u8 = 0b10_0000;

/// Whether the byte `words` says that its document may keep a request on
/// a ticket of its host's own ([`InForce::words`]).
#[cfg(feature = "follower")]
pub(super) const fn holds_of(words: u8) -> bool {
    words & HOLDS != 0
}

/// The bit of [`InForce::words`] that is set where a profile of the
/// document places by a ring.
const RINGS: u8 = 0b100_0000;

/// Whether the byte `words` says that a profile of its document places by
/// a ring ([`InForce::words`]).
pub(super) const fn rings_of(words: u8) -> bool {
    words & RINGS != 0
}

/// The bit of [`InForce::words`] that is set where [`InForce::lists`]. The
/// engine reads it itself, at the entry that takes a host's wait.
const PUTS_OUT: u8 = 0b1000_0000;

/// Whether the byte `words` says that an admission of its document may put
/// a placed request out ([`InForce::words`]).
pub(super) const fn puts_out_of(words: u8) -> bool {
    words & PUTS_OUT != 0
}

/// The read depth, in block hashes, at or under which [`InForce::warn_of_estimate_depth`] warns:
/// the default of `view.max_block_hashes`.
const ESTIMATE_DEPTH_WARNED: usize = 256;

impl InForce {
    /// Warns where a match or a load limit reads `sent.uncached_tokens` and the view reads
    /// [`ESTIMATE_DEPTH_WARNED`] block hashes or fewer. The warning states the depth in blocks: a
    /// block's token size is learned only at run time. Every such load limit is warned of: the
    /// document does not say whether its host reads the estimate off a lent tree, by the tree's own
    /// bound, or at the whole prompt.
    fn warn_of_estimate_depth(spec: &AppliedSpec) {
        let depth_blocks = spec.max_block_hashes();
        let engine = spec.engine();
        let by_match = engine.matches_by_estimate();
        let by_line = engine.admitted().is_some_and(|admitted| admitted.sized());
        if (by_match || by_line) && depth_blocks <= ESTIMATE_DEPTH_WARNED {
            warn!(
                generation = spec.generation(),
                depth_blocks,
                by_match,
                by_line,
                "a binding's match or an admission's load limit reads a request's estimated uncached tokens, and a hashed source of that estimate reads no deeper than `view.max_block_hashes` blocks of a prompt: what a worker holds past that depth counts as uncached there"
            );
        }
    }

    /// Warns of each binding that reads no source of a routing key and names a profile scoring by
    /// a `consistent-hash` stage with no `prefix_tokens` ([`AppliedSpec::keyless_rings`]): the
    /// ring places nothing for it. Bindings are named by their place, counted from zero.
    fn warn_of_keyless_rings(spec: &AppliedSpec) {
        let places = spec.keyless_rings();
        if places.is_empty() {
            return;
        }
        let places: Vec<String> = places.iter().map(u32::to_string).collect();
        warn!(
            generation = spec.generation(),
            bindings = %places.join(", "),
            "a binding reads no source of a routing key, and a profile it names scores by a consistent-hash stage with no prefix_tokens: no request of the binding carries a key, and that stage scores every worker 0 for a request with none"
        );
    }

    /// Warns once, at the document's start, of each value of `view.priority.values` that no
    /// request can claim: its number stands above every cap the document holds
    /// (`TenantBands::unclaimed`), so a request carrying it is cut to its tenant's cap. A
    /// document with no table says nothing.
    fn warn_of_unclaimed_priorities(spec: &AppliedSpec) {
        let unclaimed: Vec<String> = spec
            .engine()
            .unclaimed_priorities()
            .map(|(value, at)| format!("{value} ({at})"))
            .collect();
        if unclaimed.is_empty() {
            return;
        }
        warn!(
            generation = spec.generation(),
            values = %unclaimed.join(", "),
            "no request can claim these values of `view.priority`, which stand above every tenant's cap, so a request that carries one is cut to its tenant's cap: write a `max_priority` under `tenants`, for the tenants that may claim them or for `\"*\"`"
        );
    }

    /// Warns, naming each path, where a queue lets its requests be evicted (`preemptible`) and no
    /// queue over it writes `can_preempt: true` ([`AppliedSpec::unreached_preemptible`]). The
    /// spec loads, but nothing evicts a request of such a queue, and nothing else says so.
    fn warn_of_unreached_preemptible(spec: &AppliedSpec) {
        let paths = spec.unreached_preemptible();
        if paths.is_empty() {
            return;
        }
        warn!(
            generation = spec.generation(),
            queues = %paths.join(", "),
            "a queue writes `preemptible`, and no queue over it writes `can_preempt: true`: nothing evicts a request of the queue, so the word has no effect"
        );
    }

    /// Says one line, and no warning, where an admission that is on has a `share` of `auto`,
    /// written or left out, and the host states no count of hosts
    /// ([`StageRegistry::stating_hosts`](crate::stages::StageRegistry::stating_hosts)). Several
    /// such hosts under one spec each take the whole, and no request says it.
    fn say_of_one_host_alone(spec: &AppliedSpec) {
        let admitted = spec.engine().admitted();
        if admitted.is_some_and(|admitted| admitted.alone()) {
            info!(
                generation = spec.generation(),
                "an admission's `share` is `auto` and this host states no count of hosts: it is one host alone, and takes the whole of each load limit and each rate limit"
            );
        }
    }

    /// Warns of each binding of `pd-pair` or `epd` that stands behind a `single` binding which can
    /// take the prefill of a pair of a model the two share
    /// ([`Engine::pairs_behind_singles`](crate::engine::Engine::pairs_behind_singles)): that pair
    /// is declined, and its binding is not asked. Bindings are named by their place, counted from
    /// zero. Nothing is refused: the order still answers the models the two do not share.
    fn warn_of_pairs_behind_singles(spec: &AppliedSpec) {
        let behind = spec.engine().pairs_behind_singles();
        if behind.is_empty() {
            return;
        }
        let places: Vec<String> = behind
            .iter()
            .map(|(pair, single)| format!("{pair} behind {single}"))
            .collect();
        warn!(
            generation = spec.generation(),
            bindings = %places.join(", "),
            "a binding of pd-pair or epd stands behind a binding of the single plan that shares a model with it: a pair's request that the single binding matches is declined, so write the pair's bindings first"
        );
    }

    /// Warns of each binding an earlier one hides
    /// ([`Engine::hidden_bindings`](crate::engine::Engine::hidden_bindings)), by place from zero.
    fn warn_of_hidden_bindings(spec: &AppliedSpec) {
        let hidden = spec.engine().hidden_bindings();
        if hidden.is_empty() {
            return;
        }
        let places: Vec<String> = hidden
            .iter()
            .map(|(binding, first)| format!("{binding} behind {first}"))
            .collect();
        warn!(
            generation = spec.generation(),
            bindings = %places.join(", "),
            "a binding stands behind one of its plan that asks nothing of a request and matches every model it matches: that one takes each of its requests, so write it first or remove it"
        );
    }

    /// What the engine holds of `spec`, under the next number of the
    /// process.
    pub(super) fn of(spec: AppliedSpec) -> Self {
        let generation = spec.generation();
        let mut collapses = ProfileCollapses::default();
        let document = Self::build(spec, None, &mut collapses);
        collapses.warn(generation);
        document
    }

    fn build(mut spec: AppliedSpec, base: Option<u64>, collapses: &mut ProfileCollapses) -> Self {
        let applied = next_applied();
        let thread_keeps_under = base.unwrap_or(applied);
        // The generation says the number it is held under: a request's
        // maker is handed the generation alone, and finds a list's value
        // by it ([`InProcess::members_under`]).
        spec.hold_under(applied, thread_keeps_under);
        // What a send under no lease takes of this document where it is
        // counted: its end is told while the document stands.
        let ends_unleased = match u32::try_from(applied) {
            Ok(number) if spec.engine().ends_sends() => number.checked_add(1).unwrap_or(0),
            _ => 0,
        };
        // A named profile's document is held as any document is, under a
        // number of its own: a list's value is made under each.
        let named = spec.take_named().into_iter().map(|named| Named {
            binding: named.binding,
            number: numbered(&named.name),
            name: named.name,
            document: named
                .spec
                .map(|spec| Self::build(spec, Some(thread_keeps_under), collapses)),
        });
        let named = named.collect();
        let samples = spec.engine().explain_sample() != 0;
        // `tells_ends` reads the whole set, the true-up's words included, unlike
        // [`InForce::hears`]: a limit's true-up takes the end of a lease.
        let hears = spec.engine().hears_untrued();
        let hears_beside_table = spec.engine().hears_beside_table();
        let tells_ends = spec.engine().hears().contains(EventKind::Completed);
        let needs = spec.needs();
        let seat_flags = spec.engine().seat_flags();
        let any_shadow = seat_flags & SHADOWS != 0;
        let any_second = seat_flags & (SHADOWS | CANARIES) != 0
            || (spec.engine().matches_requests() && needs.affinity);
        let engine = spec.engine();
        let held_bands = engine.admitted().and_then(|admitted| admitted.held_bands());
        let cuts_bands = engine.cuts_bands();
        let least_cap = engine.least_cap();
        let on = engine.admitted();
        let settles = on.is_some_and(|on| on.trues_up());
        let lists = on.is_some_and(|on| on.puts_out());
        let admits = on.is_some();
        let charges = on.is_some_and(|on| on.has_limits());
        let sizes = on.is_some_and(|on| on.sized());
        let sizes_encode = sizes && engine.sizes_epd();
        let load_limits_encoders = on.is_some_and(|on| on.reads_encoders());
        let holds_labels = engine.holds_labels();
        // Not under a shadow: its profile decides on the same borrow of the thread's buffers.
        let fronts_first_asks = engine.fronts_by_rank()
            && !any_shadow
            && !samples
            && !hears.contains(EventKind::Issued);
        let leases_or_samples = hears.intersects(EventSet::LEASE) || samples;
        let owes_sends_alone = engine.owes_sends_alone();
        // One row a profile: its label, and what a leased placement it
        // decided is told. The document's word on an end is every row's.
        let told = |at| Told::of(tells_ends, !engine.placed_by_rule(at));
        let labels = labels::of(&spec, collapses);
        let labels = labels.iter().zip(0u16..);
        let labels = labels.map(|(label, at)| (*label, told(at))).collect();
        let (first_ask, single_first) = FirstAsk::of(
            &spec,
            hears_beside_table,
            leases_or_samples,
            samples,
            owes_sends_alone,
        );
        Self {
            hears,
            hears_beside_table,
            leases_or_samples,
            owes_sends_alone,
            single_first,
            first_ask,
            labels,
            signals: needs.signal_cells,
            labels_road: holds_labels || admits,
            holds_labels,
            picks_labelled: !leases_or_samples && engine.picks_labelled(),
            picks_retries: !leases_or_samples && engine.some_retry_alone(),
            asks_ahead: needs.signal_cells || holds_labels || admits,
            keepers_read_signals: engine.keepers_read_signals(),
            reads_loads: needs.loads || needs.signal_cells,
            any_shadow,
            pair_beside: match (held_bands, admits, any_shadow) {
                (Some(_), _, _) => PairBeside::Holds,
                (None, true, _) => PairBeside::Judges,
                (None, false, true) => PairBeside::Shadows,
                (None, false, false) => PairBeside::Nothing,
            },
            // No band lies in a range whose ends are crossed.
            held_bands: held_bands.unwrap_or((1, 0)),
            cuts_bands,
            least_cap,
            settles,
            lists,
            settles_alone: settles && !lists,
            tells_ends,
            tells_in_line: spec.generation(),
            tells_own: spec.generation(),
            unborne: None,
            any_second,
            admits,
            charges,
            limits_estimate: on.is_some_and(|on| on.takes_estimates()),
            sizes,
            sizes_encode,
            load_limits_encoders,
            fronts_first_asks,
            samples,
            kept: Mutex::default(),
            spec,
            applied,
            shadow_tables: OnceLock::new(),
            named,
            thread_keeps_under,
            ends_unleased,
        }
    }

    /// The document behind `standing`, the one it replaces (`None` for an engine's first). It sets
    /// [`Self::unborne`], and sets a number apart: for [`Self::tells_in_line`] where an admission
    /// holds requests, states a limit of tokens or may put a request out; for [`Self::tells_own`]
    /// where it states a limit of tokens or may put a request out. A document that only holds
    /// requests tells its leases' words by its own number: the engine hears where a booking ends.
    /// The number apart sends a decode call's issue, or a lease's word, out of line, so the issue
    /// in line holds no instruction of a booking and the word in line none of a limit.
    ///
    /// # Invariants
    /// - The number apart is the one above the document's own, which no lease told under it bears;
    ///   at the last number, [`Self::unborne`], or its own where none, and the side issues in line.
    /// - Each number is above the one before, and the apply of the document bearing that number
    ///   stores the engine's number first ([`InProcess::apply`]: must agree with `number_first`).
    /// - So no thread that kept this document meets a lease of the next in line.
    pub(super) fn behind(mut self, standing: Option<&Self>) -> Self {
        let own = self.spec.generation();
        self.unborne = match standing {
            None => own.checked_sub(1),
            Some(stood) => {
                let below = own.checked_sub(1);
                let between = below.filter(|below| *below > stood.spec.generation());
                stood.unborne.or(between)
            }
        };
        let unborne = self.unborne;
        let apart = |own: u64| own.checked_add(1).or(unborne).unwrap_or(own);
        if self.pair_beside == PairBeside::Holds || self.settles || self.lists {
            self.tells_in_line = apart(own);
        }
        if self.settles || self.lists {
            self.tells_own = self.tells_in_line;
        }
        let named = self.named.iter_mut();
        for named in named.filter_map(|named| named.document.as_mut()) {
            if named.pair_beside == PairBeside::Holds || named.settles || named.lists {
                named.tells_in_line = apart(named.spec.generation());
            }
            if named.settles || named.lists {
                named.tells_own = named.tells_in_line;
            }
        }
        self
    }

    /// The generation behind whose leases a decode call issues its side
    /// in line ([`Self::tells_in_line`]).
    #[inline(always)]
    pub(super) const fn tells_in_line(&self) -> u64 {
        self.tells_in_line
    }

    /// The generation whose leases are told their words in line
    /// ([`Self::tells_own`]).
    #[inline(always)]
    pub(super) const fn tells_own(&self) -> u64 {
        self.tells_own
    }

    /// The document's words in one byte, read by one load: [`PAIRING`], [`SAMPLES`], [`ISSUES`],
    /// [`NAMES`] and [`RINGS`] for an engine's host; [`PUTS_OUT`] and, under the feature
    /// `follower`, `HOLDS` for the engine itself.
    pub(super) fn words(&self) -> u8 {
        let pairing = match self.spec.pairing() {
            Pairing::Off => OFF,
            Pairing::Lenient => LENIENT,
            Pairing::Strict => STRICT,
        };
        let samples = if self.samples { SAMPLES } else { 0 };
        let issues = if self.spec.issues_session_ids() {
            ISSUES
        } else {
            0
        };
        let names = if self.spec.engine().names_any() {
            NAMES
        } else {
            0
        };
        let rings = if self.spec.needs().ring { RINGS } else { 0 };
        let words = pairing | samples | issues | names | rings;
        let words = words | if self.lists { PUTS_OUT } else { 0 };
        #[cfg(feature = "follower")]
        {
            let engine = self.spec.engine();
            let admitted = engine.admitted();
            if engine.host_holds() && admitted.is_some_and(|held| held.enforces()) {
                return words | HOLDS;
            }
        }
        words
    }

    /// The document held for the profile `name` under the binding at `binding`, beside the name's
    /// number ([`numbered`]). `None` under a binding that does not say `override: allowed`: the
    /// name is ignored there, and this document decides.
    ///
    /// # Errors
    ///
    /// [`NoSuchProfile`] under a binding that says `override: allowed`,
    /// where `name` is no profile the binding could name. The document
    /// writes none of that name, or the validator would refuse it with the
    /// binding's `profile` written so.
    pub(super) fn named(
        &self,
        binding: u32,
        name: &[u8],
    ) -> Result<Option<Nameable<'_>>, NoSuchProfile> {
        let by_name = |named: &Named| named.name.as_bytes().cmp(name);
        let found = self.nameable(binding, |allowed| allowed.binary_search_by(by_name).ok())?;
        Ok(found.map(|named| (named.document.as_ref(), named.number)))
    }

    /// [`Self::named`] for the name a pair's placement kept by `number`:
    /// what decides a later decision of that pair under this document
    /// ([`InProcess::decode_placed`]).
    ///
    /// # Errors
    ///
    /// [`NoSuchProfile`], as [`Self::named`] answers it: this document's
    /// binding says `override: allowed` and cannot take the name.
    pub(super) fn kept(
        &self,
        binding: u32,
        number: NonZeroU16,
    ) -> Result<Option<&Self>, NoSuchProfile> {
        let by_number = |named: &Named| named.number == Some(number);
        let found = self.nameable(binding, |allowed| allowed.iter().position(by_number))?;
        Ok(found.and_then(|named| named.document.as_ref()))
    }

    /// The name a pair's placement kept by `number`, as this document writes it, for the frame of
    /// its decode call ([`Placement::decode_asked`](crate::tracking::Placement::decode_asked)).
    /// A name has one number in the process, whichever binding it stands under. `None` where no
    /// binding of this document lets a request name a profile of that number.
    #[cfg(feature = "follower")]
    pub(super) fn name_of(&self, number: NonZeroU16) -> Option<&str> {
        let mut kept = self.named.iter();
        let kept = kept.find(|named| named.number == Some(number))?;
        Some(&kept.name)
    }

    /// The one `find` finds among the profiles a request of the binding at
    /// `binding` may name, which stand in name order. `None` under a
    /// binding that lets a request name none.
    ///
    /// # Errors
    ///
    /// [`NoSuchProfile`] where the binding lets a request name a profile
    /// and `find` finds none. So too where the binding says the word and
    /// no profile stands for it. A pair's binding whose two sides differ
    /// has no own profile to stand there, and every other one may be a
    /// profile it could not take, or one whose document was let go
    /// ([`AppliedSpec::take_named`]).
    fn nameable(
        &self,
        binding: u32,
        find: impl FnOnce(&[Named]) -> Option<usize>,
    ) -> Result<Option<&Named>, NoSuchProfile> {
        let from = self.named.partition_point(|named| named.binding < binding);
        let upto = self.named.partition_point(|named| named.binding <= binding);
        let allowed = &self.named[from..upto];
        if allowed.is_empty() {
            // No profile stands for the binding: the binding's own word
            // says whether a name is ignored there or declined.
            let says = self.spec.engine().lets_name(binding);
            return if says { Err(NoSuchProfile) } else { Ok(None) };
        }
        let at = find(allowed).ok_or(NoSuchProfile)?;
        Ok(Some(&allowed[at]))
    }

    /// The documents held for the profiles a request may name
    /// ([`Self::named`]).
    fn named_documents(&self) -> impl Iterator<Item = &Self> {
        self.named
            .iter()
            .filter_map(|named| named.document.as_ref())
    }

    /// Whether `kind` is among the kinds of event the document takes
    /// ([`Self::hears`]). A decision asks it of a word on a lease.
    #[inline]
    pub(super) fn takes(&self, kind: EventKind) -> bool {
        self.hears.contains(kind)
    }

    /// Whether anybody reads the best rows of the trace of a decision kept behind a placement: a
    /// kept sample and a stage that takes the issue are its two readers. Under neither, such a
    /// decision names no best row and runs no pass over its scores for them.
    #[inline]
    pub(super) fn reads_best_rows(&self) -> bool {
        self.samples || self.takes(EventKind::Issued)
    }

    /// Whether the document takes a word on a lease ([`EventSet::LEASE`],
    /// [`Self::hears`]). Under a document that takes none, a single request
    /// costs no lease, no id and no word, and a plain one is answered a
    /// place where one pick decides its place and lands
    /// ([`Decided::Alone`](crate::engine::Decided::Alone)).
    #[inline]
    pub(super) fn hears_leases(&self) -> bool {
        self.hears.intersects(EventSet::LEASE)
    }

    /// Whether the document takes a word on the lease of a pick its session table said `verdict`
    /// of. Of a pick the table has no word for, it is the answer of what stands beside the table,
    /// a stage or a count of sends: the table passes such a pick's dispatch by.
    #[inline]
    pub(super) fn hears_leases_of(&self, verdict: SessionVerdict) -> bool {
        let hears = match verdict {
            SessionVerdict::None => self.hears_beside_table,
            _ => self.hears,
        };
        hears.intersects(EventSet::LEASE)
    }

    /// Whether the document takes a word on the lease of a pair's first pick, the request stating
    /// a session key where `keyed`. The table takes one of a keyed pair's alone, having no word for
    /// either side of a keyless pair ([`Self::hears_leases_of`]). The key is asked, not the two
    /// verdicts, as no pair's decision is read ahead of its issue: a keyed pair under a binding
    /// with no rule keeps a lease the table has no use for.
    #[inline]
    pub(super) fn hears_leases_of_pair(&self, keyed: bool) -> bool {
        self.hears_beside_table.intersects(EventSet::LEASE)
            || (keyed && self.hears.intersects(EventSet::LEASE))
    }

    /// Whether an admission of the document that keeps a booking may hold
    /// a request of the band `priority`: the band lies in the one range
    /// over those admissions' bands. A request of a band outside it is
    /// held by none of them, and is decided as under a document that
    /// keeps none.
    #[inline]
    pub(super) const fn holds_band(&self, priority: i32) -> bool {
        self.held_bands.0 <= priority && priority <= self.held_bands.1
    }

    /// The label of the profile at `position` in the document, and the
    /// empty label where the document holds no profile there
    /// ([`Loaded::label_at`]).
    #[inline]
    pub(super) fn label_at(&self, position: u16) -> &'static str {
        let label = self.labels.get(usize::from(position));
        label.map_or("", |(label, _)| *label)
    }

    /// The label of the profile at `position` and what a leased placement it decided is told
    /// ([`Loaded::told_at`]). Where no profile stands there: the empty label, and the word of a
    /// picker that picks by itself, as no profile leaves such a placement to a sessions rule.
    #[inline]
    pub(super) fn told_at(&self, position: u16) -> (&'static str, Told) {
        let told = self.labels.get(usize::from(position));
        told.copied()
            .unwrap_or_else(|| ("", Told::of(self.tells_ends, true)))
    }

    /// What hears a word of a lease issued under `generation`, an earlier one than the document's
    /// ([`Engine::stood_by`](crate::engine::Engine::stood_by) says what). The lease's dispatch is
    /// counted apart, by every count of sends in force
    /// ([`lease_events::of_host`](crate::engine::lease_events::of_host)). Asked the document's own
    /// generation or one above it, it answers every stage the document kept, and of a stage it
    /// built no more than the part that hears on: a caller that may hold such a lease tests the
    /// number first (`InForce::hearing`).
    #[inline]
    pub(super) fn stood_at(&self, generation: u64) -> Stood<'_> {
        self.spec.engine().stood_by(generation)
    }

    /// What hears a word of a lease issued under `generation`, of any generation, for a host that
    /// tells a lease's words off a file of its own. `None` above the document's generation: no
    /// stage of this engine booked such a lease.
    #[cfg(feature = "controller")]
    fn hearing(&self, generation: u64) -> Option<Stood<'_>> {
        match generation.cmp(&self.spec.generation()) {
            std::cmp::Ordering::Equal => Some(self.spec.engine().stands()),
            std::cmp::Ordering::Less => Some(self.stood_at(generation)),
            std::cmp::Ordering::Greater => None,
        }
    }

    /// Pushes `decision` of the request `id` names, taken at `at`, onto the document's ring, under
    /// `binding` (the position its request resolved to) and with what a single's shadow said. The
    /// push states the document's own number, so no push of its own starts the ring over.
    pub(super) fn keep_sample(
        &self,
        id: &[u8],
        binding: Option<u32>,
        at: Instant,
        decision: &Decision,
        shadow: Option<Shadowed>,
    ) {
        let taken = (at, GatewayId::LOCAL, id);
        let mut kept = self.kept.lock();
        kept.push(self.applied, binding, taken, decision, shadow, [None; 2]);
    }

    /// The newest decision kept of the request `request_id` names, in this document's ring or that
    /// of a document held for a profile a request named ([`Self::named`]). A record names its
    /// profile by its place, which is one place under each.
    pub(super) fn kept_sample(&self, request_id: &[u8]) -> Option<DecisionRecord> {
        let own = {
            let kept = self.kept.lock();
            kept.find(self.applied, GatewayId::LOCAL, fingerprint(request_id))
        };
        let named = self.named_documents();
        let named = named.filter_map(|document| document.kept_sample(request_id));
        own.into_iter().chain(named).max_by_key(|record| record.at)
    }

    /// Counts what a shadow said, for its binding, in the table of the
    /// place it was asked: beside a single request, or beside a side of a
    /// pair. The tables are allocated at the first count.
    pub(super) fn count_shadow(&self, said: Shadowed, asked: ShadowSide) {
        let counts = self.shadow_tables.get_or_init(Box::<ShadowCounts>::default);
        let count = counts.of(said.binding, asked, said.kind);
        count.fetch_add(1, Ordering::Relaxed);
    }

    /// Tells `each` every shadow count under the document and answers the document's number: of
    /// each binding that names a shadow, by each side its plan asks one at and each kind, zeros
    /// too. It takes no lock and allocates nothing.
    pub(super) fn shadow_counts(&self, mut each: impl FnMut(ShadowCount)) -> u64 {
        let (engine, counts) = (self.spec.engine(), self.shadow_tables.get());
        // Which sides each row counts by, a side at its place.
        let mut due = [[false; ShadowSide::COUNT]; SHADOW_ROWS];
        for at in (0..).take_while(|&at| engine.binding_at(at).is_some()) {
            let word = engine.shadow_at(at);
            let single = word.is_some_and(|(_, rows)| rows != ShadowRows::Sides);
            let [prefill, decode] = PairSide::BOTH.map(|side| engine.shadows_side(at, side));
            let row = &mut due[(at as usize).min(SHADOW_ROWS - 1)];
            for side in ShadowSide::ALL {
                row[side.index()] |= match side {
                    ShadowSide::Single => single,
                    ShadowSide::Prefill => prefill,
                    ShadowSide::Decode | ShadowSide::DecodeAgain => decode,
                };
            }
        }
        for (binding, due) in (0..).zip(due) {
            for side in ShadowSide::ALL.into_iter().filter(|side| due[side.index()]) {
                for kind in ShadowKind::ALL {
                    let cell = counts.map(|counts| counts.of(binding, side, kind));
                    let own = cell.map_or(0, |cell| cell.load(Ordering::Relaxed));
                    // A shadow asked beside a request that named its
                    // profile counts for the same binding.
                    let named = self.named_documents();
                    let named = named.filter_map(|document| document.shadow_tables.get());
                    let named = named.map(|counts| counts.of(binding, side, kind));
                    let count = own + named.map(|cell| cell.load(Ordering::Relaxed)).sum::<u64>();
                    each(ShadowCount {
                        binding,
                        side,
                        kind,
                        count,
                    });
                }
            }
        }
        self.applied
    }

    /// Tells `each` every count of [`Self::shadow_counts`] with what it
    /// grew by since `last` read it ([`Loaded::shadow_growth`]). `last` is
    /// told the document's number ahead of the first count, so a count it
    /// read under another document grew by itself whole.
    pub(super) fn shadow_growth(
        &self,
        last: &mut ShadowsRead,
        mut each: impl FnMut(ShadowCount, u64),
    ) {
        last.under(self.applied);
        self.shadow_counts(|count| each(count, last.grew(count)));
    }

    fn profile_labels(&self) -> Vec<&'static str> {
        let mut labels = Vec::with_capacity(self.labels.len());
        let mut seen = HashSet::with_capacity(self.labels.len());
        for &(label, _) in self
            .labels
            .iter()
            .chain(self.named_documents().flat_map(|named| &named.labels))
        {
            if seen.insert(label) {
                labels.push(label);
            }
        }
        labels
    }
}

/// The policy document an engine decides under, as it stood when it was asked for
/// ([`InProcess::spec`]). It reads as the document, and keeps showing it while the engine takes
/// new ones ([`InProcess::apply`]): what a caller reads of it, the place it asks of it and the
/// pick it makes under it ([`InProcess::pick`]) are one document's. Each copy is one counted
/// reference that keeps the document alive: a caller lets a handle go with the work it asked it
/// for. A caller that reads one word of the document at each request asks
/// [`DecisionEngine::with_spec`](crate::engine::DecisionEngine::with_spec), which borrows the
/// document for the call through the reference its thread keeps.
#[derive(Clone, Debug)]
pub struct SpecHandle(pub(super) Arc<InForce>);

impl Deref for SpecHandle {
    type Target = AppliedSpec;

    fn deref(&self) -> &AppliedSpec {
        &self.0.spec
    }
}

impl SpecHandle {
    /// `engine` with this handle's document, as one decision reads it ([`Loaded`]), whatever
    /// document is in force by then: for a host that decides a request under the document of the
    /// state the request read. `engine` is the engine the handle was asked of. The value borrows
    /// the handle: taking it counts nothing.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a store's world asks it for a deciding thread")
    )]
    pub(crate) fn under<'a>(&'a self, engine: &'a InProcess) -> Loaded<'a, 'a> {
        engine.under(&self.0)
    }

    /// Distinct labels of the profiles in this document, including override variants.
    #[must_use]
    pub fn profile_labels(&self) -> Vec<&'static str> {
        self.0.profile_labels()
    }

    /// Weak witness that stays alive until every thread releases this spec generation.
    #[must_use]
    pub fn live_witness(&self) -> Weak<dyn Any + Send + Sync> {
        Arc::downgrade(&self.0) as Weak<dyn Any + Send + Sync>
    }
}

thread_local! {
    /// The document this thread read last, of any engine: one counted reference
    /// ([`InProcess::in_force`] says when it is let go).
    static KEPT: Cell<Option<Rc<Kept>>> = const { Cell::new(None) };
}

/// One counted reference of a document, as a thread keeps it ([`KEPT`]).
#[derive(Debug)]
struct Kept(Arc<InForce>);

/// What an engine holds of the document in force, as one entry read it ([`InProcess::in_force`]):
/// a decision ends under the document it began under. It is one count on its thread's own
/// reference ([`Kept`]), neither `Send` nor `Sync`: a future that held it across an await could be
/// spawned on no runtime that moves its tasks, so every entry, and the engine's task
/// ([`InProcess::run`]), reads the document in plain functions.
#[derive(Debug)]
pub(in crate::engine) struct AtEntry(Rc<Kept>);

impl Deref for AtEntry {
    type Target = InForce;

    #[inline(always)]
    fn deref(&self) -> &InForce {
        let Kept(document) = &*self.0;
        document
    }
}

impl<'d> Loaded<'_, 'd> {
    /// The label of the profile at `position` ([`Self::label_at`]) and what a leased placement it
    /// decided is told ([`Told`]): whether it tells its end ([`InForce::tells_ends`]), and whether
    /// the profile's picker picks by itself, so a sessions rule that read a request's key stood
    /// over it as an override ([`Placement::key_read`](crate::tracking::Placement::key_read)).
    #[inline]
    pub(crate) fn told_at(self, position: u16) -> (&'static str, Told) {
        self.document.told_at(position)
    }

    /// What hears a word of a lease issued under `generation`, by the
    /// document this value holds ([`InForce::hearing`]): `None` for a
    /// lease of a generation above that document's.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn hearing(self, generation: u64) -> Option<Stood<'d>> {
        self.document.hearing(generation)
    }
}

impl InProcess {
    /// Says what an engine says of `spec` where it takes a document: a warning for an estimate of
    /// uncached tokens its view reads at 256 block hashes or fewer, one for a hash ring no request
    /// of its binding can key, one for a pair's binding behind a `single` one, one for a binding
    /// an earlier one hides, one for the values
    /// of its priority table no request can claim, and one where a queue permits eviction with
    /// `preemptible` but no higher queue sets `can_preempt: true`.
    /// It then logs an admission's `share` of `auto` at info level if no host count is stated.
    /// Each is said once for the document. Documents held for its named profiles say nothing.
    ///
    /// An engine says them itself where it starts and where it puts a document in force, so a host
    /// that runs an engine does not call this. It is for a host that checks a document and starts
    /// no engine, called behind that host's own check: a document it refuses says its refusal
    /// alone.
    pub fn warn_of_start(spec: &AppliedSpec) {
        InForce::warn_of_estimate_depth(spec);
        InForce::warn_of_keyless_rings(spec);
        InForce::warn_of_pairs_behind_singles(spec);
        InForce::warn_of_hidden_bindings(spec);
        InForce::warn_of_unclaimed_priorities(spec);
        InForce::warn_of_unreached_preemptible(spec);
        InForce::say_of_one_host_alone(spec);
    }

    /// Puts `spec` in force for the next decision; one under way, and a call placing a request
    /// ([`Self::place`]), ends under the document it began under. Across the call stand the
    /// engine's clock; its session table, under the new document's two times; its record of sent
    /// prompts, which a document keying a model's record another way (another index kind, or other
    /// boundaries under a hash index) can start anew; each profile's stages whose build did not
    /// change (`AppliedSpec::keep_from`); and each count of sends under the same settings. Any
    /// other count is built new and takes a copy ([`Engine::succeed`]); a load limit's count can go
    /// on with another standing count (`Engine::keep_from`). Every other stage, a registered one
    /// too, starts empty and hears no word of a lease issued under the standing document; a plugin
    /// hears on through its stage built anew ([`say`]). A host must publish each worker list again
    /// with a fresh [`ListCell`] after `apply` (as the gateway and controller do via
    /// `WorkerRegistry::publish_again`). Without republishing, each apply adds another value to
    /// the list's cell chain that stays allocated and walked past until the list is published again
    /// ([`LentList`]). While the task ([`Self::run`]) tells a snapshot, a call reads the one
    /// before. A joining list reads each worker's latest publication, including withdrawals.
    /// # Invariants
    /// - After `apply` succeeds, the host publishes each worker list again with a fresh
    ///   [`PublishedList`] or [`ListCell`] so lookups under the in-force document hit the cell's
    ///   first slot and superseded values are freed once ongoing decisions finish.
    /// - On return, on this thread, the stages built new have heard every worker standing in the
    ///   registry the program handed ([`Self::set_registry`]): the first decision finds them told.
    /// - A program that hands no registry says each join again behind the call ([`Self::joined`]).
    /// - The records of sent prefixes hear the list and forget every worker that does not stand; a
    ///   join told here writes nothing to them.
    /// - The call holds the lock a change of membership is told under while it asks the program of
    ///   its workers ([`Members::standing`], [`Members::facts_of`]); no decision takes that lock.
    /// - An asking call that first says its host asks a controller waits for it, once per engine.
    ///   This call reaches no store: a store's word of membership locks the store, then this one.
    ///
    /// # Errors
    ///
    /// [`StaleGeneration`] where `spec`'s number is not above the standing document's. Nothing
    /// changes then, but for the count of the documents refused, which a scrape reads
    /// ([`Self::render_series`]).
    ///
    /// [`say`]: crate::engine::DecisionEngine::say
    /// [`LentList`]: crate::engine::LentList
    /// [`ListCell`]: crate::engine::ListCell
    /// [`PublishedList`]: crate::engine::PublishedList
    /// [`Members::standing`]: super::membership::Members::standing
    /// [`Members::facts_of`]: super::membership::Members::facts_of
    /// [`Engine::succeed`]: crate::engine::Engine::succeed
    pub fn apply(&self, spec: AppliedSpec) -> Result<(), StaleGeneration> {
        self.apply_inner(spec, |_| {})
    }

    /// As [`Self::apply`], calling `before_publish` with the built document's distinct profile
    /// labels (including surviving override variants) after override validation and before
    /// publication. Not called when `spec` is refused as stale.
    ///
    /// Runs under the lock a change of membership is told under, as [`Members::standing`] does:
    /// `before_publish` must not call [`Self::apply`], [`Self::apply_before_publish`],
    /// [`Self::joined`] or [`Self::forget`] on this engine, and may take a lock of its own only
    /// where no holder of that lock calls into this engine.
    ///
    /// # Errors
    ///
    /// [`StaleGeneration`] where `spec`'s number is not above the standing document's.
    ///
    /// [`Members::standing`]: super::membership::Members::standing
    pub fn apply_before_publish(
        &self,
        spec: AppliedSpec,
        before_publish: impl FnOnce(&[&'static str]),
    ) -> Result<(), StaleGeneration> {
        self.apply_inner(spec, |next| before_publish(&next.profile_labels()))
    }

    fn apply_inner(
        &self,
        mut spec: AppliedSpec,
        before_publish: impl FnOnce(&InForce),
    ) -> Result<(), StaleGeneration> {
        let _held = self.telling.lock();
        let standing = self.document.load_full();
        let (stood, offered) = (standing.spec.generation(), spec.generation());
        if offered <= stood {
            self.spec_rejected();
            return Err(StaleGeneration {
                standing: stood,
                offered,
            });
        }
        // The program is asked of its workers ahead of the first change: a
        // panic of its code leaves the engine as the call found it.
        let ids = self.members.standing_ids();
        spec.share_sessions(Arc::clone(&self.sessions));
        spec.keep_from(&standing.spec);
        let next = Arc::new(InForce::of(spec).behind(Some(&*standing)));
        before_publish(&next);
        if let Some(admitted) = next.spec.engine().admitted() {
            if admitted.reads_in_flight() {
                admitted.share_in_flight_wake(
                    self.in_flight_wake_id(),
                    Arc::clone(&self.in_flight_wake.0),
                );
            }
        }
        Self::warn_of_start(&next.spec);
        // The stages built new hear the standing workers before a decision reads them, each as
        // joined, then the list. A count built new takes over between the two: a join told here
        // finds it empty, and the list drops what it took over under an id that stands no more.
        let new = next.spec.engine().hearing(|made| made == offered);
        for id in ids.as_deref().unwrap_or_default() {
            // A worker that stands is no change of membership: its join states no instant, so a
            // count built new notes none of it. A row that count lays for the worker later stands
            // behind the worker's true last change, which the take-over brings.
            let joined = Membership::Added(*id);
            self.hears(&new, &joined, |new, _| {
                self.word_caught(|| new.membership_stages_at(&joined, &|| 0));
            });
        }
        next.spec.engine().succeed(standing.spec.engine());
        if let Some(ids) = &ids {
            self.told(&new, &Membership::Snapshot(ids));
        }
        // One instant serves the settle and the follow behind it: a limit that follows the count of
        // hosts settles the counters it took over again, by amounts still nothing. At the settle's
        // instant that pays and drops nothing; at a later one it would drop the refill between.
        let turned = Instant::now();
        // The standing document's limits settle their counters, the last step ahead of the swap:
        // its amounts pay the time a counter idled under that document, and the next document's
        // amounts pay the time behind this instant alone.
        if standing.charges {
            if let Some(admitted) = standing.spec.engine().admitted() {
                admitted.settle(&self.clock, turned);
            }
        }
        // The count of hosts is the engine's: this document's admissions that follow it stand at
        // the count stated so far from their first request on. Behind the take-over and the
        // settle: a limit writes its budget under the counters' locks, which the old amounts paid.
        self.follow_hosts(&next, turned);
        let (number, words) = (next.applied, next.words());
        // Where the standing document set this number apart ([`InForce::behind`]), a thread that
        // kept it could otherwise meet this one's lease in line. An entry between the stores reads
        // the standing one; this document's leases are issued after its store.
        let number_first = standing.tells_in_line() == offered;
        if number_first {
            self.applied.store(number, Ordering::Release);
        }
        // The standing engine took words during this call's work behind the take-over: under a
        // load limit the counts take over once more, last before the store, and new ones hear the
        // list again ([`Engine::succeed_again`]). A count kept is the standing one: it heard each.
        let list = ids.as_deref().map(Membership::Snapshot);
        let engine = next.spec.engine();
        engine.succeed_again(standing.spec.engine(), list.as_ref());
        // A host that asks a controller hears no load report under this document either, told
        // before the store: else a decision could file a ticket no turn comes for. The word's first
        // saying holds this lock (`Self::asks_a_controller`); a waiter tells the document it finds.
        if self.asks.load(Ordering::Acquire) {
            Self::hear_no_report(engine);
        }
        // The file of tickets is held from the store to the push, else a ticket of the new queues
        // would stand beside the old; its rooms first hear that tickets wait ([`Pushing::tells`]).
        // Lock order: `telling`, then the file, then the load limits' `kept` or the `feed`.
        let push = self.tickets.pushing();
        push.tells(&*next);
        // The digest a hello states is held from ahead of the store to behind it: a hello between
        // would state the standing document's digest with the new one in force.
        #[cfg(feature = "follower")]
        let mut digest = self.digest.0.lock();
        #[cfg(feature = "follower")]
        {
            *digest = next.spec.digest();
        }
        let reads_in_flight = next
            .spec
            .engine()
            .admitted()
            .is_some_and(|admitted| admitted.reads_in_flight());
        if reads_in_flight {
            self.reads_in_flight.store(true, Ordering::Release);
        }
        self.document.store(next);
        // A case's step runs here, behind the store.
        #[cfg(test)]
        tests::run_behind_the_store();
        #[cfg(feature = "follower")]
        drop(digest);
        // The document first, its number second: an entry that reads the new number finds the new
        // document. Until then a thread that kept the standing one decides under it once more;
        // the other way round, an entry between would keep the standing one under the new number.
        if !number_first {
            self.applied.store(number, Ordering::Release);
        }
        self.reads_in_flight
            .store(reads_in_flight, Ordering::Release);
        // The words a host reads by one load, behind the number: an
        // entry made behind a read of the next word finds the next
        // document.
        self.words.store(words, Ordering::Release);
        self.members.owe_read();
        self.loads.handed_again();
        // A ticket stays with the admission of its name: the document
        // that stands now says whether it still waits. The push ends the
        // hold of the file that the store began.
        push.applied(&*self.document.load_full(), Instant::now());
        self.spec_applied();
        Ok(())
    }

    /// What the engine holds of the document in force, read once at an entry, for one decision or
    /// one read, with no lock. Where the thread's [`KEPT`] document bears the engine's number (no
    /// two applied documents share one), the entry takes a count on the thread's reference;
    /// otherwise it reads the engine's cell and the thread keeps that ([`Self::read_anew`]).
    ///
    /// # Invariants
    /// - A replaced document is freed, with the stages the new one did not keep, where its last
    ///   holder lets it go: the apply, a decision under it, a [`SpecHandle`] or a thread.
    /// - Each thread keeps the one document it read last: at most one replaced document a thread,
    ///   held while it idles and let go at its next entry of an engine or at its end.
    /// - A stage whose drop blocks holds that entry meanwhile, once for each document replaced.
    /// - A drop that panics at an entry unwinds out of it. The process aborts where the entry is
    ///   made while the thread already unwinds, and where the drop runs at a thread's end.
    /// - An entry made inside another on one thread, as by a stage or a request's maker that asks
    ///   the engine, takes its count like any other.
    #[inline(always)]
    pub(in crate::engine) fn in_force(&self) -> AtEntry {
        let applied = self.applied.load(Ordering::Acquire);
        let kept = KEPT.try_with(|slot| {
            let kept = match slot.take() {
                Some(kept) if kept.0.applied == applied => kept,
                _ => self.read_anew(),
            };
            slot.set(Some(Rc::clone(&kept)));
            kept
        });
        AtEntry(kept.unwrap_or_else(|_| self.read_anew()))
    }

    /// The document in force read of the engine's cell, as a reference a thread keeps: one counted
    /// reference and one allocation, paid where the thread kept another document or none (each
    /// entry of a thread that asks two engines by turns).
    #[cold]
    #[inline(never)]
    fn read_anew(&self) -> Rc<Kept> {
        Rc::new(Kept(self.document.load_full()))
    }

    /// The engine with `document`, as one decision reads it.
    #[inline(always)]
    pub(in crate::engine) fn under<'d>(&self, document: &'d InForce) -> Loaded<'_, 'd> {
        Loaded {
            object: self,
            document,
            reserved: None,
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/document/tests.rs"]
pub(super) mod tests;
