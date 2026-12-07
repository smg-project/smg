//! What the engine holds of one policy document, and the engine as one
//! decision reads it.
//!
//! [`InForce`] is one value: the document, the number a list's value is
//! made under, what the engine reads of the document once, the shadow
//! decisions counted under it and the decisions kept under it. The engine
//! keeps the value of the document in force in one field and replaces it
//! whole where it takes a new document ([`InProcess::apply`]).
//!
//! [`Loaded`] is the engine with that value, for one decision. An entry of
//! the engine reads the value once ([`InProcess::in_force`]) and hands
//! it to every function of its decision, so a decision reads one document
//! at each of its steps, whatever document is put in force meanwhile.
//!
//! [`AtEntry`] is that one read. A thread keeps a counted reference of the
//! document it read last ([`KEPT`]), and an entry that finds the engine's
//! number on it takes a plain count on the thread and makes no atomic
//! exchange.
//!
//! [`SpecHandle`] is the same value in a caller's hand
//! ([`InProcess::spec`]): it reads as the document.
//!
//! [`Loaded::members_of`] is a decision's read of a list its request
//! lends: the value the list's cell holds under the document's number,
//! made into the cell first where it holds none ([`ListCell`]).

use std::{
    cell::Cell,
    num::NonZeroU16,
    ops::Deref,
    rc::Rc,
    sync::{atomic::Ordering, Arc, OnceLock},
    time::Instant,
};

use parking_lot::Mutex;
use smg_worker::identity::basic::Worker;
use tracing::warn;

use super::{
    labels,
    lists::{LentList, ListCell},
    next_applied, InProcess, PoolMembers,
};
#[cfg(feature = "controller")]
use crate::engine::{decision_engine::RequestMaker, view::Phase};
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
        view::{fingerprint, FixedFacts, WorkerId},
    },
    names::numbered,
    stages::Lifecycle,
    store::{GatewayId, StaleGeneration},
    tracking::lease::{EventKind, EventSet, Membership},
};

/// What a pair's entry does beside its decision
/// ([`InForce::pair_beside`]): one byte for a shadow and for an
/// admission, so that a document of neither pays one test for the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PairBeside {
    /// Nothing: the pair is decided and issued.
    Nothing,
    /// A binding of the document names a shadow, and the document turns
    /// no admission on: each side's shadow is asked and what it said is
    /// counted.
    Shadows,
    /// The document turns an admission on, and none of its admissions
    /// keeps a booking (`mode: count-only` at the whole `share`): a pair's
    /// first decision is judged ahead of it, out of line
    /// ([`admitted::pair`](super::admitted::pair)), and the pair is then
    /// decided as any pair is. The sides' shadows are asked where a
    /// binding names one.
    Judges,
    /// An admission of the document holds requests (`mode: enforce`): a
    /// pair of a band one of them holds takes a road of its own, and so
    /// does the decode call of a pair that booked its part. Every pair's
    /// first decision is judged as under [`Self::Judges`]. The sides'
    /// shadows are asked where a binding names one.
    ///
    /// An admission under `count-only` at a `share` under 1 keeps a booking
    /// as one that holds requests does
    /// ([`Hold::keeps`](crate::engine::framework::admission::Hold::keeps)),
    /// and its document takes this word too. What this module says of a
    /// document that holds requests, on the road of a pair and on the
    /// road of a lease's words, it says of such a document as well.
    Holds,
}

/// What the engine holds of one policy document: the document, its number,
/// what is read of the document once, where the value is made
/// ([`Self::of`]), the shadow decisions counted under it and the decisions
/// kept under it. Those counts are written, by each decision a shadow
/// answers beside, and that ring by each decision kept.
#[derive(Debug)]
pub(in crate::engine) struct InForce {
    /// The validated document: its profiles, its bindings, and its stages
    /// with their state.
    pub(super) spec: AppliedSpec,
    /// The number of the document, which no other applied document of the
    /// process has ([`InProcess::applied`]). A list's value is made
    /// under it and read under it alone ([`Loaded::members_of`]).
    pub(in crate::engine) applied: u64,
    /// The kinds of event the document takes ([`Lifecycle::hears`]), read
    /// once, here. A document that takes no word on a lease
    /// ([`EventSet::LEASE`]) costs a single request no lease, no id and no
    /// word, and a plain one is answered a place where one pick decides its
    /// place and lands ([`Decided::Alone`](crate::engine::Decided::Alone)). A
    /// decision asks it by one kind ([`Self::takes`]) or of a lease's four
    /// ([`Self::hears_leases`]).
    ///
    /// The kinds stand as under the same document with no limit of tokens
    /// ([`Engine::hears_untrued`](crate::engine::Engine::hears_untrued)),
    /// and so does every word of the document that is read of them. A
    /// limit's true-up takes the end of a lease, and of no lease but the
    /// one of a request that the limit charged: that request keeps its
    /// lease by the word of its own charge
    /// ([`Beside::Kept`](super::with_shadow::Beside::Kept)),
    /// whatever these kinds say. A leased placement tells its end by a
    /// word of its own ([`Self::tells_ends`]).
    hears: EventSet,
    /// The kinds the document takes of a pick its session table has no
    /// word for: [`Self::hears`] without the table's own, read once, here.
    /// Under a sessions rule beside which no stage and no count of sends
    /// takes a word on a lease, such a pick of a whole pass costs its
    /// request no lease either ([`super::single::issued`]), and a place one
    /// pick decided is its request's whole answer, with no second read of
    /// its worker. A decision asks it by the table's word of its pick
    /// ([`Self::hears_leases_of`]).
    hears_beside_table: EventSet,
    /// Whether a place one pick decided may not be the whole of what the
    /// document asks of its request: a stage, a count of sends or the
    /// session table takes a word on a lease ([`Self::hears`]), or the
    /// document keeps a sample of its decisions ([`Self::samples`]). Read
    /// once, here: a place tests this word once, and under a document that
    /// asks neither it is the whole answer behind that test. Under one whose
    /// table alone takes a word, a place is the whole answer all the same
    /// ([`Self::hears_beside_table`]).
    pub(super) leases_or_samples: bool,
    /// Whether a count of sends is all that takes a word of a lease under
    /// the document, which keeps no sample
    /// ([`Engine::owes_sends_alone`](crate::engine::Engine::owes_sends_alone)),
    /// read once, here. A single request the engine's own call made is
    /// then issued no lease ([`super::single::unleased`]): its placement
    /// owes its send, which each count takes as it takes a lease's
    /// dispatch ([`Placement::sent`](crate::tracking::Placement::sent)).
    /// So is a request decided with none made, under the wider word
    /// beside this one ([`Self::owes_sends_unadmitted`]).
    pub(super) owes_sends_alone: bool,
    /// [`Self::owes_sends_alone`] but for the load limits of an admission
    /// ([`Engine::owes_sends_unadmitted`](crate::engine::Engine::owes_sends_unadmitted)),
    /// read once, here: a count of sends, with those load limits where a
    /// binding turns an admission on, is all that takes a word of a lease,
    /// and the document keeps no sample. The place one pick decides then
    /// holds no lease where the engine's own call asked, and its placement
    /// owes its send ([`Loaded::placed_or`]). Its binding names no
    /// admission, or one of limits alone, whose charge the pick is made
    /// behind ([`Self::notes_charged`]). Neither does a request that call
    /// decides with none made ([`super::single::issued_bare`]): no binding
    /// that names an admission has such a place. The send is counted to the
    /// load limits by its worker, as a lease's dispatch is. A request that
    /// call made keeps its lease beside an admission.
    pub(super) owes_sends_unadmitted: bool,
    /// What the one call for a request asks first for a single request over
    /// a list ([`SingleFirst`]), read once, here: that call tests this word
    /// and no other of the document ahead of its first ask.
    pub(super) single_first: SingleFirst,
    /// Whether the draw that call asks first ([`SingleFirst::Drawn`]) is
    /// asked by the binding a request's own facts find: a binding of the
    /// document states a fact of the request in its `match`, and every
    /// single place is drawn but for its match
    /// ([`Engine::singles_drawn_by_request`](crate::engine::Engine::singles_drawn_by_request)).
    /// Read once, here. The call reads it behind a list's word that names
    /// no profile for the request's model alone: a model one binding takes
    /// whole is drawn by its list's word, as under any document that draws
    /// first. The document's view shows no header, so the facts that find
    /// a binding are a request's own, with no list of headers made. And
    /// no single decision of the document reads who holds a prompt, which
    /// a list's bare word asks of its document too: the draw names no
    /// holder.
    pub(super) drawn_by_request: bool,
    /// Whether the place that call asks first ([`SingleFirst::Place`]) is
    /// picked under the binding a request's own facts find: a binding of
    /// the document states a fact of the request in its `match`, and one
    /// pick decides every single place but for its match
    /// ([`Engine::singles_alone_by_request`](crate::engine::Engine::singles_alone_by_request)).
    /// Read once, here. The call reads it behind a list's word that names
    /// no pick: a model one binding takes whole is picked by its list's
    /// word, as under any document that asks a place first. The
    /// document's view shows no header, so the facts that find a binding
    /// are a request's own, with no list of headers made. And no binding
    /// names a source of a routing value
    /// ([`AppliedSpec::names_key_source`]): the placement of a request
    /// made names the request's key, and a pick's names none.
    pub(super) picked_by_request: bool,
    /// The profiles' labels, by their positions in the document
    /// ([`Self::label_at`]): a labelled model's policy, and any other
    /// profile's name ([`labels::of`]), as strings that live as long as
    /// the process. Made once, here: naming the profile of a placement
    /// takes no lock.
    labels: Box<[&'static str]>,
    /// Whether a stage of the document reads a named signal
    /// ([`Needs::signal_cells`](crate::document::spec::Needs::signal_cells)),
    /// read once, here. Under such a document a single request whose
    /// profile reads one is decided with its list's signal cells in its
    /// facts ([`super::signals::decide`]). A made single request's
    /// decision tests the one word that stands ahead
    /// ([`Self::asks_ahead`]), and the labels' road tests this one for the
    /// request it holds.
    pub(super) signals: bool,
    /// Whether a made single request that is asked a word ahead is
    /// decided by the labels' road ([`super::binding_labels::decide`]),
    /// read once, here. A binding of the document holds its workers to
    /// labels (`match.labels`,
    /// [`Engine::hold_to_labels`](crate::engine::Engine::hold_to_labels)):
    /// the request is held to the workers that carry its binding's labels
    /// ahead of its decision. Or a binding names an admission that is on
    /// ([`Self::admits`]): the request is judged first, and that road
    /// decides one whose binding lists no label as it stands.
    pub(super) labels_road: bool,
    /// Whether a binding of the document holds its workers to labels, by
    /// itself: [`Self::labels_road`] less the admission's word. A pair's
    /// decision and an encode request's read it behind
    /// [`Self::asks_ahead`], where a labelled document's pair may take the
    /// labels' road ([`super::pair`]).
    pub(super) holds_labels: bool,
    /// Whether one pick decides a labelled place of the document for a
    /// request the engine's own call states
    /// ([`single::labelled`](super::single::labelled)): a single place
    /// where nothing but its binding's labels stands in the way, under one
    /// of the crate's own pickers that pick among a part of a list
    /// ([`Engine::picks_labelled`](crate::engine::Engine::picks_labelled)),
    /// and a document that takes no word on a lease and keeps no sample
    /// ([`Self::leases_or_samples`]), as a pick leaves no record. A
    /// labelled place whose request is charged ahead of its pick sets the
    /// word too ([`Self::charges_labelled`]): its pick is asked behind
    /// this one's `None`. Read once, here: under any other document a
    /// request made pays one test of this word.
    pub(super) picks_labelled: bool,
    /// Whether one pick decides a charged place of the document for a
    /// request the engine's own call states
    /// ([`single::charged`](super::single::charged)): a single place
    /// where nothing but the charge of its binding's admission stands in
    /// the way, which states a rate limit and no load limit
    /// ([`Engine::picks_charged`](crate::engine::Engine::picks_charged)),
    /// under a document that takes no word on a lease and keeps no sample
    /// ([`Self::leases_or_samples`]), as a pick leaves no record. Read
    /// once, here: the call that asks a request's place first reads it
    /// behind a pick that named none, the decision's pass reads it for a
    /// request whose list's word names such a place, and no other request
    /// pays for it.
    pub(super) picks_charged: bool,
    /// [`Self::picks_charged`] under a document that takes a word on a
    /// lease and keeps no sample: whether one pick decides a charged place
    /// of it all the same. The pass then answers the pick as it answers a
    /// pick of no limit there: the place where the session table or a
    /// count of sends alone takes the word, and else the pick noted with
    /// its lease ([`single::noted`](super::single::noted)). Under a
    /// document that keeps a sample the charged request is made, as
    /// before. So it is where the call asks first for a place that owes
    /// its send ([`SingleFirst::Owing`]): the decision behind a list's
    /// word that names no pick asks its pass none. Read once, here: the
    /// decision's pass reads it behind [`Self::picks_charged`], for a
    /// request whose list's word names such a place, and no other request
    /// pays for it.
    ///
    /// A place whose admission states a limit of tokens is none of these
    /// places, under either word
    /// ([`Engine::picks_charged`](crate::engine::Engine::picks_charged)):
    /// the charge ahead of a pick keeps no word, and the end of such a
    /// request's lease trues it up by one. Its request is made and charged
    /// at its whole decision.
    pub(super) notes_charged: bool,
    /// Whether a labelled place of the document is charged ahead of its
    /// pick ([`Engine::charges_labelled`](crate::engine::Engine::charges_labelled)),
    /// under a document that takes no word on a lease and keeps no sample.
    /// Read once, here: the decision's pass reads it behind a labelled
    /// pick that named nobody
    /// ([`place::labelled_made`](super::place::labelled_made)).
    pub(super) charges_labelled: bool,
    /// Whether the draw that the call asks first ([`SingleFirst::Drawn`])
    /// charges a request of a place of the document ahead of it: a single
    /// place where nothing but the charge of its binding's admission
    /// stands between it and its picker's draw of two rows, which states
    /// a rate limit and no load limit
    /// ([`Engine::draws_charged`](crate::engine::Engine::draws_charged)).
    /// Read once, here: the call reads it behind a list's word that names
    /// no profile for the request's model, where a request ends at a
    /// whole decision under any other document.
    pub(super) draws_charged: bool,
    /// Whether the ask of a key that the call makes first
    /// ([`SingleFirst::Key`]) lets a request that states one follow its
    /// key's settled pin with no request made: a single place of the
    /// document is its sessions rule's by assignment for a request with no
    /// key, under a rule that holds no cap of a key's requests
    /// ([`Engine::follows_settled`](crate::engine::Engine::follows_settled)).
    /// Read once, here: the call reads it behind a short path that left a
    /// keyed request to its rule, and under any other document such a
    /// request is made at once.
    pub(super) follows_settled: bool,
    /// Whether a made single request is asked a word ahead of its
    /// decision: a stage of the document reads a named signal
    /// ([`Self::signals`]), a binding of it holds its workers to labels
    /// or names an admission that is on ([`Self::labels_road`]). Read
    /// once, here: such a request's decision
    /// tests this one word, then its list's
    /// ([`PoolMembers::asks_ahead`](super::PoolMembers::asks_ahead)), and
    /// a document of none of them pays no other for the three.
    pub(super) asks_ahead: bool,
    /// Whether a stage of the document that keeps load reports keeps a
    /// signal's column too ([`Engine::keepers_read_signals`]), read once,
    /// here. Under such a document a report the task tells states its
    /// named values ([`InProcess::tell_loads`]). Under any other none is
    /// converted for a telling: a column held by a stage that keeps no
    /// report is read at decisions alone.
    ///
    /// [`Engine::keepers_read_signals`]: crate::engine::Engine::keepers_read_signals
    pub(super) keepers_read_signals: bool,
    /// Whether a decision under the document reads the load snapshot the
    /// engine's task keeps at hand: a stage of it reads a load report
    /// ([`Needs::loads`](crate::document::spec::Needs::loads)) or a named
    /// signal, whose values stand in the same reports. Read once, here. A
    /// decision under any other document reads no snapshot of the engine's.
    pub(super) reads_loads: bool,
    /// Whether a binding of the document names a shadow profile
    /// ([`SHADOWS`]), read once, here.
    pub(super) any_shadow: bool,
    /// What a pair's entry does beside its decision ([`PairBeside`]),
    /// read once, here: a pair's decision pays one test of this word for
    /// a shadow and for an admission.
    pub(super) pair_beside: PairBeside,
    /// The bands that the document's admissions which keep a booking hold,
    /// as one range, both ends inclusive
    /// ([`Admitted::held_bands`](crate::engine::framework::admission::Admitted::held_bands)):
    /// an empty range where none does. Read behind [`Self::pair_beside`],
    /// and for a first ask its host may hold for its controller alone
    /// ([`Self::holds_band`]).
    held_bands: (i32, i32),
    /// Whether the document states a tenant's highest band (`tenants`),
    /// read once, here. The engine then cuts each request's band to its
    /// tenant's, once, where the request enters a call
    /// ([`Loaded::cut_copy`], [`Loaded::made`]). A request under a document
    /// that states none pays one test of this word there.
    pub(super) cuts_bands: bool,
    /// Whether an admission of the document that is on states a limit of
    /// tokens
    /// ([`Admitted::trues_up`](crate::engine::framework::admission::Admitted::trues_up)),
    /// read once, here. Such a document keeps what such a limit charged a
    /// request until its lease's end, in a host's own process and for a
    /// single request or a pair that a controller decides, and a request
    /// that one charged takes a road of its own for it. A request
    /// that none charged keeps the road of a document that states no
    /// limit of tokens: its binding names no admission, or one whose
    /// limits count no token. A made single request tests the word in its
    /// admission's arm ([`super::signals::decide`]): at a call's first ask
    /// behind the word that a limit stands ([`Self::charges`]), at a later
    /// ask behind the word that an admission is on. Three more places test
    /// it, each once: a pair's first decision under a document that turns
    /// an admission on, ahead of its judge, at the entry that leases the
    /// pair ([`super::pair::decided`]) and at the one that a controller's
    /// deciding thread asks ([`Loaded::decide_without_lease_beside`]), and
    /// the decode call of a pair behind a lease told apart, where it
    /// issues the side. A request of a document that turns no admission on
    /// tests it nowhere. A lease's word tests it behind the compare that
    /// tells another document's lease ([`Self::tells_own`]), so a word of
    /// a lease of a document that states no limit of tokens tests it
    /// nowhere.
    pub(super) settles: bool,
    /// Whether a leased placement of the document tells its end
    /// ([`Loaded::tells_ends`]): a stage or the session table takes the
    /// end of a lease ([`Self::takes`]), or the document states a limit of
    /// tokens ([`Self::settles`]), whose true-up takes the end of a lease.
    /// Read once, here. Under a limit of tokens the word is the
    /// document's, and no one lease's: every leased placement of such a
    /// document tells its end, and the limits take that of a request they
    /// charged.
    tells_ends: bool,
    /// The generation whose leases the engine tells their words in line
    /// ([`DecisionEngine::say`]): the document's own. A word of a lease
    /// that bears another number takes the door out of line, as a lease of
    /// an earlier document always did.
    ///
    /// Under a document one of whose admissions holds requests it is a
    /// number no lease told under the document bears ([`Self::behind`]):
    /// every word of a lease takes that door, where a lease of the
    /// document's own is told with the ends of its request's booking
    /// ([`Holding`](crate::engine::framework::Holding)). So the test a
    /// word pays in line is the one compare it always paid, and the rule
    /// it runs in line holds no instruction of a booking. The issue of a
    /// pair's decode side at its decode call is told by the same word.
    /// A document that states a limit of tokens tells by that number
    /// too: the door out of line is where a lease's end trues its
    /// request up, so the rule in line holds no instruction of a limit.
    ///
    /// [`DecisionEngine::say`]: crate::engine::DecisionEngine::say
    tells_in_line: u64,
    /// The generation whose leases the door out of line tells as the
    /// document's own ([`InProcess::told_older`](super::InProcess)): the
    /// document's own number.
    ///
    /// Under a document that states a limit of tokens ([`Self::settles`])
    /// it is the number [`Self::tells_in_line`] stands at
    /// ([`Self::behind`]), which no lease told under the document bears.
    /// Every word of a lease then goes one door further, where another
    /// document's lease went always, and there a lease of the document's
    /// own is told with the limits' part
    /// ([`InProcess::told_settling`](super::InProcess)). So a word of a
    /// document that states no limit of tokens pays the one compare it
    /// always paid at that door, and no test of a limit.
    tells_own: u64,
    /// A number that no document of the engine bears, before this one or
    /// behind it, where one is known: a number below the first document's,
    /// or one strictly between two documents in a row. Each document's
    /// number is above the one before, so no later one bears either. None
    /// under an engine whose documents bore every number from zero up.
    unborne: Option<u64>,
    /// Whether a binding of the document names a second profile: a shadow
    /// or a canary ([`SHADOWS`], [`CANARIES`]), read once, here. A whole
    /// decision of a single request pays one test of it, and a place
    /// picked alone pays none. It is set too under a document one of whose
    /// bindings matches by a fact of the request beside a profile that
    /// reads who holds a prompt: a list then keeps, in a shadow word's
    /// place, the word of a model whose requests are named their holders
    /// by the request
    /// ([`Engine::list_word_at`](crate::engine::Engine::list_word_at)).
    pub(super) any_second: bool,
    /// Whether a binding of the document names an admission that is on,
    /// one that states a load limit or one that states a rate limit
    /// ([`Engine::admitted`](crate::engine::Engine::admitted)), read
    /// once, here. It is read behind a test a decision makes already: a
    /// single request's of [`Self::asks_ahead`], which such a document
    /// sets.
    pub(super) admits: bool,
    /// Whether an admission of the document that is on states a limit,
    /// read once, here: a request is then charged ahead of its judge
    /// and of its hold ([`super::admitted::charge`]). A decision reads it
    /// behind its test of [`Self::admits`]: a document that turns no
    /// admission on runs no instruction of a limit, and one whose
    /// admissions state none runs this test alone.
    pub(super) charges: bool,
    /// Whether a limit of an admission of the document that is on states
    /// the budget of an input kind
    /// ([`Admitted::takes_estimates`](crate::engine::framework::admission::Admitted::takes_estimates)),
    /// read once, here. A made single request of a host's own process is
    /// then charged by the estimate of its cached part, inside its
    /// decision ([`super::admitted::charge_looking`]). The road that keeps
    /// the word of a charge reads it, once ([`super::signals::decide`]):
    /// a document whose limits state no input kind pays that test and
    /// nothing else, and one that states no limit of tokens tests it
    /// nowhere.
    pub(super) limits_estimate: bool,
    /// Whether a load limit of an admission of the document that is on
    /// reads the encoders' pool, read once, here. A request that lends
    /// three lists then has the third asked its word
    /// ([`super::admitted::encoders_asked`]) where the load limits of its
    /// own model may read that pool, as its prefills' list says
    /// ([`PoolMembers::may_gate_encoders`](super::PoolMembers::may_gate_encoders)).
    /// A decision reads it behind its test of [`Self::admits`]. A document
    /// whose admissions write no such load limit asks no encoders' list:
    /// its encode requests are judged over their pair's two lists, and pay
    /// this test alone.
    pub(super) load_limits_encoders: bool,
    /// Whether the first ask of the engine's own call may be answered the
    /// rows a rank left in front, however few ([`super::single::decide`]):
    /// a profile of the document decides by rank and may put rows in
    /// front
    /// ([`Engine::fronts_by_rank`](crate::engine::Engine::fronts_by_rank)),
    /// no binding names a shadow, whose profile decides on the same borrow
    /// of the thread's buffers, the document keeps no sample of its
    /// decisions, and none of its stages takes a lease's issue: nobody
    /// reads the best rows of such a decision's trace. Read once, here. A
    /// whole decision of a single request pays one test of it. A request
    /// its binding's canary decides is answered up to four all the same:
    /// the word is not carried to that decision
    /// ([`records::decide_by_canary`](crate::engine::records::decide_by_canary)).
    /// Where the canary is asked by the request, the decision takes the
    /// word back as the canary takes the request
    /// ([`records::decide_by_request`](crate::engine::records::decide_by_request)).
    pub(super) fronts_first_asks: bool,
    /// Whether the document keeps a sample of its decisions: its
    /// `explain.sample` is not zero
    /// ([`Engine::explain_sample`](crate::engine::Engine::explain_sample)).
    /// Read once, here. A whole decision tests it once
    /// ([`super::sample::whole`]), and a decision kept behind a placement
    /// once more, for the best rows of its trace
    /// ([`Self::reads_best_rows`]).
    pub(super) samples: bool,
    /// The decisions kept under the document, newest last
    /// ([`super::sample`]): one ring of them behind one lock. A kept
    /// decision takes the lock for its push ([`Self::keep_sample`]), and a
    /// reader for one scan ([`Self::kept_sample`]). The ring is allocated
    /// at its first push: a document that keeps no sample holds none.
    kept: Mutex<Samples>,
    /// The shadow decisions counted so far ([`Self::shadow_counts`]), by
    /// binding, side and kind. The tables are allocated at the first of
    /// them ([`Self::count_shadow`]): a document that names no shadow keeps
    /// none.
    shadow_tables: OnceLock<Box<ShadowCounts>>,
    /// The profiles a request may name, for each binding that says
    /// `override: allowed`, by the binding's place and then by name
    /// ([`Self::named`]). Empty under a document none of whose bindings
    /// says so: no decision of [`InProcess::place`] reads it.
    named: Box<[Named]>,
    /// The number a calling thread keeps what is its own under: its count
    /// toward a sample ([`super::sample`]) and its run of lease ids
    /// ([`super::single`]). It is the document's own number. A document
    /// held for a profile a request names ([`Self::named`]) states the
    /// number of the document it is held beside. So a thread that takes
    /// plain and named requests in turn starts neither over.
    pub(super) thread_keeps_under: u64,
}

/// One profile a request may name under a binding that says
/// `override: allowed` ([`InForce::named`]).
#[derive(Debug)]
struct Named {
    /// The binding's place in the document.
    binding: u32,
    /// The profile's name, as the document writes it.
    name: Box<str>,
    /// The name's number in this process ([`numbered`]). A pair's placement
    /// keeps the name it was placed under by it, and its later decision
    /// finds the name again under the document in force then
    /// ([`InForce::kept`]). `None` where the process has no number left: a
    /// pair that names the profile is declined, and one that names the
    /// binding's own profile keeps no name.
    number: Option<NonZeroU16>,
    /// What the engine holds of the document that decides a request which
    /// names the profile. It is the document in force with that binding's
    /// `profile` written as this one, or both sides of its pair, over the
    /// same stage objects and the same session table. `None` for the
    /// binding's own profile.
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SingleFirst {
    /// A decision: the request is handed to it as its maker, and a plain
    /// one of a place one pick decides is answered that place inside it,
    /// ahead of its making.
    Decision,
    /// The request's place, ahead of the request's maker. One pick decides
    /// every single place the document names
    /// ([`Engine::singles_alone`](crate::engine::Engine::singles_alone)),
    /// or decides each for the requests its binding takes, under a match
    /// by a fact of the request ([`InForce::picked_by_request`]),
    /// and the pick is the whole of what the document asks of a plain
    /// request ([`InForce::leases_or_samples`]). So nothing of such a
    /// request is built for its pick. A request that is not plain, or that
    /// states a route's rule, is asked a decision, and so is one whose
    /// pick keeps nobody, behind that pick. A place that one pick decides
    /// but for the charge of its binding's admission counts as one: its
    /// request is charged and picked behind the pick ahead, which names
    /// no place of it ([`InForce::picks_charged`]).
    Place,
    /// The worker the request names: a binding of the document names a
    /// target source ([`AppliedSpec::names_target`]), and the request's
    /// number is read ahead of a decision.
    Target,
    /// Whether the request states a key of its place's sessions rule,
    /// ahead of the request's maker. One pick decides every single place
    /// the document names for a request that states none
    /// ([`Engine::singles_alone_unkeyed`](crate::engine::Engine::singles_alone_unkeyed)),
    /// the session table alone takes a word of a lease
    /// ([`InForce::hears_beside_table`]), and the document keeps no sample.
    /// The table has no word for a request that states no key, so its pick
    /// is the whole of what the document asks of it, and nothing of it is
    /// built. A request that states a key is its rule's. Where the rule's
    /// assignment decides a request with no key and the rule holds no cap,
    /// it follows its key's settled pin, with no request made either
    /// ([`InForce::follows_settled`]): its placement owes the table the
    /// request's dispatch under no lease. Any other is made with the key
    /// that test derived, and decided. A request that is not plain, or that states a
    /// route's rule, is asked a decision.
    ///
    /// It stands between the two words beside it: the call's out-of-line
    /// arm reads the three by one comparison with the middle one
    /// (`place::first_ahead`).
    Key,
    /// The request's place by its picker's draw of two rows, ahead of the
    /// request's maker: that draw decides every single place the document
    /// names ([`Engine::singles_drawn`](crate::engine::Engine::singles_drawn)),
    /// or decides each for the requests its binding takes, under a match
    /// by a fact of the request ([`InForce::drawn_by_request`]),
    /// no binding names a source of a routing value
    /// ([`AppliedSpec::names_key_source`]), so no request states a key,
    /// and a count of sends is all that takes a word of a lease
    /// ([`InForce::owes_sends_alone`]), so the place owes its send and
    /// nothing of a plain request is built for it. Where the draw is not
    /// asked of a list, or names no worker, the decision the request's
    /// bare facts are given names the place, with no request made. Under
    /// a match by a fact of the request those facts state what a match
    /// reads too, and that decision finds the request's binding by them.
    /// A request that is not plain, or that states a route's rule, is
    /// asked a decision. A place that draw decides but for the charge of
    /// its binding's admission counts as one: its request is charged
    /// ahead of its draw ([`InForce::draws_charged`]).
    Drawn,
    /// The request's place by one pick, ahead of the request's maker, where
    /// the place owes its send: the counts of sends, with the load limits
    /// of an admission where a binding turns one on, are all that take a
    /// word of a lease ([`InForce::owes_sends_unadmitted`]). One pick
    /// decides a single place the document names for every request, and the
    /// request of every other single place is made
    /// ([`Engine::singles_alone_or_made`](crate::engine::Engine::singles_alone_or_made)).
    /// So nothing of a plain request of the first kind is built: its
    /// placement owes its send, as the pick of a decision's pass owes it
    /// under such a document. A request of any other place is asked its
    /// decision behind that ask, which named no pick for it, and the
    /// decision asks none again. A request that is not plain, or that
    /// states a route's rule, is asked a decision.
    ///
    /// It stands last: the call's out-of-line arm tells it from the draw
    /// by one comparison more (`place::first_ahead`).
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

/// The bit of [`InForce::words`] that is set where the document may keep a
/// request on a ticket of its host's own: its host holds requests, and an
/// admission of it holds requests under `enforce`.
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

/// The read depth, in block hashes, at or under which a document that
/// reads a request's estimated uncached tokens is warned of at its start
/// ([`InForce::warn_of_estimate_depth`]): the default of
/// `view.max_block_hashes`.
const ESTIMATE_DEPTH_WARNED: usize = 256;

impl InForce {
    /// One warning at the document's start, where it reads a request's
    /// estimated uncached tokens and its view reads 256 block hashes of a
    /// prompt or fewer (`view.max_block_hashes`, written or left to the
    /// default). Two readers take that estimate: a binding that matches
    /// by it, and an admission's load limit that sizes a held request by the
    /// tokens left to prefill (`sent.uncached_tokens`). The warning names
    /// which of the two the document holds. No hashed source of the
    /// estimate matches deeper, so what a worker holds of a longer prompt
    /// past that depth counts as uncached there, and nothing else says
    /// so. The warning says the depth in blocks: a block's size in tokens
    /// may be learned only as the engine runs.
    ///
    /// The words name the hashed sources alone. A match reads no other.
    /// A load limit's estimate may come off a tree that its host lends, which
    /// reads by its own bound, or stand at the whole prompt under a
    /// profile that reads no holders: the document does not say which
    /// road its host has, so the warning is said for every such load limit.
    ///
    /// The engine calls it where it takes a document, once for it: the
    /// documents held for its named profiles say nothing.
    pub(super) fn warn_of_estimate_depth(&self) {
        let depth_blocks = self.spec.max_block_hashes();
        let engine = self.spec.engine();
        let by_match = engine.matches_by_estimate();
        let by_line = engine.admitted().is_some_and(|admitted| admitted.sized());
        if (by_match || by_line) && depth_blocks <= ESTIMATE_DEPTH_WARNED {
            warn!(
                generation = self.spec.generation(),
                depth_blocks,
                by_match,
                by_line,
                "a binding's match or an admission's load limit reads a request's estimated uncached tokens, and a hashed source of that estimate reads no deeper than `view.max_block_hashes` blocks of a prompt: what a worker holds past that depth counts as uncached there"
            );
        }
    }

    /// What the engine holds of `spec`, under the next number of the
    /// process.
    pub(super) fn of(mut spec: AppliedSpec) -> Self {
        let applied = next_applied();
        // The generation says the number it is held under: a request's
        // maker is handed the generation alone, and finds a list's value
        // by it ([`InProcess::members_under`]).
        spec.hold_under(applied);
        // A named profile's document is held as any document is, under a
        // number of its own: a list's value is made under each. What a
        // thread keeps of its own, it keeps under this document's number.
        let named = spec.take_named().into_iter().map(|named| Named {
            binding: named.binding,
            number: numbered(&named.name),
            name: named.name,
            document: named.spec.map(|spec| Self {
                thread_keeps_under: applied,
                ..Self::of(spec)
            }),
        });
        let named = named.collect();
        let samples = spec.engine().explain_sample() != 0;
        // The two words of a lease stand as under no limit of tokens: a
        // request that such a limit charged keeps its lease by the word
        // of its own charge. The end of a lease is the true-up's all the
        // same, so a leased placement tells it under such a limit.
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
        let on = engine.admitted();
        let settles = on.is_some_and(|on| on.trues_up());
        let admits = on.is_some();
        let charges = on.is_some_and(|on| on.has_limits());
        let load_limits_encoders = on.is_some_and(|on| on.reads_encoders());
        let holds_labels = engine.holds_labels();
        let fronts_first_asks = engine.fronts_by_rank()
            && !any_shadow
            && !samples
            && !hears.contains(EventKind::Issued);
        let leases_or_samples = hears.intersects(EventSet::LEASE) || samples;
        let owes_sends_alone = engine.owes_sends_alone();
        let owes_sends_unadmitted = engine.owes_sends_unadmitted();
        let draws = owes_sends_alone && !spec.names_key_source();
        // Under a match by the request each single place is drawn for the
        // requests its binding takes. What finds a binding is stated with
        // no request made where the view shows no header. And what a
        // list's bare word asks of a model (`bare_stands`) is asked of the
        // document: no source of a routing value (`draws`), and no single
        // decision that reads who holds a prompt. A binding that says
        // `override: allowed` states every profile's needs there, a
        // profile's that no single place names too.
        //
        // Neither word holds under a match by a request's estimated
        // uncached tokens: the estimate is taken of a request's hashed
        // prompt, against the list its decision reads, and neither the
        // draw nor the pick ahead of a making hashes one. Such a
        // document's requests are made.
        let estimates = engine.matches_by_estimate();
        let drawn_by_request = draws
            && !estimates
            && engine.singles_drawn_by_request()
            && spec.view_headers().next().is_none()
            && !super::singles_read_holders(&spec);
        // Under a match by the request one pick decides each single place
        // for the requests its binding takes, and the pick is the whole of
        // what the document asks of a plain request, as under a document
        // that asks a place first with no match. What finds a binding is
        // stated with no request made where the view shows no header.
        // And no binding names a source of a routing value: a request
        // made states its key, which its placement names, and a pick
        // names none.
        let picked_by_request = !leases_or_samples
            && !estimates
            && engine.singles_alone_by_request()
            && spec.view_headers().next().is_none()
            && !spec.names_key_source();
        let single_first = if spec.names_target() {
            SingleFirst::Target
        } else if picked_by_request || (!leases_or_samples && engine.singles_alone()) {
            SingleFirst::Place
        } else if draws && (engine.singles_drawn() || drawn_by_request) {
            SingleFirst::Drawn
        } else if !samples
            && !hears_beside_table.intersects(EventSet::LEASE)
            && engine.singles_alone_unkeyed()
        {
            SingleFirst::Key
        } else if owes_sends_unadmitted && engine.singles_alone_or_made() {
            // The pick of such a place asks no key, so its placement names
            // none, ahead of the request's maker as inside a decision's
            // pass: a binding may name a source of a routing value here.
            SingleFirst::Owing
        } else {
            SingleFirst::Decision
        };
        // The call's draw asks a request's own facts ahead of a charged
        // draw, and a draw under the binding they find charges nothing.
        // So the two words never both hold: a document that draws by the
        // request names no place whose draw is charged
        // (`Engine::singles_drawn_by_request`).
        debug_assert!(
            !(drawn_by_request && engine.draws_charged()),
            "a document that draws by the request names no charged draw"
        );
        Self {
            hears,
            hears_beside_table,
            leases_or_samples,
            owes_sends_alone,
            owes_sends_unadmitted,
            single_first,
            drawn_by_request,
            picked_by_request,
            labels: labels::of(&spec),
            signals: needs.signal_cells,
            labels_road: holds_labels || admits,
            holds_labels,
            picks_labelled: !leases_or_samples && engine.picks_labelled(),
            picks_charged: !leases_or_samples && engine.picks_charged(),
            notes_charged: leases_or_samples && !samples && engine.picks_charged(),
            charges_labelled: !leases_or_samples && engine.charges_labelled(),
            draws_charged: single_first == SingleFirst::Drawn && engine.draws_charged(),
            follows_settled: single_first == SingleFirst::Key && engine.follows_settled(),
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
            settles,
            tells_ends,
            tells_in_line: spec.generation(),
            tells_own: spec.generation(),
            unborne: None,
            any_second,
            admits,
            charges,
            limits_estimate: on.is_some_and(|on| on.takes_estimates()),
            load_limits_encoders,
            fronts_first_asks,
            samples,
            kept: Mutex::default(),
            spec,
            applied,
            shadow_tables: OnceLock::new(),
            named,
            thread_keeps_under: applied,
        }
    }

    /// The document as it stands behind `standing`, the one it takes the
    /// place of: `None` for an engine's first document. It keeps a number
    /// that no document of the engine bears, where one is known
    /// ([`Self::unborne`]).
    ///
    /// Under a document one of whose admissions holds requests
    /// ([`Self::pair_beside`]), or states a limit of tokens
    /// ([`Self::settles`]), no lease
    /// is told in line ([`Self::tells_in_line`]): the word stands at the
    /// number above the document's own, which no lease told under the
    /// document bears. Each document's number is above the one before.
    /// And the apply of a document that bears this very number stores the
    /// engine's number ahead of the document, so no thread that kept this
    /// one is told a lease of the next ([`InProcess::apply`]). The last
    /// number a document can bear has none above it: the word stands at
    /// the number no document bears. An engine that bore every number has
    /// none, and tells in line. A document held for a profile a request
    /// may name issues its pairs' decode sides itself: it tells by the
    /// same number.
    ///
    /// A document that states a limit of tokens tells no lease as its own
    /// at the door out of line either ([`Self::tells_own`]): that word
    /// stands at the same number, so each lease of the document's own
    /// goes one door further, where its end trues its request up.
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
        if self.pair_beside == PairBeside::Holds || self.settles {
            self.tells_in_line = apart(own);
        }
        if self.settles {
            self.tells_own = self.tells_in_line;
        }
        let named = self.named.iter_mut();
        for named in named.filter_map(|named| named.document.as_mut()) {
            if named.pair_beside == PairBeside::Holds || named.settles {
                named.tells_in_line = apart(named.spec.generation());
            }
            if named.settles {
                named.tells_own = named.tells_in_line;
            }
        }
        self
    }

    /// The generation whose leases are told their words in line
    /// ([`Self::tells_in_line`]).
    #[inline(always)]
    pub(super) const fn tells_in_line(&self) -> u64 {
        self.tells_in_line
    }

    /// The generation whose leases the door out of line tells as the
    /// document's own ([`Self::tells_own`]).
    #[inline(always)]
    pub(super) const fn tells_own(&self) -> u64 {
        self.tells_own
    }

    /// The five words of the document that an engine's host reads by one
    /// load, in one byte ([`InProcess::pairing`],
    /// [`InProcess::keeps_sample`], [`InProcess::issues_session_ids`],
    /// [`InProcess::takes_profile_names`], [`InProcess::needs_ring`]): the
    /// pairing in the bits of [`PAIRING`], [`SAMPLES`] where the document
    /// keeps a sample ([`Self::samples`]), [`ISSUES`] where a binding of it
    /// issues a session id, [`NAMES`] where a binding of it says
    /// `override: allowed`, and [`RINGS`] where a profile of it places by
    /// a ring. Under the feature `follower` the byte holds a sixth word,
    /// which the engine reads itself: the bit `HOLDS`, where the document
    /// may keep a request on a ticket of its host's own.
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

    /// What decides a request of the binding at `binding` that names the
    /// profile `name` ([`InProcess::place_overriding`]): the document held
    /// for that profile beside the name's number ([`numbered`]). For the
    /// name of the binding's own profile it answers no document beside the
    /// number: this document decides the request, and a pair's placement
    /// keeps the name by that number all the same. A document put in force
    /// later may write another profile on that binding, and the pair's
    /// later decision goes by the name ([`Self::kept`]), as its controller
    /// decides it where the decode call states the name again
    /// (`InProcess::place_asked_overriding`).
    ///
    /// `None` under a binding that does not say `override: allowed`: the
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

    /// The name a pair's placement kept by `number`, as this document
    /// writes it: what the frame of that pair's decode call states again
    /// to a controller ([`Placement::decode_asked`]). A name has one
    /// number in the process, under whichever binding it stands. `None`
    /// where no binding of this document lets a request name a profile of
    /// that number: the frame then names none.
    ///
    /// [`Placement::decode_asked`]: crate::tracking::Placement::decode_asked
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

    /// Whether `kind` is among the kinds of event the document takes: its
    /// engine's answer for its stages, its counts of sends, its limits of
    /// tokens and its session table together ([`Lifecycle::hears`]). A
    /// decision asks it of a word on a lease.
    #[inline]
    pub(super) fn takes(&self, kind: EventKind) -> bool {
        self.hears.contains(kind)
    }

    /// Whether somebody reads the best rows of the trace of a decision kept
    /// behind a placement, which hands out no trace: a kept sample
    /// ([`Self::samples`]) and a stage that takes the issue are its two
    /// readers. Under a document with neither, such a decision names no
    /// best row and no pass over its scores runs for them: a single
    /// request's ([`super::single::decide`]) and a pair's
    /// ([`super::pair::decided`]).
    #[inline]
    pub(super) fn reads_best_rows(&self) -> bool {
        self.samples || self.takes(EventKind::Issued)
    }

    /// Whether a stage of the document, a count of sends or its session
    /// table takes a word on a lease ([`EventSet::LEASE`]). Under a document
    /// where none does, a single request costs no lease, no id and no word.
    #[inline]
    pub(super) fn hears_leases(&self) -> bool {
        self.hears.intersects(EventSet::LEASE)
    }

    /// Whether the document takes a word on the lease of a pick its session
    /// table said `verdict` of. Of a pick the table has no word for
    /// ([`SessionVerdict::None`]) it is the answer of what stands beside
    /// the table, a stage or a count of sends: the table passes such a
    /// pick's dispatch by. Of any other pick it is the answer of the table
    /// too ([`Self::hears_leases`]).
    #[inline]
    pub(super) fn hears_leases_of(&self, verdict: SessionVerdict) -> bool {
        let hears = match verdict {
            SessionVerdict::None => self.hears_beside_table,
            _ => self.hears,
        };
        hears.intersects(EventSet::LEASE)
    }

    /// Whether the document takes a word on the lease of a pair's first
    /// pick, of a request that states a session key where `keyed`. A stage
    /// or a count of sends that takes one takes it of every pick. Where
    /// the session table alone takes one, it takes it of a keyed pair's:
    /// the table has no word for either side of a pair that states no
    /// key, and passes its dispatch by. Such a pair costs no lease there,
    /// as a single request's pick the table has no word for costs none
    /// ([`Self::hears_leases_of`]). The request's key is asked and not
    /// the pick's two verdicts: a keyed pair under a binding that states
    /// no rule keeps a lease the table has no use for, and no pair's
    /// decision is read ahead of its issue.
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
        label.copied().unwrap_or("")
    }

    /// What hears a word of a lease issued under `generation`, an earlier
    /// one than the document's: the stages the document kept that stood
    /// under that generation, and the session table. A stage built since
    /// hears none of it: it never heard that lease's issue. One part of
    /// such a stage may hear on, for what outlived a stage that stood
    /// ([`Lifecycle::lasting_part`]). The lease's dispatch is counted
    /// apart, by every count of sends in force
    /// ([`lease_events::of_host`](crate::engine::lease_events::of_host)).
    ///
    /// The document holds nothing for it: the answer reads the document's
    /// own profiles by the generations they were made under
    /// ([`Engine::stood_by`]). So a document whose profiles were made under
    /// many generations holds each of them once.
    ///
    /// It is written for an earlier generation alone. Asked the document's
    /// own generation or one above it, it answers every stage the document
    /// kept, and of a stage it built no more than the part that hears on:
    /// a caller that may hold such a lease tests the number first
    /// (`InForce::hearing`).
    ///
    /// [`Engine::stood_by`]: crate::engine::Engine::stood_by
    #[inline]
    pub(super) fn stood_at(&self, generation: u64) -> Stood<'_> {
        self.spec.engine().stood_by(generation)
    }

    /// What hears a word of a lease issued under `generation`, for a host
    /// that tells a lease's words off a file of its own and may find a
    /// lease of any generation there. A lease of the document's own
    /// generation is heard by the document's whole engine. One of an
    /// earlier generation is heard by what the document kept
    /// ([`Self::stood_at`]). One of a generation above the document's is
    /// heard by no stage and no table: no stage of this engine booked it.
    #[cfg(feature = "controller")]
    fn hearing(&self, generation: u64) -> Option<Stood<'_>> {
        match generation.cmp(&self.spec.generation()) {
            std::cmp::Ordering::Equal => Some(self.spec.engine().stands()),
            std::cmp::Ordering::Less => Some(self.stood_at(generation)),
            std::cmp::Ordering::Greater => None,
        }
    }

    /// `decision` pushed onto the document's ring as the decision of the
    /// request `id` names, taken at `at`. It is kept under `binding`, the
    /// position of the binding its request resolved to, and with what a
    /// single's shadow said. The document states its own number for the
    /// push, so no push of its own starts the ring over, and it holds the
    /// lock for that one push.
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

    /// The newest decision the document kept of the request `request_id`
    /// names, where it kept one ([`InProcess::explained`]): one scan of
    /// the ring under its lock, by the document's own number.
    ///
    /// A request that named its profile was kept by the document held for
    /// that profile ([`Self::named`]), in a ring of its own. The answer is
    /// the newest record of them all. A record names its profile by its
    /// place, which is one place under each.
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

    /// Tells `each` every count of the shadow decisions made under the
    /// document, and answers the document's number
    /// ([`InProcess::shadow_counts`]). The counts are of each binding that
    /// names a shadow, by the sides its plan asks one at and by each kind,
    /// a count of zero too. It takes no lock and allocates nothing: a count
    /// is one read of its cell, and a document no shadow was counted under
    /// yet reads as zeros.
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
}

/// The policy document an engine decides under, as it stood when it was
/// asked for ([`InProcess::spec`]). It reads as the document.
///
/// An engine takes a new document while it runs ([`InProcess::apply`]).
/// A handle keeps showing the document it was asked under: what a caller
/// reads of it, the place it asks of it and the pick it makes under it
/// ([`InProcess::pick`]) are one document's.
///
/// A handle is one counted reference of its document, and so is each copy
/// of it. A document lives, with its stages and what they keep, while a
/// handle of it is held or a decision under it runs: a caller lets a
/// handle go with the work it asked it for. A thread that read it last
/// keeps it too, until it asks an engine again or ends
/// ([`InProcess::apply`]). A caller that reads one word
/// of the document at each request asks
/// [`DecisionEngine::with_spec`](crate::engine::DecisionEngine::with_spec),
/// which borrows the document for the call: it reads through the
/// reference its thread keeps.
#[derive(Clone, Debug)]
pub struct SpecHandle(pub(super) Arc<InForce>);

impl Deref for SpecHandle {
    type Target = AppliedSpec;

    fn deref(&self) -> &AppliedSpec {
        &self.0.spec
    }
}

impl SpecHandle {
    /// `engine` with this handle's document, as one decision reads it
    /// ([`Loaded`]). For a host that keeps a handle beside each state it
    /// publishes, and decides a request under the document of the state
    /// the request read, whatever document is in force by then: a store's
    /// world is such a state. `engine` is the engine the handle was asked
    /// of. The value borrows the handle: taking it counts nothing.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a store's world asks it for a deciding thread")
    )]
    pub(crate) fn under<'a>(&'a self, engine: &'a InProcess) -> Loaded<'a, 'a> {
        engine.under(&self.0)
    }
}

thread_local! {
    /// The document this thread read last, of whichever engine it asked
    /// last ([`InProcess::in_force`]): one counted reference of it,
    /// which every read the thread makes of that document counts on. It is
    /// let go where the thread reads another document, and at the thread's
    /// end.
    static KEPT: Cell<Option<Rc<Kept>>> = const { Cell::new(None) };
}

/// One counted reference of a document, as a thread keeps it ([`KEPT`]).
#[derive(Debug)]
struct Kept(Arc<InForce>);

/// What an engine holds of the document in force, as one entry read it
/// ([`InProcess::in_force`]). It reads as that value, and the entry
/// holds the document by it: a decision ends under the document it began
/// under.
///
/// It is one count on its thread's own reference of the document
/// ([`Kept`]): taking it and letting it go are plain steps, and neither
/// touches the document's own count. So it stays on its thread: it is
/// neither `Send` nor `Sync`, and a future that held it across an await
/// could be spawned on no runtime that moves its tasks. No entry holds it
/// so: each is a plain function, and the engine's own task reads the
/// document in plain functions too ([`InProcess::run`]).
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

/// The engine as one decision reads it: the engine object, and what it
/// holds of the document the decision runs under.
///
/// An entry of the engine reads the document in force once
/// ([`InProcess::in_force`]) and hands this value to every function of
/// its decision. It is two references, copied where it is handed on. It
/// reads as the engine for what outlives a document: the clock, the lease
/// counter, the record of prompts. What is one document's is read in
/// [`Self::document`], and a function of a decision reads the document
/// nowhere else: the engine may hold another by then.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Loaded<'e, 'd> {
    /// The engine object, for a caller that keeps it past the decision: a
    /// request's guard holds it.
    pub(crate) object: &'e InProcess,
    /// What the engine holds of the document this decision runs under.
    pub(in crate::engine) document: &'d InForce,
}

impl Deref for Loaded<'_, '_> {
    type Target = InProcess;

    #[inline(always)]
    fn deref(&self) -> &InProcess {
        self.object
    }
}

impl<'d> Loaded<'_, 'd> {
    /// Whether a leased placement of the document this decision runs under
    /// tells its end ([`InForce::tells_ends`]): what the call that places
    /// a request states of its placement, for the split that keeps
    /// something for that word
    /// ([`Placement::sides`](crate::tracking::Placement::sides)). A stage
    /// or the session table takes a lease's end, or the document states a
    /// limit of tokens, whose true-up takes the end of a lease.
    #[inline]
    pub(crate) fn tells_ends(self) -> bool {
        self.document.tells_ends
    }

    /// What hears a word of a lease issued under `generation`, by the
    /// document this value holds ([`InForce::hearing`]): `None` for a
    /// lease of a generation above that document's.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn hearing(self, generation: u64) -> Option<Stood<'d>> {
        self.document.hearing(generation)
    }

    /// Whether a count of sends of the document this decision runs under
    /// credits a send's remainder ([`Engine::credits_a_remainder`]). A
    /// controller asks it where it files a pick's lease: the record keeps
    /// what the pick states of its first target under that word alone, for
    /// the dispatch its file tells later.
    ///
    /// [`Engine::credits_a_remainder`]: crate::engine::Engine::credits_a_remainder
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn credits_a_remainder(self) -> bool {
        self.document.spec.engine().credits_a_remainder()
    }

    /// Whether the document this value holds is the one in force on its
    /// engine: one atomic load of the engine's number, compared with the
    /// document's own, and no read of the engine's cell. The test an entry
    /// makes of the document its thread kept ([`InProcess::in_force`]).
    /// A host that holds a document beside a state it published asks it,
    /// where it tells a word that goes by the document in force.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn still_in_force(self) -> bool {
        self.object.applied.load(Ordering::Acquire) == self.document.applied
    }

    /// The document this decision runs under, as it was applied: what a
    /// host that decides frames reads beside the front it asks, where that
    /// front may be one held for a profile a frame names ([`Self::naming`]).
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn deciding_spec(self) -> &'d AppliedSpec {
        &self.document.spec
    }

    /// The front that decides a request which names the profile `name`:
    /// this engine under the document this one holds for that name, or
    /// this front itself where its own document decides
    /// ([`InForce::named`]). `maker` makes the request, and `phase` is the
    /// phase its binding is found at. No one binding answers for a model
    /// whose first binding asks a fact of the request: the request's own
    /// is then found by the request `maker` makes, under a document a
    /// binding of which says the word. Under any other document the name
    /// is ignored.
    ///
    /// What a controller's decider asks for a frame that names a profile,
    /// as the placing call asks it in a host's own process
    /// ([`InProcess::place_overriding`]). `None` where the request's
    /// binding says `override: allowed` and cannot take the name: the
    /// request is declined.
    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn naming(
        self,
        maker: &impl RequestMaker,
        phase: Phase,
        name: &[u8],
    ) -> Option<Self> {
        let document = self.document;
        let engine = document.spec.engine();
        let binding = match engine.binding_position(maker.model(), phase) {
            None if engine.names_any() && engine.matches_requests() => {
                engine.binding_position_of(&maker.make(&document.spec).facts, phase)
            }
            found => found,
        };
        let Some(binding) = binding else {
            return Some(self);
        };
        let named = document.named(binding, name).ok()?;
        let named = named.and_then(|(named, _)| named);
        Some(named.map_or(self, |named| Self {
            document: named,
            ..self
        }))
    }
}

impl Loaded<'_, '_> {
    /// The engine's value of a lent list under the document it decides
    /// under: read from the list's cell, and made into the cell first where
    /// the cell holds none under that document.
    ///
    /// A value the cell took first costs one read and one compare of the
    /// document's number, in the caller's own code. One made behind it is
    /// found out of line by a walk that starts at the cell again: one more
    /// of both for each value up to its own.
    /// Where the cell holds none under that document, the value is
    /// made here, as [`InProcess::pool_members_with_fixed_facts`] makes it, of
    /// the facts lent with the list, each worker's at its place, and of the
    /// default where the list is lent with none. The fill reads the lent
    /// list and its facts and asks the program nothing. Where several ask
    /// at once for a value the cell does not hold, one of them makes it and
    /// the others wait for it and read the same one.
    ///
    /// A value made under another document stays in the cell beside the new
    /// one, where it stood: a cell asked under a second document, or by a
    /// second engine, holds a value for each.
    ///
    /// The fill reads each worker's registration and writes the list's
    /// records, so its cost grows with the list, once for each document the
    /// list is asked under. The engine's own task pays it ahead of the
    /// list's requests where the program handed its lists
    /// ([`InProcess::set_lists`]). Else the request that asks first
    /// pays it.
    ///
    /// # Panics
    ///
    /// Facts of another count than the list's workers are an error of the
    /// program, refused in every build where the value is made: the ask
    /// panics and the cell takes no value, so each later ask of the list
    /// lent so is refused again, and the list lent right is filled. A
    /// decision's entry catches the panic and answers a fault, and the
    /// engine's task holds it and counts it
    /// ([`InProcess::upkeep_faults`]). The check stands in the fill and
    /// costs a read nothing: a cell that holds the value is read with no
    /// look at the facts.
    #[inline]
    pub(crate) fn members_of<'a>(self, lent: LentList<'a>) -> &'a PoolMembers {
        let number = self.document.applied;
        let members = match lent.cell.first_under(number) {
            // The value the cell took first is read here, in the caller.
            Some(members) => members,
            // One made behind it is found out of line, and one the cell
            // does not hold is made there.
            None => self.found_or_made(lent.workers, lent.cell, lent.facts, number),
        };
        debug_assert!(
            Arc::ptr_eq(members.workers(), lent.workers),
            "a cell is lent with the list it stands beside"
        );
        members
    }

    /// [`Self::members_of`] where the list's cell holds this document's
    /// value as the one it took first: one read of the cell, which fills
    /// nothing and so cannot fail. `None` where the cell holds no value
    /// yet, and where this document's stands behind another's:
    /// [`Self::members_of`] answers both.
    #[inline]
    pub(crate) fn members_kept<'a>(self, lent: LentList<'a>) -> Option<&'a PoolMembers> {
        lent.cell.first_under(self.document.applied)
    }

    /// [`Self::members_of`] out of line: the value of a lent list under
    /// the document `number`, found along the cell's chain, or made where
    /// the chain holds none. Several may come here at once for one empty
    /// cell: one of them makes the value and the others wait for it. It
    /// takes the lent list's three parts: its caller writes no copy of the
    /// list for a call it does not make.
    #[cold]
    #[inline(never)]
    fn found_or_made<'a>(
        self,
        workers: &'a Arc<[Arc<dyn Worker>]>,
        cell: &'a ListCell,
        facts: Option<&'a [FixedFacts]>,
        number: u64,
    ) -> &'a PoolMembers {
        let lent = LentList {
            workers,
            cell,
            facts,
        };
        let spec = &self.document.spec;
        cell.found_or_made(number, workers, || self.object.made_of(spec, lent))
    }
}

impl InProcess {
    /// The value of a lent list, made under the document `spec`: the
    /// fill's two checks of the facts lent with the list, then the list's
    /// records ([`Self::pool_members_with_fixed_facts`]).
    fn made_of(&self, spec: &AppliedSpec, lent: LentList<'_>) -> PoolMembers {
        assert!(
            lent.facts
                .is_none_or(|facts| facts.len() == lent.workers.len()),
            "a list is lent with one fact a worker, or with none"
        );
        // The ids a program states are one id space: asked of this list,
        // once a fill, in a build with debug assertions. A release build
        // writes the records of what the program stated.
        debug_assert!(
            lent.facts.is_none_or(ids_stand),
            "a list's facts state an id for every worker or for none, and no id twice"
        );
        // The entry asks once a worker, in the list's order.
        let mut stated = lent.facts.unwrap_or_default().iter();
        let facts_of = |_: &Arc<dyn Worker>| stated.next().copied().unwrap_or_default();
        self.pool_members_with_fixed_facts(spec, lent.workers, facts_of)
    }

    /// [`Loaded::members_of`] for a caller that holds its decision's
    /// document as the generation alone, as a request's maker does: the
    /// list's value under the number the engine holds that generation in
    /// force under ([`AppliedSpec::held_under`]), found along the cell's
    /// chain and made where the chain holds none, as a decision's own ask
    /// makes it. `None` for a generation no engine holds in force: no list
    /// has a value under it.
    ///
    /// Asked where a request's estimate of its uncached tokens is taken,
    /// and nowhere else: a decision reads its list by [`Loaded::members_of`].
    pub(super) fn members_under<'a>(
        &self,
        spec: &AppliedSpec,
        lent: LentList<'a>,
    ) -> Option<&'a PoolMembers> {
        let number = spec.held_under();
        if number == 0 {
            return None;
        }
        let make = || self.made_of(spec, lent);
        Some(lent.cell.found_or_made(number, lent.workers, make))
    }
}

/// Whether the ids that one list's facts state stand: one for every worker
/// of the list or for none, and no id twice. A zero states none.
/// [`FixedFacts::id`] asks the first of all a program's lists. A fill sees
/// one list, so a program that states ids on some of its lists passes it.
fn ids_stand(facts: &[FixedFacts]) -> bool {
    let stated = |fact: &FixedFacts| fact.id.filter(|id| *id != WorkerId(0));
    let mut ids: Vec<WorkerId> = facts.iter().filter_map(stated).collect();
    let count = ids.len();
    ids.sort_unstable();
    ids.dedup();
    ids.len() == count && (count == 0 || count == facts.len())
}

impl InProcess {
    /// [`Loaded::members_of`] under the document in force at the call: for
    /// a caller that asks a list's value outside a decision of the engine,
    /// as the engine's own task does ahead of a list's requests. Such a
    /// caller reads one document here and at the decision it asks beside
    /// this call only where no document is put in force between the two. A
    /// controller's deciding thread asks the value under its world's
    /// document, which its decision runs under ([`Loaded::members_of`]).
    #[inline]
    pub(crate) fn members_of<'a>(&self, lent: LentList<'a>) -> &'a PoolMembers {
        let document = self.in_force();
        self.under(&document).members_of(lent)
    }
}

impl InProcess {
    /// Puts `spec` in force on the running engine: the next decision is
    /// made under it. A decision under way ends under the document it
    /// began under, and so does a call that places a request, whose
    /// decisions are all one document's ([`Self::place`]). That document
    /// lives until the last such decision and the last handle of it
    /// ([`Self::spec`]) are gone, and until each thread that read it last
    /// asks an engine again or ends.
    ///
    /// What stands across the call: the engine's clock, its session table
    /// and its record of sent prompts. The table takes the new document's
    /// two times. A document that keys a model's record another way can
    /// start that record anew: another kind of the model's index, or other
    /// boundaries under a hash index. The stages of a profile whose name
    /// and text did not change stand too, with what they hold: the new
    /// document keeps their objects.
    ///
    /// A profile's stages are built from its own block, the document's
    /// `view` and its `signals`. So a new document that changes `view` or
    /// `signals` builds every profile anew. One change of `view` keeps
    /// them: another header list, where nothing else of the view changed.
    /// No stage is built from that list. A stage that reads a header by a
    /// place its host wrote is kept as it stands, and reads that place of
    /// the new list.
    ///
    /// A profile that names a plugin is built from the plugin's entry
    /// under `plugins` too: a changed entry builds anew the profiles that
    /// name its plugin, and no other.
    ///
    /// A profile is built anew too where one of its stages, built again,
    /// says otherwise of itself than the standing one. That is other words
    /// of a request's life to hear, or anything else the engine reads of a
    /// stage when it builds a profile. A factory of the host's own may
    /// build such a stage. A stage built again under another name is no
    /// such stage: the validation refuses its document.
    ///
    /// A count of sends stands where the standing document holds one under
    /// its settings: whichever of its readers changed, left or came, and
    /// where every profile is built anew. A profile built new reads that
    /// count. A count under settings that no standing count has is built
    /// new and takes a copy of what the standing counts hold: how is the
    /// count's own rule
    /// ([`Engine::succeed`](crate::engine::Engine::succeed)). One such
    /// count takes no copy, where both documents state an admission's load
    /// limit: a load limit's count under another report delay and no time
    /// limit. It goes on with a standing count under no time limit that
    /// counts each send whole: the one its load limit read, where the push
    /// leaves that one behind or a count that no load limit reads keeps its
    /// settings, else one that the push leaves behind. In the second place
    /// the count that keeps those settings does not stand: it is built new
    /// and takes a copy, and each profile that reads it is built anew,
    /// though its name and text did not change. Where a second load limit's
    /// count holds the count its load limit read, the load limit's count
    /// takes a copy of that one, and is told each word that the standing
    /// engine is told from the copy's read on. Every other stage starts
    /// empty, a registered one too.
    ///
    /// The keep stands between two documents validated over the stock
    /// table, or over one table of the host's own as it stood at both
    /// validations ([`StageRegistry`](crate::stages::StageRegistry)). A
    /// host that builds its table anew for each document keeps no stage:
    /// its counts of sends go on.
    ///
    /// What a caller may rely on when the call returns: the stages built
    /// new have heard every worker that stands in the registry the
    /// program handed ([`Self::set_registry`]), each as joined and then
    /// the list of them, on the calling thread. A stage kept is told none
    /// of them again: it heard each as it came. So the first decision
    /// under the new document finds its stages told. A count built new
    /// takes over behind those joins and ahead of the list: a join this
    /// call tells drops no send the count takes over, and the list drops
    /// what it took over under an id that stands no more. A program that
    /// hands no registry says each join again behind the call
    /// ([`Self::joined`]). The engine's task reads the registry whole once
    /// more at its next upkeep and takes the load channel again there
    /// ([`Self::run`]). A stage that keeps load reports is told each
    /// worker's report then, as behind a start. Until then a decision
    /// under a document that reads load reports reads the snapshot the
    /// task kept last, and none behind a document that read none. The
    /// task fills the cells of the program's lists under the new document
    /// at that upkeep too ([`Self::set_lists`]): a request that asks a
    /// list ahead of it makes the list's value itself.
    ///
    /// A word of a lease issued under the standing document reaches the
    /// stages kept, the counts kept and the session table from here on,
    /// and no stage built since ([`DecisionEngine::say`]): such a stage
    /// never heard the lease's issue. A plugin hears on through the stage
    /// of its name built anew. The shadow counts start at zero
    /// ([`Self::shadow_counts`]). A list keeps the
    /// value the engine made of it under each document until the list
    /// falls ([`LentList`]): a list that stands across many documents is
    /// read past the values of the earlier ones. The document replaced
    /// is freed, with the stages the new one did not keep, where its last
    /// holder lets it go: this call, the last decision under it, or a
    /// thread that read it last. Each thread that asks an engine keeps the
    /// one document it read last, until it asks again or ends: so at most
    /// one replaced document stands for each thread, and an idle thread
    /// holds one for as long as it idles. As a rule the last holder is
    /// such a thread, and those stages are dropped at its next entry of
    /// an engine, which is a decision, a word of a lease or a read of the
    /// document, or at its end. A stage whose drop blocks holds that
    /// entry meanwhile, once for each document replaced. A drop that
    /// panics at an entry unwinds out of it. The process aborts where
    /// the entry is made while the thread already unwinds, as a request's
    /// guard dropped with a report owed speaks for its lease, and where
    /// the drop runs at a thread's end, as any value does that panics
    /// while a thread's own storage is torn down.
    ///
    /// [`DecisionEngine::say`]: crate::engine::DecisionEngine::say
    /// [`LentList`]: crate::engine::LentList
    ///
    /// The call holds the lock a change of membership is told under, and
    /// asks the program of its workers under it
    /// ([`Members::standing`](super::membership::Members::standing),
    /// [`Members::facts_of`](super::membership::Members::facts_of)). No decision
    /// takes that lock: decisions run on beside the call. The call reaches
    /// no store: a store's word of membership takes the store's lock of its
    /// workers first and this one behind it.
    ///
    /// The engine's records of sent prefixes hear the list told here and
    /// forget every worker that does not stand. A join told here writes
    /// nothing to them.
    ///
    /// # Errors
    ///
    /// [`StaleGeneration`] where `spec`'s number is not above the standing
    /// document's. Nothing changes then, but for the count of the
    /// documents refused, which a scrape reads ([`Self::render_series`]).
    pub fn apply(&self, mut spec: AppliedSpec) -> Result<(), StaleGeneration> {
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
        next.warn_of_estimate_depth();
        // The stages built new hear the workers that stand before a
        // decision reads them: each as joined, then the list of them, as
        // the task's whole read of the registry says it. A stage kept
        // heard them as they came. A count built new takes over between
        // the two: a join told here finds the count empty and drops no
        // send the standing count holds, and the list drops what stands
        // under an id that is gone.
        let new = next.spec.engine().hearing(|made| made == offered);
        for id in ids.as_deref().unwrap_or_default() {
            // A worker that stands is no change of membership: its join
            // states no instant, so a count built new notes none of it. A
            // row that count lays for the worker later stands behind the
            // worker's true last change, which the take-over brings.
            let joined = Membership::Added(*id);
            self.hears(&new, &joined, |new, _| {
                self.word_caught(|| new.membership_stages_at(&joined, &|| 0));
            });
        }
        next.spec.engine().succeed(standing.spec.engine());
        if let Some(ids) = &ids {
            self.told(&new, &Membership::Snapshot(ids));
        }
        // The standing document's limits settle their counters, the last
        // step ahead of the swap: its amounts pay the time a counter
        // idled under it, and the next document's amounts pay the time
        // behind this instant alone.
        if standing.charges {
            if let Some(admitted) = standing.spec.engine().admitted() {
                admitted.settle(&self.clock, Instant::now());
            }
        }
        let (number, words) = (next.applied, next.words());
        // A standing document that holds requests tells no lease in line
        // by the number above its own ([`InForce::behind`]). Where this
        // document bears that number, the engine's number is stored ahead
        // of the document: stored behind it, a thread that kept the
        // standing document for an entry more could be told a lease of
        // this one in that line. An entry between the two stores reads
        // the standing document of the cell once more, and every lease
        // of this document is issued behind its store.
        let number_first = standing.tells_in_line() == offered;
        if number_first {
            self.applied.store(number, Ordering::Release);
        }
        // The engine that stood took words while this call did its own
        // work behind the take-over. Under a document that states a load limit
        // the counts take over once more, the last step ahead of the
        // store, and those built new hear the list again behind it
        // ([`Engine::succeed_again`]). A count kept is the standing one
        // itself: it heard each of those words.
        let list = ids.as_deref().map(Membership::Snapshot);
        let engine = next.spec.engine();
        engine.succeed_again(standing.spec.engine(), list.as_ref());
        self.document.store(next);
        // The document first, its number second: an entry that reads the
        // new number finds the new document in the cell. Until the number
        // stands, a thread that kept the standing document decides under
        // it once more, as a decision that began ahead of this call does.
        // Stored the other way round, an entry between the two would read
        // the standing document under the new number, keep it, and read
        // the cell again at its next entry.
        if !number_first {
            self.applied.store(number, Ordering::Release);
        }
        // The words a host reads by one load, behind the number: an
        // entry made behind a read of the next word finds the next
        // document.
        self.words.store(words, Ordering::Release);
        self.members.owe_read();
        self.loads.handed_again();
        // A ticket stays with the admission of its name: the document
        // that stands now says whether it still waits.
        self.tickets
            .applied(&*self.document.load_full(), Instant::now());
        self.spec_applied();
        Ok(())
    }

    /// What the engine holds of the document in force, read for one
    /// decision or one read: a decision reads it once, at its entry, and no
    /// lock is taken.
    ///
    /// The calling thread keeps the document it read last ([`KEPT`]). Where
    /// that document's number is the engine's, the entry takes a count on
    /// the thread's reference of it: one atomic load of the engine's
    /// number, no atomic exchange, and nothing allocated. The numbers are
    /// compared and no address: no two applied documents of the process
    /// share a number. Otherwise the entry reads the engine's cell and the
    /// thread keeps what it read ([`Self::read_anew`]).
    ///
    /// An entry made inside another on one thread, as by a stage or a
    /// request's maker that asks the engine, takes its count like any
    /// other. A thread whose own storage is being torn down keeps nothing:
    /// an entry made there, as by a word of a lease said from a
    /// destructor, reads the cell each time.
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

    /// The document in force read of the engine's cell, as a reference a
    /// thread keeps: one counted reference of the document, and one
    /// allocation. What an entry pays where its thread kept another
    /// document or none: at a thread's first entry, at its first entry
    /// behind a new document, and at each entry of a thread that asks two
    /// engines by turns.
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
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/document/tests.rs"]
mod tests;
