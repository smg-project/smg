//! A single request's whole decision in a gateway's own process.
//!
//! **The short path, in front** ([`alone`]). Where the document decides the
//! request's place by one pick of its picker
//! ([`Place::Alone`](crate::engine::Place::Alone)), the decision is that
//! pick: the picker's own rule over the list, with one read of each worker
//! the rule asks. A rotation reads the worker its turn lands on, and a scan
//! reads the list in order up to the first eligible worker. It writes no
//! record and takes no lock. It answers a plain request ([`Plain`]) over a
//! list where the rule finds an eligible worker, and it reads no fact of a
//! request: the engine asks it before the request is made, so no request
//! is made for such a decision. Under a document that keeps a sample of its
//! decisions the request's maker is asked its id behind the pick
//! ([`RequestMaker::request_id`]).
//!
//! A place whose profile leaves the placement to its binding's sessions
//! rule is decided so too, for a request that states no key of the rule,
//! where the rule's assignment is `random` ([`Engine::alone_for`]): the
//! rule pins nothing for such a request, and its assignment draws a worker
//! for it. There the request's maker is asked one word ahead of the pick,
//! with the document: whether the request states a key
//! ([`RequestMaker::states_session_key`]). A request that states one, and
//! one whose maker does not say, is made and decided as before. A place
//! whose one scorer is the hash ring keyed by a key's own text is decided
//! so as well, for a request that states no key the ring places by: the
//! ring ranks no row for it, and its picker draws a worker for it. There
//! the maker is asked that word and, behind a request that states no
//! session's key, one more: whether it states a client's value
//! ([`RequestMaker::states_client_key`]). The pick
//! is the `random` picker's draws of the calling thread's own over the
//! list ([`Loaded::pick_assigned`]): a draw that lands on a worker that is
//! not eligible is made again, and draws that all do leave the request to
//! the whole pass.
//!
//! A place that one pick decides under no rule is decided so under a
//! sessions rule too, for a request that states no key of the rule, where
//! the rule places no such request and the binding states nothing else
//! beside its profile. The maker is asked the same one word, and the pick
//! is the profile's own picker's: under round robin such a request and a
//! new key's first request take the turns of one rotation, the list's.
//!
//! **A key's rows, between** ([`keys::decide`]). A keyed request that is
//! made is decided by the rows its key names: under a sessions rule its
//! key's pin, which is one worker's record, and under a ring the workers
//! its key reaches on the ring its caller lent. It answers where those rows
//! say what the whole pass would, and nothing where they do not.
//!
//! **The whole pass, behind them** ([`decide`]). Every other request is made
//! and put to the engine's whole decision over records written for it from
//! the gateway's own data ([`records::decide`]): where no key's rows
//! answered it, a retry that names the workers it tried, a list the
//! picker's turns find no eligible worker of, and a place a scorer orders
//! the rows of. The binding's rule for a pool every worker of which is
//! vetoed so has one home. The test of a tried worker has that home and
//! one more: the one pick of a retry the engine's own call made
//! ([`alone_retried`]), which leaves a list it keeps nobody of to this
//! pass.
//!
//! **A hard demand** ([`Demands`](crate::engine::Demands)). A request that
//! states one is held to the places of its list whose worker meets it, by
//! what the list's host said of each worker when the list's records were
//! made and by the rank the worker's object registered
//! ([`PoolRecords::meeting`]), among the places its host holds it to.
//! It is then decided as a request held to places is, so a key's pin on
//! a worker that does not meet the demand is not followed. A list the
//! demands leave nobody is shed with no endpoint, under the stage of the
//! demand that took its last worker. A pair that states a demand is
//! held to it a side at a time
//! ([`PairLists::decide`](super::pair::PairLists::decide)).
//!
//! **A retry** names the workers it tried ([`RequestFacts::tried`]). Over
//! a list where an engine holds several workers, the ranks of a
//! data-parallel engine, it is decided with every worker of a tried
//! worker's engine named as tried ([`PoolRecords::tried_engines`]): a
//! failed attempt reached the engine its ranks share. So a stage that
//! passes a tried worker over passes its engine over, and hands the
//! engine again where no other worker is left. The keyed decision and the
//! whole pass read the same list. A tried worker the list no longer holds
//! names itself alone.
//!
//! A retry the engine's own call made is answered one pick ahead of its
//! making, on that call's first ask, where it is plain but for its attempt,
//! those workers, its route's rule and a demand that every worker of its
//! list meets ([`alone_retried`]). That is at a place one pick decides,
//! under the crate's own picker that picks in a list's order or one of its
//! two that draw, and under a document that takes no word on a lease and
//! keeps no sample. The pick is the picker's own over the list, among the
//! workers the rule takes, held off the workers tried where the place's
//! profile lists that filter. A retry held off a worker so is picked only
//! over a list where each engine holds one worker. Under the picker that
//! picks in a list's order, one that states a rule is picked only where
//! each worker it tried stands ahead of the pick: a rule that refuses the
//! pick at the call's ask is asked on of the list behind it. A pick that
//! keeps nobody leaves the retry to the whole pass, as one whose rule
//! refuses a decision's count of workers does. A rotation's retry turns
//! the set of the workers it is left, by the records' own form
//! ([`retried`]), and a host's own picker is asked for its `pick` at a
//! retry, as before. So is every retry a host's own maker hands.
//!
//! **What is refused by name.** The list a host hands is its request's own:
//! every worker of it is dialed on a wire the request states. A list that is
//! not, and a subset hint, are declined under the stage that would have run
//! them.
//!
//! **A request held to places of its list**
//! ([`Constraints::places`](crate::engine::view::Constraints::places)) is
//! made and decided over the list's own records: it is not plain, the
//! keyed decision leaves it to the whole pass, and that pass opens with
//! the places. A pair whose request states places is declined ([`PLACES`]).

use std::{
    cell::Cell,
    sync::{atomic::Ordering, Arc},
    time::Instant,
};

use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot, runtime::RoutingState};

use super::{keys, made::Made, overlap, request::Retried, Loaded, PoolMembers};
use crate::{
    document::AppliedSpec,
    engine::{
        decision::{Decision, Shed, ShedReason, Trace, MAX_TARGETS, NO_STAGE, SUBSET_HINT, WIRES},
        decision_engine::{AlonePick, DecideOutcome, Leased, Plain, Request, RequestMaker},
        demands::UnmetDemand,
        framework::{AloneAsks, Engine, PoolWord, RowTest},
        lease_events,
        records::{self, PoolRecords},
        sticky_sessions::SessionVerdict,
        view::{AffinityHolder, Constraints, Phase, RequestFacts, Session, WorkerId},
    },
    stages::Lifecycle,
    tracking::lease::{EventKind, Lease, LeaseId, LeaseKind, Side, DISPATCH_TTL},
};

thread_local! {
    /// The calling thread's own list of the places that meet a request's
    /// demands, taken for one decision and put back behind it: such a
    /// request allocates nothing once the list has grown to its pool.
    static MEETING: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };

    /// The calling thread's own list of the workers a retry is decided to
    /// have tried, where an engine of its list holds several
    /// ([`retried`]): taken for one decision and put back behind it, as
    /// [`MEETING`] is. A pair's retry takes it the same way.
    pub(super) static TRIED: Cell<Vec<WorkerId>> = const { Cell::new(Vec::new()) };

    /// The calling thread's own run of lease ids ([`lease_id`]): the number
    /// the document its engine decides under keeps a thread's own under,
    /// the run's next id and how many ids the run has left.
    static IDS: Cell<(u64, u64, u64)> = const { Cell::new((0, 0, 0)) };
}

/// The ids a thread takes of its engine's counter at once.
pub(super) const ID_RUN: u64 = 64;

/// The id of the next lease the calling thread issues a single request: no
/// other lease of the engine has it. A thread takes [`ID_RUN`] ids of the
/// engine's counter at once and issues them one by one, in rising order: the
/// word every deciding thread shares is written once a run, where a write a
/// lease made each caller wait for the others' line. The ids a thread leaves
/// of its run name no lease. A pair's lease takes its own step of the
/// counter, so its id may read above a single's the thread issues after it.
///
/// The run stands under the number the document keeps a thread's own under.
/// A request that names its profile is decided under a document held beside
/// the one in force, and takes the next id of the same run.
#[inline]
fn lease_id(own: Loaded<'_, '_>) -> LeaseId {
    let engine = own.document.thread_keeps_under;
    let (of, next, left) = IDS.get();
    if left != 0 && of == engine {
        IDS.set((of, next + 1, left - 1));
        return LeaseId(next);
    }
    let first = own.leases.0.fetch_add(ID_RUN, Ordering::Relaxed) + 1;
    IDS.set((engine, first + 1, ID_RUN - 1));
    LeaseId(first)
}

/// The stage a pair whose request states places is declined under
/// ([`Constraints::places`](crate::engine::view::Constraints::places)):
/// one set of places cannot hold a pair's two lists. An encode request
/// that states places of its own is declined under it too.
pub(super) use crate::engine::decision::PLACES;

/// What the short path answers of a plain single request ([`alone`]).
pub(super) enum Ahead {
    /// The place one pick decided, and the profile whose pick it is.
    Place(AlonePick),
    /// No pick decides the request's place, and its whole decision reads
    /// of a request its seed and the instant alone ([`AloneAsks::Bare`]):
    /// a caller that holds the request's bare facts runs that decision
    /// over them and makes no request
    /// ([`Loaded::decide_bare`](super::Loaded::decide_bare)).
    Bare,
    /// The request's place is a charged one: one pick's but for the charge
    /// of its binding's admission ([`AloneAsks::Charged`]). Nothing was
    /// picked. The call that places a request charges a request it states
    /// itself and then picks ([`charged`]). Any other request is made, as
    /// under [`Self::Made`]. It names no profile: a variant that carried
    /// one cost every caller of the short path four or five instructions,
    /// counted with Callgrind, so the charged road reads the word again.
    Charged,
    /// The request is made and takes the whole pass ([`decide`]).
    Made,
}

/// The short path: the place in `members`, the engine's value of the list
/// its host lent, of the worker picked for the plain single request `maker`
/// would make, and the profile whose pick it is ([`Ahead::Place`]). Else
/// the request takes the whole pass ([`decide`]): its place is not
/// decided by one pick, a worker of the list is not dialed on a wire it
/// states, or the pick's rule finds no eligible worker. That pass reads a
/// request made ([`Ahead::Made`]), but at a place whose decision reads of
/// a request its seed and the instant alone ([`Ahead::Bare`]). At a
/// charged place it picks nothing and says so ([`Ahead::Charged`]): the
/// list's one word names such a place, and a request of any other place
/// reads no word for it. Its caller
/// asks no list's value for a request of another phase.
///
/// The pick is the profile's picker's, for every plain request of a place
/// that picker decides alone. At a place whose sessions rule's assignment
/// decides a request with no key ([`Engine::alone_for`]) it is the draws
/// of that assignment ([`Loaded::pick_assigned`]), for a request whose maker
/// says it states no key of the rule
/// ([`RequestMaker::states_session_key`]): a request that states a key is
/// made and decided by its rule, as before. At a place whose hash ring
/// ranks no row for a request with no key it is the same draws, for a
/// request whose maker says it states no session's key and then no
/// client's value ([`RequestMaker::states_client_key`]): a request that
/// states either is made and placed by the ring, as before. At a place
/// one pick decides under no rule, under a sessions rule that places no
/// request without a key, it is the profile's picker's again, for a
/// request whose maker says it states no key of the rule. The maker is
/// asked at those three kinds of place and nowhere else, with the
/// document. Draws that all land on workers that are not eligible answer
/// `None` too.
///
/// Where the rule finds no eligible worker, the turn a rotation took of the
/// list is handed back, under a profile whose whole decision draws the
/// list's turn ([`Loaded::pick_ahead`]). Under such a profile a request
/// the whole pass then draws for takes one turn of its list, and one it
/// draws nothing for takes none.
///
/// It ends in the place picked. It reads no fact of a request but that one
/// word, so none is made ahead of it, and nothing a host is handed of a
/// pick is built here.
/// Under a document that takes no word on a lease the place is the whole
/// answer. Under one whose session table alone takes a word it is the whole
/// answer too, on the pick's one read of its worker: the table has no word
/// for a pick made under a binding that states no rule, or for a request
/// that states no key of its rule, as a whole pass's lease has it
/// ([`issued`]). Any other pick is noted ([`noted`]).
pub(super) fn alone(
    own: Loaded<'_, '_>,
    maker: &(impl RequestMaker + ?Sized),
    plain: Plain,
    members: &PoolMembers,
) -> Ahead {
    alone_by(own, maker.model(), plain, members, |spec, _, by_client| {
        maker.states_session_key(spec) || (by_client && maker.states_client_key(spec))
    })
}

/// [`alone`] by what a request states, for a caller that holds no maker of
/// it: its `model`, and `states_key`, whether it states a key of its
/// place's. The word is asked at the three kinds of place that ask a key and
/// nowhere else, with the document, the place of the request's binding in
/// it where the list keeps one ([`PoolMembers::alone_at`]) and whether a
/// client's value counts behind a session's key (a ring's place). [`alone`]
/// answers it by its maker. The call that picks a place ahead of its own
/// maker ([`super::place`]) answers yes under a document none of whose
/// places asks a key, so a request of such a place is handed to its
/// decision. Under a document that has a key asked first it answers by the
/// sources of the binding at that place, with no second lookup of the
/// model's binding, and by the model where it is handed no place. It keeps
/// what it derived for the request's making.
#[inline]
pub(super) fn alone_by(
    own: Loaded<'_, '_>,
    model: &str,
    plain: Plain,
    members: &PoolMembers,
    states_key: impl FnOnce(&AppliedSpec, Option<u32>, bool) -> bool,
) -> Ahead {
    debug_assert_eq!(plain.phase, Phase::Single, "a single request's");
    // The whole pass declines such a list by name.
    if !plain.wires.is_empty() && !plain.wires.contains(members.wires()) {
        return Ahead::Made;
    }
    let spec = &own.document.spec;
    let (word, at) = members.alone_at(spec, model);
    let Some((profile, asks)) = word else {
        return Ahead::Made;
    };
    let eligible = |state: RoutingState| state.eligible();
    // Each arm that keeps nobody leaves at once, as the pick's own answer
    // has it: the arms meet with a position in hand.
    let position = match asks {
        // A rule that places no request without a key leaves such a
        // request to the profile's own pick, and a request that states a
        // key is the rule's: the maker says which this is. Both places end
        // in one call of the pick.
        AloneAsks::Nothing | AloneAsks::SessionKeyByPicker => {
            if asks == AloneAsks::SessionKeyByPicker && states_key(spec, at, false) {
                return Ahead::Made;
            }
            let Some(position) = own.pick_ahead(profile, members, eligible) else {
                return Ahead::Made;
            };
            position
        }
        // No pick decides the place: its whole decision does, over the
        // request's bare facts where the caller holds them.
        AloneAsks::Bare => return Ahead::Bare,
        // The charge comes ahead of the pick, and it is the caller's.
        AloneAsks::Charged => return Ahead::Charged,
        // The rule's assignment decides a request with no key, and the
        // rule itself one that states a key: the maker says which this is.
        // The ring ranks no row for a request that states no key it
        // places by, a session's or else a client's: the client's value is
        // asked for behind a request that states no session's key.
        //
        // Both places end in one call of the draws. Two calls of them
        // stand out of line, 19 instructions a pick.
        AloneAsks::SessionKey | AloneAsks::RingKey => {
            if states_key(spec, at, asks == AloneAsks::RingKey) {
                return Ahead::Made;
            }
            let Some(position) = own.pick_assigned(members, eligible) else {
                return Ahead::Made;
            };
            position
        }
    };
    let Ok(place) = u32::try_from(position) else {
        return Ahead::Made;
    };
    Ahead::Place(AlonePick {
        place,
        profile: profile.0,
        generation: spec.generation(),
    })
}

/// One pick for a retry that is plain but for its attempt, the workers it
/// tried, what it demands and its route's rule ([`Made::retried`]), at a
/// place of `model` that one pick decides and that asks nothing of a
/// request ([`AloneAsks::Nothing`]): the place in `members` of the worker
/// picked, and the profile whose pick it is. The engine's pass asks it of
/// a request its own call made, ahead of that request's making
/// ([`Loaded::placed_or`](super::Loaded::placed_or)).
///
/// The pick is the profile's picker's own over the list
/// ([`Picker::pick_alone`](crate::engine::framework::Picker::pick_alone)),
/// with one read of each worker it asks, under the crate's own picker that
/// picks in a list's order and under its two that draw
/// ([`Engine::retries_alone`]). It is held off the workers the retry tried
/// where the profile lists that filter: the workers the whole pass keeps
/// for the retry, picked among by the rule the pass picks by. A scan so
/// answers the first eligible worker the retry did not try, and a draw is
/// uniform over those workers. No record is written and no request is
/// made.
///
/// The retry's route's rule is asked here, of a worker the pick would
/// name: one that is eligible and that the retry did not try. A worker
/// the rule refuses is passed as one that is not eligible is, so the place
/// is the one the whole pass ends on: its walk passes a target the rule
/// refuses, and its hold decides among the workers the rule takes. The
/// rule is asked of [`MAX_TARGETS`] workers at the most, as many as that
/// walk asks ahead of the hold. Where it refuses them all the pick keeps
/// nobody and reads no worker behind them: a rule that takes few workers
/// of a long list is asked of the list by the hold alone, as before. The
/// call asks the rule of the pick once more, as of any pick
/// (`place::single::ask`), and that answer stands.
///
/// A rule that refuses there the worker it took here sends the retry on
/// as a first attempt whose pick its rule refuses, and no road of it hands
/// the retry a worker it tried while another can be sent to. Under a
/// picker that draws the call decides again, and that decision is the
/// whole pass's, off the workers tried. Under the picker that picks in a
/// list's order the rule is asked on of the list behind the pick
/// (`place::asked_on`), a walk that leaves no worker out. So there a
/// retry that states a rule is picked only where each worker it tried has
/// a place in the list ahead of the pick ([`PoolRecords::place_of`]): the
/// walk then reads none of them.
///
/// The rule is asked through `made`, under a catch of its own
/// ([`Made::asked_at_a_pick`]): the engine's catch would count its panic a
/// fault of the engine. Where it panics the pick keeps nobody, the pass
/// ends, and the panic reaches the caller behind it.
///
/// `None` leaves the retry to the whole pass, which decides it as before:
/// - at any other place, and under the crate's own rotation, since its
///   retry turns the set of the workers it is left ([`retried`]);
/// - under a host's own picker, which is asked for its `pick` at a retry;
/// - where a worker of the list may fail the retry's demands, by the
///   list's own entry ([`PoolRecords::all_meet`]): the pass holds such a
///   retry to the workers that meet them ([`held`]);
/// - for a retry held off a worker it tried, over a list where an engine
///   holds several workers ([`PoolRecords::has_ranks`]): a tried worker
///   there names every worker of its engine
///   ([`PoolRecords::tried_engines`]). A retry that names nobody, or whose
///   profile keeps the workers tried, is picked over such a list too;
/// - under the picker that picks in a list's order, for a retry that
///   states a rule, where a worker it tried stands behind the pick or has
///   no place in the list: the rule's walk behind a refused pick would
///   read that worker;
/// - where the pick keeps nobody: a list every eligible worker of which
///   was tried is handed whole, where the filter of the workers tried
///   steps aside.
pub(super) fn alone_retried(
    own: Loaded<'_, '_>,
    model: &str,
    made: &Made<'_, '_>,
    retried: Retried<'_>,
    plain: Plain,
    members: &PoolMembers,
) -> Option<AlonePick> {
    let Retried {
        tried,
        demands,
        admits,
    } = retried;
    debug_assert_eq!(plain.phase, Phase::Single, "a single request's");
    // The whole pass declines such a list by name.
    if !plain.wires.is_empty() && !plain.wires.contains(members.wires()) {
        return None;
    }
    let spec = &own.document.spec;
    let (word, _) = members.alone_at(spec, model);
    let Some((profile, AloneAsks::Nothing)) = word else {
        return None;
    };
    let leaves_tried = spec.engine().retries_alone(profile.0)?;
    let picker = own.picker_of(profile)?;
    let workers: &[Arc<dyn Worker>] = &members.workers;
    // What a worker of the request's role holds of the demands, as the
    // whole pass judges them ([`held`]). The list's records are read where
    // the pick is held to a demand or off a worker, and nowhere else: a
    // retry that demands nothing and names nobody reads none, and neither
    // does one that demands nothing under a profile that keeps the workers
    // tried.
    let demands = demands.held_by(plain.phase.role());
    let off_tried = leaves_tried && !tried.is_empty();
    // The list's records, where the pick is held off a worker.
    let mut listed = None;
    if off_tried || !demands.is_none() {
        let records = members.records(spec, &own.clock);
        if !(demands.is_none() || records.all_meet(demands)) {
            return None;
        }
        if off_tried {
            if records.has_ranks() {
                return None;
            }
            listed = Some(records);
        }
    }
    let ids = listed.map_or(&[][..], PoolRecords::ids);
    let pool = PoolWord {
        rows: workers.len(),
        word: &members.rotation.0,
    };
    // The calls of the rule the pick has left. Behind the last of them it
    // keeps no worker and reads none.
    let mut asks = MAX_TARGETS;
    let position = picker.pick_alone(&pool, &mut |at| {
        if asks == 0 {
            return false;
        }
        let was_tried = ids.get(at).is_some_and(|id| tried.contains(id));
        let worker = workers.get(at).filter(|_| !was_tried);
        let Some(worker) = worker.filter(|worker| worker.routing_state().eligible()) else {
            return false;
        };
        // A retry that states no rule is sent to a worker that is ready.
        admits.is_none_or(|admits| {
            asks -= 1;
            let taken = made.asked_at_a_pick(admits, worker.as_ref());
            // A rule that panicked is asked no more.
            if taken.is_none() {
                asks = 0;
            }
            taken == Some(true)
        })
    })?;
    let place = u32::try_from(position).ok()?;
    // The call asks the rule of the pick once more, and a rule may refuse
    // there the worker it took here. Under the picker that picks in a
    // list's order the call then asks it on of the list behind the pick
    // (`place::asked_on`), a walk that leaves no worker out. So such a pick
    // stands only where each worker the retry tried has a place in the
    // list ahead of it: the walk then reads none of them.
    if let (Some(records), Some(_)) = (listed, admits) {
        let ahead = |id: &WorkerId| records.place_of(*id).is_some_and(|at| at < place);
        if spec.engine().picks_in_order(profile.0) && !tried.iter().all(ahead) {
            return None;
        }
    }
    Some(AlonePick {
        place,
        profile: profile.0,
        generation: spec.generation(),
    })
}

/// The pick of a plain single request of a place whose binding asks
/// nothing but its labels, under one of the crate's own pickers that pick
/// among a part of a list ([`PoolMembers::labelled`], [`super::OwnPicker`]): the
/// place in `members` of a worker of the list's cut for the binding's mask
/// ([`PoolRecords::cut_at`]), and the profile whose pick it is. `None`
/// where the place of `model` is no such place, and where the request is
/// made for another cause, named below.
///
/// It picks a place whose request is charged nothing: a place under a
/// limit answers `None`, since the list keeps that place's word apart
/// ([`PoolMembers::labelled_charged`]). That place is picked by the same
/// body ([`labelled_by`]), for a caller that read its word and charged
/// the request ahead of the pick ([`labelled_charged`]). The body stands
/// in line in both: the pick that is charged nothing tests nothing of the
/// other's, and the charged one reads its word once.
///
/// The decision's pass asks it behind the short path ([`alone`]), where
/// that path answered that the request is made ([`Ahead::Made`]), under a
/// document that names such a place
/// ([`InForce::picks_labelled`](super::document::InForce::picks_labelled)),
/// for a request the engine's own call states
/// ([`Loaded::placed_or`](super::Loaded::placed_or)). So the
/// short path is the one it was, word and body: a request of a place one
/// pick decides runs what it ran. A host's own maker makes its request of
/// a labelled place, as before, and the entry of such a host holds none of
/// this. The call that picks a place ahead of its own maker
/// ([`super::place`]) asks none of it either: it picks under a document
/// whose every single place one pick decides, for every request or for
/// one that states no key, and a labelled place is none
/// ([`Engine::singles_alone`](crate::engine::Engine::singles_alone)).
///
/// The rotation takes the cut's turn ([`Loaded::pick_cut`]): one step of the
/// rotation of the set of the cut's every row, and one read of the worker
/// the turn lands on. A whole decision held to the cut turns that rotation
/// where it keeps every row of it. So while every labelled worker is
/// eligible, a pick and a request made take the turns of one rotation. A
/// turn that lands on a worker that is not eligible is left to the pass
/// over the cut: the workers that pass take turns by the rotation of
/// their own set, the one a whole decision turns among them.
///
/// Under the picker that picks in a list's order, and under one that
/// draws, the pick is the picker's own over the cut
/// ([`Loaded::pick_cut_alone`]). The first names the cut's first worker
/// that is eligible, as a whole decision held to the cut names it. The
/// second draws among the cut's workers and reads the ones its draws land
/// on: a uniform draw over the eligible ones, as a whole decision held to
/// the cut draws among the rows it keeps. That decision draws by the
/// request's seed, and the pick by the calling thread's own sequence, as
/// the pick of a place that lists no label does. A pick names no
/// alternate.
///
/// A pick leaves no record, so under a document that keeps a sample or
/// takes a word on a lease the request is made, as before: the document's
/// word is no, and this is not asked. So is one whose cut holds no
/// eligible worker: its shed is the made road's to name. So is one whose
/// draws all land on workers that are not eligible. So is one that
/// states a wire a worker of the list is not dialed on: the whole pass
/// declines such a list by name, as the short path leaves it.
///
/// A request made for another cause is asked one read of its list here
/// and nothing more, behind the list's first request that asks
/// ([`PoolMembers::skips_labelled`]). That first request reads the word
/// below, and the list keeps it, as before. Where its model is the
/// list's first, its single place is no labelled one, and no request of
/// another model came over the list, every later answer is `None` ahead
/// of the word: no word of this pick is read, and no name is compared.
///
/// The rotation's place is told by one test of the list's word, where the
/// word was tested for a place, and its turn runs as it ran. Every other
/// answer of the word is read behind that test, out of line
/// ([`labelled_alone`]).
///
/// Out of line, and marked cold for its place in its caller's code alone:
/// the paths of a pick and of a request made are laid as they were, and a
/// request of a place that lists no label runs none of this.
#[cold]
#[inline(never)]
pub(super) fn labelled(
    own: Loaded<'_, '_>,
    model: &str,
    plain: Plain,
    members: &PoolMembers,
) -> Option<AlonePick> {
    debug_assert!(
        own.document.picks_labelled && !own.document.leases_or_samples,
        "asked under a document one pick decides a labelled place of"
    );
    // The list's first request asked, and its requests are all of a model
    // whose place is no labelled one: no word is read, no name compared.
    if members.skips_labelled() {
        return None;
    }
    if !plain.wires.is_empty() && !plain.wires.contains(members.wires()) {
        return None;
    }
    let word = members.labelled(&own.document.spec, model);
    labelled_by(own, members, word, |state| state.eligible())
}

/// [`labelled`] at a labelled place under a limit, by `word`, the list's
/// word of that place ([`PoolMembers::labelled_charged`]). Its caller
/// read the word, tested the request's wires and charged the request
/// ahead of this pick ([`labelled_made`](super::place::labelled_made)):
/// the word is read once a request, and nothing is tested twice.
pub(super) fn labelled_charged(
    own: Loaded<'_, '_>,
    word: super::LabelledWord,
    members: &PoolMembers,
) -> Option<AlonePick> {
    debug_assert!(
        own.document.first_ask.charges_labelled && !own.document.leases_or_samples,
        "asked under a document that charges a labelled place ahead of its pick"
    );
    labelled_by(own, members, Some(word), |state| state.eligible())
}

/// The one body of [`labelled`] and [`labelled_charged`]: the pick by the
/// list's word of a labelled place, and `None` under no word. `admits` is
/// each caller's own test of a worker's state, so each holds its own copy
/// of the rotation's turn ([`Loaded::pick_cut`]). In line in both.
#[inline(always)]
fn labelled_by(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    word: Option<super::LabelledWord>,
    admits: impl Fn(RoutingState) -> bool + Copy,
) -> Option<AlonePick> {
    let spec = &own.document.spec;
    let Some((profile, at, super::OwnPicker::Turns)) = word else {
        let (profile, at, _) = word?;
        return labelled_alone(own, members, profile, at);
    };
    let (cut, key) = members.records(spec, &own.clock).cut_at(at)?;
    let position = own.pick_cut(profile, members, cut, key, admits)?;
    Some(AlonePick {
        place: u32::try_from(position).ok()?,
        profile: profile.0,
        generation: spec.generation(),
    })
}

/// [`labelled`] under the crate's own picker that picks in a list's order,
/// and under one that draws: the picker's own pick over the list's cut at
/// `at` ([`Loaded::pick_cut_alone`]), answered as the rotation's turn is.
/// `None` where no pick keeps a worker: the request is made.
///
/// Out of line: the rotation's turn runs none of it.
#[inline(never)]
fn labelled_alone(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    profile: super::AloneProfile,
    at: u8,
) -> Option<AlonePick> {
    let spec = &own.document.spec;
    let (cut, _) = members.records(spec, &own.clock).cut_at(at)?;
    let position = own.pick_cut_alone(profile, members, cut, |state| state.eligible())?;
    Some(AlonePick {
        place: u32::try_from(position).ok()?,
        profile: profile.0,
        generation: spec.generation(),
    })
}

/// The pick of a plain single request of a place whose binding asks
/// nothing but the charge of its admission, which states a rate limit and no
/// load limit ([`Ahead::Charged`]): the place in `members` of the
/// worker that the picker of `profile` picks, as the short path picks a
/// place nothing stands in the way of ([`alone_by`]). No request is made:
/// the pick reads no fact of one. Its caller charged the request ahead of
/// it, as a whole decision is charged ahead.
///
/// `None` where the pick keeps nobody: the request is made, and its whole
/// decision names its shed. The turn a rotation took of the list is then
/// handed back, as the short path hands it back ([`Loaded::pick_ahead`]).
///
/// A pick leaves no record. Under a document that takes a word on a lease
/// and keeps no sample its caller's pass answers it as it answers a pick
/// of no limit there, noted where a stage takes that word ([`noted`]).
/// Under a document that keeps a sample the request is made, as before:
/// both of the document's words are no, and this is not asked.
pub(super) fn charged(
    own: Loaded<'_, '_>,
    profile: super::AloneProfile,
    members: &PoolMembers,
) -> Option<AlonePick> {
    debug_assert!(
        own.document.first_ask.picks_charged || own.document.first_ask.notes_charged,
        "asked under a document one pick decides a charged place of"
    );
    let position = own.pick_ahead(profile, members, |state| state.eligible())?;
    Some(AlonePick {
        place: u32::try_from(position).ok()?,
        profile: profile.0,
        generation: own.document.spec.generation(),
    })
}

/// The short path of a call's request that was held, ahead of its first
/// ask, to the workers its route's rule takes, and is plain but for their
/// places ([`Made::held`]): the place in `members` of the worker picked
/// among those at `places`, and the profile whose pick it is. `None` where
/// the request takes the whole pass ([`decide`]), held to the places: one
/// pick does not decide every request of the place of `model`, a worker of
/// the list is not dialed on a wire the request states, or no worker at
/// the places is eligible.
///
/// The pick is the crate's own rotation's alone: a request is held for it
/// under that picker and under no other ([`Made::held`]). A host's own
/// picker that takes turns keeps the whole decision, where its own `pick`
/// turns: its pick among a set
/// ([`Picker::pick_among`](crate::engine::Picker::pick_among)) may be the
/// trait's default, which takes the first.
///
/// The pick is the pass a plain request's refused turn takes, over those
/// places alone ([`Loaded::pick_held`]): the workers there that are
/// eligible take turns by the rotation of their own set, and no turn of
/// the list is taken. A whole decision held to the same places keeps the
/// same workers and turns among them too. The place picked is answered as
/// a plain request's is ([`alone`]).
///
/// Over a list that rests, where the places are a third of it or more,
/// no worker is read for the pick ([`Loaded::pick_eligible`]): the pass
/// would keep every place there, so the key of their set is folded from
/// the list's rows and its turn is taken. Over a list that does not
/// rest, and for fewer places, the pass picks.
///
/// At a place where a request's key decides ([`AloneAsks::SessionKey`],
/// [`AloneAsks::RingKey`]) the whole pass decides: the hold is a picker's
/// that takes turns, and such a place's one pick is a draw. So it does at
/// a place under a rule that leaves a request with no key to its profile
/// ([`AloneAsks::SessionKeyByPicker`]): no maker is asked here, so a held
/// request cannot say whether it states a key.
///
/// Out of line: a request that states no rule runs none of it.
#[inline(never)]
pub(super) fn alone_among(
    own: Loaded<'_, '_>,
    model: &str,
    plain: Plain,
    members: &PoolMembers,
    places: &[u32],
) -> Option<AlonePick> {
    debug_assert_eq!(plain.phase, Phase::Single, "a single request's");
    // The whole pass declines such a list by name.
    if !plain.wires.is_empty() && !plain.wires.contains(members.wires()) {
        return None;
    }
    let spec = &own.document.spec;
    let (profile, AloneAsks::Nothing) = members.alone(spec, model)? else {
        return None;
    };
    let position = own.pick_eligible(profile, members, places)?;
    Some(AlonePick {
        place: u32::try_from(position).ok()?,
        profile: profile.0,
        generation: spec.generation(),
    })
}

/// The short path's pick under a document that takes a word on a lease,
/// as its host takes it: the decision that names the worker at the place
/// picked, alone ([`AlonePick::decision`]), and its lease, issued here as a
/// whole pass's is ([`issued`]). The lease states the size `plain` states,
/// the two lengths of its `text`, characters and bytes, and no session, and
/// is dated at `now` on the engine's clock. The issue is told where a
/// stage takes it, under a catch of its own as a whole pass's is.
///
/// The decision is written into `whole`, the room its caller keeps, with
/// no later decode, and the answer is whether it was: no, with `whole`
/// left as it stood, where the list holds no worker at the place. Handed
/// back as a value it was written twice, into its answer and into that
/// room.
pub(super) fn noted(
    own: Loaded<'_, '_>,
    pick: AlonePick,
    members: &PoolMembers,
    plain: Plain,
    text: (u32, u32),
    now: Instant,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> bool {
    let position = pick.place as usize;
    let Some(worker) = members.workers().get(position) else {
        return false;
    };
    // The list's records name each worker once a list: a pick reads the id
    // there and hashes no address.
    let document = own.document;
    let records = members.records(&document.spec, &own.clock);
    let Some(&id) = records.ids().get(position) else {
        return false;
    };
    let dp_rank = records::worker_rank(worker.as_ref());
    let lease = Lease {
        id: lease_id(own),
        kind: LeaseKind::Credit,
        side: Side::Single,
        target_index: 0,
        booked: id,
        generation: pick.generation,
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        issued_micros: own.clock.micros(now),
        tokens: plain.prompt_tokens,
        chars: text.0,
        bytes: text.1,
    };
    let decided = DecideOutcome {
        decision: pick.decision(id, dp_rank),
        lease: Some(Leased {
            lease,
            due: now + DISPATCH_TTL,
        }),
        decode_session: Session::NONE,
    };
    let (decided, _) = whole.insert((decided, false));
    if document.takes(EventKind::Issued) {
        let stages = document.spec.engine();
        own.word_caught(|| stages.on_decision_issued(&lease, &decided.decision));
    }
    true
}

/// How a made request's whole decision runs over its pool's records. The
/// caller of [`decide`] states the form where it is written, so [`decide`]
/// holds no test of it. One form runs the binding's live profile alone
/// ([`WithoutShadow`]): one call of [`records::decide`] and nothing else.
/// Another runs the binding's shadow profile behind it
/// ([`super::with_shadow`]). A third runs the binding's canary profile in
/// the live profile's place ([`super::by_canary`]). A fourth is the first
/// for a request whose model's requests are named their holders by the
/// request ([`ByRequest`]). A fifth asks the canary of the request's
/// binding where the engine finds that binding ([`SecondByRequest`]). A
/// sixth is the first again, over the bare facts of a request that was
/// not made ([`Unmade`]). A seventh is the fifth with the shadow of the
/// binding found behind it (`ShadowByRequest`, in [`super::with_shadow`]).
/// Any of them runs behind a step where its road states one
/// ([`BehindStep`]).
pub(super) trait WholeDecision {
    /// Whether a keyed request is answered by the rows its key names
    /// where they answer, ahead of this decision ([`keys::decide`]). Those
    /// rows say what the binding's own profile would, so the canary's form
    /// answers for its key itself. A constant of the form: no decision
    /// tests it.
    const KEYED: bool = true;

    /// Whether the form asks those rows itself, behind a step of its own
    /// ([`Self::decide_keyed`]): the word of a form behind a step that
    /// wraps a keyed form ([`BehindStep`]). [`by_facts`] keeps the
    /// request's facts as they stand ahead of the naming for such a form
    /// alone. A constant of the form: under any other, no decision holds a
    /// test of it or a copy for it.
    const KEYED_BEHIND: bool = false;

    /// Whether a retry under this form is decided by the records' decision
    /// of one ([`records::decide_retried`]) where [`decide`] runs it out of
    /// line ([`retried`]). The decision is the same: a retry the crate's
    /// own rotation's draw leaves is asked no draw, and over a list at rest
    /// it takes its set's turn with no record written. A form says so
    /// where its own decision is the records' plain one
    /// ([`records::decide`]) and its request may name a worker it tried. A
    /// constant of the form: under a form that says nothing, [`decide`]
    /// holds the one test of a retry it held and no code of that road.
    const TURNS_RETRIES: bool = false;

    /// Whether the form's requests are named their holders by the request
    /// ([`Self::rows`]). The lookup says it to the holders' test of a lent
    /// placement map ([`Engine::keeps_for`]), which then asks the request's
    /// own profile where the document's profiles read rows of their own. A
    /// constant of the form: under a form that says nothing the test is
    /// the model's, with no word of the document read.
    const BY_REQUEST: bool = false;

    /// Whether the lookup that names a request's holders may ask the
    /// form's decision again ([`overlap::Again`]). Of a naming that says
    /// its cap it then asks the records' decision that may answer so
    /// ([`records::decide_or_again`]) in the place of [`Self::decide`],
    /// and a naming whose holder the pass keeps costs no test of its own.
    /// A form says so where its own decision is the records' plain one
    /// ([`records::decide`]) and nothing runs with it: no step, no canary
    /// and no second profile. A constant of the form: under a form that
    /// says nothing, a full naming is held to the pass's test ahead of the
    /// decision, as it was.
    const ASKS_AGAIN: bool = false;

    /// The rows the request is named who holds its prompt from, where a
    /// binding of its phase reads them ([`Engine::names_holders`]): zero
    /// for a request that is named none, one for the list's own table,
    /// and above it a later set of rows
    /// ([`overlap::PoolAffinity::of_rows`]). Every form says the list's
    /// own table of its type but three, which say their request's own word
    /// ([`ByRequest`], [`SecondByRequest`] and the shadow's form beside a
    /// request match): a form that names every request holds no test of
    /// this.
    #[inline(always)]
    fn rows(&self) -> u16 {
        1
    }

    /// The engine's whole decision over `records`, the records of
    /// `workers`, for the request `facts` state. It is run by reference:
    /// the lookup that names a request's holders takes a decision it may
    /// ask again ([`overlap::decide`]), and asks it once.
    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision;

    /// [`Self::decide`] for a caller that hands the keyed entry
    /// ([`keys::decide`]) as a function, which is asked with the facts the
    /// decision is made over. A form asks nothing of it, but one that asks
    /// a key's rows behind its step ([`Self::KEYED_BEHIND`]): that form
    /// asks it between its step and the decision of the form it wraps.
    /// Every answer of the entry is then the form's own, a pin followed
    /// and a ring's walk alike.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "what `decide` takes, and the keyed entry"
    )]
    fn decide_keyed(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
        _: impl FnOnce(&mut RequestFacts<'_>) -> Option<Decision>,
    ) -> Decision {
        self.decide(engine, records, workers, live, facts, cx)
    }
}

/// [`WholeDecision::KEYED`] of `whole`'s form. Its caller's test of it is
/// of a constant, and compiles to nothing under a form that is keyed.
const fn keyed_first<W: WholeDecision>(_: &W) -> bool {
    W::KEYED
}

/// [`WholeDecision::TURNS_RETRIES`] of `whole`'s form. Each test of it is
/// of a constant, and what stands behind it compiles to nothing under a
/// form that says nothing of a retry.
const fn turns_retries<W: WholeDecision>(_: &W) -> bool {
    W::TURNS_RETRIES
}

/// The whole decision by the live profile alone.
pub(super) struct WithoutShadow;

impl WholeDecision for WithoutShadow {
    const TURNS_RETRIES: bool = true;
    const ASKS_AGAIN: bool = true;

    #[inline(always)]
    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        records::decide(engine, records, workers, live, facts, cx)
    }
}

/// The whole decision by the live profile alone, of a request whose
/// model's requests are named their holders by the request
/// ([`Engine::names_by_request`]): under a document a binding of which
/// matches by a fact of the request, the model's bindings name more
/// profiles than one, and one of them reads who holds a prompt. The value
/// is the word of the profile that decides this request
/// ([`Engine::names_holders`]): the rows it is named its holders from,
/// the list's own table or a later set where two such profiles read rows
/// of their own. A request whose profile reads none takes the whole pass,
/// and nothing is kept of where its prompt went.
pub(super) struct ByRequest(pub(super) u16);

impl WholeDecision for ByRequest {
    const TURNS_RETRIES: bool = true;
    const BY_REQUEST: bool = true;
    const ASKS_AGAIN: bool = true;

    #[inline(always)]
    fn rows(&self) -> u16 {
        self.0
    }

    #[inline(always)]
    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        records::decide(engine, records, workers, live, facts, cx)
    }
}

/// The whole decision of a request whose model's requests ask their
/// binding's canary by the request ([`Engine::SECOND_BY_REQUEST`]): under a
/// document a binding of which matches by a fact of the request, one of
/// the model's bindings names a canary. The engine reads the canary off
/// the binding its own lookup finds, and that canary takes the request or
/// leaves it ([`records::decide_by_request`]). No key's rows answer ahead:
/// they would say the binding's own profile's word of a request its canary
/// may take. The value is [`ByRequest`]'s: the word of the binding's own
/// profile, the rows it reads who holds a prompt from. It names the
/// request its holders whichever profile decides, as under the canary of
/// a binding that asks nothing.
pub(super) struct SecondByRequest(pub(super) u16);

impl WholeDecision for SecondByRequest {
    const KEYED: bool = false;
    const BY_REQUEST: bool = true;

    #[inline(always)]
    fn rows(&self) -> u16 {
        self.0
    }

    #[inline(always)]
    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        records::decide_by_request(engine, records, workers, live, facts, cx)
    }
}

/// The whole decision by the live profile alone, over a request's bare
/// facts ([`Loaded::decide_bare`](super::Loaded::decide_bare)): what
/// [`WithoutShadow`] runs. It is a form of its own so that [`decide`] is
/// compiled once for a request that was not made and once for a made one,
/// each with its one caller. With one instance for both, a made request's
/// decision was called where it stood in line, 30 instructions a decision
/// more. Bare facts name no worker tried ([`Made::bare`]), so the form
/// says nothing of a retry ([`WholeDecision::TURNS_RETRIES`]).
pub(super) struct Unmade;

impl WholeDecision for Unmade {
    const ASKS_AGAIN: bool = true;

    #[inline(always)]
    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        records::decide(engine, records, workers, live, facts, cx)
    }
}

/// What the road of a made single request states beside it of a step
/// taken inside its whole decision: nothing ([`Unstepped`]), or the
/// admission step of a request that its load limits size by its estimate
/// ([`SteppedBy`]). Each function of that road hands the word on, and the
/// one that states the form wraps it ([`Self::whole`]). The word is a type
/// of the road: under [`Unstepped`] each of those functions is the code
/// it was, and holds no test of a step.
pub(super) trait Stepped {
    /// The form `W` as this word leaves it.
    type Whole<W: WholeDecision>: WholeDecision;

    /// The form the road's last function states, with the step in front.
    fn whole<W: WholeDecision>(self, whole: W) -> Self::Whole<W>;
}

/// No step: the form stands as its road states it.
pub(super) struct Unstepped;

impl Stepped for Unstepped {
    type Whole<W: WholeDecision> = W;

    #[inline(always)]
    fn whole<W: WholeDecision>(self, whole: W) -> W {
        whole
    }
}

/// A step taken where the whole decision is handed its rows: the function
/// is asked with the facts the decision is made over and its constraints,
/// and answers a decision in the whole decision's place, or none.
pub(super) struct SteppedBy<F>(pub(super) F);

impl<F> Stepped for SteppedBy<F>
where
    F: FnMut(&RequestFacts<'_>, &Constraints<'_>) -> Option<Decision>,
{
    type Whole<W: WholeDecision> = BehindStep<F, W>;

    fn whole<W: WholeDecision>(self, whole: W) -> BehindStep<F, W> {
        BehindStep {
            step: self.0,
            whole,
        }
    }
}

/// The form `W` behind a step ([`SteppedBy`]): the step is asked first,
/// with the rows the request was named in its facts, and the form decides
/// where the step answers nothing. So a request the step answers has no
/// stage asked, and the naming around it stores nothing for it, as behind
/// any decision with no pick.
///
/// No key's rows answer ahead ([`WholeDecision::KEYED`]): the keyed entry
/// renews a pin it follows, and a request the step answers is to leave
/// nothing but that answer. Behind a step that passes, the form asks
/// those rows itself where the form it wraps is keyed
/// ([`WholeDecision::KEYED_BEHIND`]), and the wrapped form decides where
/// they answer nothing. A form that is not keyed follows its key's pin
/// itself behind the step, as a canary's does. A retry takes no step, so
/// the form says nothing of one.
pub(super) struct BehindStep<F, W> {
    step: F,
    whole: W,
}

impl<F, W: WholeDecision> WholeDecision for BehindStep<F, W>
where
    F: FnMut(&RequestFacts<'_>, &Constraints<'_>) -> Option<Decision>,
{
    const KEYED: bool = false;
    const KEYED_BEHIND: bool = W::KEYED;
    const BY_REQUEST: bool = W::BY_REQUEST;

    #[inline(always)]
    fn rows(&self) -> u16 {
        self.whole.rows()
    }

    /// The form asked with no keyed entry: its step, and then the form it
    /// wraps.
    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        self.decide_keyed(engine, records, workers, live, facts, cx, |_| None)
    }

    /// The step, then the keyed entry where the wrapped form is keyed, and
    /// then that form. The entry is asked behind the naming, so the count
    /// of leaves that guards a pin made ahead ([`overlap::decide_behind`])
    /// has no window to cover.
    fn decide_keyed(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
        keyed: impl FnOnce(&mut RequestFacts<'_>) -> Option<Decision>,
    ) -> Decision {
        if let Some(answer) = (self.step)(&*facts, cx) {
            return answer;
        }
        if Self::KEYED_BEHIND {
            if let Some(keyed) = keyed(facts) {
                return keyed;
            }
        }
        self.whole.decide(engine, records, workers, live, facts, cx)
    }
}

/// One made request's decision over `members`, the list its host handed,
/// at `now`: by the rows its key names where they answer
/// ([`keys::decide`]), and else the engine's whole decision over records
/// written for the request from the list's workers, run as `whole` states
/// ([`WholeDecision`]). Each worker's report is read from `loads`, the
/// host's load snapshot for this decision. A request that states what no
/// stage here runs is declined under that stage's name.
///
/// `maker` is asked for the request's entry in its host's token tree of
/// sent prefixes ([`RequestMaker::token_key`]), or in its string tree
/// ([`RequestMaker::text_key`]), where the host lends the request's place
/// one ([`overlap::decide`]). It is asked of the maker's own type and no
/// argument carries the entry: a maker that names none costs a decision
/// nothing. The decision is compiled once for each maker type, as the
/// engine's entry that calls it is, and once more for the trait object
/// through which a copy that carries signal cells asks
/// ([`super::signals::decide`]). The entry `token_key` names is the
/// request's entry in a placement map its host lends, too.
///
/// A request that states a hard demand is decided under its constraints
/// held to the workers that meet it ([`held`]). A list the demands leave
/// nobody is shed with no endpoint under the stage of the demand that took
/// its last worker ([`UnmetDemand::stage`]), as a pool its request's
/// demands emptied is shed over a store's rows.
///
/// A retry over a list where an engine holds several workers is decided
/// with every worker of the engines it tried named as tried ([`retried`]).
/// A retry under a document whose every profile turns the crate's own
/// rotation is decided there too, by the records' decision of a retry
/// ([`records::decide_retried`]), under a form that says so
/// ([`WholeDecision::TURNS_RETRIES`]): from the draw's floor up, and
/// under it over a list at rest ([`PoolRecords::turns_a_retry`]). A first
/// attempt pays one test for both, and a retry that takes neither road
/// runs the code it ran behind two tests more. Under a form that says
/// nothing of a retry the second road is not compiled.
///
/// `late` is the request as the engine's own call made it, where that call
/// asks ([`Loaded::decide_into`]): the lookup asks it for the prompt's
/// block hashes on a road that reads them ([`Made::hashed_whole`]).
///
/// A request its own call made (`late`) is one whose decision is kept
/// behind a placement, which hands out no trace. Where no stage of the
/// document takes the issue too and the document keeps no sample, nothing
/// reads the best rows of its trace, and the run reads none
/// ([`records::Live::unread`]).
#[expect(
    clippy::too_many_arguments,
    reason = "a made request, its list, its maker and the request its call made, the loads, the instant and the whole decision"
)]
pub(super) fn decide(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    whole: impl WholeDecision,
) -> Decision {
    let spec = &own.document.spec;
    let cx = request.constraints;
    // These two declines are stated a second time where a labelled
    // binding's request is left no place (`names_the_shed`, in
    // `binding_labels`): a decline added here is stated there too.
    if cx.subset_hint.is_some() {
        return declined(own, request, SUBSET_HINT);
    }
    if !cx.wire_modes.is_empty() && !cx.wire_modes.contains(members.wires()) {
        return declined(own, request, WIRES);
    }
    let records = members.records(spec, &own.clock);
    // The calling thread's list of places, where the request states a
    // demand: lent for this decision and given back behind it. The rest of
    // the decision stands once and takes its constraints by reference.
    let mut meeting = None;
    let narrowed;
    let cx = if cx.demands.is_none() {
        &cx
    } else {
        match held(records, cx, request.facts.phase, &mut meeting) {
            Ok(held) => {
                narrowed = held;
                &narrowed
            }
            Err(unmet) => return left_nobody(own, request, meeting, unmet),
        }
    };
    let facts = &mut request.facts;
    // One value for every record of the decision: its instant, the host's
    // snapshot as the host holds it, the name the key's requests are
    // counted under on a worker, as the request's maker states it, for a
    // stage that reads that count, and the list's own word, the one a
    // pick alone turns ([`InProcess::pick`]): a draw of this decision
    // takes the list's next turn. The maker is asked under a document
    // that reads the count and under no other.
    let mut name = [0; Session::TEXT_LEN];
    let key = if spec.engine().needs().session_in_flight {
        maker.session_counted_under().name(facts, &mut name)
    } else {
        None
    };
    // The engine's own call made the request (`late`): its decision is kept
    // behind a placement, where a kept sample and a stage that takes the
    // issue are the two readers of the best rows of its trace.
    let document = own.document;
    let unread = late.is_some() && !document.reads_best_rows();
    // On its first ask that call reads the decision's first target and no
    // other, for a request that states no rule of its route
    // ([`Made::names_first_target_alone`], which keeps the word with the
    // call): it sends to that target or decides again, and an ask named
    // fewer than four workers is none of the call's three, as a ring's
    // walk named one is none. The document says once whether such a
    // decision may be answered the rows a rank left in front
    // ([`InForce::fronts_first_asks`]): one of its profiles decides by
    // rank, nobody reads its decisions and it names no shadow. Under any
    // other document the word costs this one test.
    let first_alone =
        document.fronts_first_asks && late.is_some_and(Made::names_first_target_alone);
    let live = records::Live::of_front(spec.engine(), &own.clock, now, loads, key)
        .turning(&members.rotation.0)
        .unread(unread)
        .first_alone(first_alone);
    // A retry leaves every worker of the engines it tried: over a list
    // where an engine holds several, its facts name them all. And under a
    // document whose every profile turns the crate's own rotation, a retry
    // is decided by the records' own form for one, where the list says so
    // ([`PoolRecords::turns_a_retry`]). Both stand out of line. The
    // document's word is read in line and the list is asked by a cold
    // call behind it: a retry under any other document comes to a first
    // attempt's code behind no call, as it did. The form's word stands
    // ahead of both and is a constant: a form that says nothing of a
    // retry holds the first road's test alone.
    let turned = || {
        let engine = spec.engine();
        engine.every_retry_turns() && records.turns_a_retry(engine, members.workers(), cx)
    };
    let decision = if facts.tried.is_empty()
        || !(records.has_ranks() || (turns_retries(&whole) && turned()))
    {
        by_facts::<false, _>(
            own, members, records, &live, facts, cx, maker, late, now, whole,
        )
    } else {
        retried(
            own, members, records, &live, facts, cx, maker, late, now, whole,
        )
    };
    if let Some(meeting) = meeting {
        MEETING.set(meeting);
    }
    decision
}

/// [`decide`]'s decision by the facts handed, which are the request's own
/// or a retry's ([`retried`]): by the rows the key names where they answer,
/// and else the whole decision, run as `whole` states.
///
/// A pin the keyed entry followed is the answer either way. Where its rule
/// keeps it from the profile ([`lease_events::stages_hear`]) it is returned
/// as it stands. Where it is the profile's own it is handed through the
/// lookup that names a request's holders ([`handed_on`]), so its prompt is
/// handed on as behind any pick, and by the rule's word a followed pin is
/// recorded the same on both its paths. A request that is named no holder
/// ([`WholeDecision::rows`]) has no such lookup: an answer made ahead for
/// it is returned as it stands, as its whole pass's pick is.
///
/// A form behind a step is asked no key's rows ahead. Where the form it
/// wraps is keyed it asks them itself, behind its step
/// ([`WholeDecision::KEYED_BEHIND`]), and is handed the keyed entry on
/// both roads that ask it. Inside the lookup the entry reads the request's
/// facts as they stood ahead of the naming, and the lookup hands its
/// answer on as it hands the whole pass's pick. On the road that asks no
/// lookup its answer is returned as it stands, as the whole pass's pick is
/// there. A followed pin so leaves what the whole pass's pin left on each
/// road.
///
/// In line at both its callers: a first attempt calls nothing for it.
/// `RETRY` says which caller's instance this is, [`retried`]'s or
/// [`decide`]'s. Each instance so has one caller, and the compiler keeps
/// what a first attempt runs in line there. With one instance for both
/// callers a first attempt's whole decision was called, 30 instructions a
/// decision more. A retry's instance asks the records' decision of a
/// retry under a form that says so ([`WholeDecision::TURNS_RETRIES`]),
/// and no other instance holds it.
///
/// `maker` is the request's own, a retry's too: the lookup that names a
/// request's holders asks it for the request's entry in a lent tree or
/// placement map, and which target of its pick the request's caller sends
/// to. `now` is the decision's instant, the one its records are of: the
/// lookup reads and writes a lent placement map by it, and no clock is
/// read again.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "a decision's inputs, the request's maker, the request its call made, the decision's instant and the whole decision"
)]
fn by_facts<const RETRY: bool, W: WholeDecision>(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    records: &PoolRecords,
    live: &records::Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    now: Instant,
    mut whole: W,
) -> Decision {
    let spec = &own.document.spec;
    let (engine, workers) = (spec.engine(), members.workers());
    // The rows the request is named its holders from: a constant under
    // every form but the three that say their request's own word.
    let rows = whole.rows();
    // A keyed request is decided by the rows its key names, where they say
    // what the whole pass would: its key's pin, or its ring's walk.
    // Read ahead of the keyed entry: a leave told behind a pin's choice is
    // seen where the pin is handed on.
    let leaves = own.affinity.leaves();
    // A call that reads the first target of this decision and no other is
    // named that target alone: nobody reads the best rows of its trace, and
    // the call sends to its first target or gives the decision up. The
    // keyed entry asks that of `late` where a ring's walk is reached.
    let keyed = if keyed_first(&whole) {
        keys::decide(engine, records, workers, live, facts, cx, late)
    } else {
        // The keyed entry dates the decision. A form that passes it by is
        // dated here: the lookup below reads its list by that instant.
        facts.now_micros = live.now_micros();
        None
    };
    match keyed {
        // A pin its rule keeps from the profile: no holder is named for it
        // and nothing is kept of where its prompt went. Nor is anything
        // kept behind an answer made ahead for a request that is named no
        // holder, a pin or a ring's walk: its whole pass keeps nothing
        // either. The form says that word, a constant under every form but
        // the three that say their request's own.
        Some(keyed) if rows == 0 || !lease_events::stages_hear(&keyed, Side::Single) => keyed,
        // A pin that is the profile's own goes through the same lookup with
        // its answer made: through the table of a later set of rows here,
        // for a request that is named its holders from one.
        Some(keyed) if rows > 1 => overlap::decide_behind(
            &own.affinity,
            members.affinity().of_rows(rows, spec),
            spec,
            workers,
            records.ids(),
            facts,
            |page| maker.token_key(page),
            || maker.text_key(),
            |target| maker.sends_to(target),
            || late?.hashed_whole(spec),
            || now,
            leaves,
            keyed,
        ),
        Some(keyed) => handed_on(
            own, members, records, facts, maker, late, keyed, leaves, now,
        ),
        // No binding of the phase reads who holds a prompt: the whole pass,
        // asked here. The lookup below asks the same first, but its call
        // lays its arguments ahead of that, the holders' test among them,
        // and a decision that reads none of them is not to pay for them.
        // The lookup's own check of the phase's needs is kept here. A
        // request that is named no holder takes the whole pass too: its
        // form says so, and a form that names every request holds no
        // test of it.
        None if rows == 0 || !engine.needs_for_phase(facts.phase).affinity => {
            debug_assert!(
                rows == 0 || !engine.needs_for(facts.model, facts.phase).affinity,
                "a phase's needs hold the needs of each of its decisions"
            );
            // A retry's instance asks the records' decision of a retry,
            // under a form that says so. Both words are constants.
            if RETRY && turns_retries(&whole) {
                records::decide_retried(engine, records, workers, live, facts, cx)
            } else if W::KEYED_BEHIND {
                // A form that asks a key's rows behind its step is handed
                // the entry over the facts it decides by: no naming turned
                // them. The entry is asked where it can answer the request
                // at all ([`Engine::may_key`]), so a request with no key
                // pays that word's tests behind its step and nothing else.
                // What the entry answers is returned as it stands, as the
                // whole pass's pick is on this road: nothing is kept of
                // where the prompt went.
                let entry = |facts: &mut RequestFacts<'_>| {
                    if !engine.may_key(facts) {
                        return None;
                    }
                    keys::decide(engine, records, workers, live, facts, cx, late)
                };
                whole.decide_keyed(engine, records, workers, live, facts, cx, entry)
            } else {
                // Any other form decides as it stands. The word above is a
                // constant of the form, so no other form holds a test of
                // it or a call for it here.
                whole.decide(engine, records, workers, live, facts, cx)
            }
        }
        // A profile whose stages read who holds the prompt is named its
        // rows from the gateway's own data, at the decision's instant
        // written above, and its pick can be recorded behind it. Under
        // a tree index the prefix of a pick that is named its rows by no
        // tree is recorded nowhere.
        //
        // A form that asks a key's rows behind its step asks them inside
        // the lookup, over the request's facts as they stand here, ahead
        // of the naming: the lookup hands the decision its rows in the
        // facts, and the entry answers nothing for a request that carries
        // a column. A column that the request's host handed itself stands
        // in the facts here too, so that request stays the whole pass's,
        // as ahead of a step. The arm is taken where the entry can answer the
        // request at all ([`Engine::may_key`]): a request with no key
        // pays that word's tests and takes the arm below, as each request
        // of any other form does behind a constant. What the entry
        // answers in there is the form's own answer: the lookup states it
        // and hands its prompt on as it does behind a pin the whole pass
        // follows.
        None if W::KEYED_BEHIND && engine.may_key(facts) => {
            let mut ahead = *facts;
            let named = (rows, W::BY_REQUEST);
            // A step and the keyed entry run inside this decision: it is
            // asked once.
            looked_up::<overlap::Never>(
                own,
                members,
                records,
                live,
                facts,
                cx,
                maker,
                late,
                now,
                named,
                |facts, _| {
                    if RETRY && turns_retries(&whole) {
                        records::decide_retried(engine, records, workers, live, facts, cx)
                    } else {
                        let entry = |_: &mut RequestFacts<'_>| {
                            keys::decide(engine, records, workers, live, &mut ahead, cx, late)
                        };
                        whole.decide_keyed(engine, records, workers, live, facts, cx, entry)
                    }
                },
            )
        }
        None => {
            let named = (rows, W::BY_REQUEST);
            // The lookup may ask this decision again where the road says
            // so ([`Road`]), a constant. It then says beside the facts
            // whether their naming says its cap (`capped`), and such a
            // naming is the records' decision that may answer so. Every
            // other naming is the form's plain decision, as under any
            // other word of the road: the code it was.
            //
            // The lookup says that word as a constant at each ask it makes
            // ahead of its table, so the decision is one call there. It
            // holds the decision in line at each ask, two of them in the
            // guarded pass of a host's own entry, and that pass is built
            // into its caller only while the compiler counts it small
            // enough: a test of the naming here, with a second call behind
            // it, put it out of line and cost every decision 89 to 121
            // instructions by that entry, counted with Callgrind.
            looked_up::<(W, Road<RETRY>)>(
                own,
                members,
                records,
                live,
                facts,
                cx,
                maker,
                late,
                now,
                named,
                |facts, capped| {
                    if RETRY && turns_retries(&whole) {
                        records::decide_retried(engine, records, workers, live, facts, cx)
                    } else if <(W, Road<RETRY>) as overlap::Again>::ASKS && capped {
                        records::decide_or_again(engine, records, workers, live, facts, cx)
                    } else {
                        whole.decide(engine, records, workers, live, facts, cx)
                    }
                },
            )
        }
    }
}

/// The road of [`by_facts`] that a form's plain decision is asked on, for
/// the word of that decision ([`overlap::Again`]): a first attempt's
/// instance, or a retry's (`RETRY`). No value of it is made.
enum Road<const RETRY: bool> {}

/// A form's plain decision may be asked again where the form says so
/// ([`WholeDecision::ASKS_AGAIN`]), but on a retry's road under a form
/// that asks the records' decision of a retry
/// ([`WholeDecision::TURNS_RETRIES`]): that decision answers a full naming
/// as it stands.
impl<W: WholeDecision, const RETRY: bool> overlap::Again for (W, Road<RETRY>) {
    const ASKS: bool = W::ASKS_AGAIN && !(RETRY && W::TURNS_RETRIES);
}

/// [`by_facts`]'s decision through the lookup that names a request's holders
/// ([`overlap::decide_hashed`]): `decide` makes the decision over the facts
/// that the lookup hands it. `named` is the form's two words of the naming:
/// the rows a request is named its holders from ([`WholeDecision::rows`]),
/// and whether the request's own profile is asked where profiles read rows
/// of their own ([`WholeDecision::BY_REQUEST`]). `A` says whether the
/// lookup may ask `decide` again ([`overlap::Again`]), and the lookup
/// tells `decide` beside the facts whether their naming says its cap.
///
/// In line at both arms of [`by_facts`] that ask it, which differ by the
/// decision they hand, by that word of it and by nothing else: each arm
/// runs what the one call ran there.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what `by_facts` takes, the form's two words of the naming, and the decision"
)]
fn looked_up<A: overlap::Again>(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    records: &PoolRecords,
    live: &records::Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    now: Instant,
    (rows, by_request): (u16, bool),
    decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
) -> Decision {
    let spec = &own.document.spec;
    let (engine, workers) = (spec.engine(), members.workers());
    overlap::decide_hashed::<A>(
        &own.affinity,
        members.affinity().of_rows(rows, spec),
        spec,
        workers,
        records.ids(),
        facts,
        cx.places,
        |page| maker.token_key(page),
        || maker.text_key(),
        |target| maker.sends_to(target),
        || late?.hashed_whole(spec),
        // The test the whole pass asks of a row, for the holders a naming
        // names: asked of each holder's record as a read of one worker
        // writes it, up to the first that every filter keeps. A lent
        // placement map asks it of each head (`head`), and a naming that
        // fills its cap asks it of the holders named, but where the
        // decision's own draw asked its filters about them
        // ([`overlap::Again`]). A head stands by a
        // holder every filter keeps. Where none of its named holders is
        // one, the head's word is said out of line (`refused`). The test
        // is made anew for each ask: one more lookup of the request's
        // binding. The form says, as a constant, whether the request's own
        // profile is asked where profiles read rows of their own.
        &|facts, holders, head| {
            let test = engine.keeps_for(by_request, facts.model, facts.phase, facts, cx)?;
            let read = |place: u32| records.read(workers, live, place);
            let keeps = |at: u32| read(at).is_some_and(|row| test.keeps(&row));
            let first = holders.iter().position(|holder| keeps(holder.row));
            if first.is_some() || !head {
                return Some(first);
            }
            let stands = refused(&test, holders, cx.places, records, workers, live);
            stands.map(|kept| kept.then_some(0))
        },
        || now,
        decide,
    )
}

/// The holder test's word on a head none of whose named `holders` passes
/// every filter of `test`, for [`looked_up`]: `Some(false)` where the head
/// is passed for the next, and `None` where the pass alone says which
/// rows stay, so the head stands as named.
///
/// The head is passed where the hard filters refuse its every holder
/// ([`RowTest::keeps_hard`]). Were each record to stay as it is read
/// here, a holder that soft filters alone refuse would stay in the pass
/// only where each of them steps aside. None does while another worker
/// the request may take passes every filter, so the head is passed then
/// too. The workers a request may take are its `places` where it states
/// them, and the whole list otherwise. Of these the look leaves out each
/// holder the head names, whether or not the places hold it: each read
/// makes a worker's record anew, and a holder that passes by then is no
/// reason to pass its own head.
///
/// Out of line: its code stays off the path of a head one of whose
/// holders passes every filter at its first read. A head that comes here
/// reads more records: those of its holders again, up to the first the
/// hard filters keep, and then those of the other workers the request may
/// take, up to the first that passes every filter. Where the hard filters
/// refuse every holder no other worker is read.
#[inline(never)]
fn refused(
    test: &RowTest<'_>,
    holders: &[AffinityHolder],
    places: Option<&[u32]>,
    records: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &records::Live<'_>,
) -> Option<bool> {
    let read = |place: u32| records.read(workers, live, place);
    let hard = |at: u32| read(at).is_some_and(|row| test.keeps_hard(&row));
    if !holders.iter().any(|holder| hard(holder.row)) {
        return Some(false);
    }
    let other = |place: u32| holders.iter().all(|holder| holder.row != place);
    let passes = |at: u32| other(at) && read(at).is_some_and(|row| test.keeps(&row));
    let elsewhere = match places {
        Some(places) => places.iter().any(|&place| passes(place)),
        None => (0..workers.len() as u32).any(passes),
    };
    elsewhere.then_some(false)
}

/// A pin the keyed entry followed that is the profile's own
/// ([`lease_events::stages_hear`]), handed through the lookup that names a
/// request's holders ([`overlap::decide`]) with `keyed`, its answer, in the
/// whole decision's place. The lookup returns that answer as it was handed:
/// no stage is asked again and no row is written for a decision's pass.
/// Where the profile's stages read who holds the prompt, the lookup does
/// behind this answer what it does behind any pick. It states in the pick
/// what the pin's worker holds of the request, from the rows it names,
/// and states no share for a request decided inside a lent placement map.
/// It hands the prompt to a tree or a placement map its host lends, by the
/// entry and the target its maker names, or to the record of sent prefixes
/// where its rows or its whole column were read there: under a tree index
/// a pin that is named its rows, and that no tree decides, is handed to
/// neither. It may read its list's table again, as any decision that finds
/// the table expired, and a tree's match marks the path it walked as used.
/// Where no binding of the phase reads affinity, the lookup is one test.
///
/// Out of line: its code stays off the path of a request with no pin, and
/// of a pin its rule keeps from the profile.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the list and its records, the request's facts, its maker and the request its call made, the answer, the leaves read ahead of it and the decision's instant"
)]
fn handed_on(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    records: &PoolRecords,
    facts: &mut RequestFacts<'_>,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    keyed: Decision,
    leaves: u64,
    now: Instant,
) -> Decision {
    let spec = &own.document.spec;
    overlap::decide_behind(
        &own.affinity,
        members.affinity(),
        spec,
        members.workers(),
        records.ids(),
        facts,
        |page| maker.token_key(page),
        || maker.text_key(),
        |target| maker.sends_to(target),
        || late?.hashed_whole(spec),
        || now,
        leaves,
        keyed,
    )
}

/// A retry's decision, out of line: over a list where an engine holds
/// several workers, and under a document whose every profile turns the
/// crate's own rotation ([`decide`] says which retries come here).
/// The request is decided ([`by_facts`]) by a copy of its facts whose tried
/// workers are its own and every other worker of their engines, which the
/// list's records name in one operation ([`PoolRecords::tried_engines`]).
/// The key's rows, the whole pass and a binding's shadow profile so read
/// one list, and the request's own list stays as its host made it. The
/// decision's instant is written back into `facts`: the request's lease
/// is dated by it. The request's maker goes with the copy, so a retry is
/// decided inside a lent tree or placement map as a first attempt is.
///
/// The workers stand in the calling thread's own list ([`TRIED`]), so a
/// retry allocates nothing once the list has grown. Out of line and cold:
/// a first attempt's path holds one test of this and nothing else, and so
/// does the path of a retry that does not come here. The records' own
/// answer is read here all the same: over a list with no such engine they
/// hand no list back, and the copy names the request's own.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "a decision's inputs, the request's maker, the request its call made, the decision's instant and the whole decision"
)]
fn retried(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    records: &PoolRecords,
    live: &records::Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    now: Instant,
    whole: impl WholeDecision,
) -> Decision {
    let tried = PoolRecords::tried_engines([records], facts.tried, || TRIED.take());
    let mut widened = RequestFacts {
        tried: tried.as_deref().unwrap_or(facts.tried),
        ..*facts
    };
    // The binding the labels' road lent the request goes on with the
    // retry's copy: the word names the facts it was stated for, and the
    // copy's are others.
    let _lending = own.document.spec.engine().lend_on(facts, &widened);
    let decision = by_facts::<true, _>(
        own,
        members,
        records,
        live,
        &mut widened,
        cx,
        maker,
        late,
        now,
        whole,
    );
    facts.now_micros = widened.now_micros;
    if let Some(tried) = tried {
        TRIED.set(tried);
    }
    decision
}

/// The constraints a request that states a hard demand is decided under
/// ([`held_in`]). The places stand in `meeting`, the calling thread's own
/// list, taken where a row is judged ([`held_taking`]): its caller puts it
/// back ([`MEETING`]). Out of line: its code stays off the path of a
/// request that states no demand.
///
/// A request stands alone here, so its list is held to what a worker of
/// its `phase`'s role holds of the demands ([`Demands::held_by`]). A
/// prefill worker holds the input alone, with no decode beside it to hold
/// the rest: a host states both bounds whatever the phase.
///
/// [`Demands::held_by`]: crate::engine::demands::Demands::held_by
#[inline(never)]
fn held<'a>(
    records: &PoolRecords,
    cx: Constraints<'a>,
    phase: Phase,
    meeting: &'a mut Option<Vec<u32>>,
) -> Result<Constraints<'a>, UnmetDemand> {
    let demands = cx.demands.held_by(phase.role());
    let cx = Constraints { demands, ..cx };
    // Where the role holds none of them, no row is judged.
    if demands.is_none() {
        return Ok(cx);
    }
    held_taking(records, cx, meeting)
}

/// [`held_in`] for a single request, whose list is the calling thread's
/// own ([`MEETING`]): it is taken into `meeting` behind the test of the
/// list's entry ([`PoolRecords::all_meet`]). A list whose every worker
/// meets the demands is not walked, so the thread's list is not taken for
/// it and [`decide`] has none to put back.
///
/// Out of line behind [`held`], as [`held_in`] stood behind it: a request
/// whose demand a worker fails runs the test and the walk in one function,
/// as it did.
#[inline(never)]
fn held_taking<'a>(
    records: &PoolRecords,
    cx: Constraints<'a>,
    meeting: &'a mut Option<Vec<u32>>,
) -> Result<Constraints<'a>, UnmetDemand> {
    if records.all_meet(cx.demands) {
        return Ok(cx);
    }
    walked_in(records, cx, meeting.insert(MEETING.take()))
}

/// The shed of a request whose demands leave its list nobody ([`held`]):
/// no endpoint, under the stage of the demand that took its last worker
/// ([`UnmetDemand::stage`]). The calling thread's list of places is put
/// back first ([`MEETING`]), as [`decide`] puts it back behind a decision.
///
/// Cold and out of line: its code stays off the path of a request whose
/// demands a worker meets, and out of the pass that holds [`decide`]. The
/// guarded pass of a host's own entry ([`Loaded::decide_into`]) is built
/// into its caller only while the compiler counts it small enough, and
/// this shed, with the list's return, was part of that count.
#[cold]
#[inline(never)]
fn left_nobody(
    own: Loaded<'_, '_>,
    request: &Request<'_>,
    meeting: Option<Vec<u32>>,
    unmet: UnmetDemand,
) -> Decision {
    MEETING.set(meeting.unwrap_or_default());
    shed(own, request, ShedReason::NoEndpoints, unmet.stage())
}

/// The constraints a request that states a hard demand is decided under:
/// its own, held to the places of the list whose worker meets its demands,
/// among the places its host holds it to ([`PoolRecords::meeting`]). They
/// are the decision's places ([`Constraints::places`]), so the request is
/// answered no other worker. Where every worker the request may take meets
/// the demands, it is held to no more than its host said. Where none does,
/// the answer is the demand that took the last worker.
///
/// A list whose own entry meets the demands is not walked: every worker of
/// it meets them, the demand is judged once for the list
/// ([`PoolRecords::all_meet`]), and `kept` stands as it was.
///
/// The places are written into `kept`, a list its caller keeps: the
/// count of a pair's decode has its own ([`super::pair`]). A door that
/// asks the entry itself comes to the walk alone ([`walked_in`]): a single
/// request's, whose list is its thread's ([`held_taking`]), and each side
/// of a pair, judged by what that side's role is held to.
pub(super) fn held_in<'a>(
    records: &PoolRecords,
    cx: Constraints<'a>,
    kept: &'a mut Vec<u32>,
) -> Result<Constraints<'a>, UnmetDemand> {
    // Every worker of the list meets the demands, by the list's own
    // entry: no row is judged, and `kept` stands as it was.
    if records.all_meet(cx.demands) {
        return Ok(cx);
    }
    walked_in(records, cx, kept)
}

/// [`held_in`] behind the test of the list's entry: the walk of the
/// list's rows ([`PoolRecords::meeting`]), and the constraints held to
/// the places it keeps. A door that asks the entry itself, ahead of what
/// it sets up for the walk, comes here for the walk alone: a single
/// request ahead of its thread's list ([`held_taking`]), and each side of
/// a pair ahead of its constraints ([`super::pair`]). Each door asks the
/// entry once on its way here.
///
/// Laid into its callers: a road that runs the walk enters no function
/// more for it.
#[inline(always)]
pub(super) fn walked_in<'a>(
    records: &PoolRecords,
    cx: Constraints<'a>,
    kept: &'a mut Vec<u32>,
) -> Result<Constraints<'a>, UnmetDemand> {
    match records.meeting(cx.demands, cx.places, kept) {
        None => Ok(cx),
        Some(unmet) if kept.is_empty() => Err(unmet),
        Some(_) => Ok(Constraints {
            places: Some(kept),
            ..cx
        }),
    }
}

/// The answer for a request whose host handed no list: a pool of no worker,
/// which no stage emptied.
pub(super) fn over_none(own: Loaded<'_, '_>, request: &Request<'_>) -> Decision {
    shed(own, request, ShedReason::NoEndpoints, NO_STAGE)
}

/// The answer for a request that states what no stage of this engine runs,
/// under the name of the stage that would have run it. Cold: [`decide`]'s
/// tests are then predicted to pass. Without it, one test more in front
/// of the whole pass kept the pass from being inlined, 43 instructions a
/// decision.
#[cold]
pub(super) fn declined(
    own: Loaded<'_, '_>,
    request: &Request<'_>,
    stage: &'static str,
) -> Decision {
    shed(own, request, ShedReason::PolicyDeclined, stage)
}

pub(super) fn shed(
    own: Loaded<'_, '_>,
    request: &Request<'_>,
    reason: ShedReason,
    emptied_by: &'static str,
) -> Decision {
    Decision::Shed(Shed {
        reason,
        emptied_by,
        retry_after_secs: 1,
        wait_allowed: false,
        amount: None,
        side: None,
        trace: Trace {
            seed: request.facts.seed,
            generation: own.document.spec.generation(),
            ..Trace::default()
        },
    })
}

/// The decision as its host takes it. Under a document that takes a word
/// on a lease a pick is issued before the answer leaves: its lease takes
/// the next id, books the pick's first target and is dated at the
/// decision's instant, and the stages that take the issue hear of it here,
/// on the calling thread and under a catch of its own
/// ([`super::InProcess::word_caught`]). A stage that panics at the issue
/// is held and counted, the stages behind it do not hear it, and the pick
/// and its lease are answered all the same: the guard tells the lease's
/// dispatch and its end as any lease's. From the answer the lease is its
/// guard's: nothing of it is filed.
///
/// A pick the binding's sessions rule keeps from the profile is issued
/// too, and no stage hears its issue ([`lease_events::stages_hear`]).
///
/// Under a document that takes no word a pick has no lease: no id is
/// taken, and its guard owes the engine nothing. Nor has a pick the
/// session table has no word for ([`SessionVerdict::None`]: a request
/// with no key or under a binding that states no rule, and any other pick
/// the table is told nothing of) under a document whose session table
/// alone takes one: the table passes such a dispatch by. A stage or a
/// count of sends that takes a word keeps every pick's lease.
pub(super) fn issued(
    own: Loaded<'_, '_>,
    decision: Decision,
    request: &Request<'_>,
    now: Instant,
) -> DecideOutcome {
    let lease = leased(own, &decision, request, now);
    DecideOutcome {
        decision,
        lease,
        decode_session: Session::NONE,
    }
}

/// [`issued`] for the decision of a request that a limit of tokens charged
/// ([`Beside::Kept`](super::with_shadow::Beside::Kept)): its
/// pick is issued a lease whatever the document hears of one
/// ([`leased_by`]). The end of that lease trues the limits up, behind the
/// door that tells a lease of such a document out of line. The stages hear
/// the issue where the document takes it, as of any pick.
pub(super) fn issued_kept(
    own: Loaded<'_, '_>,
    decision: Decision,
    request: &Request<'_>,
    now: Instant,
) -> DecideOutcome {
    let lease = leased_by::<true>(own, &decision, request, now);
    DecideOutcome {
        decision,
        lease,
        decode_session: Session::NONE,
    }
}

/// [`issued`], written into `whole` beside `later`, the room the caller of
/// the pass keeps for its whole decision. The decision is written there
/// first and once, and its lease is issued over it where it stands
/// ([`leased`]): a stage that takes the issue is handed it there. Handed
/// back as a value it was written three times, out of the arm that
/// decided it, into its outcome and into that room.
#[inline(always)]
pub(super) fn issued_into(
    own: Loaded<'_, '_>,
    decision: Decision,
    request: &Request<'_>,
    now: Instant,
    later: bool,
    whole: &mut Option<(DecideOutcome, bool)>,
) {
    let decided = DecideOutcome {
        decision,
        lease: None,
        decode_session: Session::NONE,
    };
    let (decided, _) = whole.insert((decided, later));
    decided.lease = leased(own, &decided.decision, request, now);
}

/// The lease `decision`'s pick is issued, due a dispatch's time behind
/// `now`, and `None` for a decision that is issued none ([`issued`]). The
/// stages that take the issue hear of it here.
///
/// Not generic, so it is compiled once, in this crate: every pick that no
/// limit of tokens charged is issued by this one function. A generic
/// issue ([`leased_by`]) is compiled into each host's own entry instead,
/// where a build may lay it out another way.
fn leased(
    own: Loaded<'_, '_>,
    decision: &Decision,
    request: &Request<'_>,
    now: Instant,
) -> Option<Leased> {
    leased_by::<false>(own, decision, request, now)
}

/// [`leased`], and the lease of a request that a limit of tokens charged.
///
/// `KEPT` says that a limit of tokens charged the request
/// ([`issued_kept`]): its pick is issued a lease whatever the document
/// hears of one. The word is its caller's, compiled in: the issue of
/// every other pick tests nothing for it.
#[inline(always)]
fn leased_by<const KEPT: bool>(
    own: Loaded<'_, '_>,
    decision: &Decision,
    request: &Request<'_>,
    now: Instant,
) -> Option<Leased> {
    let facts = &request.facts;
    let document = own.document;
    let noted = decision
        .pick()
        .filter(|pick| KEPT || document.hears_leases_of(pick.session_verdict));
    let lease = noted.and_then(|pick| {
        let first = pick.targets.first()?;
        Some(Lease {
            id: lease_id(own),
            kind: LeaseKind::Credit,
            side: Side::Single,
            target_index: 0,
            booked: first.id,
            generation: pick.trace.generation,
            session: facts.session(),
            session_verdict: pick.session_verdict,
            issued_micros: facts.now_micros,
            tokens: facts.prompt_tokens,
            chars: facts.prompt_chars,
            bytes: facts.prompt_bytes,
        })
    });
    let issue = document.takes(EventKind::Issued);
    if let Some(lease) = lease.as_ref().filter(|_| issue) {
        // Asked behind the document's own word: a document whose stages
        // take no issue reads nothing of the pick here.
        if lease_events::stages_hear(decision, Side::Single) {
            own.word_caught(|| document.spec.engine().on_decision_issued(lease, decision));
        }
    }
    lease.map(|lease| Leased {
        lease,
        due: now + DISPATCH_TTL,
    })
}

/// [`issued`] for a decision over a request's bare facts
/// ([`Loaded::decide_bare_at`]), which the engine's own call for a request
/// alone asks: its answer goes into a placement and nowhere else.
///
/// Under a document where the counts of sends, with the load limits of an
/// admission where a binding turns one on, are all that take a word of a
/// lease, and that keeps no sample ([`FirstAsk::owes_sends_unadmitted`]),
/// the pick is issued no lease: no id is taken, and nothing of the pick is
/// told. A count reads of a single request's lease its dispatch alone, and
/// of that the rank, the instant and the size. The placement states the
/// three itself at its send
/// ([`Placement::sent`](crate::tracking::Placement::sent)), by what the
/// call that placed the request states of it (`place::owing`). Such a
/// place's binding states no sessions rule, so the pick is the profile's
/// own and its session table has no word for it. It names no admission
/// either: a request of it books nothing a load limit would end, and the
/// load limits take its send by its worker.
///
/// Under any other document the decision is issued as every whole
/// decision is. Either way it is written into `whole`, the room its
/// caller keeps, once and with no later decode ([`issued_into`]).
///
/// `made` is the request as its call states it. Where the pick is issued
/// no lease it keeps the decision's instant with the count the bare facts
/// state of it, the two a lease would carry ([`Dated`]): the placement's
/// send reads them there.
///
/// [`FirstAsk::owes_sends_unadmitted`]: super::first_ask::FirstAsk
/// [`Dated`]: super::made::Dated
#[inline(always)]
pub(super) fn issued_bare(
    own: Loaded<'_, '_>,
    decision: Decision,
    request: &Request<'_>,
    made: &Made<'_, '_>,
    now: Instant,
    whole: &mut Option<(DecideOutcome, bool)>,
) {
    if !own.document.first_ask.owes_sends_unadmitted {
        return issued_into(own, decision, request, now, false, whole);
    }
    made.dated.keep(now, request.facts.now_micros);
    unleased(decision, false, whole);
}

/// A decision written into `whole` beside `later` with no lease, where the
/// placement it goes into owes its send: the one over a request's bare
/// facts ([`issued_bare`]), beside the load limits of an admission too, and
/// the one over the single request the engine's own call made
/// ([`Loaded::placed_or`]), under a document where a count of sends is all
/// that takes a word of a lease ([`InForce::owes_sends_alone`]). A limit's
/// shed ahead of a charged pick is written here under any document
/// (`place::charged_made`): a shed is issued no lease. A request made
/// states in its facts the instant and the size its placement states at its
/// send, which its lease would carry. The decision states what the worker
/// holds, which a lease's dispatch reads of it: the placement keeps that
/// share for its send, and a count that credits a send's remainder takes
/// the send less it. No binding of such a document states a sessions rule:
/// one makes the engine's session table take a lease's words.
///
/// [`InForce::owes_sends_alone`]: super::document::InForce
#[inline(always)]
pub(super) fn unleased(decision: Decision, later: bool, whole: &mut Option<(DecideOutcome, bool)>) {
    debug_assert!(
        decision
            .pick()
            .is_none_or(|pick| { pick.session_verdict == SessionVerdict::None && !pick.untold() }),
        "no binding states a sessions rule where a count of sends alone takes a lease's word"
    );
    let decided = DecideOutcome {
        decision,
        lease: None,
        decode_session: Session::NONE,
    };
    *whole = Some((decided, later));
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/single/tests.rs"]
pub(crate) mod tests;
