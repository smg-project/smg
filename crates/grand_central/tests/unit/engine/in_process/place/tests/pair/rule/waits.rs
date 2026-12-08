//! The cases of a pair's wait for a prefill's room under a route's rule. A
//! rule the request states is asked before the call waits: for a pair that
//! names no worker, the wait a call's first ask says goes to the rule (the
//! placing module's `goes_to_the_rule`), and the call's next decision is
//! made among the workers the rule takes. A pair that names a worker has
//! its rule asked where it is counted, and its cases stand with the named
//! pair's. Under a picker that takes turns the rule is asked ahead of the
//! first decision: where it takes a worker of each list that decision's
//! wait answers the call, and no second one is made.
//!
//! The classic router counts a prefill only while the route's filter takes
//! it, refuses for the prefill's role where none is left, and reads the
//! prefills' limit behind that
//! (`model_gateway/src/routers/common/placement.rs:3469-3472`, `:3522-3540`
//! and `:3597-3607` on main `9db3fdac9`).

use super::{turns::turning, *};

/// A pair's host whose prefills have room or stand at their admission
/// limit, and that counts its reads of a prefill's limit. A decision asks
/// a place once at most ([`PairAdmission`]): over one prefill the count is
/// the decisions that read it.
#[derive(Debug)]
struct Limit {
    room: bool,
    read: Cell<u32>,
}

impl Limit {
    fn of(room: bool) -> Self {
        Self {
            room,
            read: Cell::new(0),
        }
    }
}

impl PairAdmission for Limit {
    fn has_capacity(&self, _: usize) -> bool {
        self.read.set(self.read.get() + 1);
        self.room
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

/// What a case's rule takes of one prefill and one decode.
#[derive(Clone, Copy, Debug)]
enum Takes {
    /// Both workers.
    Both,
    /// The prefill and no decode.
    Prefill,
    /// The decode and no prefill.
    Decode,
}

/// What a case's request states beside its rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stated {
    /// Nothing more.
    Plain,
    /// A hard demand every worker meets: both lists stay whole, and the
    /// pair's decision is handed no part.
    Demand,
    /// An earlier attempt that tried the one prefill.
    Retry,
}

/// The shed under the route's rule's name, for no side.
const RULED: Unplaced = Unplaced::Shed {
    reason: ShedReason::NoEndpoints,
    emptied_by: "admits",
    retry_after_secs: 1,
    side: None,
};

/// [`waiting_under`] a picker that keeps no order on both sides
/// ([`paired`]): no call is held ahead. Nothing is issued.
fn waiting(takes: Option<Takes>, stated: Stated) -> (Option<Unplaced>, u32, u32) {
    let (engine, heard) = paired(false);
    let answered = waiting_under(engine, takes, stated);
    assert!(said(&heard).is_empty(), "nothing issued");
    answered
}

/// What a call of `engine` answers over one prefill at its admission limit
/// beside one open decode, how often its decisions read that prefill's
/// limit, and how often its rule was asked of a worker. The rule takes
/// `takes`, and `None` states no rule. The request states `stated` beside
/// it. The engine counts no fault.
fn waiting_under(
    engine: &'static InProcess,
    takes: Option<Takes>,
    stated: Stated,
) -> (Option<Unplaced>, u32, u32) {
    let mut lists = Lists::of(1, 1);
    let seeing = |list: &Arc<[Arc<dyn Worker>]>| {
        PublishedList::with_facts(Arc::clone(list), |_| FixedFacts {
            vision: true,
            ..FixedFacts::default()
        })
    };
    lists.published = [seeing(&lists.prefills), seeing(&lists.decodes)];
    let classes = lists.every();
    let limit = Limit::of(false);
    let (prefill, decode) = (lists.prefill_id(0), lists.decode_id(0));
    let asks = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        asks.set(asks.get() + 1);
        let id = worker_id(worker);
        match takes {
            Some(Takes::Prefill) => id == prefill,
            Some(Takes::Decode) => id == decode,
            Some(Takes::Both) | None => true,
        }
    };
    let rule: WorkerRule<'_> = &rule;
    let tried = [prefill];
    let retried = stated == Stated::Retry;
    let request = PlaceRequest {
        admits: takes.map(|_| rule),
        demands: Demands {
            vision: stated == Stated::Demand,
            ..Demands::default()
        },
        attempt: u8::from(retried),
        tried: if retried { &tried } else { &[] },
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &limit)))
    };
    let answer = engine.place(&request).err();
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    (answer, limit.read.get(), asks.get())
}

/// A pair waits for no room of a prefill its route's rule refuses. Its one
/// prefill stands at the caller's admission limit beside an open decode,
/// and the rule refuses that prefill: the request is shed with no endpoint
/// under the rule's name, at once, as a pair whose rule takes no worker of
/// a list is. The call's one decision says the wait. The rule is then
/// asked of the prefill, and of no decode behind its refusal.
///
/// The classic router asks the rule where it counts a prefill, and refuses
/// for the prefill's role where the rule takes none
/// (`model_gateway/src/routers/common/placement.rs:3469-3472`,
/// `:3522-3540` on main `9db3fdac9`), ahead of the prefills' limit
/// (`:3597-3607`).
#[test]
fn a_pair_waits_for_no_room_of_a_prefill_its_rule_refuses() {
    let answered = waiting(Some(Takes::Decode), Stated::Plain);
    assert_eq!(answered, (Some(RULED), 1, 1));
}

/// A rule that takes the prefill at its limit leaves the wait. The call
/// asks the rule of both lists, once a worker, and its second decision,
/// held to the rule's workers, says the wait again: that answer is the
/// call's, and no rule is asked behind it. Two decisions read the
/// prefill's limit. Under no rule the call makes one decision and asks no
/// rule.
///
/// The classic router reads a prefill's limit among the open prefills the
/// rule takes, and answers that they are at capacity (`:3597-3607`, and
/// `:3669-3674` for its policy's pick).
#[test]
fn a_pair_whose_rule_takes_its_full_prefill_waits_behind_a_second_decision() {
    let waits = Some(Unplaced::PrefillsFull);
    assert_eq!(waiting(Some(Takes::Both), Stated::Plain), (waits, 2, 2));
    assert_eq!(waiting(None, Stated::Plain), (waits, 1, 0), "no rule");
}

/// A pair held ahead to the workers its rule takes waits behind its first
/// decision. Under round robin on both sides the rule is asked of both
/// lists ahead of that decision, once a worker, and takes both: the
/// decision is made among the rule's workers and says the wait, which
/// answers the call. One decision reads the prefill's limit, where a
/// picker that keeps no order makes two
/// ([`a_pair_whose_rule_takes_its_full_prefill_waits_behind_a_second_decision`]),
/// and the rule is asked no second time. A hard demand every worker meets
/// and a retry that tried the prefill wait so too.
///
/// Where the rule takes no worker of a list nothing is held, and the call
/// asks as under a picker that keeps no order, behind the rule's calls
/// ahead: one that refuses the prefill is asked of it twice and of no
/// decode, and one that takes no decode is asked of both workers twice.
/// Under no rule the call makes one decision and asks none.
#[test]
fn a_pair_held_ahead_waits_behind_its_first_decision() {
    let waits = Some(Unplaced::PrefillsFull);
    let held = |takes, stated| waiting_under(turning(), takes, stated);
    assert_eq!(held(Some(Takes::Both), Stated::Plain), (waits, 1, 2));
    assert_eq!(held(Some(Takes::Both), Stated::Demand), (waits, 1, 2));
    assert_eq!(held(Some(Takes::Both), Stated::Retry), (waits, 1, 2));
    assert_eq!(
        held(Some(Takes::Decode), Stated::Plain),
        (Some(RULED), 1, 2)
    );
    assert_eq!(
        held(Some(Takes::Prefill), Stated::Plain),
        (Some(RULED), 2, 4)
    );
    assert_eq!(held(None, Stated::Plain), (waits, 1, 0), "no rule");
}

/// A rule that takes the full prefill and no decode sheds the request under
/// its own name, at once: the request waits for no prefill that has no
/// decode to pair with. One decision more is held to the rule's prefill,
/// with no decode lent, and its answer is not the call's.
///
/// The classic router refuses such a request for the decode's role where
/// the prefill is open, as it is here: no open prefill the rule takes has
/// an open partner (`:3565-3592`), ahead of the prefills' limit.
#[test]
fn a_pair_whose_rule_takes_its_full_prefill_and_no_decode_is_shed_under_the_rule() {
    let answered = waiting(Some(Takes::Prefill), Stated::Plain);
    assert_eq!(answered, (Some(RULED), 2, 2));
}

/// A hard demand does not keep the wait ahead of the rule. A pair's own
/// request that states a hard demand every worker meets is held to no
/// part of a list, and waits as a pair that states none. A rule that
/// refuses the full prefill sheds the request under its own name. One
/// that takes both workers leaves the wait, behind a second decision. One
/// that takes no decode sheds the request under its own name behind one
/// decision more, held to the rule's prefill, as for any pair
/// ([`a_pair_whose_rule_takes_its_full_prefill_and_no_decode_is_shed_under_the_rule`]).
///
/// The classic router holds a retry's wire and the route's rule in one
/// filter, asked ahead of the limit (`:3428-3433`, `:3469-3472`).
#[test]
fn a_pair_that_states_a_hard_demand_asks_its_rule_ahead_of_the_wait() {
    let waits = Some(Unplaced::PrefillsFull);
    let demanding = |takes| waiting(takes, Stated::Demand);
    assert_eq!(demanding(Some(Takes::Decode)), (Some(RULED), 1, 1));
    assert_eq!(demanding(Some(Takes::Both)), (waits, 2, 2));
    assert_eq!(demanding(Some(Takes::Prefill)), (Some(RULED), 2, 2));
    assert_eq!(demanding(None), (waits, 1, 0), "no rule");
}

/// A retry asks its rule ahead of the wait as a first attempt does. The
/// request tried its one prefill, which stays its candidate where no other
/// is left, and stands at its limit: the call's first decision says the
/// wait. A rule that refuses that prefill sheds the request under its own
/// name, at once, and one that takes both workers leaves the wait, behind
/// a second decision. Under no rule the retry makes one decision.
///
/// The classic router asks its filter of a retry's prefills as of a first
/// attempt's, ahead of the limit, and steps aside from a tried prefill
/// only while another open one is left (`:3469-3472`, `:3597-3607`).
#[test]
fn a_retry_asks_its_rule_ahead_of_the_wait_for_the_prefill_it_tried() {
    let waits = Some(Unplaced::PrefillsFull);
    let retried = |takes| waiting(takes, Stated::Retry);
    assert_eq!(retried(Some(Takes::Decode)), (Some(RULED), 1, 1));
    assert_eq!(retried(Some(Takes::Both)), (waits, 2, 2));
    assert_eq!(retried(None), (waits, 1, 0), "no rule");
}

/// A call that places at its first ask makes one decision under a rule
/// too: the rule is asked of the pick's two workers, and of no list. Two
/// workers stand on each side, so a rule asked of the lists would be asked
/// four times.
#[test]
fn a_pair_placed_at_its_first_ask_makes_one_decision_under_a_rule() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let limit = Limit::of(true);
    let asks = Cell::new(0_u32);
    let rule = |_: &dyn Worker| {
        asks.set(asks.get() + 1);
        true
    };
    let request = PlaceRequest {
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &limit)))
    };
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(lists.places(&placement), (0, 0));
    assert_eq!(asks.get(), 2, "the pick's two workers, and no list");
    let issued = |worker| ("issued at 0".to_owned(), worker);
    let both = [issued(lists.prefill_id(0)), issued(lists.decode_id(0))];
    assert_eq!(said(&heard), both, "one decision issued");
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}
