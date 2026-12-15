//! For an unnamed pair with a possible match and no hold ahead, `goes_to_the_rule`
//! sends the first wait to the route's rule if present. If both workers qualify
//! here, the second decision confirms the wait. Named pairs check the rule when
//! counting workers.
//!
//! Round robin checks ahead. If both workers qualify, the first wait stands.
//! If a list loses all workers, no hold applies and the usual checks follow.
//!
//! The classic gateway combines a retry's wire and route rule in one filter before
//! checking capacity. In these cases it refuses for the prefill role if none qualify,
//! or for decode if an open prefill has no open partner. Here the rule can instead
//! shed the pair without naming a side.

use super::{turns::turning, *};

/// `PairAdmission` checks each prefill's limit at most once per decision.
/// With one prefill the count gives the number of decisions that checked it.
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

#[derive(Clone, Copy, Debug)]
enum Takes {
    Both,
    Prefill,
    Decode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stated {
    Plain,
    /// Every worker meets the demand, so the decision still gets both lists whole.
    Demand,
    /// An earlier attempt that tried the one prefill.
    Retry,
}

const RULED: Unplaced = Unplaced::Shed {
    reason: ShedReason::NoEndpoints,
    emptied_by: "admits",
    retry_after_secs: 1,
    side: None,
};

/// Neither picker keeps order here and the pair has no hold ahead.
fn waiting(takes: Option<Takes>, stated: Stated) -> (Option<Unplaced>, u32, u32) {
    let (engine, heard) = paired(false);
    let answered = waiting_under(engine, takes, stated);
    assert!(said(&heard).is_empty(), "nothing issued");
    answered
}

/// With one full prefill and one open decode, return the error, prefill limit reads
/// and rule calls. `None` in `takes` omits the rule.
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

/// Refusing the only prefill short-circuits the rule before it sees the decode.
#[test]
fn a_pair_waits_for_no_room_of_a_prefill_its_rule_refuses() {
    let answered = waiting(Some(Takes::Decode), Stated::Plain);
    assert_eq!(answered, (Some(RULED), 1, 1));
}

#[test]
fn a_pair_whose_rule_takes_its_full_prefill_waits_behind_a_second_decision() {
    let waits = Some(Unplaced::PrefillsFull);
    assert_eq!(waiting(Some(Takes::Both), Stated::Plain), (waits, 2, 2));
    assert_eq!(waiting(None, Stated::Plain), (waits, 1, 0), "no rule");
}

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

/// The extra decision gets the accepted prefill and no decode. Its result leaves `RULED` intact.
#[test]
fn a_pair_whose_rule_takes_its_full_prefill_and_no_decode_is_shed_under_the_rule() {
    let answered = waiting(Some(Takes::Prefill), Stated::Plain);
    assert_eq!(answered, (Some(RULED), 2, 2));
}

#[test]
fn a_pair_that_states_a_hard_demand_asks_its_rule_ahead_of_the_wait() {
    let waits = Some(Unplaced::PrefillsFull);
    let demanding = |takes| waiting(takes, Stated::Demand);
    assert_eq!(demanding(Some(Takes::Decode)), (Some(RULED), 1, 1));
    assert_eq!(demanding(Some(Takes::Both)), (waits, 2, 2));
    assert_eq!(demanding(Some(Takes::Prefill)), (Some(RULED), 2, 2));
    assert_eq!(demanding(None), (waits, 1, 0), "no rule");
}

/// The tried prefill stays eligible here because no alternative remains.
#[test]
fn a_retry_asks_its_rule_ahead_of_the_wait_for_the_prefill_it_tried() {
    let waits = Some(Unplaced::PrefillsFull);
    let retried = |takes| waiting(takes, Stated::Retry);
    assert_eq!(retried(Some(Takes::Decode)), (Some(RULED), 1, 1));
    assert_eq!(retried(Some(Takes::Both)), (waits, 2, 2));
    assert_eq!(retried(None), (waits, 1, 0), "no rule");
}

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
