//! A pair asked once more at a gateway under a controller's address. The
//! route asks its controller for the pair first, and places the pair by
//! what it holds of that ask. Where the controller gave no answer, the
//! gateway's own engine decides the pair, and its miss is asked of that
//! engine once more, as a pair's is at a gateway under no controller. A
//! controller's own refusal is the request's answer and is asked of nobody
//! again: the pair route's cases hold that under a served controller.

use smg_grand_central::{
    service::worker_follower::{LinkKeeper, WorkerFollowerSettings},
    store::MemoryStore,
    worker_host::Objects,
};
use smg_worker::test_support::RefusedAddress;

use super::*;
use crate::routers::common::prefill_admission::{
    acquire_prefill, PrefillAcquireError, PrefillAdmissionRejection, PrefillAhead,
};

/// A pair that its controller did not answer is asked of the gateway's own
/// engine once more. Nothing listens at the controller's address, so the
/// gateway's link holds no session: the route's ask comes back with no
/// answer, which is no refusal. The pair is placed by what the route holds,
/// so the gateway's own engine decides it, and the rest is the family's
/// first case. The first prefill's veto lifts inside the call, the engine
/// sheds the pair, and the gateway's read behind the miss finds a prefill
/// and a decode available. The engine is asked once more, and the pair
/// stands on the first prefill. The engine counts no shed.
#[tokio::test]
async fn a_pair_its_controller_did_not_answer_is_asked_once_more() {
    let (registry, policies) = under_keeps(Stands::Down, Some(0), true);
    let registry = Arc::new(registry);
    // Nothing listens at the address: each dial of the link is refused.
    let unserved = RefusedAddress::reserve();
    let address = unserved.addr().to_string();
    let settings = WorkerFollowerSettings::of(address, None, "gateway".to_owned());
    let objects = Arc::new(Objects::new(Arc::clone(&registry)));
    let store = Arc::new(MemoryStore::new());
    let mut keeper = LinkKeeper::start(settings, store, Arc::clone(&objects), || {});
    policies.set_controller(keeper.under_controller(objects));
    let Decider::Controller(under) = OwnPlacer(policies.engine()).decider(&policies) else {
        panic!("the gateway is under a controller");
    };

    let pairs = pairs_of(&registry, &policies);
    let inputs = PlacementInputs::default();
    let stated = Stated::nothing;
    let no_items = None::<NoEncode>;
    let ask = under.ask_pair(
        &registry,
        &policies,
        MODEL,
        &pairs,
        None,
        inputs,
        stated(),
        no_items,
    );
    let asked = ask.expect("the index pairs the fleet").await;
    assert!(asked.unanswered(), "the controller gave no answer");
    assert!(!asked.refused(), "and no answer is no refusal");
    assert_eq!(kept(), 0, "the ask runs no filter of the gateway's");

    let placed = select_pair(
        &registry,
        &policies,
        MODEL,
        &pairs,
        None,
        None,
        inputs,
        stated,
        Some(asked),
    );
    let pair = match placed {
        Ok(pair) => pair,
        Err(failure) => panic!("{:?} for {:?}", failure.verdict, failure.role),
    };
    assert_eq!(pair.prefill.url(), FIRST);
    assert_eq!(sheds(&policies), 0, "a placed call counts no shed");
    assert_eq!(
        placed_with_no_session(&policies),
        1,
        "the second ask's pair"
    );
    keeper.stop().await;
}

/// The engine's count of the pairs it placed by itself under `no-session`.
fn placed_with_no_session(policies: &PolicyRegistry) -> u64 {
    let mut page = String::new();
    let engine = policies.engine().expect("the gateway's engine");
    engine.render_series(&mut page);
    let row = "smg_policy_placed_without_controller_total{reason=\"no-session\"} ";
    let count = page.lines().find_map(|line| line.strip_prefix(row));
    count.map_or(0, |count| count.parse().expect("a count"))
}

/// A gateway whose controller's address nothing listens at: its link holds
/// no session, and each ask comes back with no answer. The address stays
/// reserved while the case holds it.
fn with_no_session(
    registry: &Arc<WorkerRegistry>,
    policies: &PolicyRegistry,
) -> (LinkKeeper, RefusedAddress) {
    let unserved = RefusedAddress::reserve();
    let address = unserved.addr().to_string();
    let settings = WorkerFollowerSettings::of(address, None, "gateway".to_owned());
    let objects = Arc::new(Objects::new(Arc::clone(registry)));
    let store = Arc::new(MemoryStore::new());
    let mut keeper = LinkKeeper::start(settings, store, Arc::clone(&objects), || {});
    policies.set_controller(keeper.under_controller(objects));
    (keeper, unserved)
}

/// One pair through the prefill admission as a pair route hands it: the
/// controller is asked first, and its answer goes to the first run alone.
/// The prefill's slot is held while the answer is.
async fn admitted(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    admission: &PrefillAdmission,
) -> Result<(PlacedPair, PrefillAhead), PrefillAcquireError<Box<PairFailure>>> {
    let Decider::Controller(under) = OwnPlacer(policies.engine()).decider(policies) else {
        panic!("the gateway is under a controller");
    };
    let pairs = pairs_of(registry, policies);
    let inputs = PlacementInputs::default();
    let no_items = None::<NoEncode>;
    let ask = under.ask_pair(
        registry,
        policies,
        MODEL,
        &pairs,
        None,
        inputs,
        Stated::nothing(),
        no_items,
    );
    let mut asked = Some(ask.expect("the index pairs the fleet").await);
    let mut ran = Default::default();
    let selected = acquire_prefill(
        Some(admission),
        None,
        |pair: &PlacedPair| &pair.prefill,
        |capacity| {
            let inputs = PlacementInputs::default().at_run(&mut ran);
            let stated = Stated::nothing;
            select_pair(
                registry,
                policies,
                MODEL,
                &pairs,
                None,
                capacity,
                inputs,
                stated,
                asked.take(),
            )
        },
        |pair| (pair, None),
    );
    selected.await
}

/// A pair that a full prefill queue refuses is placed by nobody, so it
/// counts nothing. Its controller gave no answer, the one prefill the
/// filter keeps is at its limit, and the queue takes no request.
#[tokio::test]
async fn a_pair_a_full_prefill_queue_refuses_counts_nothing() {
    let (registry, policies) = under_keeps(Stands::Open, Some(0), false);
    let registry = Arc::new(registry);
    let (keeper, _unserved) = with_no_session(&registry, &policies);
    registry
        .get_by_url(FIRST)
        .expect("registered")
        .increment_load();
    let admission = PrefillAdmission::new(1, 0, Duration::ZERO);
    let refused = admitted(&registry, &policies, &admission).await;
    let full = PrefillAdmissionRejection::QueueFull;
    let rejected = matches!(refused, Err(PrefillAcquireError::Rejected(why)) if why == full);
    assert!(rejected, "the queue is full");
    assert_eq!(placed_with_no_session(&policies), 0, "nothing is placed");
    keeper.stop().await;
}

/// A pair that waits in the prefill queue counts once, when the gateway
/// places it at the queue's head, under the reason of its first run. The
/// first pair takes the one prefill's slot and counts once: a selection
/// that places at its first run is not counted again.
#[tokio::test]
async fn a_pair_that_waits_in_the_prefill_queue_counts_once_when_placed() {
    let (registry, policies) = under_keeps(Stands::Open, Some(0), false);
    let registry = Arc::new(registry);
    let (keeper, _unserved) = with_no_session(&registry, &policies);
    let admission = PrefillAdmission::new(1, 1, Duration::from_secs(5));
    let first = admitted(&registry, &policies, &admission).await;
    let held = first.unwrap_or_else(|_| panic!("the first pair is admitted"));
    assert_eq!(placed_with_no_session(&policies), 1, "the first pair");

    let waiting = admitted(&registry, &policies, &admission);
    tokio::pin!(waiting);
    assert!(futures::poll!(waiting.as_mut()).is_pending(), "it waits");
    assert_eq!(
        placed_with_no_session(&policies),
        1,
        "a wait counts nothing"
    );
    drop(held);
    let second = waiting.await;
    assert!(second.is_ok(), "the slot takes the pair that waited");
    assert_eq!(placed_with_no_session(&policies), 2, "placed at the head");
    keeper.stop().await;
}
