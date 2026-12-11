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
