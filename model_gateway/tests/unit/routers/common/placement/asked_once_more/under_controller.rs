//! A pair asked once more at a gateway under a controller's address. The
//! route asks its controller for the pair first, and places the pair by
//! what it holds of that ask. Where the controller gave no answer, the
//! gateway's own engine decides the pair, and its miss is asked of that
//! engine once more, as a pair's is at a gateway under no controller. A
//! controller's own refusal is the request's answer and is asked of nobody
//! again: the pair route's cases hold that under a served controller.

use smg_grand_central::{
    engine::{Role, WireModes},
    service::worker_follower::{LinkKeeper, WorkerFollowerSettings},
    store::{HealthPolicy, MemoryStore, Registrant, WorkerFacts},
    worker_host::Objects,
};
use smg_worker::test_support::RefusedAddress;

use super::*;
use crate::{
    app_context::worker_follower_tests::{until, Apart},
    routers::common::prefill_admission::{
        acquire_prefill, hold_unbounded, PrefillAcquireError, PrefillAdmissionRejection,
        PrefillAhead,
    },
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
    pair.prefill.take_count().count();
    assert_eq!(
        placed_with_no_session(&policies),
        1,
        "the second ask's pair"
    );
    keeper.stop().await;
}

/// The engine's count of the pairs it placed by itself under `no-session`.
fn placed_with_no_session(policies: &PolicyRegistry) -> u64 {
    placed_by_itself(policies, "no-session")
}

/// The engine's count of the pairs it placed by itself under `reason`.
fn placed_by_itself(policies: &PolicyRegistry, reason: &str) -> u64 {
    let mut page = String::new();
    let engine = policies.engine().expect("the gateway's engine");
    engine.render_series(&mut page);
    let row = format!("smg_policy_placed_without_controller_total{{reason=\"{reason}\"}} ");
    let count = page.lines().find_map(|line| line.strip_prefix(&row));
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
    let mut ran = Runs::default();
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
        |pair| (pair, None, CountAtSend::default()),
    );
    selected.await
}

/// A pair its gateway placed in its controller's stead, whose answer keeps
/// no side and names no routing value, reads as a classic pair ahead of its
/// send: a batch's sub-requests make their own refusals, as at a gateway
/// that counts nothing. A single pair's count is made where its prefill
/// goes out; a batch takes the count out first and makes it at its first
/// sub-request past those refusals (`execute_batch_dispatch`).
#[tokio::test]
async fn a_counted_pair_that_keeps_no_side_asks_no_refusal_ahead_of_its_send() {
    let (registry, policies) = under_keeps(Stands::Open, Some(0), false);
    let registry = Arc::new(registry);
    let (keeper, _unserved) = with_no_session(&registry, &policies);
    let admission = PrefillAdmission::new(1, 1, Duration::from_secs(5));
    let admitted = admitted(&registry, &policies, &admission).await;
    let (pair, slot) = admitted.unwrap_or_else(|_| panic!("the pair is admitted"));
    drop(slot);
    assert!(!pair.prefill.tells_end(), "the pair keeps no side");
    let handed_on = |pair: PlacedPair| {
        let (prefill, unsent, count) = pair.prefill.unsent();
        ((prefill, pair.decode), unsent, count)
    };
    let (_, ahead) = hold_unbounded(pair, None, |pair| &pair.prefill, handed_on);
    let asked = ahead.ahead_of_its_send(|| Err("the batch is refused whole"));
    assert_eq!(asked, Ok(()), "each sub-request refuses itself");
    assert_eq!(placed_with_no_session(&policies), 0, "not sent yet");
    let (_load, count) = ahead.sent();
    count.count();
    assert_eq!(placed_with_no_session(&policies), 1, "counted at the send");
    keeper.stop().await;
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
    let first_sent = held.0.prefill.guard(None);
    held.0.prefill.take_count().count();
    assert_eq!(placed_with_no_session(&policies), 1, "the first pair");

    let waiting = admitted(&registry, &policies, &admission);
    tokio::pin!(waiting);
    assert!(futures::poll!(waiting.as_mut()).is_pending(), "it waits");
    assert_eq!(
        placed_with_no_session(&policies),
        1,
        "a wait counts nothing"
    );
    drop((first_sent, held));
    let second = waiting.await;
    let (pair, _ahead) = second.unwrap_or_else(|_| panic!("the slot takes the pair that waited"));
    pair.prefill.take_count().count();
    assert_eq!(placed_with_no_session(&policies), 2, "placed at the head");
    keeper.stop().await;
}

/// A pair that loses the last prefill slot between its selection and the
/// admission's reservation is selected again at the queue's head, and
/// counts once, when it is sent. A request outside the queue takes the
/// slot behind the first selection, and lets it go while the pair waits.
#[tokio::test]
async fn a_pair_that_loses_its_prefill_slot_and_is_placed_at_the_head_counts_once() {
    let (registry, policies) = under_keeps(Stands::Open, Some(0), false);
    let registry = Arc::new(registry);
    let (keeper, _unserved) = with_no_session(&registry, &policies);
    let first = registry.get_by_url(FIRST).expect("registered");
    let admission = PrefillAdmission::new(1, 1, Duration::from_secs(5));
    let Decider::Controller(under) = OwnPlacer(policies.engine()).decider(&policies) else {
        panic!("the gateway is under a controller");
    };
    let pairs = pairs_of(&registry, &policies);
    let no_items = None::<NoEncode>;
    let inputs = PlacementInputs::default();
    let ask = under.ask_pair(
        &registry,
        &policies,
        MODEL,
        &pairs,
        None,
        inputs,
        Stated::nothing(),
        no_items,
    );
    let mut asked = Some(ask.expect("the index pairs the fleet").await);
    let (mut ran, mut runs) = (Default::default(), 0);
    let taker = Arc::clone(&first);
    let waiting = acquire_prefill(
        Some(&admission),
        None,
        |pair: &PlacedPair| &pair.prefill,
        |capacity| {
            let inputs = PlacementInputs::default().at_run(&mut ran);
            let stated = Stated::nothing;
            let placed = select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                capacity,
                inputs,
                stated,
                asked.take(),
            );
            runs += 1;
            if runs == 1 {
                assert!(placed
                    .as_ref()
                    .is_ok_and(|pair| pair.prefill.url() == FIRST));
                // Another request takes the slot ahead of the reservation.
                taker.increment_load();
            }
            placed
        },
        |pair| pair.prefill.unsent(),
    );
    tokio::pin!(waiting);
    assert!(
        futures::poll!(waiting.as_mut()).is_pending(),
        "it lost the slot"
    );
    assert_eq!(placed_with_no_session(&policies), 0, "lost the slot");
    first.decrement_load();
    admission.notify_capacity_changed();
    let (_prefill, ahead) = waiting
        .await
        .unwrap_or_else(|_| panic!("placed at the head"));
    let (_load, count) = ahead.sent();
    assert_eq!(placed_with_no_session(&policies), 0, "admitted but unsent");
    count.count();
    assert_eq!(placed_with_no_session(&policies), 1, "a pair counts once");
    keeper.stop().await;
}

/// A pair its controller picked that loses its prefill slot between the
/// pick and the admission's reservation is placed by the gateway at the
/// queue's head, and counts once under `no-target-held` when it is sent.
#[tokio::test]
async fn a_controllers_pick_that_loses_its_prefill_slot_counts_at_the_head_under_no_target_held() {
    let document = PolicySpec::pair_presets("round_robin", "round_robin").expect("the presets");
    let served = Apart::serving(serde_json::to_vec(&document).expect("the spec's text")).await;
    for (url, role) in [(FIRST, Role::Prefill), ("grpc://d:1", Role::Decode)] {
        tell_paired(&served, url, role);
    }
    let (registry, policies) = under_keeps(Stands::Open, Some(0), false);
    let registry = Arc::new(registry);
    let settings = WorkerFollowerSettings::of(served.address.to_string(), None, "gateway".into());
    let objects = Arc::new(Objects::new(Arc::clone(&registry)));
    let store = Arc::new(MemoryStore::new());
    let mut keeper = LinkKeeper::start(settings, store, Arc::clone(&objects), || {});
    policies.set_controller(keeper.under_controller(objects));
    until("the session with the controller", || keeper.link().stands()).await;
    let Decider::Controller(under) = OwnPlacer(policies.engine()).decider(&policies) else {
        panic!("the gateway is under a controller");
    };
    let pairs = pairs_of(&registry, &policies);
    assert!(pairs.can_pair(), "the followed fleet pairs");
    let picked = async {
        loop {
            let no_items = None::<NoEncode>;
            let inputs = PlacementInputs::default();
            let ask = under.ask_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                inputs,
                Stated::nothing(),
                no_items,
            );
            let asked = ask.expect("the index pairs the fleet").await;
            if !asked.unanswered() && !asked.refused() {
                break asked;
            }
            // The controller's lists may not hold the fleet yet.
            tokio::task::yield_now().await;
        }
    };
    let within = tokio::time::timeout(Duration::from_secs(20), picked).await;
    let mut asked = Some(within.expect("the controller picks the pair"));

    let first = registry.get_by_url(FIRST).expect("registered");
    let admission = PrefillAdmission::new(1, 1, Duration::from_secs(5));
    let (mut ran, mut runs) = (Default::default(), 0);
    let taker = Arc::clone(&first);
    let waiting = acquire_prefill(
        Some(&admission),
        None,
        |pair: &PlacedPair| &pair.prefill,
        |capacity| {
            let inputs = PlacementInputs::default().at_run(&mut ran);
            let stated = Stated::nothing;
            let answer = asked.take();
            let placed = select_pair(
                &registry, &policies, MODEL, &pairs, None, capacity, inputs, stated, answer,
            );
            runs += 1;
            if runs == 1 {
                assert!(placed
                    .as_ref()
                    .is_ok_and(|pair| pair.prefill.url() == FIRST));
                // Another request takes the slot ahead of the reservation.
                taker.increment_load();
            }
            placed
        },
        |pair| pair.prefill.unsent(),
    );
    tokio::pin!(waiting);
    assert!(
        futures::poll!(waiting.as_mut()).is_pending(),
        "the pick lost the slot"
    );
    assert_eq!(placed_by_itself(&policies, "no-target-held"), 0);
    first.decrement_load();
    admission.notify_capacity_changed();
    let (_prefill, ahead) = waiting
        .await
        .unwrap_or_else(|_| panic!("placed at the head"));
    let (_load, count) = ahead.sent();
    assert_eq!(placed_by_itself(&policies, "no-target-held"), 0);
    count.count();
    assert_eq!(placed_by_itself(&policies, "no-target-held"), 1);
    keeper.stop().await;
    served.stopped().await;
}

/// Tells `served` a ready vLLM gRPC worker of [`MODEL`] at `url` in `role`,
/// on the KV transport of the case's fleet.
fn tell_paired(served: &Apart, url: &str, role: Role) {
    let connector = ("kv_connector".to_owned(), "NixlConnector".to_owned());
    let stated = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        engine_kind: "vllm".to_owned(),
        incarnation: 1,
        role,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
        labels: [connector].into_iter().collect(),
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    let told = served
        .holder
        .upsert(&served.store, stated, Registrant::Control);
    let id = told.expect("the controller's store takes the row").id();
    let revision = served.holder.read_row(id).expect("the row stands").revision;
    served.holder.connect_row(&served.store, id, revision);
}

/// A pair that registers between an ask of nobody and the selection's own
/// read of the index counts once, under `not-asked`.
#[tokio::test]
async fn a_pair_first_paired_behind_an_ask_of_nobody_counts_under_not_asked() {
    let (registry, policies) = under_keeps(Stands::Open, Some(0), false);
    let registry = Arc::new(registry);
    let (keeper, _unserved) = with_no_session(&registry, &policies);
    let Decider::Controller(under) = OwnPlacer(policies.engine()).decider(&policies) else {
        panic!("the gateway is under a controller");
    };
    // The index as the ask read it: no decode is registered yet.
    let prefill = pd_registry(&[(FIRST, WorkerType::Prefill, Some("NixlConnector"))]);
    let unpaired = pairs_of(&prefill, &policies);
    let inputs = PlacementInputs::default();
    let mut ran = Runs::default();
    let no_items = None::<NoEncode>;
    let ask = under.ask_pair(
        &registry,
        &policies,
        MODEL,
        &unpaired,
        None,
        inputs.at_ask(&ran),
        Stated::nothing(),
        no_items,
    );
    assert!(ask.is_none(), "the controller is asked nothing");
    let pairs = pairs_of(&registry, &policies);
    let inputs = inputs.at_run(&mut ran);
    let stated = Stated::nothing;
    let placed = select_pair(
        &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
    );
    let pair = placed.unwrap_or_else(|_| panic!("the gateway's engine places the pair"));
    pair.prefill.take_count().count();
    assert_eq!(placed_by_itself(&policies, "not-asked"), 1);
    keeper.stop().await;
}
