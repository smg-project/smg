//! A pair under its controller's answer is asked once. A gateway that runs
//! its own engine asks it once more for a pair it shed for want of a
//! worker, where a worker that the request may use stands available on
//! each side. A route that holds a controller's refusal or its pick for
//! the pair asks nothing again: a refusal is the request's answer, and a
//! pick was charged by its controller, also one that the gateway gives up.

use std::sync::atomic::{AtomicU32, Ordering};

use super::*;

/// A pair that its controller shed is not asked of the gateway's own
/// engine. The controller holds a pair's spec and no worker of the model,
/// so it sheds every pair for want of a worker. The gateway holds a prefill
/// and a decode its controller was never told, both ready: a worker stands
/// available on each side, and its own engine places the pair where it is
/// asked. Placed by the controller's answer, the pair is refused by the
/// controller's shed, and no second ask places it.
///
/// An answer that comes behind the route's wait is no refusal: the case
/// asks again until the controller's shed is the answer it holds. The
/// controller's list is proven from its first lead
/// ([`proven_from_its_first_lead`]): under an unproven list it would
/// answer `Busy`, and shed nothing for want of a worker.
#[tokio::test]
async fn a_pair_its_controller_shed_is_not_asked_of_the_gateways_own_engine() {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let document = document.expect("the pair presets");
    let (controller, [address, _], _file) = controller_holding(&document).await;
    proven_from_its_first_lead(&controller);
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (app, router) = pair_gateway(Some(address)).await;
        until("the session with the controller", || stands(&app)).await;
        hold_here(&router, "http://prefill.invalid:1", WorkerType::Prefill);
        hold_here(&router, "http://decode.invalid:1", WorkerType::Decode);
        assert!(router.pd_pairs(MODEL).can_pair(), "the gateway's own pair");

        let inputs = PlacementInputs::default();
        let stated = placement::Stated::nothing;
        let under = asking(&router);
        let by_its_answer = async {
            loop {
                let ask = router.ask_pd_pair(&under, MODEL, inputs, stated());
                let asked = ask.expect("the index pairs the two").await;
                if asked.refused() {
                    break router.select_pd_pair(MODEL, inputs, None, stated, Some(asked));
                }
                // The answer came behind the wait, and is let go.
                drop(asked);
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        let placed = tokio::time::timeout(WITHIN, by_its_answer)
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for the controller's shed"));
        let Err(failure) = placed else {
            panic!("a pair its controller shed is placed");
        };
        let shed = matches!(failure.verdict, PlacementFailure::ShedUnder(..));
        assert!(shed, "the controller's shed: {:?}", failure.verdict);

        // The gateway's own engine, asked by itself, places the same pair:
        // a second ask behind the controller's shed would have placed it.
        let own = router.select_pd_pair(MODEL, inputs, None, stated, None);
        assert!(own.is_ok(), "the gateway's own engine places the pair");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// A pair whose controller's pick the gateway gives up is asked once. The
/// controller holds the pair's spec, a prefill and a decode, and picks the
/// two. At the gateway that prefill is not ready where the answer is
/// placed, so no target of the pick holds: the pick is given up, and the
/// gateway's own engine decides the pair as a request that its controller
/// passed and charged. The route's rule takes every worker, and its second
/// call of that prefill inside the placing call makes the prefill ready: a
/// veto that lifts behind the engine's decision, where the gateway reads
/// its workers again. The engine sheds the pair for want of a worker, and
/// the gateway's read behind the miss finds a prefill and a decode
/// available. Nothing is asked again: an ask made once more would
/// state the request as the gateway's own, and its end would charge the
/// gateway's limits of tokens for a request its controller charged. The
/// pair is refused, and the gateway's own engine, asked with no answer,
/// places the same pair.
///
/// An answer that is no pick is let go: the case asks again until the
/// controller, whose lists hold the pair by then, picks.
#[tokio::test]
async fn a_pair_whose_pick_the_gateway_gave_up_is_asked_once() {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let document = document.expect("the pair presets");
    let (controller, [address, _], _file) = controller_holding(&document).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (prefill, _) = spawn_recording_stub("{}").await;
        let (decode, _) = spawn_recording_stub("{}").await;
        tell_worker(&holder, &store, &prefill, Role::Prefill);
        tell_worker(&holder, &store, &decode, Role::Decode);
        let (app, router) = gateway_following(address).await;
        let told = router.worker_registry.get_by_url(&prefill);
        let told = told.expect("the gateway follows the prefill");

        // The route's rule takes every worker. Inside one placing call it
        // is asked of the prefill twice: by the engine's pass over its
        // lists, ahead of its decision, and by the gateway's read behind
        // the miss. The second call makes the prefill ready.
        let asked_of_it = AtomicU32::new(0);
        let lifts = |worker: &dyn Worker| {
            let its = worker.url() == told.url();
            if its && asked_of_it.fetch_add(1, Ordering::Relaxed) == 1 {
                told.set_status(WorkerStatus::Ready);
            }
            true
        };
        let inputs = PlacementInputs {
            candidate_filter: Some(&lifts),
            ..PlacementInputs::default()
        };
        let stated = placement::Stated::nothing;
        let under = asking(&router);
        let by_its_pick = async {
            loop {
                told.set_status(WorkerStatus::Ready);
                let ask = router.ask_pd_pair(&under, MODEL, inputs, stated());
                let asked = ask.expect("the index pairs the two").await;
                if asked.refused() || asked.unanswered() {
                    drop(asked);
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    continue;
                }
                // The pick's prefill is not ready where the pick is placed.
                told.set_status(WorkerStatus::NotReady);
                asked_of_it.store(0, Ordering::Relaxed);
                break router.select_pd_pair(MODEL, inputs, None, stated, Some(asked));
            }
        };
        let placed = tokio::time::timeout(WITHIN, by_its_pick)
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for the controller's pick"));
        let asked_of_it = asked_of_it.load(Ordering::Relaxed);
        let Err(failure) = placed else {
            panic!("a pair whose pick the gateway gave up is placed: {asked_of_it} call(s)");
        };
        assert!(
            told.is_available(),
            "the veto lifted inside the call, at call 2 of {asked_of_it}: {:?}",
            failure.verdict
        );

        // The gateway's own engine, asked with no answer, places the same
        // pair: a second ask behind the pick would have placed it.
        let own = router.select_pd_pair(MODEL, inputs, None, stated, None);
        assert!(own.is_ok(), "the gateway's own engine places the pair");
        assert!(stands(&app), "the session stood throughout");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}
