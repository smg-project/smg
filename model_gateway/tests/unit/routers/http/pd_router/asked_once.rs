//! For a local pair shed for lack of workers, `pair_came_free` allows one more ask if
//! each side has an eligible worker available. A controller refusal is final. Even a
//! discarded pick was charged by the controller. A fresh local ask could charge the
//! gateway's token limits again at completion.

use std::sync::atomic::{AtomicU32, Ordering};

use super::*;

/// Only the gateway knows the pair. An unproven list would yield `Busy`. A late answer
/// does not count as a refusal.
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

        let own = router.select_pd_pair(MODEL, inputs, None, stated, None);
        assert!(own.is_ok(), "the gateway's own engine places the pair");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// Discarding the pick leaves the local engine to decide with the controller's charge intact.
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

        // The prefill must stay unavailable through the engine's decision. The second call
        // restores it for the gateway's check after the miss, within the same placement.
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

        let own = router.select_pd_pair(MODEL, inputs, None, stated, None);
        assert!(own.is_ok(), "the gateway's own engine places the pair");
        assert!(stands(&app), "the session stood throughout");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}
