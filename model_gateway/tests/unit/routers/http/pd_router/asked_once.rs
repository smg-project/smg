//! A pair under its controller's answer is asked once. A gateway that runs
//! its own engine asks it once more for a pair it shed for want of a
//! worker, where a worker that the request may use stands available on
//! each side. A route that holds a controller's answer for the pair asks
//! nothing again: the controller's shed is the request's answer.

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
