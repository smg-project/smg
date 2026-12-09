//! The snapshot: what a served controller tells an operator of the plugins
//! its host handed it, a row a plugin of each kind this crate holds.

#[cfg(feature = "wasm")]
use std::sync::Arc;
use std::{net::SocketAddr, time::Duration};

#[cfg(feature = "wasm")]
use smg_grand_central::plugins::wasm;
use smg_grand_central::{
    plugins::{grpc::Plugin, shared::BreakerSpec},
    service::{
        controller::{Config, Controller, Listener, Scope, State, PRINCIPAL_ENTRY},
        proto::{
            self, grand_central_client::GrandCentralClient, snapshot_request::Slice,
            SnapshotRequest,
        },
    },
    stages::StageRegistry,
};
use tokio::sync::oneshot;
use tonic::{metadata::AsciiMetadataValue, Request};

use crate::{
    decide, decide_with, facts, pool, profile, runtime, single_engine, spec,
    support::grpc_plugin::{Behaviour, TestPlugin, ALL},
};

/// The plugins slice of a controller bound over `catalog`, as its control
/// scope answers an operator. The controller is served on a runtime of this
/// call alone: the plugins were loaded outside it, and their holder drops
/// them outside it.
fn told(catalog: StageRegistry) -> Vec<proto::PluginState> {
    let loopback = SocketAddr::from(([127, 0, 0, 1], 0));
    let listener = Listener::of("served".to_owned(), loopback, Scope::ALL.to_vec(), None);
    let mut config = Config::of("tells-plugins".to_owned(), vec![listener], loopback);
    config.shutdown_settle = Duration::from_millis(100);
    config.shutdown_grace = Duration::from_secs(5);
    config.decide_shards = 2;
    let served = async {
        let mut controller = Controller::bind_with(config, catalog)
            .await
            .expect("the controller binds");
        controller
            .identity_as_told("served")
            .expect("a listener of the configuration");
        let addr = controller
            .addresses()
            .of(Scope::Control)
            .expect("every scope is mounted");
        let mut readiness = controller.readiness();
        let (stop, stopped) = oneshot::channel::<()>();
        let serve = controller.serve(async {
            let _ = stopped.await;
        });
        let ask = async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            let mut client = GrandCentralClient::connect(format!("http://{addr}"))
                .await
                .expect("the listener accepts");
            let mut asked = SnapshotRequest::default();
            asked.slices = vec![Slice::Plugins.into()];
            let mut asked = Request::new(asked);
            asked
                .metadata_mut()
                .insert(PRINCIPAL_ENTRY, AsciiMetadataValue::from_static("operator"));
            let answer = client
                .get_snapshot(asked)
                .await
                .expect("the snapshot is served")
                .into_inner();
            stop.send(()).expect("the serve is listening for the stop");
            answer
        };
        let (served, answer) = tokio::join!(serve, ask);
        served.expect("a clean stop");
        answer
    };
    let answer = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime")
        .block_on(served);
    assert!(!answer.truncated, "{answer:?}");
    answer.plugins
}

/// The WebAssembly kind's part: three guests of one component, each loaded
/// as a filter and a scorer, decided twice (a budget gone on arrival, then
/// a decision its stages answer) and handed to `catalog` behind what it
/// holds. `laws` gains the row the slice owes each: the SHA-256 of the
/// component the host handed, its counts, and a breaker that so few
/// failures leave closed. The first guest declines its filter: no fault
/// drops its instance, so one stands. The second traps in its filter, and
/// the third spins in its score until its fuel is out, which the slow
/// calibration ends ahead of any clock: a budget hit beside the gone
/// budget. The close of a decision makes an instance a fault dropped
/// again, under a frame on the wall clock that a held runner can end: such
/// a row is owed one instance where this thread holds one, and none where
/// it holds none. The case keeps the guests past the controller.
#[cfg(feature = "wasm")]
fn guests_handed(
    catalog: &mut StageRegistry,
    laws: &mut Vec<proto::PluginState>,
) -> Vec<Arc<wasm::Plugin>> {
    use std::fmt::Write as _;

    use sha2::{Digest as _, Sha256};
    use smg_grand_central::{
        engine::{Filter, Profile, Scorer, WeightedScorer},
        plugins::shared::OpenDecisions,
        stages::{Best, Healthy, LeastRequests},
    };

    use crate::{
        guest_loaded,
        support::wasm_guest::{mode, record_guest},
    };

    let guests = Arc::new(wasm::Runtime::new(&OpenDecisions::new()).expect("a runtime"));
    let component = record_guest();
    let digest = Sha256::digest(&component)
        .iter()
        .fold("sha256:".to_owned(), |mut hex, byte| {
            write!(hex, "{byte:02x}").expect("a string takes every write");
            hex
        });
    let candidates = pool(4);
    let mut gone = facts(2);
    gone.budget_micros = 0;
    // A guest's name, what it does, and its declines, traps and calls out
    // of fuel.
    let rows = [
        ("declining", mode::DECLINE_FILTER, 1, 0, 0),
        ("trapping", mode::TRAP_IN_FILTER, 0, 1, 0),
        ("spinning", mode::SPIN_IN_SCORE, 0, 0, 1),
    ];
    rows.into_iter()
        .map(|(name, does, declines, traps, spent)| {
            let mut row = wasm::PluginSpec::new(name, component.clone());
            row.config = vec![does];
            // A thousand times below a host's speed, under a frame of a
            // second: the fuel ends a spin, and no honest call nears it.
            row.fuel_per_micro = 1;
            row.budget_micros = 1_000_000;
            let guest = guest_loaded(&guests, &row);
            let bound = guest.bind();
            let healthy: Option<Box<dyn Filter>> = Some(Box::new(Healthy));
            let least: Option<Box<dyn Scorer>> = Some(Box::new(LeastRequests));
            let mut profile = Profile::of(name.into(), Box::new(Best));
            profile.filters = vec![Box::new(wasm::WasmFilter::new(Arc::clone(&bound), healthy))];
            profile.scorers = vec![WeightedScorer::of(
                Box::new(wasm::WasmScorer::new(bound, least)),
                1.0,
            )];
            let engine = single_engine(profile);
            // The gone budget first: nothing decides behind a fault.
            decide_with(&engine, &gone, &candidates);
            decide(&engine, &candidates, 1);
            let counted = guest.stats();
            assert_eq!(
                (
                    counted.declined,
                    counted.traps,
                    counted.fuel_exhausted,
                    counted.budget_gone
                ),
                (declines, traps, spent, 1),
                "{name}: {counted:?}"
            );
            assert!(
                traps + spent == 1 || guest.is_warm(),
                "{name}: no fault dropped its instance"
            );
            catalog.plugin(&guest).expect("a free name");

            let mut law = proto::PluginState::default();
            name.clone_into(&mut law.plugin);
            law.digest.clone_from(&digest);
            law.instances = u32::from(guest.is_warm());
            law.traps = traps;
            law.budget_hits = 1 + spent;
            law.declines = declines;
            laws.push(law);
            guest
        })
        .collect()
}

/// A served controller tells a row of each plugin its host handed it, in
/// the order of the hand-over and no order of names, and reads each kind
/// off that kind's own counts: no kind is told by its name alone. The
/// remote plugin shows no digest, the stream of the one thread that loaded
/// it and decided, no trap, its Busy as a decline a stage, and the budget
/// that was gone on arrival, the failure that opened its breaker. A build
/// with the WebAssembly kind hands three guests too (`guests_handed`). A
/// kind this crate gains is handed here: a read that knows nothing of it
/// tells its name alone, and its row fails this case.
#[test]
fn a_served_controller_tells_a_row_of_each_kind_of_plugin_it_was_handed() {
    let served = TestPlugin::serve();
    served.behave(Behaviour::Decline {
        stages: ALL,
        reason: proto::decline::Reason::Budget as i32,
    });
    let runtime = runtime();
    let mut row = spec(&served, "remote");
    row.breaker = BreakerSpec::default();
    row.breaker.failures = 1;
    row.breaker.cooldown_micros = 600_000_000;
    let remote = Plugin::load(&runtime, row).expect("the plugin loads");
    let engine = single_engine(profile(&remote, ALL));
    let candidates = pool(4);
    decide(&engine, &candidates, 1);
    let mut gone = facts(2);
    gone.budget_micros = 0;
    decide_with(&engine, &gone, &candidates);
    let counted = remote.stats();
    assert_eq!(
        (
            counted.busy,
            counted.declined,
            counted.budget_gone,
            counted.own_misses,
            counted.breaker_opens
        ),
        (1, 3, 1, 0, 1),
        "{counted:?}"
    );

    let mut catalog = StageRegistry::builtin();
    catalog.plugin(&remote).expect("a free name");
    let mut law = proto::PluginState::default();
    "remote".clone_into(&mut law.plugin);
    law.instances = 1;
    law.budget_hits = 1;
    law.declines = 3;
    law.breaker_open = true;
    #[cfg_attr(
        not(feature = "wasm"),
        expect(
            unused_mut,
            reason = "the WebAssembly kind's rows join under its feature"
        )
    )]
    let mut laws = vec![law];
    #[cfg(feature = "wasm")]
    let _guests = guests_handed(&mut catalog, &mut laws);
    assert_eq!(told(catalog), laws);
}
