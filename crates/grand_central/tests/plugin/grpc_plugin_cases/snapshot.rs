//! Check each plugin kind in registration order, with counts that expose a name-only row.
//! The gRPC row has no digest or traps. Loading and deciding on one thread use one instance.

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

/// The controller runs on a private runtime. Load the plugins and drop their last
/// references outside it.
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

/// Keep the returned guests alive past the controller. A decline leaves the instance
/// warm. After a trap or fuel exhaustion, close tries to rebuild it, but a stalled
/// runner can exhaust the wall-clock limit. Expect exactly what this thread holds.
/// Fuel exhaustion adds a budget hit to the one on arrival. These failures leave
/// the default breaker closed.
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
    let rows = [
        ("declining", mode::DECLINE_FILTER, 1, 0, 0),
        ("trapping", mode::TRAP_IN_FILTER, 0, 1, 0),
        ("spinning", mode::SPIN_IN_SCORE, 0, 0, 1),
    ];
    rows.into_iter()
        .map(|(name, does, declines, traps, spent)| {
            let mut row = wasm::PluginSpec::new(name, component.clone());
            row.config = vec![does];
            // Let fuel stop the spin before the clock while leaving ordinary calls ample fuel.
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

/// Busy adds a decline per stage. A zero budget on arrival opens the gRPC breaker here.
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
