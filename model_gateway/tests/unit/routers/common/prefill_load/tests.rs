use std::time::Duration;

use smg_worker::identity::basic::{Worker, WorkerType};

use super::*;
use crate::{
    config::types::PolicyConfig,
    policies::PolicyRegistry,
    routers::{
        common::{
            placement::{
                select_pair,
                tests::{
                    hearing_pair_sides_on, hearing_pairs_on, keyed_pairs_on, one_pair, pairs_of,
                    MODEL,
                },
                PlacedPair, PlacementInputs, Stated,
            },
            prefill_admission::{acquire_prefill, PrefillAdmission, PrefillSelectionContext},
            snapshot::WorkerRegistry,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
};

pub(crate) fn worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Prefill)
            .build(),
    )
}

pub(crate) fn handed_on(
    pair: PlacedPair,
) -> ((Arc<dyn Worker>, Placed), Option<Unsent>, CountAtSend) {
    let (prefill, unsent, count) = pair.prefill.unsent();
    ((prefill, pair.decode), unsent, count)
}

async fn acquired(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    admission: Option<&PrefillAdmission>,
    inputs: PlacementInputs<'_>,
) -> ((Arc<dyn Worker>, Placed), PrefillAhead) {
    let pairs = pairs_of(registry, policies);
    let select = |capacity: Option<&PrefillSelectionContext<'_>>| {
        select_pair(
            registry,
            policies,
            MODEL,
            &pairs,
            None,
            capacity,
            inputs,
            Stated::nothing,
            None,
        )
    };
    let acquired = acquire_prefill(
        admission,
        Some("key"),
        |pair: &PlacedPair| &pair.prefill,
        select,
        handed_on,
    )
    .await;
    let Ok(acquired) = acquired else {
        panic!("the pair is placed");
    };
    acquired
}

#[tokio::test]
async fn a_served_pair_of_the_engine_is_heard_at_its_prefills_send() {
    for admitted in [false, true] {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, false);
        let said = || heard.lock().expect("the stage heard").clone();
        let admission = admitted.then(|| PrefillAdmission::new(1, 0, Duration::from_secs(1)));
        let inputs = PlacementInputs::default();
        let ((prefill, decode), ahead) =
            acquired(&registry, &policies, admission.as_ref(), inputs).await;
        assert_eq!(
            (prefill.load(), prefill.routing_key_inflight("key")),
            (1, 1),
            "counted from the selection on: admission {admitted}"
        );
        assert_eq!(
            said(),
            ["issued", "issued"],
            "nothing is said ahead of the send: admission {admitted}"
        );

        let (load, _count) = ahead.sent();
        assert_eq!(said()[2..], ["dispatched Prefill"], "admission {admitted}");
        assert_eq!(prefill.load(), 1, "counted once: admission {admitted}");
        let decode_guard = decode.sent(decode.ahead(Some("key")));
        drop(decode);
        drop(load);
        assert_eq!(prefill.load(), 0, "admission {admitted}");
        assert_eq!(said()[3..], ["dispatched Decode", "completed Cancelled"]);
        drop(decode_guard);
        assert_eq!(
            said()[3..],
            [
                "dispatched Decode",
                "completed Cancelled",
                "completed Cancelled"
            ],
            "two dispatches, two ends, no release: admission {admitted}"
        );
    }
}

#[tokio::test]
async fn a_prefill_never_sent_is_heard_as_a_release() {
    for admitted in [false, true] {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, false);
        let said = || heard.lock().expect("the stage heard").clone();
        let admission = admitted.then(|| PrefillAdmission::new(1, 0, Duration::from_secs(1)));
        let inputs = PlacementInputs::default();
        let ((prefill, decode), ahead) =
            acquired(&registry, &policies, admission.as_ref(), inputs).await;
        assert_eq!(prefill.load(), 1, "admission {admitted}");
        assert_eq!(said(), ["issued", "issued"], "admission {admitted}");

        drop(ahead);
        assert_eq!(
            (prefill.load(), prefill.routing_key_load()),
            (0, 0),
            "admission {admitted}"
        );
        assert_eq!(
            said()[2..],
            ["released Abandoned"],
            "the prefill's side, with no dispatch: admission {admitted}"
        );
        drop(decode);
        assert_eq!(
            said()[2..],
            ["released Abandoned", "released Abandoned"],
            "admission {admitted}"
        );

        let (_, next) = acquired(&registry, &policies, admission.as_ref(), inputs).await;
        assert_eq!(prefill.load(), 1, "admission {admitted}");
        drop(next);
    }
}

#[tokio::test]
async fn a_load_asks_ahead_of_its_send_for_the_engines_answer_alone() {
    for admitted in [false, true] {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, false);
        let said = || heard.lock().expect("the stage heard").clone();
        let admission = admitted.then(|| PrefillAdmission::new(1, 0, Duration::from_secs(1)));
        let inputs = PlacementInputs::default();

        let ((prefill, decode), ahead) =
            acquired(&registry, &policies, admission.as_ref(), inputs).await;
        assert_eq!(
            ahead.ahead_of_its_send(|| Err("refused")),
            Err("refused"),
            "admission {admitted}"
        );
        drop(ahead);
        assert_eq!(prefill.load(), 0, "admission {admitted}");
        assert_eq!(
            said()[2..],
            ["released Abandoned"],
            "refused, with no dispatch and no end: admission {admitted}"
        );
        drop(decode);

        let heard_so_far = said().len();
        let ((_, decode), ahead) = acquired(&registry, &policies, admission.as_ref(), inputs).await;
        assert_eq!(
            ahead.ahead_of_its_send(|| Ok::<(), &str>(())),
            Ok(()),
            "admission {admitted}"
        );
        let (load, _count) = ahead.sent();
        assert_eq!(
            said()[heard_so_far..],
            ["issued", "issued", "dispatched Prefill"],
            "admission {admitted}"
        );
        drop((load, decode));
    }

    let classic = PrefillAhead::classic(PrefillLoadGuard::Unbounded {
        _guard: WorkerLoadGuard::with_key(worker("grpc://classic:1"), None),
    });
    let asked = classic.ahead_of_its_send(|| -> Result<(), &str> {
        panic!("a classic answer's send asks nothing")
    });
    assert_eq!(asked, Ok(()));
}

#[tokio::test]
async fn a_prefill_counts_under_the_engines_routing_value_from_its_send_on() {
    for admitted in [false, true] {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        keyed_pairs_on(&policies);
        let admission = admitted.then(|| PrefillAdmission::new(1, 0, Duration::from_secs(1)));
        let inputs = PlacementInputs {
            rid: Some("conversation-1"),
            ..Default::default()
        };
        let ((prefill, _decode), ahead) =
            acquired(&registry, &policies, admission.as_ref(), inputs).await;
        let counts = || {
            (
                prefill.load(),
                prefill.routing_key_inflight("key"),
                prefill.routing_key_inflight("conversation-1"),
            )
        };
        assert_eq!(
            counts(),
            (1, 1, 0),
            "ahead of the send: admission {admitted}"
        );

        let (load, _count) = ahead.sent();
        assert_eq!(
            counts(),
            (1, 0, 1),
            "from the send on: admission {admitted}"
        );
        let replica = load.replicate();
        drop(load);
        drop(replica);
        assert_eq!(counts(), (0, 0, 0), "admission {admitted}");
        assert_eq!(prefill.routing_key_load(), 0, "admission {admitted}");
    }
}

#[tokio::test]
async fn every_replica_of_a_prefills_load_tells_the_one_side() {
    const NEVER_SENT: &str = "released Decode Abandoned";
    let told = [Some(true), Some(false), None];
    let orders = [false, true].map(|admitted| told.map(|good_first| (admitted, good_first)));
    for (admitted, good_first) in orders.into_iter().flatten() {
        let order = format!("admission {admitted}, a good answer first {good_first:?}");
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pair_sides_on(&policies);
        let ends = || {
            let heard = heard.lock().expect("the stage heard");
            let ends = heard
                .iter()
                .filter(|word| word.starts_with("completed") || word.starts_with("released"));
            let mut ends: Vec<String> = ends.cloned().collect();
            ends.sort();
            ends
        };
        let admission = admitted.then(|| PrefillAdmission::new(1, 0, Duration::from_secs(1)));
        let inputs = PlacementInputs::default();
        let ((prefill, decode), ahead) =
            acquired(&registry, &policies, admission.as_ref(), inputs).await;
        drop(decode);

        let mut loads = ahead.sent().0.replicate_to(2);
        let load = loads.pop().expect("the load itself");
        let mut replicas = loads.pop().expect("its replica").replicate_to(2);
        let replica = replicas.pop().expect("the replica itself");
        let of_a_replica = replicas.pop().expect("a replica of the replica");
        let counted = if admitted { 1 } else { 3 };
        assert_eq!(prefill.load(), counted, "{order}");
        if good_first == Some(true) {
            load.end().report(200, || true);
        }
        of_a_replica.end().report(503, || true);
        if good_first == Some(false) {
            load.end().report(200, || true);
        }
        drop(load);
        drop(of_a_replica);
        assert_eq!(
            ends(),
            [NEVER_SENT],
            "no end while a replica stands: {order}"
        );

        drop(replica);
        assert_eq!(
            ends(),
            ["completed Prefill ServerError 503", NEVER_SENT],
            "{order}"
        );
        assert_eq!(prefill.load(), 0, "{order}");
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn a_classic_replica_keeps_nothing_and_the_load_is_no_wider() {
    let prefill = worker("grpc://p:1");
    let load = PrefillLoadGuard::Unbounded {
        _guard: WorkerLoadGuard::with_key(Arc::clone(&prefill), None),
    };
    let mut loads = load.replicate_to(2);
    let load = loads.pop().expect("the load itself");
    let replica = loads.pop().expect("its replica");
    assert!(load.end().is_empty() && replica.end().is_empty());
    let PrefillLoadGuard::Unbounded { _guard: guard } = &replica else {
        panic!("a guard of its own");
    };
    assert!(guard.kept().is_none());
    assert_eq!(prefill.load(), 2);

    assert_eq!(size_of::<WorkerLoadGuard>(), 56);
    assert_eq!(size_of::<PrefillLoadGuard>(), 56);
}

#[tokio::test]
async fn a_drop_only_unobservable_prefill_skips_batch_refusal_and_keeps_its_drop_hook() {
    use smg_grand_central::document::{AppliedSpec, PolicySpec};
    use smg_worker::{
        identity::basic::ConnectionMode,
        model_card::ModelCard,
        test_support::{no_health_check, without_runtime_state},
    };

    use crate::routers::common::placement::tests::engine_on;

    let registry = WorkerRegistry::new();
    let raw_prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://p-unobs:1")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .kv_connector("NixlConnector")
            .health_config(no_health_check())
            .build(),
    );
    registry
        .register(without_runtime_state(raw_prefill))
        .expect("prefill registers");
    let decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://d-unobs:1")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .kv_connector("NixlConnector")
            .health_config(no_health_check())
            .build(),
    );
    registry.register(decode).expect("decode registers");

    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));

    for admitted in [false, true] {
        let admission = admitted.then(|| PrefillAdmission::new(1, 0, Duration::from_secs(1)));
        let ((prefill, decode), ahead) = acquired(
            &registry,
            &policies,
            admission.as_ref(),
            PlacementInputs::default(),
        )
        .await;
        assert_eq!(
            ahead.ahead_of_its_send(|| Err("the batch is refused whole")),
            Ok(()),
            "drop-only prefill must not trigger batch-wide refusal (admitted={admitted})"
        );
        let (load, _count) = ahead.sent();
        let has_hook = match &load {
            PrefillLoadGuard::Unbounded { _guard } => _guard.kept().is_some(),
            PrefillLoadGuard::Admission { _reservation } => _reservation
                .load_guard
                .as_ref()
                .is_some_and(|g| g.kept().is_some()),
        };
        assert!(
            has_hook,
            "drop-only prefill retains InFlightDrop hook (admitted={admitted})"
        );
        assert_eq!(prefill.load(), 1);
        drop((load, decode));
        assert_eq!(prefill.load(), 0);
    }
}
