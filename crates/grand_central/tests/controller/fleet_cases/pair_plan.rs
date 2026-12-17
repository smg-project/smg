//! Prefill picks both sides of a pair. A later decode call needs the prefill's lease.

use std::time::Instant;

use openai_protocol::worker::RuntimeType;
use smg_grand_central::{
    engine::Role,
    service::{
        client::Answer,
        proto::{self, decision::Outcome, DecideRequest, Decision, Side},
    },
};

use crate::{
    fleet::{within, Harness, Shape, GATEWAY, POLL_INTERVAL, PROBE_INTERVAL, ROOM},
    for_model, given_up, monitored, nth, row_of, Picked, ASKS, CASE, HELD,
};

const PAIRED: &str = "fleet-paired-model";

/// Even if released unsent, a decode can count from issue until its worker reports or the
/// send count expires. Keep the busy decode heavier even with all `ASKS` between reports.
const HELD_DECODES: u32 = HELD + ASKS as u32;

const PAIR_FLEET: [Shape; 4] = [
    Shape {
        model: PAIRED,
        role: Role::Prefill,
        ranks: 1,
        runtime: RuntimeType::Vllm,
    },
    Shape {
        model: PAIRED,
        role: Role::Prefill,
        ranks: 1,
        runtime: RuntimeType::Vllm,
    },
    Shape {
        model: PAIRED,
        role: Role::Decode,
        ranks: 1,
        runtime: RuntimeType::Vllm,
    },
    Shape {
        model: PAIRED,
        role: Role::Decode,
        ranks: 1,
        runtime: RuntimeType::Vllm,
    },
];

const PAIR_PLAN: &str = r#"{
  "apiVersion": "smg.policy/v1",
  "profiles": {
    "side": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" }
  },
  "bindings": [
    {
      "plan": "pd-pair",
      "profile": { "prefill": "side", "decode": "side" }
    }
  ]
}"#;

fn at_prefill(n: u64) -> DecideRequest {
    let mut ask = for_model(nth("pair", n), PAIRED);
    if let Some(facts) = &mut ask.facts {
        facts.phase = proto::Phase::Prefill.into();
    }
    ask
}

/// Return prefill then decode. Releasing their shared ID must clear both leases before the
/// next request reads the rows.
async fn paired(harness: &mut Harness, ask: DecideRequest) -> Result<(Picked, Picked), String> {
    let before = harness.leases(GATEWAY);
    let answer = harness.client().decide(ask).await;
    let Ok(Answer::Decision(
        Decision {
            leases,
            outcome: Some(Outcome::Pick(pick)),
            ..
        },
        _,
    )) = &answer
    else {
        return Err(format!("no pick: {answer:?}"));
    };
    let sides: Vec<(u64, Side)> = leases
        .iter()
        .map(|lease| (lease.id, lease.side()))
        .collect();
    let &[(id, Side::Prefill), (decode, Side::Decode)] = sides.as_slice() else {
        return Err(format!(
            "a pair's pick carries a lease a side, the prefill side's first: {leases:?}"
        ));
    };
    if id != decode {
        return Err(format!("a pair's leases are one id's: {leases:?}"));
    }
    let target = pick.targets.first().ok_or("a pick with no target")?;
    let pair = target
        .pair
        .as_ref()
        .ok_or("a pair's target names no decode side")?;
    let rows = (
        row_of(harness, target.id, target.dp_rank)?,
        row_of(harness, pair.decode_id, pair.decode_dp_rank)?,
    );
    given_up(harness, &[id], before).await?;
    Ok(rows)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pair_plan_answers_its_prefill_for_both_sides_by_the_loads_their_engines_told() {
    let case = async {
        let mut harness = Harness::start().await.expect("the harness starts");
        let engines = harness
            .register(&PAIR_FLEET)
            .await
            .expect("the pair's fleet registers");
        let (held_prefill, idle_prefill) = (engines[0], engines[1]);
        let (idle_decode, held_decode) = (engines[2], engines[3]);
        let sides = [
            (Role::Prefill, held_prefill, HELD),
            (Role::Decode, held_decode, HELD_DECODES),
        ];
        harness.feed();
        within(
            "each side's rows are healthy and hold a load report",
            PROBE_INTERVAL + POLL_INTERVAL + ROOM,
            || {
                sides.iter().all(|&(side, ..)| {
                    harness.pool(PAIRED, side).is_ok_and(|pool| {
                        pool.len() == 2 && pool.iter().all(|row| row.healthy && row.load.is_some())
                    })
                })
            },
        )
        .await
        .expect("the pair's fleet turns ready");

        for (_, held, count) in sides {
            harness
                .hold(held, count as usize)
                .await
                .expect("the held requests");
        }
        within(
            "each side's held engine reads its requests, and no other",
            POLL_INTERVAL + POLL_INTERVAL + ROOM,
            || {
                sides.iter().all(|&(side, held, count)| {
                    harness.pool(PAIRED, side).is_ok_and(|pool| {
                        pool.iter().all(|row| {
                            row.load
                                .is_some_and(|load| (load.running == count) == (row.engine == held))
                        })
                    })
                })
            },
        )
        .await
        .expect("the loads follow on both sides");

        // Check one monitor snapshot for samples from all four engines since the pool checks.
        let told = Instant::now();
        monitored(&harness, &engines, told)
            .await
            .expect("the monitor's reports follow");

        // If a side ignores load, 64 fair draws between two engines miss the busy one
        // less than once in 10^19 runs.
        let document = serde_json::from_str(PAIR_PLAN).expect("a well-formed document");
        harness
            .apply_document(document)
            .expect("the pair plan's document applies");
        for n in 0..ASKS {
            let (prefill, decode) = paired(&mut harness, at_prefill(n))
                .await
                .expect("a pair's pick answers a request at its prefill");
            assert_eq!(
                prefill.engine, idle_prefill,
                "a pair's prefill side leaves the engine that holds requests: {prefill:?}"
            );
            assert_eq!(
                decode.engine, idle_decode,
                "a pair's decode side leaves the engine that holds requests: {decode:?}"
            );
        }
        harness.stop().await.expect("a clean stop");
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

/// With `decode_later`, only prefill gets a lease up front. Decode dispatch books that side.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_handle_over_a_link_asks_its_decode_again_of_a_served_controller() {
    use smg_grand_central::{
        engine::{InProcess, Phase, Request, RequestFacts},
        service::client::Link,
        tracking::{DecisionGuard, Outcome, Side as Ended, TransportClass},
    };
    use tonic::transport::Endpoint;

    const ASKER: &str = "fleet-pair-handle";
    let case = async {
        let mut harness = Harness::start().await.expect("the harness starts");
        let engines = harness
            .register(&PAIR_FLEET)
            .await
            .expect("the pair's fleet registers");
        harness.feed();
        within(
            "each side's rows are healthy",
            PROBE_INTERVAL + POLL_INTERVAL + ROOM,
            || {
                [Role::Prefill, Role::Decode].into_iter().all(|side| {
                    harness
                        .pool(PAIRED, side)
                        .is_ok_and(|pool| pool.len() == 2 && pool.iter().all(|row| row.healthy))
                })
            },
        )
        .await
        .expect("the pair's fleet turns ready");
        let document = serde_json::from_str(PAIR_PLAN).expect("a well-formed document");
        harness
            .apply_document(document)
            .expect("the pair plan's document applies");
        let endpoint = Endpoint::from_shared(format!("http://{}", harness.gateway()));
        let endpoint = endpoint.expect("the gateway scope's address");
        let link = Box::pin(Link::connect(endpoint, ASKER)).await;
        let link = link.expect("the link's session");

        let mut asked = Request::of(b"pair-held", {
            let mut facts = RequestFacts::default();
            facts.model = PAIRED;
            facts.phase = Phase::Prefill;
            facts.budget_micros = 5_000_000;
            facts
        });
        asked.constraints.decode_later = true;
        let started = Instant::now();
        let held = Box::pin(DecisionGuard::<&InProcess>::asked(
            &link, &asked, started, ROOM,
        ))
        .await;
        let mut handle = held.expect("the controller's decision");
        assert!(handle.decode_chosen(), "the prefill's lease alone");
        let first = handle.take(0).expect("a pair's first target");
        handle.dispatched(Instant::now());

        // The decode call runs on its own stream and can arrive before the session's prefill
        // dispatch. The controller then refuses the call and leaves the decode chosen for retry.
        let until = Instant::now() + ROOM;
        let taken = loop {
            let again = Box::pin(handle.asked_decode(&asked, Instant::now(), ROOM)).await;
            if let Some(taken) = again.expect("the call is in turn") {
                break taken;
            }
            assert!(
                handle.decode_chosen(),
                "a call the controller refuses leaves the decode chosen"
            );
            assert!(Instant::now() < until, "the controller picks a decode");
        };
        assert_eq!(taken.id, first.id, "behind the prefill the handle holds");
        let decode = taken.pair.expect("a decode").decode_id;
        let (engine, _) = harness.named(decode.0).expect("a row of the fleet");
        assert!(engines[2..].contains(&engine), "an engine that decodes");
        assert!(!handle.decode_chosen());
        let filed = harness.leases(ASKER);
        assert_eq!(
            filed, 1,
            "the pick is issued under the lease the call named"
        );
        handle.dispatched_decode(Instant::now());
        let decoded = Outcome::reported(0, TransportClass::Ok).with_served(Ended::Decode, decode);
        handle.completed(&decoded, Instant::now());
        let prefilled =
            Outcome::reported(0, TransportClass::Ok).with_served(Ended::Prefill, first.id);
        handle.completed(&prefilled, Instant::now());
        within("both ends leave the store's file", ROOM, || {
            harness.leases(ASKER) == 0
        })
        .await
        .expect("the two sides' ends end the pair's lease");
        assert!(link.stands());
        drop(link);
        harness.stop().await.expect("a clean stop");
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}
