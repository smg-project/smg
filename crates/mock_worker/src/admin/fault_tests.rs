use std::sync::Barrier;

use tokio::sync::mpsc;

use super::{
    tests::{gen_of, query, response_parts, restart, spawn_reg},
    *,
};
use crate::engine::{GenEvent, NewRequest};

#[tokio::test]
async fn fault_status_reports_replay_and_unreplayable_fields() {
    let name = "grpc:fault-status-replay-fields";
    let params = engine::EngineParams {
        block_size: 16,
        prefix_cache: true,
        kv_capacity_tokens: 4096,
        ..Default::default()
    };
    let eng = Engine::spawn_named(params, name.into(), true);

    let (st, body) = response_parts(fault_status(Path(name.into())).await).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).expect("json");
    let w = &v["workers"][0];
    assert_eq!(w["drop_unreplayable_pending"], 0);
    assert_eq!(w["dropped_unreplayable_total"], 0);
    assert!(w["replay_page_cap"].is_null());
    assert_eq!(w["replay_drop_pending"], 0);
    assert_eq!(w["replay_dropped_total"], 0);

    eng.fault_drop_unreplayable(4);
    let (tx, mut rx) = mpsc::unbounded_channel();
    eng.submit(NewRequest {
        request_id: "replay-field-req".into(),
        prompt_token_ids: vec![1; 64],
        max_new: 1,
        choice: 0,
        events: tx,
    });
    while let Some(ev) = rx.recv().await {
        if matches!(ev, GenEvent::Done { .. }) {
            break;
        }
    }
    eng.fault_replay_page_cap(Some(5));
    eng.fault_replay_drop(6);
    assert!(engine::take_armed(&mut locked(eng.controls()).replay));
    assert!(engine::take_armed(&mut locked(eng.controls()).replay));

    let (st, body) = response_parts(fault_status(Path(name.into())).await).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).expect("json");
    let w = &v["workers"][0];
    assert_eq!(w["drop_unreplayable_pending"], 3);
    assert_eq!(w["dropped_unreplayable_total"], 1);
    assert_eq!(w["dropped_total"], 1);
    assert_eq!(w["replay_page_cap"], 5);
    assert_eq!(w["replay_drop_pending"], 4);
    assert_eq!(w["replay_dropped_total"], 2);

    eng.fault_replay_page_cap(None);
    let (st, cleared) = response_parts(fault_status(Path(name.into())).await).await;
    assert_eq!(st, StatusCode::OK, "{cleared}");
    assert!(
        serde_json::from_str::<Value>(&cleared).expect("json")["workers"][0]["replay_page_cap"]
            .is_null()
    );
    eng.retire_from_oracle();
}

#[tokio::test]
async fn refused_load_fail_answers_400_and_keeps_the_armed_status() {
    let name = "grpc:load-fail-refused";
    let eng = spawn_reg(name);

    let (st, body) = response_parts(
        fault_load_fail(Path(name.into()), Query(query(&[("status", "503")]))).await,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(eng.fault_status().load_fail_status, 503);

    let (st, body) = response_parts(
        fault_load_fail(Path(name.into()), Query(query(&[("status", "200")]))).await,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body,
        "status must be 0 or an error status (400-599), got 200"
    );

    let (st, body) = response_parts(
        fault_load_fail(
            Path("grpc:load-fail-unknown".into()),
            Query(query(&[("status", "200")])),
        )
        .await,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");

    let (st, body) = response_parts(apply_in(name, false, |e| e.fault_load_fail(200))).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body,
        "status must be 0 or an error status (400-599), got 200"
    );

    assert_eq!(
        eng.fault_load_fail(200).expect_err("invalid").kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(eng.fault_status().load_fail_status, 503);

    let (st, body) =
        response_parts(fault_load_fail(Path(name.into()), Query(query(&[("status", "0")]))).await)
            .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(eng.fault_status().load_fail_status, 0);
    eng.retire_from_oracle();
}

#[tokio::test]
async fn a_no_op_fail_clears_the_armed_fault() {
    let name = "grpc:fail-cleared";
    let eng = spawn_reg(name);

    let (st, body) =
        response_parts(fault_fail(Path(name.into()), Query(query(&[("status", "503")]))).await)
            .await;
    assert_eq!(st, StatusCode::OK, "{body}");

    let (st, body) = response_parts(
        fault_fail(
            Path(name.into()),
            Query(query(&[("status", "503"), ("count", "0")])),
        )
        .await,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body, "count must be at least 1");
    assert!(eng.fault_status().fail.is_some());

    let bad = RequestFault {
        status: 503,
        stall: Duration::ZERO,
        after_tokens: None,
        finish_error: false,
        error: None,
        scope: FaultScope::Requests(0),
    };
    let (st, body) =
        response_parts(apply_in(name, false, |e| e.fault_fail(Some(bad.clone())))).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body, "count must be at least 1");
    assert!(eng.fault_status().fail.is_some());

    for pairs in [
        &[][..],
        &[("status", "0")],
        &[("stall_ms", "0")],
        &[("status", "0"), ("count", "0")],
        &[("status", "0"), ("count", "1"), ("secs", "1")],
    ] {
        let (st, body) =
            response_parts(fault_fail(Path(name.into()), Query(query(&[("status", "503")]))).await)
                .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        assert!(eng.fault_status().fail.is_some());

        let (st, body) =
            response_parts(fault_fail(Path(name.into()), Query(query(pairs))).await).await;
        assert_eq!(st, StatusCode::OK, "{pairs:?}: {body}");
        assert!(
            eng.fault_status().fail.is_none() && eng.inject().is_none(),
            "{pairs:?}"
        );
    }
    eng.retire_from_oracle();
}

#[tokio::test]
async fn restart_publisher_racing_a_concurrent_retire_answers_only_well_formed_200_or_503() {
    let singles: Vec<Engine> = (0..64)
        .map(|i| spawn_reg(&format!("zmq:race-one-{i}")))
        .collect();
    let pair_start = Arc::new(Barrier::new(2));
    let (t_singles, t_pair) = (singles.clone(), Arc::clone(&pair_start));
    let retiree = std::thread::spawn(move || {
        for rank in &t_singles {
            t_pair.wait();
            rank.retire_from_oracle();
        }
    });
    let mut unexpected = Vec::new();
    for rank in &singles {
        pair_start.wait();
        let (status, body) = restart(rank.name()).await;
        match status {
            StatusCode::OK => match serde_json::from_str::<Value>(&body)
                .ok()
                .and_then(|v| v["workers"].as_array().cloned())
            {
                Some(ws)
                    if ws.len() == 1
                        && ws[0]["worker"] == rank.name()
                        && ws[0]["generation"] == 1
                        && gen_of(rank) == 1 => {}
                _ => unexpected.push(format!("{}: bad 200 {body}", rank.name())),
            },
            StatusCode::SERVICE_UNAVAILABLE => {
                if !body.starts_with(&format!("{}: ", rank.name())) || gen_of(rank) != 0 {
                    unexpected.push(format!("{}: bad 503 {body}", rank.name()));
                }
            }
            other => unexpected.push(format!("{}: unexpected {other}: {body}", rank.name())),
        }
    }
    retiree.join().expect("retire thread");
    assert!(unexpected.is_empty(), "{unexpected:?}");
}
