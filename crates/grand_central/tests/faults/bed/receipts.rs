use std::{
    collections::HashMap,
    future::{pending, ready},
    net::SocketAddr,
    time::{Duration, Instant, UNIX_EPOCH},
};

use axum::{http::StatusCode, routing::get, Json, Router};
use serde_json::{json, Value};
use smg_grand_central::service::proto::{self, decision::Outcome, explain_request::Key};
use tokio::{net::TcpListener as Listener, task::JoinSet, time};
use tonic::Status;

use super::{
    leader_picks, local_pick, promotion_after, same_fleet,
    unit::{lease_at, receipt, received},
    Decisions, KillAttempt, KillSkip, Recovery, Replication, PACE,
};
use crate::{load::gateway_index, net::loopback, replicas::ROOM};

fn recovery_with_local_sends(first: [Instant; 2], right: u64) -> [Recovery; 2] {
    let empty = Decisions::default();
    let totals = Decisions::from_metrics(&format!(
        "smg_worker_selection_total{{policy=\"default\"}} {right}"
    ))
    .expect("local selections at the second gateway");
    [
        Recovery::new(first[0], empty, empty),
        Recovery::new(first[1], empty, totals),
    ]
}

#[derive(Clone, Copy, Debug)]
enum Explanation {
    Missing,
    Pick(u64, i64),
    Shed,
    Empty,
    Unavailable,
}

#[tokio::test(start_paused = true)]
async fn a_worker_must_be_serving_a_request_across_the_signal() {
    let url = "http://worker";
    let entered = time::Instant::now().into_std();
    for (age, sent, busy) in [
        (0, 1, false),
        (1, 1, true),
        (380, 399, true),
        (380, 400, false),
        (399, 401, false),
        (400, 401, false),
    ] {
        let killed = entered + Duration::from_millis(age);
        let fleet = received(url, [(0, entered)]);
        let routes = HashMap::from([(0, (loopback(), url, entered..=entered))]);
        let mut recovery = recovery_with_local_sends([killed; 2], 0);
        let usage = fleet
            .usage(
                routes,
                killed,
                UNIX_EPOCH,
                killed + PACE..killed + PACE * 2,
                &mut recovery,
            )
            .expect("a pre-exit request");
        let signal = killed..=entered + Duration::from_millis(sent);
        let result = usage.busy_through(signal);
        assert_eq!(result.is_ok(), busy, "signal from +{age} to +{sent} ms");
        if let Err(err) = result {
            assert!(
                err.contains("signal") && !err.contains("SIGKILL"),
                "signal from +{age} to +{sent} ms: {err}"
            );
        }
    }
}

#[test]
fn the_standby_must_keep_the_registered_fleet_through_promotion() {
    use proto::WorkerStatus::{Draining, Failed, NotReady, Pending, Ready, Unspecified};

    let registered = &[1, 2, 3, 4];
    let cases: &[(&[u64], bool, proto::WorkerStatus, bool)] = &[
        (registered, true, Ready, true),
        (&[2, 3, 4, 1], true, Ready, true),
        (&[1, 2, 3], true, Ready, false),
        (&[1, 2, 3, 3], true, Ready, false),
        (&[1, 2, 3, 5], true, Ready, false),
        (&[1, 2, 3, 4, 5], true, Ready, false),
        (registered, false, Ready, false),
        (registered, true, Pending, false),
        (registered, true, Unspecified, false),
        (registered, true, NotReady, false),
        (registered, true, Draining, false),
        (registered, true, Failed, false),
    ];
    for &(ids, last, status, expected) in cases {
        let mut page = proto::WorkerSnapshot::default();
        page.last = last;
        for &id in ids {
            let mut row = proto::WorkerRow::default();
            row.id = id;
            row.status = i32::from(if id == 2 { status } else { Ready });
            page.workers.push(row);
        }
        assert_eq!(
            same_fleet(registered, &page),
            expected,
            "{ids:?}, last={last}, worker 2 {status:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_current_term_receipt_can_precede_the_leading_log() {
    let killed = time::Instant::now().into_std();
    let ms = Duration::from_millis;
    let log = r#"{"timestamp":"1970-01-01T00:00:04.100000Z","fields":{"message":"leading","term":1,"took_unsynced":false}}"#;
    let lease = lease_at(4_000_000, 5_000_000);
    let wall = UNIX_EPOCH + ms(1_000);
    let acquired = lease
        .acquired_after(wall)
        .expect("lease acquired after the signal");
    let (logged, _) = promotion_after(log, 1, wall).expect("leading line");
    assert_eq!((acquired, logged), (ms(3_000), ms(3_100)));
    let url = "http://worker";
    for (arrival, accepted) in [(2_999, false), (3_000, true), (3_050, true), (3_100, true)] {
        let entered = killed + ms(arrival);
        let late = killed + logged + PACE;
        let fleet = received(url, [(0, entered), (2, late), (1, late)]);
        let (first, ()) = fleet
            .observe(
                killed..killed + acquired,
                wall,
                [loopback(); 2],
                async |_, _, _: &str| Ok(None),
                async |_, _, _| Ok(Some(wall + ms(3_000))),
                ready(Ok(())),
            )
            .await
            .expect("both gateways see a confirmed pick");
        assert_eq!(first, [if accepted { entered } else { late }, late]);
        let write = killed + PACE;
        let routes = [0, 1, 2].map(|id| (id, (loopback(), url, write..=write)));
        let mut recovery = recovery_with_local_sends(first, 0);
        let usage = fleet.usage(
            routes.into(),
            killed,
            wall,
            write..killed + acquired,
            &mut recovery,
        );
        assert_eq!(usage.is_ok(), accepted, "receipt after {arrival} ms");
    }
}

#[tokio::test(start_paused = true)]
async fn only_writes_begun_before_exit_can_use_an_old_pick() {
    use Explanation::{Empty, Missing, Pick, Shed, Unavailable};

    let killed = time::Instant::now().into_std();
    let ms = Duration::from_millis;
    let first = killed + ms(3_100);
    for (issued, completed, arrival, pick, counted) in [
        (4, 4, 3, Missing, None),
        (4, 4, 1_000, Missing, Some(0)),
        (4, 6, 1_000, Missing, Some(0)),
        (4, 6, 3_101, Missing, Some(0)),
        (4, 6, 3_101, Pick(99, 3_100), None),
        (4, 6, 3_101, Shed, None),
        (4, 6, 3_101, Empty, None),
        (4, 6, 3_101, Unavailable, None),
        (4, 6, 3_101, Pick(42, 0), None),
        (4, 6, 3_101, Pick(42, 2_999), None),
        (4, 6, 3_101, Pick(42, 3_100), Some(1)),
        (5, 5, 1_000, Missing, None),
        (6, 7, 2_999, Missing, None),
        (6, 7, 3_000, Pick(42, 2_999), None),
        (6, 7, 3_000, Pick(42, 3_000), Some(0)),
        (6, 7, 3_001, Missing, None),
        (5, 5, 3_100, Missing, None),
        (6, 7, 3_101, Pick(99, 3_100), None),
        (6, 7, 3_101, Shed, None),
        (6, 7, 3_101, Pick(42, 3_099), Some(0)),
        (6, 7, 3_101, Pick(42, 3_100), Some(1)),
        (3_100, 3_101, 3_102, Missing, None),
        (3_100, 3_101, 3_102, Pick(99, 3_101), None),
        (3_100, 3_101, 3_102, Pick(42, 3_101), Some(1)),
    ] {
        let mut row = receipt((7, killed + ms(arrival)));
        let write = killed + ms(issued)..=killed + ms(completed);
        let empty = Decisions::default();
        let mut counts = Recovery::new(first, empty, empty);
        let outage = killed + ms(5)..killed + ms(3_000);
        let mut picked = leader_picks(vec![42], async |_| match pick {
            Missing => Err(Status::not_found("no pick")),
            Empty => Ok(proto::DecisionRecord::default()),
            Unavailable => Err(Status::unavailable("no response")),
            Pick(worker, at) => Ok(controller_pick(worker, at * 1_000)),
            Shed => Ok(controller_record(
                Outcome::Shed(proto::Shed::default()),
                3_100_000,
            )),
        });
        row.explain(
            &(killed..outage.end),
            UNIX_EPOCH,
            time::Instant::now() + ROOM,
            async || Ok(None),
            async || picked(loopback(), 7, 0).await,
        )
        .await
        .expect("the lookup completed");
        let result = row.record_interval(write, killed, UNIX_EPOCH, &outage, &mut counts);
        assert_eq!(
            result.ok().map(|_| counts.after().0),
            counted,
            "write {issued}..={completed} ms, arrival {arrival} ms, pick {pick:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_slow_clock_sample_needs_a_fresh_renewal_before_dating_placements() {
    let mut last = lease_at(1, 1);
    let deadline = time::Instant::now() + ROOM;
    for (renewal, pause_us, allowed) in [
        (2, 2_000, false),
        (2, 0, false),
        (3, 2, false),
        (3, 0, false),
        (4, 1, true),
    ] {
        let wall = async {
            time::advance(Duration::from_micros(pause_us)).await;
            UNIX_EPOCH
        };
        let mut sent = false;
        let kill = async {
            sent = true;
            Ok(())
        };
        let sample = last
            .try_kill(
                Duration::ZERO,
                deadline,
                || Ok(lease_at(1, renewal)),
                (ready(Ok(())), ready(())),
                wall,
                kill,
            )
            .await
            .expect("the signal fits the renewal window");
        assert_eq!(sent, allowed, "renewal {renewal}, paused {pause_us} µs");
        match (allowed, pause_us) {
            (true, _) => assert!(matches!(sample, KillAttempt::Killed(_))),
            (false, 0) => assert!(matches!(sample, KillAttempt::Unchanged)),
            (false, _) => assert!(matches!(
                sample,
                KillAttempt::Skipped(KillSkip::SampledLate)
            )),
        }
    }
}

#[tokio::test(start_paused = true)]
async fn every_explained_pick_must_fit_between_the_write_and_worker_entry() {
    let killed = time::Instant::now().into_std();
    let us = Duration::from_micros;
    let outage = killed + PACE..killed + us(3_000_000);
    let entered = killed + us(3_100_000);
    let write = killed + us(3_050_000)..=killed + us(3_050_010);
    for (micros, valid) in [
        (3_049_998, false),
        (3_049_999, true),
        (3_050_000, true),
        (3_050_005, true),
        (3_100_000, true),
        (3_100_001, true),
        (3_100_002, false),
        (3_300_000, false),
    ] {
        for local in [true, false] {
            let mut row = receipt((7, entered));
            let picked = UNIX_EPOCH + us(micros);
            row.explain(
                &(killed..outage.end),
                UNIX_EPOCH,
                time::Instant::now() + ROOM,
                async || Ok(local.then_some(picked)),
                async || Ok((!local).then_some(picked)),
            )
            .await
            .expect("both lookups fit");
            for (first, after) in [(*write.start(), true), (entered + us(1), false)] {
                let empty = Decisions::default();
                let mut counts = Recovery::new(first, empty, empty);
                let result = row.clone().record_interval(
                    write.clone(),
                    killed,
                    UNIX_EPOCH,
                    &outage,
                    &mut counts,
                );
                assert_eq!(result.is_ok(), valid, "local={local}, pick at {micros} us");
                let counted = valid && after;
                assert_eq!(
                    counts.after(),
                    (u64::from(counted && !local), u64::from(counted && local))
                );
                assert_eq!(counts.alone_during(), u64::from(valid && local && !after));
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_pick_dated_past_worker_entry_is_asked_again_and_its_earliest_date_stands() {
    use std::cell::Cell;

    /// A pick's date in µs, a record evicted since, or the reader's error.
    type Answer = Result<Option<u64>, &'static str>;

    let url = "http://worker";
    let killed = time::Instant::now().into_std();
    let us = Duration::from_micros;
    let acquired = killed + us(3_000_000);
    let entered = killed + us(3_100_000);
    let next = entered + PACE;
    let write = killed + us(3_050_000);
    let late: Answer = Ok(Some(3_101_800));
    let rows: &[(&[Answer], usize, bool)] = &[
        (&[Ok(Some(3_100_000))], 1, true),
        (&[Ok(Some(3_100_001))], 1, true),
        (&[late, Ok(Some(3_099_800))], 2, true),
        (&[late, Ok(None), Ok(Some(3_099_800))], 3, true),
        (
            &[late, Err("a pick for worker 99"), Ok(Some(3_099_800))],
            2,
            false,
        ),
        (&[late, Err("unavailable"), Ok(Some(3_099_800))], 2, false),
        (&[late, Ok(Some(3_102_500)), Ok(Some(3_100_001))], 3, true),
        (&[late, Ok(Some(3_100_900)), Ok(Some(3_100_002))], 3, false),
        (&[Ok(Some(3_049_998))], 1, false),
    ];
    for &(answers, asks, valid) in rows {
        for local in [true, false] {
            let fleet = received(url, [(7, entered), (0, next), (1, next)]);
            let asked = Cell::new(0);
            let answer = || {
                let n = asked.get();
                asked.set(n + 1);
                answers[n.min(answers.len() - 1)]
                    .map(|at| at.map(|micros| UNIX_EPOCH + us(micros)))
                    .map_err(str::to_owned)
            };
            let gateway = async |_, id: usize, _: &str| {
                if local && id == 7 {
                    answer()
                } else {
                    Ok(None)
                }
            };
            let controller = async |_, id: usize, _| match id {
                7 => answer(),
                _ => Ok(Some(UNIX_EPOCH + (next - killed))),
            };
            let (first, ()) = fleet
                .observe(
                    killed..acquired,
                    UNIX_EPOCH,
                    [loopback(); 2],
                    gateway,
                    controller,
                    ready(Ok(())),
                )
                .await
                .expect("both gateways see a confirmed pick");
            let routes = [0, 1, 7].map(|id| (id, (loopback(), url, write..=write)));
            let mut recovery = recovery_with_local_sends(first, u64::from(local));
            let result = fleet.usage(
                routes.into(),
                killed,
                UNIX_EPOCH,
                killed + PACE..acquired,
                &mut recovery,
            );
            assert_eq!(
                (asked.get(), result.is_ok()),
                (asks, valid),
                "local={local}, answers {answers:?}: {:?}",
                result.err()
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_conflict_cannot_date_recovery_or_hide_behind_an_old_write() {
    let url = "http://worker";
    let killed = time::Instant::now().into_std();
    let promoted = killed + PACE;
    let next = promoted + PACE;
    for local in [false, true] {
        let fleet = received(url, [(7, promoted), (0, next), (1, next)]);
        let gateway =
            async |_, id: usize, _: &str| Ok((local && id == 7).then_some(UNIX_EPOCH + PACE));
        let controller = leader_picks(vec![42], async |ask| {
            let target = if explained_id(&ask) == Some(7) {
                99
            } else {
                42
            };
            Ok(controller_pick(target, 10_000))
        });
        let (first, ()) = fleet
            .observe(
                killed..promoted,
                UNIX_EPOCH,
                [loopback(); 2],
                gateway,
                controller,
                ready(Ok(())),
            )
            .await
            .expect("keep the evidence until the run can report its counts");
        assert_eq!(first, [next; 2]);
        let routes = [0, 1, 7].map(|id| (id, (loopback(), url, killed..=killed)));
        let mut recovery = recovery_with_local_sends(first, u64::from(local));
        let result = fleet.usage(
            routes.into(),
            killed,
            UNIX_EPOCH,
            killed + PACE / 2..promoted,
            &mut recovery,
        );
        assert_eq!(result.is_ok(), local);
        if let Err(error) = result {
            assert!(
                error.contains("request 7") && error.contains("99"),
                "{error}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn both_explanations_share_the_placement_deadline() {
    let now = time::Instant::now();
    let row = receipt((7, now.into_std()));
    let mut started = false;
    let expired = row.lookup("gateway", now - PACE, async {
        started = true;
        Ok(None)
    });
    assert!(expired.await.is_err());
    assert!(!started, "an expired lookup should not start");

    for (source, replies_late) in [
        ("gateway", false),
        ("controller", false),
        ("gateway", true),
        ("controller", true),
    ] {
        let start = time::Instant::now();
        let at = start.into_std();
        let fleet = received("http://worker", [(0, at), (7, at)]);
        let late = PACE / 2;
        let local = async |_, id: usize, _: &str| {
            if id == 0 {
                time::advance(PACE).await;
            } else if source == "gateway" {
                if !replies_late {
                    return pending().await;
                }
                time::advance(ROOM - PACE + late).await;
            } else {
                time::advance(ROOM - PACE * 2).await;
            }
            Ok(None)
        };
        let picked = async |_, id: usize, _| {
            if id == 7 && source == "controller" {
                if !replies_late {
                    return pending().await;
                }
                time::advance(PACE + late).await;
            }
            Ok(Some(UNIX_EPOCH + PACE))
        };
        let first = fleet.observe(
            at..at,
            UNIX_EPOCH,
            [loopback(); 2],
            local,
            picked,
            ready(Ok(())),
        );
        let error = time::timeout(ROOM + PACE, first)
            .await
            .expect("a lookup cannot extend the placement deadline")
            .expect_err("no explanation in time");
        assert!(
            error.contains("request 7") && error.contains(source),
            "{error}"
        );
        assert_eq!(
            start.elapsed(),
            if replies_late { ROOM + late } else { ROOM }
        );
    }
}

fn pick_at(target: &str, at: &str) -> Value {
    json!({
        "at_unix_micros": at,
        "decision": {"pick": {"targets": [{"url": target}]}}
    })
}

fn explained_id(ask: &proto::ExplainRequest) -> Option<usize> {
    let Key::RequestId(key) = ask.key.as_ref()? else {
        return None;
    };
    std::str::from_utf8(key).ok()?.parse().ok()
}

fn controller_pick(worker: u64, micros: i64) -> proto::DecisionRecord {
    let mut target = proto::Target::default();
    target.id = worker;
    let mut pick = proto::Pick::default();
    pick.targets.push(target);
    controller_record(Outcome::Pick(pick), micros)
}

fn controller_record(outcome: Outcome, micros: i64) -> proto::DecisionRecord {
    let mut decision = proto::Decision::default();
    decision.outcome = Some(outcome);
    let mut record = proto::DecisionRecord::default();
    record.decision = Some(decision);
    record.at_unix_micros = micros;
    record
}

#[tokio::test(start_paused = true)]
async fn only_a_receipt_explained_by_the_promoted_leader_dates_recovery() {
    let url = "http://worker";
    let gateways = [1, 2].map(|port| SocketAddr::from(([127, 0, 0, 1], port)));
    let promoted = time::Instant::now().into_std();
    for (old, first) in [(0, 2), (1, 3), (3, 4), (4, 3)] {
        let arrivals = [(1, 0), (2, old), (3, 1), (5, 2), (7, 3), (4, first), (6, 5)];
        let fleet = received(
            url,
            arrivals.map(|(id, step)| (id, promoted + PACE * step - PACE)),
        );
        let local = async |gateway, id, worker: &str| {
            assert_eq!(gateway, gateways[gateway_index(id)]);
            assert_eq!(worker, url);
            Ok(matches!(id, 3 | 5).then_some(UNIX_EPOCH + PACE))
        };
        let explain = async |ask: proto::ExplainRequest| {
            let id = explained_id(&ask).expect("numeric request ID");
            assert_eq!(
                ask.gateway_id,
                format!("faults-{}", gateways[id % 2].port())
            );
            assert_ne!(id, 1, "the worker received this request before promotion");
            if id == 2 {
                return Err(Status::not_found("old leader"));
            }
            assert!(!matches!(id, 3 | 5), "the gateway dispatched locally");
            Ok(controller_pick(42, 1))
        };
        let actual = fleet
            .observe(
                promoted - PACE..promoted,
                UNIX_EPOCH,
                gateways,
                local,
                leader_picks(vec![42], explain),
                ready(Ok(())),
            )
            .await;
        assert_eq!(
            actual,
            Ok(([promoted + PACE * (first - 1), promoted + PACE * 2], ())),
            "old pick at step {old}, first new pick at {first}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_local_send_needs_the_gateways_pick_for_that_request_and_worker() {
    let url = "http://127.0.0.1:9010";
    let missing = json!({"code": "DECISION_NOT_KEPT"});
    let sent = time::Instant::now().into_std();
    let signal = sent + Duration::from_secs(1);
    let killed = UNIX_EPOCH + Duration::from_secs(1);
    let promoted = signal + Duration::from_secs(3);
    let arrival = promoted + Duration::from_millis(1);
    for (named, status, record, count, expected) in [
        (url, StatusCode::OK, pick_at(url, "999999"), 1, Some(false)),
        (url, StatusCode::OK, pick_at(url, "1000000"), 1, None),
        (url, StatusCode::OK, pick_at(url, "3999999"), 2, None),
        (url, StatusCode::OK, pick_at(url, "4000000"), 2, Some(true)),
        (url, StatusCode::OK, pick_at(url, "4000000"), 1, None),
        (url, StatusCode::OK, pick_at(url, "bad"), 2, None),
        (url, StatusCode::NOT_FOUND, missing.clone(), 1, Some(false)),
        (url, StatusCode::NOT_FOUND, missing, 2, None),
        (
            url,
            StatusCode::NOT_FOUND,
            json!({"code": "EXPLAIN_SAMPLE_OFF"}),
            1,
            None,
        ),
        ("other", StatusCode::OK, pick_at(url, "4000001"), 2, None),
        (url, StatusCode::OK, pick_at("other", "4000001"), 2, None),
        (
            url,
            StatusCode::OK,
            json!({"decision": {"shed": {}}}),
            2,
            None,
        ),
    ] {
        let explain = get(move || async move { (status, Json(record)) });
        let router = Router::new().route("/policy/explain/7", explain).route(
            "/policy/explain/9",
            get(move || async move { Json(pick_at(url, "4000002")) }),
        );
        let mut servers = JoinSet::new();
        let listener = Listener::bind(loopback()).await.expect("the gateway port");
        let gateway = listener.local_addr().expect("the gateway");
        servers.spawn(async move { axum::serve(listener, router).await });
        let second = arrival + PACE;
        let recovered = second + PACE;
        let fleet = received(
            url,
            [(9, arrival), (7, second), (0, recovered), (1, recovered)],
        );
        let routes = HashMap::from([
            (7, (gateway, named, sent..=sent)),
            (9, (gateway, url, signal..=signal)),
            (0, (gateway, url, promoted..=promoted)),
            (1, (gateway, url, promoted..=promoted)),
        ]);
        let seven = local_pick(gateway, 7, url).await;
        let nine = local_pick(gateway, 9, url).await;
        let local = async |_, id: usize, _: &str| match id {
            7 => seven.clone(),
            9 => nine.clone(),
            _ => Ok(None),
        };
        let picked =
            async |_, id: usize, _| Ok((id < 2).then_some(killed + Duration::from_secs(3)));
        let result = fleet
            .observe(
                signal..promoted,
                killed,
                [gateway; 2],
                local,
                picked,
                ready(Ok(())),
            )
            .await
            .and_then(|(first, ())| {
                let mut recovery = recovery_with_local_sends(first, count);
                fleet.usage(routes, signal, killed, signal..promoted, &mut recovery)
            })
            .map(|usage| {
                assert_eq!(usage.peaks(arrival..second, 0), Ok((1, 1)));
                usage.peaks(second..recovered, 0).is_ok()
            });
        assert_eq!(result.ok(), expected, "request 7 named {named}, {status}");
    }
}

#[tokio::test(start_paused = true)]
async fn both_gateways_count_decisions_at_recovery_even_when_receipts_and_scrapes_lag() {
    let killed = time::Instant::now().into_std();
    let at = |ms| killed + Duration::from_millis(ms);
    let url = "http://worker";
    for (placed, [left, right], after) in [
        (4, [10, 10], [0, 0]),
        (5, [5, 7], [1, 0]),
        (5, [10, 10], [1, 0]),
        (6, [10, 10], [1, 0]),
        (7, [7, 7], [1, 1]),
        (7, [10, 10], [1, 1]),
        (9, [10, 10], [1, 1]),
    ] {
        let gateways = [1, 2].map(|port| SocketAddr::from(([127, 0, 0, 1], port)));
        let local = async |_, id: usize, _: &str| {
            Ok((id < 2).then_some(UNIX_EPOCH + Duration::from_millis(placed)))
        };
        let arrivals = [12, 12, 5, 7, left, right, 9, 9, 11, 11, 12, 12].map(at);
        let fleet = received(url, arrivals.into_iter().enumerate());
        let routes = (0..arrivals.len())
            .map(|id| {
                let sent = match id {
                    0..=5 => at(1),
                    6..=9 => killed,
                    _ => at(8),
                };
                (id, (gateways[gateway_index(id)], url, sent..=sent))
            })
            .collect();
        // 4 and 5 started after exit. Only 8 and 9 of the older requests were reissued.
        let picked = leader_picks(vec![42], async |ask| {
            let ms = match explained_id(&ask).expect("numeric request ID") {
                2 => 4,
                3 => 6,
                4 | 5 | 8 | 9 => placed,
                6 | 7 => return Err(Status::not_found("old leader")),
                10 | 11 => 8,
                _ => return Err(Status::invalid_argument("a local decision")),
            };
            Ok(controller_pick(
                42,
                i64::try_from(ms).expect("milliseconds") * 1_000,
            ))
        });
        let (first, ()) = fleet
            .observe(
                killed..at(3),
                UNIX_EPOCH,
                gateways,
                local,
                picked,
                ready(Ok(())),
            )
            .await
            .expect("a new placement for each gateway");
        assert_eq!(first, [at(5), at(7)]);
        let final_counts = Decisions::from_metrics(
            "smg_worker_selection_total{policy=\"controller\"} 5\n\
             smg_worker_selection_total{policy=\"default\"} 1\n\
             smg_policy_placed_without_controller_total{reason=\"no-target-held\"} 1",
        )
        .expect("drained gateway");
        let mut recovery =
            first.map(|entry| Recovery::new(entry, Decisions::default(), final_counts));
        fleet
            .usage(routes, killed, UNIX_EPOCH, at(1)..at(3), &mut recovery)
            .expect("all placements match");
        for (counts, local) in recovery.iter().zip(after) {
            assert_eq!(
                counts.after(),
                (1 + 2 * local, local),
                "picks at +{placed} ms, receipts at +{left} and +{right} ms"
            );
            assert_eq!(counts.alone_during(), 1 - local);
            assert_eq!(counts.held(Replication::Copying), local == 1);
            assert!(counts.held(Replication::Off));
            assert!(counts.held(Replication::Refused));
        }
    }
}
