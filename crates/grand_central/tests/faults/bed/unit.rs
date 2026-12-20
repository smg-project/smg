use std::{
    future::{ready, Future},
    io,
    net::TcpListener,
    ops::Range,
    os::unix::process::ExitStatusExt,
    pin::pin,
    process::{Command, ExitStatus, Stdio},
    sync::Arc,
    time::{Duration, Instant, UNIX_EPOCH},
};

use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
};
use mock_worker::drain::WorkerInFlight;
use parking_lot::Mutex;
use smg_grand_central::service::{
    elector::{ElectionSettings, FileLease, LeaseRecord},
    proto,
};
use tokio::{net::TcpListener as Listener, sync::Notify, task::JoinSet, time};

use super::{
    check_exit, gateway_ports, on_free_ports, promotion_after, start_leader, Decisions, Fleet,
    Interval, KillAt, KillAttempt, KillSkip, LeaseRead, Process, Receipt, Receipts, Recovery,
    Replication, Usage, Worker, LOAD_POLL, LOAD_POLL_MS, NUMBERS, PACE, PORT_TAKEN, TERMS_FROM,
};
use crate::{net::loopback, replicas::ROOM};

fn lease_read(value: u64) -> LeaseRead {
    lease_at(10, 10 + value)
}

pub(super) fn lease_at(acquired: u64, renewed: u64) -> LeaseRead {
    let mut record = LeaseRecord::default();
    "leader".clone_into(&mut record.holder);
    record.term = 1;
    record.acquired_at_micros = acquired;
    record.renewed_at_micros = renewed;
    record.duration_ms = 3_000;
    LeaseRead {
        started: time::Instant::now(),
        record,
    }
}

#[test]
fn a_gateway_inherits_neither_proxies_nor_caller_authentication() {
    let dir = tempfile::tempdir().expect("gateway log");
    let mut command = Command::new("env");
    command.env_clear().env("TOKIO_WORKER_THREADS", "4");
    for setting in [
        "HTTP_PROXY",
        "SMG_API_KEY",
        "SMG_TENANT_API_KEYS_FILE",
        "CONTROL_PLANE_API_KEYS",
        "CONTROL_PLANE_API_KEYS_FILE",
        "JWT_ISSUER",
        "JWT_AUDIENCE",
        "JWT_JWKS_URI",
    ] {
        command.env(setting, "test");
    }
    let mut process = Process::spawn(command, &dir.path().join("env.log")).expect("env");
    assert!(process.child.wait().expect("env exits").success());
    assert_eq!(process.tail(), "TOKIO_WORKER_THREADS=4");
}

#[test]
fn both_gateway_ports_stay_reserved_until_the_pair_is_chosen() {
    let (http, metrics, _listeners) = gateway_ports().expect("gateway ports");
    assert_ne!(http, metrics);
    for address in [http, metrics] {
        let result = TcpListener::bind(address);
        assert_eq!(
            result.expect_err("reserved").kind(),
            io::ErrorKind::AddrInUse
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_stalled_startup_probe_still_reports_a_bind_failure_or_the_deadline() {
    let listener = Listener::bind(loopback()).await.expect("a silent listener");
    let address = listener.local_addr().expect("the taken port");
    let dir = tempfile::tempdir().expect("gateway log");
    for (path, exited, remaining) in [("/readiness", true, ROOM), ("/workers", false, PACE * 3)] {
        let log = dir.path().join(path.trim_start_matches('/'));
        let child = Command::new("cat")
            .stdin(Stdio::piped())
            .spawn()
            .expect("a child waiting on stdin");
        let mut process = Process { child, log };
        if exited {
            std::fs::write(&process.log, PORT_TAKEN).expect("the bind error");
            process.child.wait().expect("child exits on EOF");
        }
        let deadline = time::Instant::now() + remaining;
        let probe = process.until(address, path, deadline, |_, _| true);
        let error = time::timeout(PACE * 4, probe)
            .await
            .expect("a silent peer cannot hide an exit or consume a new budget")
            .expect_err("no response");
        assert_eq!(error.contains("not ready"), !exited, "{error}");
        assert_eq!(time::Instant::now() < deadline, exited);
        let mut first = Some(error);
        let started = on_free_ports(|| ready(first.take().map_or(Ok(()), Err))).await;
        assert_eq!(started.is_ok(), exited, "only a bind failure retries");
    }
}

#[test]
fn only_a_conflict_on_the_pairs_port_retries_controller_startup() {
    let taken = "listener replication on 127.0.0.1:PORT: Address already in use (os error 98)";
    let other = "listener gateway on 127.0.0.1:PORT: Address already in use (os error 98)";
    for (mut failures, mut probe, attempts, succeeds) in [
        (vec![taken], Ok(true), 2, true),
        (vec![], Ok(false), 2, true),
        (vec![taken; NUMBERS], Ok(true), NUMBERS, false),
        (vec![], Err(io::ErrorKind::PermissionDenied), 1, false),
        (vec!["controller exited at its start"], Ok(true), 1, false),
        (vec!["controller bound nothing in 30s"], Ok(true), 1, false),
        (vec![other], Ok(true), 1, false),
    ] {
        let mut starts = 0;
        let result = start_leader(
            |port| {
                starts += 1;
                match failures.pop() {
                    Some(error) => Err(error.replace("PORT", &port.to_string())),
                    None => Ok(()),
                }
            },
            |_| std::mem::replace(&mut probe, Ok(true)).map_err(io::Error::from),
        );
        assert_eq!((starts, result.is_ok()), (attempts, succeeds), "{result:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_late_wakeup_counts_in_both_the_worker_report_and_the_receipt() {
    use std::task::{Context, Waker};

    let worker = Arc::new(Worker {
        number: 0,
        hold: Duration::from_millis(400),
        running: WorkerInFlight::default(),
        requests: Arc::default(),
        log: tempfile::tempfile().expect("worker log"),
    });
    let mut headers = HeaderMap::new();
    headers.insert("x-request-id", "17".parse().expect("an id"));
    let mut request = pin!(Worker::chat(
        State(Arc::clone(&worker)),
        headers,
        Bytes::new()
    ));
    assert!(request
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
        .is_pending());
    time::timeout(PACE, worker.requests.arrived.notified())
        .await
        .expect("guard entry must wake the observer");
    let elapsed = Duration::from_millis(410);
    time::advance(elapsed).await;
    assert_eq!(worker.loads().0["loads"][0]["num_running_reqs"], 1);
    assert_eq!(request.await.status(), StatusCode::OK);
    assert_eq!(worker.loads().0["loads"][0]["num_running_reqs"], 0);
    let recorded = worker.requests.rows.lock();
    let request = &recorded[0];
    assert_eq!(request.id, 17);
    assert_eq!(request.left, Some(request.entered + elapsed));
}

pub(super) fn receipt((id, entered): (usize, Instant)) -> Receipt {
    Receipt {
        worker: 0,
        id,
        entered,
        left: Some(entered + Duration::from_millis(400)),
        pick: Ok(None),
    }
}

pub(super) fn received(url: &str, arrivals: impl IntoIterator<Item = (usize, Instant)>) -> Fleet {
    let mut requests: Vec<_> = arrivals.into_iter().map(receipt).collect();
    requests.sort_by_key(|row| row.entered);
    Fleet {
        urls: vec![url.to_owned()],
        requests: Arc::new(Receipts {
            rows: Mutex::new(requests),
            arrived: Notify::new(),
        }),
        servers: JoinSet::new(),
    }
}

#[tokio::test(start_paused = true)]
async fn a_kill_waits_for_a_request_that_a_worker_took_in_less_than_the_given_age() {
    use std::task::{Context, Waker};

    fn is_over(wait: std::pin::Pin<&mut impl Future<Output = ()>>) -> bool {
        wait.poll(&mut Context::from_waker(Waker::noop()))
            .is_ready()
    }

    let url = "http://worker";
    let fresh = Duration::from_millis(200);
    for (age, held, goes) in [
        (0, true, true),
        (199, true, true),
        (200, true, false),
        (0, false, false),
    ] {
        let fleet = received(url, [(0, time::Instant::now().into_std())]);
        if held {
            fleet.requests.rows.lock()[0].left = None;
        }
        time::advance(Duration::from_millis(age)).await;
        let mut wait = pin!(fleet.busy_within(fresh));
        assert_eq!(is_over(wait.as_mut()), goes, "{age} ms old, held {held}");
        if !goes {
            let mut arrival = receipt((1, time::Instant::now().into_std()));
            arrival.left = None;
            fleet.requests.rows.lock().push(arrival);
            fleet.requests.arrived.notify_one();
            assert!(is_over(wait.as_mut()), "an arrival ends the wait");
        }
    }
    let start = time::Instant::now().into_std();
    let behind_done = received(url, [(0, start), (1, start + Duration::from_millis(10))]);
    behind_done.requests.rows.lock()[0].left = None;
    time::advance(Duration::from_millis(100)).await;
    assert!(
        is_over(pin!(behind_done.busy_within(fresh))),
        "an earlier in-flight request still counts"
    );
    let idle = received(url, []);
    assert!(!is_over(pin!(idle.busy_within(fresh))), "no request yet");
}

#[tokio::test(start_paused = true)]
async fn receipts_keep_their_explanations_through_history_rollover_and_drain() {
    use std::cell::Cell;

    let url = "http://worker";
    let killed = time::Instant::now().into_std();
    let led = killed + PACE;
    for batch in [1, 1_024] {
        let fleet = received(url, [(0, led), (2, led), (1, led)]);
        fleet.requests.rows.lock()[0].left = None;
        let oldest = Cell::new(0);
        let read = Notify::new();
        let picked = async |_, id: usize, _| {
            if id == 0 {
                fleet.requests.rows.lock()[0].left = Some(led + PACE);
            }
            if id == 2 + batch {
                read.notify_one();
            }
            Ok((id >= oldest.get()).then_some(UNIX_EPOCH + PACE))
        };
        let drain = async {
            oldest.set(3);
            let rows = (3..3 + batch).map(|id| receipt((id, led)));
            fleet.requests.rows.lock().extend(rows);
            fleet.requests.arrived.notify_one();
            read.notified().await;
            oldest.set(3 + batch);
            fleet.requests.rows.lock().push(receipt((3 + batch, led)));
            Ok(())
        };
        let observe = fleet.observe(
            killed..led,
            UNIX_EPOCH,
            [loopback(); 2],
            async |_, _, _: &str| Ok(None),
            picked,
            drain,
        );
        let (first, ()) = time::timeout(ROOM, observe)
            .await
            .expect("the observer keeps reading during drain")
            .expect("both gateways recovered");
        let routes = (0..batch + 4)
            .map(|id| (id, (loopback(), url, led..=led)))
            .collect();
        let empty = Decisions::default();
        let mut recovery = first.map(|at| Recovery::new(at, empty, empty));
        fleet
            .usage(routes, killed, UNIX_EPOCH, killed..led, &mut recovery)
            .expect("an expired decision was captured at receipt");
        let count: u64 = recovery.iter().map(|result| result.after().0).sum();
        assert_eq!(usize::try_from(count), Ok(batch + 4));
    }
}

fn measured(
    requests: &[(usize, u64, u64, bool)],
    window: Range<u64>,
    limit: usize,
) -> Result<(usize, usize), String> {
    let origin = time::Instant::now().into_std();
    let at = |ms| origin + Duration::from_millis(ms);
    let intervals = requests
        .iter()
        .map(|&(worker, start, end, local)| Interval {
            worker,
            entered: at(start),
            left: at(end),
            local,
        })
        .collect();
    Usage {
        killed: at(window.start),
        workers: 2,
        intervals,
    }
    .peaks(at(window.start)..at(window.end), limit)
}

#[tokio::test(start_paused = true)]
async fn an_excess_dates_the_first_overlap_from_the_kill() {
    let killed = time::Instant::now().into_std();
    let step = Duration::from_millis(10);
    let end = killed + step * 2;
    for (entered, offset) in [
        (killed - step, "-10ms"),
        (killed, "+0ns"),
        (killed + step, "+10ms"),
    ] {
        let usage = Usage {
            killed,
            workers: 1,
            intervals: vec![Interval {
                worker: 0,
                entered,
                left: end,
                local: false,
            }],
        };
        let excess = usage.peaks(killed - step..end, 0).expect_err("over limit");
        assert!(
            excess.contains(&format!("signal{offset}")) && !excess.contains("SIGKILL"),
            "{excess}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_request_counts_until_its_worker_finishes_it() {
    for (end, fifth, peak) in [(410, 401, 5), (401, 401, 4), (400, 401, 4)] {
        let requests = [
            (0, 0, end, false),
            (0, 10, 420, false),
            (0, 20, 430, false),
            (0, 30, 440, false),
            (0, fifth, 810, false),
            (1, 350, 760, false),
        ];
        assert_eq!(
            measured(&requests, 400..500, 5),
            Ok((peak, peak + 1)),
            "first ends at {end}, fifth starts at {fifth}"
        );
        assert_eq!(measured(&requests, 400..500, 4).is_ok(), peak <= 4);
    }
}

#[tokio::test(start_paused = true)]
async fn only_a_local_request_still_on_that_worker_can_explain_an_excess() {
    for (worker, start, end, fifth_by_controller, allowed) in [
        (1, 200, 610, true, false),
        (0, 0, 400, true, false),
        (0, 0, 401, true, false),
        (0, 810, 1_210, true, false),
        (0, 200, 610, true, false),
        (0, 200, 610, false, true),
    ] {
        let mut requests = vec![
            (0, 300, 700, false),
            (0, 320, 720, false),
            (0, 340, 740, false),
            (0, 360, 760, false),
            (worker, start, end, true),
        ];
        if fifth_by_controller {
            requests.push((0, 401, 801, false));
        }
        assert_eq!(
            measured(&requests, 100..1_300, 4).is_ok(),
            allowed,
            "local request on {worker} from {start} to {end}"
        );
    }
}

#[test]
fn every_drained_local_selection_needs_one_known_reason() {
    let reasons = |reason, n| {
        format!("smg_policy_placed_without_controller_total{{reason=\"{reason}\"}} {n}\n")
    };
    let first = Decisions::default();
    for (local, recorded, expected) in [
        (0, String::new(), true),
        (
            0,
            "smg_policy_placed_without_controller_total 1".to_owned(),
            false,
        ),
        (0, reasons("unknown", 0), false),
        (1, String::new(), false),
        (1, reasons("unknown", 1), false),
        (
            1,
            "smg_policy_placed_without_controller_total{other_reason=\"unsent\"} 1".to_owned(),
            false,
        ),
        (
            1,
            "smg_policy_placed_without_controller_total{} 1".to_owned(),
            false,
        ),
        (1, reasons("unsent", 2), false),
        (2, reasons("no-target-held", 1), false),
        (
            2,
            reasons("no-target-held", 1) + &reasons("unsent", 1),
            true,
        ),
        (2, reasons("past-deadline", 1) + &reasons("busy", 1), false),
    ] {
        let page = format!("smg_worker_selection_total{{policy=\"default\"}} {local}\n{recorded}");
        let held = Decisions::from_metrics(&page)
            .is_ok_and(|drained| first.held(drained, 0, Replication::Off));
        assert_eq!(held, expected, "{page}");
    }
}

#[test]
fn a_gateway_holds_retryable_requests_through_its_first_controller_placement() {
    let sample = |local: u64, reason: &str, sent: u64| {
        Decisions::from_metrics(&format!(
            r#"smg_worker_selection_total{{model="m",policy="default"}} {local}
smg_policy_placed_without_controller_total{{reason="{reason}"}} {sent}"#
        ))
        .expect("a metrics page")
    };
    for replication in [Replication::Copying, Replication::Off, Replication::Refused] {
        for (reason, retry) in [
            ("busy", true),
            ("no-session", true),
            ("late", true),
            ("no-credit", true),
            ("in-flight", true),
            ("no-target-held", false),
            ("past-deadline", false),
            ("not-asked", false),
            ("unsent", false),
        ] {
            let before = sample(2, reason, 2);
            let allowed = !retry && replication != Replication::Copying;
            for (baseline, during, drained, expected) in [
                (before, 0, before, true),
                (before, 1, sample(3, reason, 3), allowed),
                (before, 0, sample(3, reason, 3), !retry),
                (sample(3, reason, 2), 0, sample(3, reason, 3), !retry),
                (before, 0, sample(3, reason, 2), false),
                (before, 1, sample(3, reason, 4), false),
            ] {
                assert_eq!(
                    baseline.held(drained, during, replication),
                    expected,
                    "{replication:?}, {reason}, before {baseline:?}, during {during}, drained {drained:?}"
                );
            }
        }
    }
}

#[test]
fn the_promoted_term_dates_the_take_across_midnight() {
    let killed = UNIX_EPOCH + Duration::from_secs(86_399);
    let log = r#"{"timestamp":"1970-01-01T23:59:59Z","fields":{"message":"leading","term":1,"took_unsynced":true}}
{"timestamp":"1970-01-02T00:00:01Z","fields":{"message":"following","term":2,"took_unsynced":true}}
{"timestamp":"1970-01-02T00:00:02.998000Z","fields":{"message":"leading","term":2,"took_unsynced":false}}
{"timestamp":"1970-01-02T00:00:05.000001Z","fields":{"message":"leading","term":3,"took_unsynced":true}}"#;
    for (term, micros, unsynced) in [(2, 3_998_000, false), (3, 6_000_001, true)] {
        let observed = promotion_after(log, term, killed);
        assert_eq!(observed, Some((Duration::from_micros(micros), unsynced)));
    }
}

#[test]
fn a_promotion_needs_a_time_after_the_kill_and_a_sync_state() {
    let log = r#"{"fields":{"message":"leading","term":2,"took_unsynced":false}}
{"timestamp":"bad","fields":{"message":"leading","term":3,"took_unsynced":true}}
{"timestamp":"1970-01-01T00:00:05Z","fields":{"message":"leading","term":4}}
{"timestamp":"1970-01-01T00:00:00Z","fields":{"message":"leading","term":5,"took_unsynced":false}}"#;
    let killed = UNIX_EPOCH + Duration::from_secs(1);
    for term in 1..=5 {
        assert_eq!(promotion_after(log, term, killed), None, "term {term}");
    }
}

#[test]
fn only_sigkill_with_the_same_lease_counts_as_the_fault() {
    for (exit, lease, valid) in [
        (9, 1, true),
        (9, 2, false),
        (0, 1, false),
        (1 << 8, 1, false),
        (137 << 8, 1, false),
        (15, 1, false),
    ] {
        let status = ExitStatus::from_raw(exit);
        let result = check_exit(status, &lease_read(1).record, &lease_read(lease).record);
        assert_eq!(result.is_ok(), valid, "{status}, lease {lease}");
    }
}

#[test]
fn a_lease_alone_cannot_prove_the_leader_survived_drain() {
    let mut lease = lease_read(1);
    "standby@127.0.0.2:9000".clone_into(&mut lease.record.holder);
    lease.record.term = 2;
    assert!(lease.confirm(None).is_err());
    for (id, address, term, leads, valid) in [
        ("standby", "127.0.0.2:9000", 2, true, true),
        ("standby", "127.0.0.2:9000", 2, false, false),
        ("standby", "127.0.0.2:9000", 1, true, false),
        ("standby", "127.0.0.2:9000", 3, true, false),
        ("other", "127.0.0.2:9000", 2, true, false),
        ("standby", "127.0.0.1:9000", 2, true, false),
    ] {
        let mut info = proto::LeaderInfo::default();
        id.clone_into(&mut info.controller_id);
        address.clone_into(&mut info.address);
        info.term = term;
        info.is_leader = leads;
        assert_eq!(lease.confirm(Some(&info)).is_ok(), valid, "{info:?}");
    }
}

#[test]
fn the_lease_file_must_match_the_leader_rpc_on_both_sides_of_the_kill() {
    let dir = tempfile::tempdir().expect("lease directory");
    let mut file = FileLease::new(dir.path().join("lease"));
    assert!(LeaseRead::agreed(&mut file, "leader", 1).is_err());
    let initial = lease_read(1);
    let killed = UNIX_EPOCH + TERMS_FROM + Duration::from_secs(3);
    for (holder, term, agreed, promoted) in [
        ("leader", 1, true, false),
        ("standby", 1, false, false),
        ("leader", 3, false, false),
        ("", 1, false, false),
        ("standby", 2, false, false),
        ("standby", 3, false, true),
        ("standby", 4, false, true),
    ] {
        let mut record = lease_read(1).record;
        holder.clone_into(&mut record.holder);
        record.term = term;
        std::fs::write(
            file.path(),
            serde_json::to_vec(&record).expect("lease JSON"),
        )
        .expect("a lease file");
        let result = LeaseRead::agreed(&mut file, "leader", 1);
        assert_eq!(result.is_ok(), agreed, "{record:?}");
        let result = initial.promoted(&mut file, "standby", term, killed);
        assert_eq!(result.is_ok(), promoted, "{record:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_kill_requires_both_overload_and_a_renewal_of_the_agreed_lease() {
    for (holder, term, acquired, renewed, busy, expected) in [
        ("leader", 1, 10, 21, true, Ok(true)),
        ("leader", 1, 10, 21, false, Err(())),
        ("leader", 1, 10, 20, true, Ok(false)),
        ("leader", 1, 10, 19, true, Err(())),
        ("standby", 1, 10, 21, true, Err(())),
        ("", 1, 10, 21, true, Err(())),
        ("leader", 3, 10, 21, true, Err(())),
        ("leader", 1, 11, 21, true, Err(())),
    ] {
        let mut last = lease_read(10);
        let read = || {
            let mut sample = lease_read(0);
            holder.clone_into(&mut sample.record.holder);
            sample.record.term = term;
            sample.record.acquired_at_micros = acquired;
            sample.record.renewed_at_micros = renewed;
            Ok(sample)
        };
        let deadline = last.started + ROOM;
        let mut sent = false;
        let overload = ready(busy.then_some(()).ok_or_else(|| "empty queue".to_owned()));
        let wall = ready(UNIX_EPOCH);
        let kill = async {
            sent = true;
            Ok(())
        };
        let result = last
            .try_kill(
                Duration::ZERO,
                deadline,
                read,
                (overload, ready(())),
                wall,
                kill,
            )
            .await;
        assert_eq!(
            result
                .map(|kill| matches!(kill, KillAttempt::Killed(_)))
                .map_err(|_| ()),
            expected,
            "{holder} {term} acquired {acquired} renewed {renewed}"
        );
        assert_eq!(sent, expected == Ok(true));
    }
}

#[tokio::test(start_paused = true)]
async fn a_queue_that_empties_before_a_worker_arrival_aborts_the_kill() {
    use std::cell::Cell;

    for (before, after, expected) in [(1, 0, false), (2, 1, true)] {
        let mut last = lease_read(10);
        let deadline = last.started + ROOM;
        let held = Cell::new(before);
        let overload = async {
            let page = format!(
                "smg_policy_admission_held{{admission=\"gate\"}} {}\n",
                held.get()
            );
            crate::load::held_over_room(&page, "gate").map(|_| ())
        };
        let in_flight = async {
            time::advance(Duration::from_millis(10)).await;
            assert_eq!(held.replace(after), before);
        };
        let mut sent = false;
        let result = last
            .try_kill(
                Duration::ZERO,
                deadline,
                || Ok(lease_read(11)),
                (overload, in_flight),
                ready(UNIX_EPOCH),
                async {
                    sent = true;
                    Ok(())
                },
            )
            .await;
        assert_eq!(
            matches!(result, Ok(KillAttempt::Killed(_))),
            expected,
            "held {before} -> {after}: {result:?}"
        );
        assert_eq!(result.is_err(), !expected, "held {before} -> {after}");
        assert_eq!(sent, expected, "held {before} -> {after}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_late_or_superseded_read_requires_a_new_renewal_before_either_kill() {
    let ms = Duration::from_millis;
    for at in [KillAt::AfterRenewal, KillAt::BeforeRenewal] {
        let mut last = lease_read(0);
        let delay = at.delay(ElectionSettings::default());
        let deadline = last.started + ROOM;
        for (gap, reading, value, confirmed, allowed) in [
            (800, 0, 1, 1, false),
            (1, 0, 1, 1, false),
            (3_500, 0, 2, 2, false),
            (1, 0, 2, 2, false),
            (1, 30, 3, 3, false),
            (1, 0, 4, 4, false),
            (1, 0, 5, 6, false),
            (1, 0, 6, 6, false),
            (2, 1, 7, 7, true),
        ] {
            time::advance(ms(gap)).await;
            let mut next = Some(lease_read(value));
            time::advance(ms(reading)).await;
            let mut sent = false;
            let read = || Ok(next.take().unwrap_or_else(|| lease_read(confirmed)));
            let wall = ready(UNIX_EPOCH);
            let kill = async {
                sent = true;
                Ok(())
            };
            let sample = last
                .try_kill(
                    delay,
                    deadline,
                    read,
                    (ready(Ok(())), ready(())),
                    wall,
                    kill,
                )
                .await
                .expect("the signal fits");
            assert_eq!(sent, allowed, "{at:?}, lease {value}, gap {gap} ms");
            let age = match sample {
                KillAttempt::Killed((_, _, age)) => Some(age),
                KillAttempt::Unchanged | KillAttempt::Skipped(_) => None,
            };
            assert_eq!(age, allowed.then_some(ms(gap + reading) + delay));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn the_lease_reads_and_wakeup_share_one_timing_budget_up_to_the_signal() {
    let ms = Duration::from_millis;
    assert_eq!(LOAD_POLL.as_millis().to_string(), LOAD_POLL_MS);
    for (at, target) in [(KillAt::AfterRenewal, 0), (KillAt::BeforeRenewal, 715)] {
        let delay = at.delay(ElectionSettings::default());
        assert_eq!(delay, ms(target));
        for (gap, late, wait, scrape, wall_us, signal, remaining, expected) in [
            (30, 0, 0, 0, 0, 0, 1_000, Ok(30)),
            (31, 0, 0, 0, 0, 0, 1_000, Err(KillSkip::ReadLate)),
            (5, 25, 0, 0, 0, 0, 1_000, Ok(30)),
            (5, 26, 0, 0, 0, 0, 1_000, Err(KillSkip::ReadLate)),
            (1, 3_500, 0, 0, 0, 0, 5_000, Err(KillSkip::ReadLate)),
            (5, 0, 195, 0, 0, 0, 1_000, Ok(200)),
            (5, 0, 196, 0, 0, 0, 1_000, Err(KillSkip::Idle)),
            (5, 0, 0, 35, 0, 0, 1_000, Ok(40)),
            (5, 0, 0, 36, 0, 0, 1_000, Err(KillSkip::OverloadUnread)),
            (5, 0, 0, 35, 1, 0, 1_000, Err(KillSkip::SampledLate)),
            (5, 0, 195, 35, 0, 0, 1_000, Ok(235)),
            (5, 0, 195, 36, 0, 0, 1_000, Err(KillSkip::OverloadUnread)),
            (1, 0, 0, 0, 0, 19, 1_000, Ok(1)),
            (1, 0, 0, 0, 0, 400, 1_000, Ok(1)),
            (2, 0, 0, 0, 0, 0, 1, Err(KillSkip::ReadLate)),
        ] {
            if delay.is_zero() && late != 0 {
                continue;
            }
            let mut last = lease_read(0);
            let deadline = last.started + ms(remaining);
            time::advance(ms(gap)).await;
            let overload = async {
                if scrape > 0 {
                    time::advance(ms(scrape)).await;
                }
                Ok(())
            };
            let in_flight = async {
                if wait > 0 {
                    time::advance(ms(wait)).await;
                }
            };
            let wall = async {
                if wall_us > 0 {
                    time::advance(Duration::from_micros(wall_us)).await;
                }
                UNIX_EPOCH
            };
            let mut sent = false;
            let kill = async {
                sent = true;
                time::advance(ms(signal)).await;
                Ok(())
            };
            let (result, ()) = tokio::join!(biased;
                last.try_kill(delay, deadline, || Ok(lease_read(1)), (overload, in_flight), wall, kill),
                time::advance(delay + ms(late))
            );
            let attempt = result.expect("a kill, or a wait for another renewal");
            assert_eq!(
                sent,
                expected.is_ok(),
                "{at:?}, gap {gap}, late {late}, wait {wait}, scrape {scrape}, wall_us {wall_us}, signal {signal}, attempt {attempt:?}"
            );
            match (attempt, expected) {
                (KillAttempt::Killed((call, _, age)), Ok(want)) => {
                    assert_eq!(*call.end() - *call.start(), ms(signal));
                    assert_eq!(
                        age,
                        ms(want) + delay,
                        "{at:?}, gap {gap}, late {late}, wait {wait}, scrape {scrape}, signal {signal}"
                    );
                }
                (KillAttempt::Skipped(why), Err(want)) => {
                    assert_eq!(
                        why, want,
                        "{at:?}, gap {gap}, late {late}, wait {wait}, scrape {scrape}, wall_us {wall_us}"
                    );
                }
                (other, want) => panic!(
                    "expected {want:?}, got {other:?} for {at:?}, gap {gap}, late {late}, wait {wait}, scrape {scrape}"
                ),
            }
            // Rows end on a whole millisecond: a timer rounds its deadline up to the next one.
            if wall_us % 1_000 != 0 {
                time::advance(Duration::from_micros(1_000 - (wall_us % 1_000))).await;
            }
        }
    }
}
