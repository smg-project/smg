use smg_grand_central::service::proto::{
    worker_event::Event, HealthPolicy, Replaced, Snapshot, StatusChanged, WorkerEvent, WorkerRow,
    WorkerStatus,
};

use super::*;

fn row(id: u64, status: WorkerStatus) -> WorkerRow {
    let mut row = WorkerRow::default();
    row.id = id;
    row.revision = 1;
    row.status = status as i32;
    row.wire = WireMode::Grpc as i32;
    row.role = Role::Single as i32;
    row.runtime = "sglang".to_owned();
    row.models = vec!["m1".to_owned()];
    row.url = "grpc://127.0.0.1:30001".to_owned();
    row
}

fn event(inner: Event) -> WorkerEvent {
    let mut event = WorkerEvent::default();
    event.seq = 7;
    event.membership_epoch = 2;
    event.term = 3;
    event.event = Some(inner);
    event
}

#[test]
fn wait_ready_fails_when_register_event_is_not_ready() {
    let pending = row(0x2a, WorkerStatus::Pending);
    let mut replaced = Replaced::default();
    replaced.old = Some(row(0x11, WorkerStatus::Ready));
    replaced.new = Some(pending.clone());
    let cases = [
        ("registered", event(Event::Registered(pending.clone()))),
        ("relabelled", event(Event::Relabelled(pending.clone()))),
        ("replaced", event(Event::Replaced(replaced))),
    ];

    for (prefix, reply) in cases {
        let mut stderr = Vec::new();
        let err = report_register(&mut stderr, &reply, true).expect_err("pending row must fail");
        let printed = String::from_utf8(stderr).expect("utf8");
        assert!(printed.starts_with(prefix), "{printed}");
        assert!(printed.contains("status=pending"), "{printed}");
        let message = format!("{err:#}");
        assert!(message.contains("000000000000002a"), "{message}");
        assert!(message.contains("status=pending"), "{message}");
        assert!(message.contains("--mode upsert"), "{message}");
    }

    let mut ready_out = Vec::new();
    report_register(
        &mut ready_out,
        &event(Event::Registered(row(0x2a, WorkerStatus::Ready))),
        true,
    )
    .expect("ready row succeeds");
    assert!(String::from_utf8(ready_out)
        .expect("utf8")
        .contains("status=ready"));

    let mut unwaited_out = Vec::new();
    report_register(&mut unwaited_out, &event(Event::Registered(pending)), false)
        .expect("pending row succeeds when wait_ready is false");
}

#[test]
fn truncated_snapshot_fails_with_empty_stdout() {
    let mut snapshot = Snapshot::default();
    snapshot.controller_id = "c1".to_owned();
    snapshot.term = 4;
    snapshot.generation = 2;
    snapshot.workers = vec![row(1, WorkerStatus::Ready)];
    snapshot.truncated = true;

    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let err = write_snapshot(&mut stdout, &mut stderr, &snapshot)
        .expect_err("truncated snapshot must fail");
    assert!(stdout.is_empty(), "partial list must not reach stdout");
    let meta = String::from_utf8(stderr).expect("utf8");
    assert!(meta.contains("workers=1 truncated=true"), "{meta}");
    let message = format!("{err:#}");
    assert!(message.contains("truncated"), "{message}");
    assert!(message.contains("--model"), "{message}");

    snapshot.truncated = false;
    let mut full_out = Vec::new();
    let mut full_err = Vec::new();
    write_snapshot(&mut full_out, &mut full_err, &snapshot).expect("complete snapshot succeeds");
    let rows = String::from_utf8(full_out).expect("utf8");
    assert!(rows.contains("id=0000000000000001"), "{rows}");
}

#[test]
fn unknown_status_and_role_numbers_print_as_raw_integers() {
    assert_eq!(status_name(0), "unspecified");
    assert_eq!(status_name(99), "99");
    assert_eq!(status_name(-1), "-1");
    assert_eq!(role_name(0), "unspecified");
    assert_eq!(role_name(99), "99");
    assert_eq!(role_name(-1), "-1");

    let mut stderr = Vec::new();
    let mut status = StatusChanged::default();
    status.worker_id = 0x10;
    status.old = 99;
    status.new = 100;
    write_event(&mut stderr, &event(Event::Status(status))).expect("format status");
    let text = String::from_utf8(stderr).expect("utf8");
    assert!(text.contains("old=99 new=100"), "{text}");
}

#[test]
fn write_row_prints_health_checks_off_only_when_disabled() {
    let mut disabled = row(1, WorkerStatus::Ready);
    let mut policy = HealthPolicy::default();
    policy.disabled = true;
    disabled.health_policy = Some(policy);

    let mut out = Vec::new();
    write_row(&mut out, &disabled).expect("format row");
    assert!(String::from_utf8(out)
        .expect("utf8")
        .contains("health_checks=off"));

    let mut enabled = row(1, WorkerStatus::Pending);
    enabled.health_policy = Some(HealthPolicy::default());
    let mut out = Vec::new();
    write_row(&mut out, &enabled).expect("format row");
    assert!(!String::from_utf8(out)
        .expect("utf8")
        .contains("health_checks=off"));
}

#[test]
fn register_request_preserves_standing_signals_and_overrides_events_only() {
    let args = |wire, kv_events| RegisterArgs {
        url: "http://127.0.0.1:30001".to_owned(),
        wire,
        role: None,
        models: Vec::new(),
        runtime: None,
        labels: Vec::new(),
        health_checks: Toggle::On,
        kv_events,
        mode: RegisterMode::Upsert,
    };
    let mut standing_http = Signals::default();
    standing_http.events = false;
    standing_http.loads = true;
    standing_http.scrape = true;
    standing_http.scrape_interval_ms = 2_500;
    standing_http.scrape_family = "sglang".to_owned();

    let mut standing_grpc = standing_http.clone();
    standing_grpc.events = true;

    let mut expected_events_off = Signals::default();
    expected_events_off.events = false;
    expected_events_off.loads = true;
    expected_events_off.scrape = true;
    expected_events_off.scrape_interval_ms = 2_500;

    let mut expected_events_on = expected_events_off.clone();
    expected_events_on.events = true;

    let http_same_wire = register_request(args(Some(Wire::Http), None), Some(&standing_http))
        .spec
        .expect("spec");
    assert_eq!(http_same_wire.signals, None);

    let grpc_to_http = register_request(args(Some(Wire::Http), None), Some(&standing_grpc))
        .spec
        .expect("spec");
    assert_eq!(grpc_to_http.signals, Some(expected_events_off.clone()));

    let events_off = register_request(
        args(Some(Wire::Grpc), Some(Toggle::Off)),
        Some(&standing_grpc),
    )
    .spec
    .expect("spec");
    assert_eq!(events_off.signals, Some(expected_events_off));

    let events_on = register_request(
        args(Some(Wire::Grpc), Some(Toggle::On)),
        Some(&standing_http),
    )
    .spec
    .expect("spec");
    assert_eq!(events_on.signals, Some(expected_events_on));

    let absent_http = register_request(args(Some(Wire::Http), None), None)
        .spec
        .expect("spec");
    assert_eq!(absent_http.signals, None);

    let absent_events_on = register_request(args(Some(Wire::Grpc), Some(Toggle::On)), None)
        .spec
        .expect("spec");
    assert!(absent_events_on
        .signals
        .is_some_and(|signals| signals.events
            && !signals.loads
            && signals.scrape_interval_ms == 0));

    let grpc_default = register_request(args(Some(Wire::Grpc), None), Some(&standing_grpc))
        .spec
        .expect("spec");
    assert_eq!(grpc_default.signals, None);

    let inherited_wire = register_request(args(None, None), Some(&standing_grpc))
        .spec
        .expect("spec");
    assert_eq!(inherited_wire.signals, None);
}

#[test]
fn find_standing_signals_handles_truncation_and_masks_credentials() {
    let mut standing = Signals::default();
    standing.events = true;
    standing.loads = true;
    standing.scrape = true;
    standing.scrape_interval_ms = 2_500;

    let mut present = row(1, WorkerStatus::Ready);
    present.url = "http://127.0.0.1:30001".to_owned();
    present.signals = Some(standing.clone());

    let mut snapshot = Snapshot::default();
    snapshot.workers = vec![present];
    snapshot.truncated = true;

    let found = find_standing_signals(&snapshot, "http://127.0.0.1:30001")
        .expect("present row succeeds even when truncated");
    assert_eq!(found, Some(standing));

    let err = find_standing_signals(&snapshot, "http://user:secret@127.0.0.1:30002")
        .expect_err("absent row on truncated snapshot must fail");
    let message = format!("{err:#}");
    assert!(message.contains("truncated"), "{message}");
    assert!(!message.contains("secret"), "{message}");
    assert!(message.contains("127.0.0.1:30002"), "{message}");

    snapshot.truncated = false;
    let missing = find_standing_signals(&snapshot, "http://127.0.0.1:30002")
        .expect("absent row on complete snapshot returns None");
    assert_eq!(missing, None);
}
