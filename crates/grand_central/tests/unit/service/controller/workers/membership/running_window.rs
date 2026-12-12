use std::num::NonZeroU32;

use super::*;
use crate::{tests::logs::CapturedLogs, worker_host::WindowSource};

fn report_window(store: &MemoryStore, door: &MembershipCalls, key: &str, window: u32) {
    let row = door.objects.read_row_under(key).expect("registered worker");
    let id = door.objects.object(row.id).expect("object id");
    let worker = door.objects.registry().get(&id).expect("worker");
    let revision = worker.revision();
    let state = worker.runtime_state().expect("worker runtime");
    let count = NonZeroU32::new(window).expect("a positive window");
    state.report_window_for_test(count);
    let written = door.objects.publish_window(store, &id, revision, TERM);
    assert_eq!(written, Some(revision));
    let updated = door.objects.told_row(store, row.id).expect("published row");
    assert_eq!(updated.revision, row.revision + 1);
    assert_eq!(updated.facts.max_running, Some(window));
    assert_eq!(
        door.objects.publish_window(store, &id, revision, TERM),
        written
    );
    assert_eq!(
        door.objects.standing(&id).expect("same row").revision,
        updated.revision
    );
}

#[test]
fn an_unchecked_registration_warns_only_when_it_has_no_window() {
    let logs = CapturedLogs::start();
    let (_, door) = door();
    let register = |spec| {
        door.register(&operator(), under(TERM), &ask(spec, Mode::Add))
            .expect("registration");
    };
    let mut bounded = unchecked("grpc://b:9000");
    bounded
        .labels
        .insert("max_num_seqs".to_owned(), "4".to_owned());
    register(bounded);
    let message = "max_running_requests or max_num_seqs";
    assert!(!logs.text().contains(message));
    register(unchecked(URL));
    let lines = logs.text();
    let mut warnings = lines.lines().filter(|line| line.contains(message));
    let warning = warnings.next().expect("missing window");
    assert!(
        warning.contains("WARN") && !warning.contains(URL),
        "{warning}"
    );
    assert!(warnings.next().is_none());
}

#[test]
fn repeating_a_registration_keeps_the_window_and_an_explicit_label_overrides_it() {
    let (store, door) = door();
    let upsert = |spec| {
        let event = door
            .register(&operator(), under(TERM), &ask(spec, Mode::Upsert))
            .expect("registration");
        row_of(&event)
    };
    upsert(spec(URL));
    let row = door.objects.read_row_under(URL).expect("registered worker");
    report_window(&store, &door, URL, 70_000);
    let worker = || door.objects.object_of(row.id).expect("registered worker");
    let kept = object_kept(&door, row.id);
    let repeated = upsert(spec(URL));
    assert_eq!(repeated.max_running, 70_000);
    assert!(repeated.labels.is_empty());
    assert_eq!(worker().running_window().count(), Some(70_000));
    assert!(worker().metadata().spec.labels.is_empty());
    assert_eq!(worker().max_running_requests(), Some(u16::MAX));
    kept();

    for name in ["max_num_seqs", "max_running_requests"] {
        let mut request = spec(URL);
        request.labels.insert(name.to_owned(), "4".to_owned());
        let updated = upsert(request);
        assert_eq!(updated.max_running, 70_000);
        assert_eq!(updated.labels.len(), 1);
        assert_eq!(worker().max_running_requests(), Some(4));
    }
    assert!(upsert(spec(URL)).labels.is_empty());
    assert_eq!(worker().running_window().count(), Some(70_000));
    assert_eq!(worker().max_running_requests(), Some(u16::MAX));
}

#[test]
fn changing_the_engine_family_in_place_requires_a_new_window() {
    let (store, door) = door();
    let register = |runtime: &str| {
        let mut worker = spec(URL);
        worker.runtime = runtime.to_owned();
        door.register(&operator(), under(TERM), &ask(worker, Mode::Upsert))
            .expect("register the worker");
        door.objects.read_row_under(URL).expect("registered worker")
    };
    let first = register("trtllm");
    report_window(&store, &door, URL, 8);
    let old = door.objects.object_of(first.id).expect("original worker");
    let alias = register("tensorrt-llm");
    assert_eq!(alias.id, first.id);
    assert_eq!(alias.facts.max_running, Some(8));

    let changed = register("sglang");
    assert_eq!(changed.id, first.id);
    assert_eq!(changed.facts.max_running, None);
    assert_eq!(old.max_running_requests(), None);
    let state = old.runtime_state().expect("shared runtime");
    assert!(state.reads_engine_window());
    assert_eq!(state.engine_window(old.revision()), None);
    report_window(&store, &door, URL, 3);
    assert_eq!(old.max_running_requests(), Some(3));
}

#[test]
fn a_rank_rereads_its_window_only_when_a_patch_changes_its_share() {
    let (store, door) = door();
    door.register(&operator(), under(TERM), &ask(wide(URL, 4), Mode::Add))
        .expect("register the ranks");
    let key = format!("{URL}@1");
    report_window(&store, &door, &key, 16);
    for (name, value, learned) in [("tier", "fast", Some(16)), ("attn_dp_size", "4", None)] {
        let row = door.objects.read_row_under(&key).expect("rank");
        let patch = proto::PatchWorkerRequest {
            worker_id: row.id.0,
            labels: [(name.to_owned(), value.to_owned())].into(),
            revision: row.revision,
            ..Default::default()
        };
        door.patch(&operator(), under(TERM), &patch).expect("patch");
        let worker = door.objects.object_of(row.id).expect("patched rank");
        let state = worker.runtime_state().expect("worker runtime");
        let window = state.engine_window(worker.revision());
        assert_eq!(window.and_then(|w| w.count()), learned, "{name}");
        assert_eq!(worker.running_window().count(), learned, "{name}");
        let patched = door.objects.read_row_under(&key).expect("patched row");
        assert_eq!(patched.facts.max_running, learned, "{name}");
    }
}

#[test]
fn a_hosted_writer_can_set_change_and_clear_a_control_rows_window() {
    let (_, door) = door();
    let hosted = ReplicaMembershipWriter::new(Arc::new(door), operator(), under(TERM));
    for max_running in [Some(12), Some(4), None] {
        hosted
            .found_one(&Registrant::Control, URL, &|_| WorkerFacts {
                max_running,
                ..found_facts()
            })
            .expect("write the stated facts");
        let row = hosted.read_under(URL).expect("the written row");
        assert_eq!(row.facts.max_running, max_running);
        assert!(row.facts.labels.is_empty());
        let worker = hosted.door.objects.object_of(row.id).expect("the worker");
        assert_eq!(worker.max_running_requests().map(u32::from), max_running);
    }
}

#[test]
fn a_registration_read_before_the_probe_keeps_the_newer_window() {
    let (store, door) = door();
    door.register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
        .expect("registration");
    report_window(&store, &door, URL, 12);
    let mut facts = door.objects.read_row_under(URL).expect("worker").facts;
    facts.labels.insert("tier".to_owned(), "fast".to_owned());
    report_window(&store, &door, URL, 8);
    door.lay_row(facts, Registrant::Control, TERM, WindowSource::Engine)
        .expect("relabelled");
    let current = door.objects.read_row_under(URL).expect("worker").facts;
    assert_eq!(current.labels["tier"], "fast");
    assert_eq!(current.max_running, Some(8));
}

#[test]
fn a_registration_in_place_keeps_a_report_waiting_for_publication() {
    let (store, door) = door();
    door.register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
        .expect("register");
    let row = door.objects.read_row_under(URL).expect("worker");
    let id = door.objects.object(row.id).expect("object id");
    let worker = door.objects.registry().get(&id).expect("registered worker");
    let state = worker.runtime_state().expect("worker runtime");
    state.report_window_for_test(NonZeroU32::new(8).expect("positive"));
    let mut request = spec(URL);
    request.labels.insert("tier".to_owned(), "fast".to_owned());
    door.register(&operator(), under(TERM), &ask(request, Mode::Upsert))
        .expect("relabel");
    let updated = door.objects.registry().get(&id).expect("same worker");
    assert_eq!(updated.max_running_requests(), Some(8));
    door.objects
        .publish_window(&store, &id, updated.revision(), TERM)
        .expect("publish the report");
    let current = door.objects.read_row_under(URL).expect("worker");
    assert_eq!(current.facts.max_running, Some(8));
}

#[test]
fn a_new_incarnation_keeps_only_the_window_its_registration_supplies() {
    for (mode, width, limit) in [
        (Mode::Replace, 1, None),
        (Mode::Upsert, 1, Some(4)),
        (Mode::Replace, 2, Some(4)),
        (Mode::Upsert, 2, None),
    ] {
        let (store, door) = door();
        door.register(&operator(), under(TERM), &ask(wide(URL, width), Mode::Add))
            .expect("first registration");
        let key = |rank| match width {
            1 => URL.to_owned(),
            _ => format!("{URL}@{rank}"),
        };
        for rank in 0..width {
            report_window(&store, &door, &key(rank), 16);
        }
        let mut next = unchecked(URL);
        next.dp_size = width;
        if mode == Mode::Upsert {
            next.models = vec!["another-model".to_owned()];
        }
        if let Some(window) = limit {
            next.labels
                .insert("max_num_seqs".to_owned(), window.to_string());
        }
        door.register(&operator(), under(TERM), &ask(next, mode))
            .expect("replacement");
        for rank in 0..width {
            let row = door.objects.read_row_under(&key(rank)).expect("new worker");
            assert_eq!(row.facts.max_running, None);
            let worker = door.objects.object_of(row.id).expect("replacement");
            assert_eq!(worker.max_running_requests(), limit);
        }
    }
}
