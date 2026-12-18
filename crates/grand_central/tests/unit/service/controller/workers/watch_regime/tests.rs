use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::Worker,
    load::state::LoadSnapshot,
    registry::WorkerRegistry,
    runtime::StallReason,
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
};
use tonic::Code;

use super::{asked, least, read, Seats, INTERVAL_MAX, STREAMS_MAX};
use crate::{
    engine::view::{WireModes, WorkerId},
    service::{
        controller::principal::tests::told,
        proto::{self, OverloadRegime as Word},
    },
    store::{MemoryStore, Registrant, WorkerFacts},
    worker_host::{Members, Objects},
};

const GENERATION: u64 = 7;

/// A holder of worker objects over a store of its own, and the reports
/// the load monitor holds of its workers.
struct Fleet {
    objects: Objects<Members>,
    store: MemoryStore,
    reports: Vec<(String, WorkerLoadResponse)>,
}

impl Fleet {
    fn new() -> Self {
        Self {
            objects: Objects::new(Arc::new(WorkerRegistry::new())),
            store: MemoryStore::new(),
            reports: Vec::new(),
        }
    }

    /// A worker at `url` that serves `model` in `zone`, as its
    /// registration leaves it: not ready.
    fn registered(
        &self,
        url: &str,
        model: &str,
        zone: Option<&str>,
    ) -> (WorkerId, Arc<dyn Worker>) {
        let facts = WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            incarnation: 1,
            models: vec![model.to_owned()],
            dp_size: 1,
            wire_modes: WireModes::GRPC,
            zone: zone.map(str::to_owned),
            ..WorkerFacts::default()
        };
        let written = self.objects.upsert(&self.store, facts, Registrant::Control);
        let id = written.expect("the store takes the write").id();
        let object = self.objects.registry().get_by_url(url);
        (id, object.expect("an object"))
    }

    /// A ready worker at `url` whose registration states `models` as they
    /// are given: none, or one twice.
    fn stating(&self, url: &str, models: &[&str]) {
        let facts = WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            incarnation: 1,
            models: models.iter().map(|model| (*model).to_owned()).collect(),
            dp_size: 1,
            wire_modes: WireModes::GRPC,
            ..WorkerFacts::default()
        };
        let written = self.objects.upsert(&self.store, facts, Registrant::Control);
        let id = written.expect("the store takes the write").id();
        self.objects.connect_row(&self.store, id, 1);
    }

    /// The same worker, ready: a new row stands at its first revision.
    fn ready(&self, url: &str, model: &str, zone: Option<&str>) -> Arc<dyn Worker> {
        let (id, object) = self.registered(url, model, zone);
        self.objects.connect_row(&self.store, id, 1);
        object
    }

    /// The report of the worker at `url`: its queue, its running requests
    /// and its window, as sampled at `sampled_at`.
    fn reports(
        &mut self,
        url: &str,
        (queued, running, window): (i32, i32, i32),
        sampled_at: Instant,
    ) {
        let report = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                num_waiting_reqs: queued,
                num_running_reqs: running,
                max_running_requests: window,
                ..SchedulerLoadSnapshot::default()
            }],
            sampled_at: Some(sampled_at),
            ..WorkerLoadResponse::default()
        };
        self.reports.push((url.to_owned(), report));
    }

    /// One tick's frames of `models` at `now`.
    fn read(&self, models: &[&str], now: Instant) -> Vec<proto::Regime> {
        let loads = LoadSnapshot::from_loads_for_test(self.reports.clone());
        let mut models: Vec<String> = models.iter().map(|model| (*model).to_owned()).collect();
        models.sort_unstable();
        read(&self.objects, &loads, &models, GENERATION, now)
    }
}

/// Writes the overload verdict on `worker`, as the load monitor does: by
/// the object's own call, which publishes the state a decision reads.
fn overloaded(worker: &Arc<dyn Worker>) {
    assert!(worker.set_overloaded(true), "the verdict is new");
}

/// Writes a liveness veto on `worker`, as the load monitor does.
fn stalled(worker: &Arc<dyn Worker>, reason: StallReason) {
    assert!(worker.set_stall(Some(reason)), "the veto is new");
}

/// A frame's model, zone, word and count of counted workers.
fn said(frame: &proto::Regime) -> (&str, &str, Word, u32) {
    let word = Word::try_from(frame.regime).expect("a word of the contract");
    (
        frame.model_group.as_str(),
        frame.zone.as_str(),
        word,
        frame.healthy_workers,
    )
}

/// The word counts the overload verdicts over a pair's counted workers:
/// none refused, some, every one. A pair whose one worker is not ready
/// counts none, and reads saturated too. The frames come by model, and
/// each states the generation.
#[test]
fn a_pairs_word_counts_the_overload_verdicts_over_its_counted_workers() {
    let fleet = Fleet::new();
    for url in ["http://none-a:1", "http://none-b:1"] {
        fleet.ready(url, "none", None);
    }
    fleet.ready("http://some-a:1", "some", None);
    overloaded(&fleet.ready("http://some-b:1", "some", None));
    for url in ["http://all-a:1", "http://all-b:1"] {
        overloaded(&fleet.ready(url, "all", None));
    }
    fleet.registered("http://unready:1", "unready", None);

    let frames = fleet.read(&[], Instant::now());
    let read: Vec<_> = frames.iter().map(said).collect();
    assert_eq!(
        read,
        [
            ("all", "", Word::Saturated, 2),
            ("none", "", Word::None, 2),
            ("some", "", Word::Partial, 2),
            ("unready", "", Word::Saturated, 0),
        ]
    );
    assert!(frames.iter().all(|frame| frame.generation == GENERATION));
}

/// A model the request names always answers: one that holds no worker is
/// one frame of no zone, every number zero, saturated. A request that
/// names no model is told of the models that hold a worker, and a request
/// that names one is told of no other.
#[test]
fn a_named_model_that_holds_no_worker_is_one_frame_of_no_zone() {
    let fleet = Fleet::new();
    fleet.ready("http://m:1", "m", Some("east"));

    let frames = fleet.read(&["absent", "m"], Instant::now());
    let absent = proto::Regime {
        model_group: "absent".to_owned(),
        regime: Word::Saturated as i32,
        generation: GENERATION,
        ..proto::Regime::default()
    };
    assert_eq!(frames.first(), Some(&absent));
    let read: Vec<_> = frames.iter().map(said).collect();
    assert_eq!(
        read,
        [
            ("absent", "", Word::Saturated, 0),
            ("m", "east", Word::None, 1)
        ]
    );

    let every: Vec<_> = fleet.read(&[], Instant::now());
    assert_eq!(
        every.iter().map(said).collect::<Vec<_>>(),
        [("m", "east", Word::None, 1)]
    );
    let other: Vec<_> = fleet.read(&["absent"], Instant::now());
    assert_eq!(
        other.iter().map(said).collect::<Vec<_>>(),
        [("absent", "", Word::Saturated, 0)]
    );
}

/// A worker that states a model id twice is one member of its pair: it is
/// counted once, and its report is summed once.
#[test]
fn a_worker_that_states_a_model_twice_is_one_member_of_its_pair() {
    let mut fleet = Fleet::new();
    let url = "grpc://10.0.0.1:8000";
    fleet.stating(url, &["model-a", "model-a"]);
    let now = Instant::now();
    fleet.reports(url, (5, 2, 8), now);
    let frames = fleet.read(&[], now);
    let [frame] = frames.as_slice() else {
        panic!("one pair: {frames:?}");
    };
    assert_eq!(said(frame), ("model-a", "", Word::None, 1));
    assert_eq!((frame.queued, frame.headroom), (5, 0.75));
}

/// A worker that names no model is told under the id the registry lists it
/// by: `unknown` where it carries no `model_id` label. Asked by that id,
/// the pair answers with its worker.
#[test]
fn a_worker_that_names_no_model_is_told_under_the_registrys_id_of_it() {
    let mut fleet = Fleet::new();
    let url = "grpc://10.0.0.1:8000";
    fleet.stating(url, &[]);
    let now = Instant::now();
    fleet.reports(url, (5, 2, 8), now);
    for models in [&[][..], &["unknown"][..]] {
        let frames = fleet.read(models, now);
        let [frame] = frames.as_slice() else {
            panic!("one pair: {frames:?}");
        };
        assert_eq!(said(frame), ("unknown", "", Word::None, 1));
        assert_eq!(frame.queued, 5);
    }
}

/// A worker with no report yet is counted, stands free of the veto and
/// adds to no sum of the reports. Its requests in flight are the
/// controller's own count, and are summed whatever the reports say.
#[test]
fn a_worker_with_no_report_is_counted_and_adds_to_no_sum_of_the_reports() {
    let mut fleet = Fleet::new();
    let now = Instant::now();
    let reported = fleet.ready("http://reported:1", "m", None);
    let silent = fleet.ready("http://silent:1", "m", None);
    reported.increment_load();
    silent.increment_load();
    silent.increment_load();
    fleet.reports("http://reported:1", (3, 2, 4), now);
    let report = &mut fleet.reports[0].1;
    report.dp_rank_count = 2;
    report.loads[0].sampled_at = Some(now - Duration::from_millis(1_500));
    report.loads.push(SchedulerLoadSnapshot {
        dp_rank: 1,
        max_running_requests: 4,
        sampled_at: Some(now),
        ..Default::default()
    });

    let frames = fleet.read(&["m"], now);
    let [frame] = frames.as_slice() else {
        panic!("one pair: {frames:?}");
    };
    assert_eq!(said(frame), ("m", "", Word::None, 2));
    assert_eq!((frame.queued, frame.in_flight), (3, 3));
    assert_eq!(frame.median_report_age_ms, 1_500);
    // Six free places of the eight the one report states.
    assert!((frame.headroom - 0.75).abs() < f32::EPSILON, "{frame:?}");
}

/// The headroom is zero where no counted worker's report states a window:
/// capacity unknown. The word reads no window, and stands as it was. The
/// median of an even count of reports is the lower of the two in the
/// middle, and a sum stops at its field's width.
#[test]
fn a_pair_whose_reports_state_no_window_reads_no_headroom() {
    let mut fleet = Fleet::new();
    let now = Instant::now();
    for (url, age) in [
        ("http://a:1", 400),
        ("http://b:1", 100),
        ("http://c:1", 300),
        ("http://d:1", 200),
    ] {
        fleet.ready(url, "m", None);
        fleet.reports(url, (i32::MAX, 5, 0), now - Duration::from_millis(age));
    }

    let frames = fleet.read(&["m"], now);
    let [frame] = frames.as_slice() else {
        panic!("one pair: {frames:?}");
    };
    assert_eq!(said(frame), ("m", "", Word::None, 4));
    assert_eq!(frame.headroom.to_bits(), 0.0_f32.to_bits());
    assert_eq!(frame.median_report_age_ms, 200);
    assert_eq!(frame.queued, u32::MAX);
}

/// One model in two zones and in none is three frames, by zone. A window
/// that is full leaves no free place, and one that is over its count
/// leaves none either.
#[test]
fn one_model_in_two_zones_is_a_frame_a_zone_in_order() {
    let mut fleet = Fleet::new();
    let now = Instant::now();
    fleet.ready("http://west:1", "m", Some("west"));
    fleet.ready("http://east-a:1", "m", Some("east"));
    overloaded(&fleet.ready("http://east-b:1", "m", Some("east")));
    fleet.ready("http://nowhere:1", "m", None);
    fleet.reports("http://west:1", (0, 4, 4), now);
    fleet.reports("http://east-a:1", (1, 9, 8), now);
    fleet.reports("http://east-b:1", (2, 0, 8), now);

    let frames = fleet.read(&[], now);
    let read: Vec<_> = frames.iter().map(said).collect();
    assert_eq!(
        read,
        [
            ("m", "", Word::None, 1),
            ("m", "east", Word::Partial, 2),
            ("m", "west", Word::None, 1),
        ]
    );
    let headroom: Vec<u32> = frames
        .iter()
        .map(|frame| frame.headroom.to_bits())
        .collect();
    assert_eq!(
        headroom,
        [0.0_f32.to_bits(), 0.5_f32.to_bits(), 0.0_f32.to_bits()]
    );
    assert_eq!(
        frames.iter().map(|frame| frame.queued).collect::<Vec<_>>(),
        [0, 3, 0]
    );
}

/// A draining worker and one under a liveness veto are not counted: the
/// word, the count and every sum are of the workers a decision may take
/// before the overload veto. Their pair stands, so a zone whose every
/// worker is left out reads saturated with no worker.
#[test]
fn a_draining_worker_and_one_under_a_liveness_veto_are_left_out() {
    let mut fleet = Fleet::new();
    let now = Instant::now();
    let kept = fleet.ready("http://kept:1", "m", Some("east"));
    let (draining, drained) = fleet.registered("http://draining:1", "m", Some("east"));
    fleet.objects.connect_row(&fleet.store, draining, 1);
    assert!(fleet.objects.drain_row(&fleet.store, draining, 1));
    let unreachable = fleet.ready("http://unreachable:1", "m", Some("east"));
    stalled(&unreachable, StallReason::Unreachable);
    let lone = fleet.ready("http://lone:1", "m", Some("west"));
    stalled(&lone, StallReason::Wedged);
    for (url, worker) in [
        ("http://kept:1", &kept),
        ("http://draining:1", &drained),
        ("http://unreachable:1", &unreachable),
        ("http://lone:1", &lone),
    ] {
        worker.increment_load();
        fleet.reports(url, (5, 1, 4), now);
    }

    let frames = fleet.read(&["m"], now);
    let read: Vec<_> = frames.iter().map(said).collect();
    assert_eq!(
        read,
        [
            ("m", "east", Word::None, 1),
            ("m", "west", Word::Saturated, 0)
        ]
    );
    let sums: Vec<_> = frames
        .iter()
        .map(|frame| (frame.queued, frame.in_flight, frame.headroom.to_bits()))
        .collect();
    assert_eq!(
        sums,
        [(5, 1, 0.75_f32.to_bits()), (0, 0, 0.0_f32.to_bits())]
    );
    // The one counted worker refused: every counted worker is.
    overloaded(&kept);
    let frames = fleet.read(&["m"], now);
    assert_eq!(
        frames.first().map(said),
        Some(("m", "east", Word::Saturated, 1))
    );
}

/// The interval's three answers. None asked is the load monitor's, one
/// second at the least: a monitor that polls every 250 milliseconds tells
/// its streams every second, and one that polls every 2.9 seconds tells
/// them every 2.9, no faster than its reports come. A shorter one is
/// raised to it; one over a minute is refused by the field's name.
#[test]
fn the_interval_is_the_monitors_at_the_shortest_and_a_minute_at_the_longest() {
    assert_eq!(least(Duration::ZERO), Duration::from_secs(1));
    assert_eq!(least(Duration::from_millis(100)), Duration::from_secs(1));
    assert_eq!(least(Duration::from_millis(250)), Duration::from_secs(1));
    assert_eq!(least(Duration::from_secs(2)), Duration::from_secs(2));
    assert_eq!(
        least(Duration::from_millis(2_900)),
        Duration::from_millis(2_900)
    );
    assert_eq!(INTERVAL_MAX, Duration::from_secs(60));

    let monitor = Duration::from_secs(2);
    let every = |interval_ms| {
        let request = proto::RegimeRequest {
            models: Vec::new(),
            interval_ms,
        };
        asked(&request, monitor).map(|(_, every)| every)
    };
    assert_eq!(every(0).expect("the monitor's"), monitor);
    assert_eq!(every(500).expect("raised"), monitor);
    assert_eq!(every(5_000).expect("as asked"), Duration::from_secs(5));
    assert_eq!(every(60_000).expect("the longest"), INTERVAL_MAX);
    let refused = every(60_001).expect_err("over a minute");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::InvalidArgument,
            "interval_ms: a stream is told every 60000 ms at the longest"
        )
    );
}

/// The models are held to a watch's bounds, and a model is named once.
/// Each refusal names the field. The list a stream keeps is in order.
#[test]
fn the_models_are_held_to_a_watchs_bounds_and_named_once() {
    let naming = |models: Vec<String>| {
        let request = proto::RegimeRequest {
            models,
            interval_ms: 0,
        };
        asked(&request, Duration::from_secs(1))
    };
    let refusal = |models: Vec<String>| {
        let refused = naming(models).expect_err("refused");
        assert_eq!(refused.code(), Code::InvalidArgument);
        refused.message().to_owned()
    };
    assert_eq!(
        refusal((0..129).map(|n| format!("m{n}")).collect()),
        "models: a watch names at most 128 model ids"
    );
    assert_eq!(
        refusal(vec!["m".to_owned(), String::new()]),
        "models: a model id is not empty and holds no blank and no control character"
    );
    assert_eq!(
        refusal(vec!["m".repeat(257)]),
        "models: a model id is at most 256 bytes"
    );
    assert_eq!(
        refusal(vec!["b".to_owned(), "a".to_owned(), "b".to_owned()]),
        "models: a model id is named once"
    );
    let (kept, _) = naming(vec!["b".to_owned(), "a".to_owned()]).expect("two models");
    assert_eq!(kept, ["a", "b"]);
    let (most, _) = naming((0..128).map(|n| format!("m{n}")).collect()).expect("the most");
    assert_eq!(most.len(), 128);
}

/// A principal holds four streams and a fifth is refused by name. A seat
/// given back is taken again. The table holds the principals it was built
/// for, and a principal whose last seat went back leaves no row.
#[test]
fn a_principal_holds_four_streams_and_the_table_its_principals() {
    let seats = Seats::new(2);
    let (a, b, c) = (told("operator-a"), told("operator-b"), told("operator-c"));
    let of = seats.seat(&a).expect("a seat");
    for _ in 1..STREAMS_MAX {
        seats.seat(&a).expect("a seat");
    }
    let refused = seats.seat(&a).expect_err("the fifth");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::ResourceExhausted,
            "this principal holds its ceiling of 4 open WatchRegime streams: end one, then ask again"
        )
    );
    seats.left(of);
    seats.seat(&a).expect("the seat that went back");
    seats.seat(&a).expect_err("four are held again");

    let other = seats.seat(&b).expect("another principal's seat");
    let refused = seats.seat(&c).expect_err("a third principal");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::ResourceExhausted,
            "this replica holds its ceiling of 2 principals with a WatchRegime stream: ask again later"
        )
    );
    seats.left(other);
    seats.seat(&c).expect("the row a principal left");
}
