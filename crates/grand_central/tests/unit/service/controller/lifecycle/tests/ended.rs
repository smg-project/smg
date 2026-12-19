//! Cases of the requests a `Completed` frame counts as ended, on the rank its side's dispatch
//! named. A case's instants stand a millisecond apart: a dispatch's frame is read one behind `t0`,
//! and the worker's report is sampled at two and told at three.

use smg_worker::load::state::{one_rank_load, LoadSnapshot};

use super::*;
use crate::{
    engine::{framework::Scorer, view::LoadRow},
    policies::least_load::LeastLoad,
    service::controller::frame_loads,
};

const NUMBER: u64 = 5;
const TEN_MS: Duration = Duration::from_millis(10);

fn behind(t0: Instant, millis: u64) -> Instant {
    t0 + Duration::from_millis(millis)
}

/// Tells `count` the report of `rank` that reflects the case's dispatches.
fn tell(store: &MemoryStore, count: &DispatchCredit, rank: (WorkerId, u16), t0: Instant) {
    let at = |millis| store.micros(behind(t0, millis));
    count.reported(rank, NUMBER, || at(2), at(3));
}

/// The requests `count` holds as ended on `rank` behind the report told.
fn ended(count: &DispatchCredit, rank: (WorkerId, u16)) -> u32 {
    let tally = count.credits().tally.load();
    let row = tally.get(&rank);
    row.map_or(0, |row| row.release_counting(0, NUMBER))
}

/// A good end of `lease` whose gateway states `span` from its dispatch.
fn ending(lease: u64, served: WorkerId, span: Duration) -> proto::Completed {
    proto::Completed {
        duration_micros: u32::try_from(span.as_micros()).expect("a short span"),
        ..a_completed(lease, served)
    }
}

/// A request its worker's report reflects, which ended behind that report's telling, counts
/// once. Nothing counts for an end that states no span, one dated no later than the telling, a
/// failed one, or one said on the encode side.
#[test]
fn a_completed_frame_counts_a_request_its_workers_report_still_counts() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let served = WorkerId(7);
    let rank = (served, 0);
    let count = counting(&store, 1);
    let hand = open(&store, A);
    for id in 1..=6 {
        issued_on(&store, id, 1, served, t0);
        dispatched(&store, &hand, &a_dispatched(id), behind(t0, 1)).expect("the frame reads");
    }
    tell(&store, &count, rank, t0);
    let said = |frame: proto::Completed| {
        completed(&store, &hand, &frame).expect("the frame reads");
        ended(&count, rank)
    };
    assert_eq!(said(ending(1, served, Duration::ZERO)), 0, "no span");
    let at_the_telling = Duration::from_millis(2);
    assert_eq!(said(ending(2, served, at_the_telling)), 0, "no later");
    let failed = proto::Completed {
        status: 500,
        class: Class::ServerError.into(),
        ..ending(3, served, TEN_MS)
    };
    assert_eq!(said(failed), 0, "a failed end");
    let encoded = proto::Completed {
        side: proto::Side::Encode.into(),
        ..ending(4, served, TEN_MS)
    };
    assert_eq!(said(encoded), 0, "an encode's end");
    assert_eq!(said(ending(5, served, TEN_MS)), 1);
    assert_eq!(said(ending(5, served, TEN_MS)), 1, "said again");
    assert_eq!(said(ending(6, served, TEN_MS)), 2);
}

/// A decode issued with its prefill and never sent ends with its pair: it counts nothing on its
/// worker. A decode that was sent counts there, and a prefill's end counts nowhere.
#[test]
fn a_decode_that_was_never_sent_counts_no_end_and_a_sent_one_counts_on_its_worker() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let [prefill, decode] = ["p", "d"].map(|key| worker(&store, key));
    let count = counting(&store, 1);
    let hand = open(&store, A);
    issued_pair(&store, (1, 1), (prefill, decode), LeaseState::ISSUED, t0);
    // The second pair's decode stood chosen: its dispatch is its issue, and lays its row.
    issued_pair(&store, (2, 1), (prefill, decode), LeaseState::Chosen, t0);
    let sides = [
        (1, proto::Side::Prefill),
        (2, proto::Side::Prefill),
        (2, proto::Side::Decode),
    ];
    for (id, side) in sides {
        let frame = proto::Dispatched {
            side: side.into(),
            ..a_dispatched(id)
        };
        dispatched(&store, &hand, &frame, behind(t0, 1)).expect("the frame reads");
    }
    for worker in [prefill, decode] {
        assert_eq!(sends(&count, worker), 2 - u32::from(worker == decode));
        tell(&store, &count, (worker, 0), t0);
    }
    let said = |id: u64, side: proto::Side, served: WorkerId| {
        let frame = proto::Completed {
            side: side.into(),
            ..ending(id, served, TEN_MS)
        };
        completed(&store, &hand, &frame).expect("the frame reads");
        [prefill, decode].map(|worker| ended(&count, (worker, 0)))
    };
    assert_eq!(said(1, proto::Side::Decode, decode), [0, 0], "never sent");
    assert_eq!(said(2, proto::Side::Prefill, prefill), [0, 0], "a prefill");
    assert_eq!(said(2, proto::Side::Decode, decode), [0, 1]);
}

#[test]
fn an_end_is_told_once_to_each_count_of_the_engine_in_force() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let rank = (WorkerId(7), 0);
    let applied = store.apply(counted_twice(1, [1_000, 9_000]));
    applied.expect("a later generation");
    let counts = store.deciding(|world| world.spec().engine().sent_credits.to_vec());
    assert_eq!(counts.len(), 2);
    let hand = open(&store, A);
    issued_on(&store, 1, 1, rank.0, t0);
    dispatched(&store, &hand, &a_dispatched(1), behind(t0, 1)).expect("the frame reads");
    for count in &counts {
        tell(&store, count, rank, t0);
    }
    completed(&store, &hand, &ending(1, rank.0, TEN_MS)).expect("the frame reads");
    let held: Vec<u32> = counts.iter().map(|count| ended(count, rank)).collect();
    assert_eq!(held, [1, 1]);
}

/// An end counts on the rank its dispatch named: the pick's second target here. A dispatch that
/// named no target of its pick entered no count, and its end counts nowhere.
#[test]
fn an_end_counts_on_the_rank_its_dispatch_named_and_nowhere_where_it_named_none() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let [first, second] = [(WorkerId(7), 0), (WorkerId(9), 2)];
    let count = counting(&store, 1);
    let hand = open(&store, A);
    // Three leases of one pick, dispatched on its second target, on no target and on its first.
    for (id, target_index) in [(1, 1), (2, 3), (3, 0)] {
        let mut record = lease(A, id, t0);
        record.lease.generation = 1;
        record.picked = two_targets();
        store.issue(record).expect("a lease");
        let frame = proto::Dispatched {
            target_index,
            ..a_dispatched(id)
        };
        dispatched(&store, &hand, &frame, behind(t0, 1)).expect("the frame reads");
    }
    for rank in [first, second] {
        tell(&store, &count, rank, t0);
    }
    let said = |id: u64, served: WorkerId| {
        completed(&store, &hand, &ending(id, served, TEN_MS)).expect("the frame reads");
        [first, second].map(|rank| ended(&count, rank))
    };
    assert_eq!(said(2, first.0), [0, 0], "its dispatch named no target");
    assert_eq!(said(1, second.0), [0, 1]);
    assert_eq!(said(3, first.0), [1, 1]);
}

/// A `least-load` stage made in code feeds a count of its own, which no controller tells a
/// report or a request's end. A leased request is sent to a worker, a report that reflects it is
/// told, and the request ends: the stage prices the worker as that report states it.
#[test]
fn a_stage_made_in_code_over_its_own_count_prices_a_worker_as_it_reports() {
    #[derive(Debug)]
    struct Own(Arc<LeastLoad>);

    impl Lifecycle for Own {
        fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since: u32) {
            self.0.on_dispatched(lease, target, side, since);
        }

        fn hears(&self) -> EventSet {
            self.0.hears()
        }
    }

    impl Scorer for Own {
        fn name(&self) -> &'static str {
            "own-load"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }
    }

    let stage = Arc::new(LeastLoad::new(0.15, 1_024, 1_000.0));
    let mut catalog = StageRegistry::builtin();
    let shared = Arc::clone(&stage);
    let added = catalog.scorer("own-load", move || Box::new(Own(Arc::clone(&shared))));
    added.expect("a free name");
    let mut document = PolicySpec::preset("least_load").expect("a preset of this build");
    document.generation = 1;
    let profile = document.profiles.get_mut("least_load");
    profile.expect("the preset's profile").score = vec!["own-load".into()];
    let digest = document.digest().expect("the document digests");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let served = ready(
        &store,
        &objects,
        "a",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let applied = store.apply(spec.expect("the catalog holds the stage"));
    applied.expect("a later generation");
    let told = store.deciding(|world| world.spec().engine().counting_ended().count());
    assert_eq!(told, 0, "the engine lists no count of a stage's own");
    let t0 = Instant::now();
    issued_on(&store, 1, 1, served, t0);
    let hand = open(&store, A);
    dispatched(&store, &hand, &a_dispatched(1), behind(t0, 1)).expect("the frame reads");
    assert_eq!(stage.held(served), 1, "the stage's own count took the send");

    let object = objects.object_of(served).expect("the registered worker");
    let mut report = one_rank_load(0, 0.0, 0.0);
    report.sampled_at = Some(behind(t0, 2));
    let newest = LoadSnapshot::from_loads_for_test(vec![(object.url().to_owned(), report)]);
    store.deciding(|world| frame_loads::tell(world, &objects, &newest, behind(t0, 3)));
    completed(&store, &hand, &ending(1, served, TEN_MS)).expect("the frame reads");

    // The worker's row beside a peer's: each reports one request, under the number told.
    let (sample, _) = newest.scored_for(object.as_ref()).expect("its report");
    let row = |id| Candidate {
        id,
        load: Some(LoadRow {
            running: 1,
            ..LoadRow::default()
        }),
        load_sampled_at_micros: store.micros(behind(t0, 2)),
        load_publication: sample.publication,
        ..Candidate::default()
    };
    let pool = [row(served), row(WorkerId(served.0 + 1))];
    let mut scores = [0.0; 2];
    stage.score(&RequestFacts::default(), &pool, &[0, 1], &mut scores);
    assert_eq!(scores, [1.0, 1.0]);
    assert_eq!(stage.held(served), 0, "the report reflects the send");
}
