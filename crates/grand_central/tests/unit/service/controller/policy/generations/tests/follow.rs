use std::{
    cell::Cell,
    future::Future,
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc,
    },
    task::{Context, Waker},
    thread,
    time::{Duration, Instant},
};

use tokio::sync::watch;

use super::{
    super::{one_switch, Generations, NOT_ABOVE, NUMBER},
    applied, election, followed, generations, generations_under, sent, switched, yaml,
};
use crate::{
    document::{
        operator::{
            spec_file::Door,
            test_support::{faulting, standing, stock, with_line, Logged, LEAST_LOAD, RANDOM},
            ApplyOutcome, Format, SpecRejected,
        },
        spec::{AppliedSpec, Digest, PolicySpec, SpecError},
    },
    engine::view::WorkerId,
    service::{
        controller::{
            replication::{
                election::LeasePlace,
                journaled,
                standby::{Follower, Halt, Lag, LagWriter},
            },
            wire,
            workers::{worker_objects::WorkerObjects, worker_wire},
        },
        elector::{Elector, Take, TickOutcome},
        proto::{self, replication_event::Event as Sent},
        replication::{Entry, Log},
    },
    stages::registry::StageRegistry,
    store::{Journal, MembershipChange, MemoryStore, Position, WorkerRow, WorkerStatus},
};

#[test]
fn a_standby_runs_its_leaders_generation_under_the_leaders_number() {
    let (led, leader) = generations();
    assert_eq!(
        leader.standing_sent(),
        worker_wire::generation_told(0),
        "no document is held yet"
    );
    yaml(&leader, RANDOM).expect("a valid document");
    yaml(&leader, LEAST_LOAD).expect("a changed document");
    let told = sent(&leader);
    assert_eq!(told, leader.sent(2), "the standing one, by its number");
    assert_eq!(leader.sent(1), worker_wire::generation_told(1));

    let (store, standby) = generations();
    followed(&standby, &told).expect("above the unbound one");
    assert_eq!(standing(&store), standing(&led));
    assert_eq!(
        wire::spec_document(standby.document(0).expect("held")),
        wire::spec_document(leader.document(0).expect("held"))
    );
    assert_eq!(standby.apply_counts().applied, 1);
    followed(&standby, &told).expect("the standing one again");
    followed(&standby, &worker_wire::generation_told(9)).expect("no document");
    assert_eq!(standing(&store), standing(&led));
    assert_eq!(standby.apply_counts().applied, 1);
}

#[test]
fn a_replica_that_read_the_same_file_under_a_lower_number_takes_its_leaders() {
    let (_, leader) = generations();
    yaml(&leader, with_line(LEAST_LOAD, 5)).expect("a claim above none");
    let (store, standby) = generations();
    yaml(&standby, LEAST_LOAD).expect("a valid document");
    let (own, digest) = standing(&store);
    assert_eq!(own, 1);
    followed(&standby, &sent(&leader)).expect("the leader's number is above its own");
    assert_eq!(
        standing(&store),
        (5, digest),
        "one document, the leader's number"
    );
    assert_eq!(standby.document(0).expect("held").generation, 5);
}

#[test]
fn a_generation_that_is_not_above_the_standing_one_is_not_followed() {
    let (_, leader) = generations();
    yaml(&leader, RANDOM).expect("a valid document");
    let (store, standby) = generations();
    yaml(&standby, LEAST_LOAD).expect("a valid document");
    let own = standing(&store);
    let refused = followed(&standby, &sent(&leader)).expect_err("another document");
    assert_eq!((refused.path, refused.why), (NUMBER, NOT_ABOVE));
    assert_eq!(standing(&store), own);
    yaml(&standby, RANDOM).expect("a changed document");
    let own = standing(&store);
    assert_eq!(own.0, 2);
    let refused = followed(&standby, &sent(&leader)).expect_err("under its own");
    assert_eq!((refused.path, refused.why), (NUMBER, NOT_ABOVE));
    assert_eq!(standing(&store), own);
    assert_eq!(standby.document(0).expect("held").generation, 2);
    let mut told = sent(&standby);
    told.document.as_mut().expect("a document").format = "json".to_owned();
    let refused = followed(&standby, &told).expect_err("another form");
    assert_eq!((refused.path, refused.why), (NUMBER, NOT_ABOVE));
    assert_eq!(standing(&store), own);
}

#[test]
fn an_event_this_replica_cannot_run_is_refused_by_its_path() {
    let (store, standby) = generations();
    yaml(&standby, RANDOM).expect("a valid document");
    let own = standing(&store);
    let push = |document: &str, format: &str| {
        Some(proto::SpecPush {
            generation: 2,
            document: document.as_bytes().to_vec(),
            format: format.to_owned(),
            ..proto::SpecPush::default()
        })
    };
    let mut told = worker_wire::generation_told(2);
    told.document = push(&LEAST_LOAD.replace("healthy", "no-such-stage"), "yaml");
    let refused = followed(&standby, &told).expect_err("a stage this build lacks");
    assert_eq!(refused.path, "generation.document");
    told.document = push(LEAST_LOAD, "toml");
    let refused = followed(&standby, &told).expect_err("no such form");
    assert_eq!(refused.path, "generation.document.format");
    let refused = followed(&standby, &proto::GenerationEvent::default());
    assert_eq!(refused.expect_err("no number").path, NUMBER);
    assert_eq!(standing(&store), own);
    assert_eq!(standby.apply_counts().applied, 1);
    told.document = push(LEAST_LOAD, "yaml");
    followed(&standby, &told).expect("above its own");
    assert_eq!(standing(&store).0, 2);
}

#[test]
fn a_standby_does_not_follow_a_generation_whose_bindings_differ_on_the_overload_switch() {
    let led = Arc::new(MemoryStore::new());
    let stock_pass = AppliedSpec::validate_digested;
    let leader = Generations::validating(Arc::clone(&led), stock(), stock_pass, None);
    yaml(&leader, RANDOM).expect("a valid document");
    yaml(&leader, switched(Some(false), None)).expect("the older build takes it");
    assert_eq!(standing(&led).0, 2);

    let (store, standby) = generations();
    yaml(&standby, RANDOM).expect("a valid document");
    let own = standing(&store);
    let refused = followed(&standby, &sent(&leader)).expect_err("its bindings differ");
    assert_eq!(refused.path, "generation.document");
    assert_eq!(standing(&store), own, "the standby keeps its own");

    yaml(&leader, switched(Some(false), Some(false))).expect("every binding off");
    followed(&standby, &sent(&leader)).expect("above its own");
    assert_eq!(standing(&store).0, 3);
}

#[test]
fn an_event_over_the_held_bytes_of_another_generation_is_not_the_standing_one() {
    let (store, door) = generations();
    assert_eq!(yaml(&door, RANDOM), Ok(ApplyOutcome::Generation(1)));
    let mut next: PolicySpec = serde_yaml::from_str(LEAST_LOAD).expect("a document");
    next.generation = 2;
    store
        .apply(AppliedSpec::validate(&next).expect("a valid document"))
        .expect("above the standing one");
    let (_, leader) = generations();
    yaml(&leader, LEAST_LOAD).expect("a valid document");
    yaml(&leader, RANDOM).expect("a changed document");
    followed(&door, &sent(&leader)).expect_err("not above the standing one");
    assert_eq!(standing(&store).0, 2);
}

#[test]
fn the_sources_document_stood_once_it_was_applied_or_told() {
    let (_, alone) = generations();
    assert!(alone.source_stood(), "no source handed one");
    yaml(&alone, RANDOM).expect("a valid document");
    assert!(alone.source_stood(), "applied here");

    let (_, door) = generations();
    door.defer(RANDOM.into(), Format::Yaml)
        .expect("a valid document");
    assert!(!door.source_stood(), "passed, never applied");
    let (_, leader) = generations();
    yaml(&leader, LEAST_LOAD).expect("a valid document");
    followed(&door, &sent(&leader)).expect("above no generation");
    assert!(!door.source_stood(), "another document than the source's");
    yaml(&leader, RANDOM).expect("a changed document");
    followed(&door, &sent(&leader)).expect("above its own");
    assert!(door.source_stood(), "told while it followed");

    let (_, taken) = generations();
    taken
        .defer(RANDOM.into(), Format::Yaml)
        .expect("a valid document");
    taken.at_take();
    assert!(taken.source_stood(), "applied at its first take");

    let (_, moved) = generations();
    moved
        .defer(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    followed(&moved, &sent(&leader)).expect("above no generation");
    assert!(!moved.source_stood(), "another document than the source's");
    assert!(matches!(
        yaml(&moved, RANDOM),
        Ok(ApplyOutcome::Unchanged(2))
    ));
    assert!(moved.source_stood(), "the source handed what stands");
}

#[test]
fn a_shown_document_stood_by_the_order_of_its_hand_and_the_generations() {
    let (store, door) = generations();
    let (_, leader) = generations();
    door.shown(Some(RANDOM.as_bytes()), Format::Yaml);
    assert!(!door.source_stood(), "ahead of its generation");
    yaml(&leader, RANDOM).expect("a valid document");
    followed(&door, &sent(&leader)).expect("above no generation");
    assert!(door.source_stood(), "its generation entered");
    yaml(&leader, LEAST_LOAD).expect("a changed document");
    followed(&door, &sent(&leader)).expect("above its own");
    assert!(
        door.source_stood(),
        "replaced by its leader: a mount that lags"
    );
    door.shown(Some(RANDOM.as_bytes()), Format::Yaml);
    assert!(
        !door.source_stood(),
        "behind the generation that replaced it"
    );
    door.shown(Some(LEAST_LOAD.as_bytes()), Format::Yaml);
    assert!(door.source_stood(), "the document that stands");
    door.shown(None, Format::Yaml);
    assert!(!door.source_stood(), "a file no look could read");
    door.shown(Some(LEAST_LOAD.as_bytes()), Format::Yaml);
    assert!(door.source_stood());
    door.shown(Some(b"{ no policy"), Format::Yaml);
    assert!(!door.source_stood(), "a file that does not parse");
    assert_eq!(standing(&store).0, 2, "a hand applies nothing");
    assert_eq!(door.apply_counts(), applied(2, 0));
    assert_eq!(
        door.document(0).expect("held").document,
        LEAST_LOAD.as_bytes()
    );
}

#[test]
fn a_followed_generation_holds_the_doors_lock_from_its_pass_until_it_lands() {
    let (_, leader) = generations();
    yaml(&leader, RANDOM).expect("a valid document");
    let told = sent(&leader);
    let (store, standby) = generations();
    let locked = || standby.applying_lock().try_lock().is_none();

    let following = standby.following(&told).expect("above no generation");
    assert!(locked(), "held behind the pass");
    following.land(None).expect("it lands");
    assert!(!locked(), "let go behind the entry");
    assert_eq!(standing(&store).0, 1);

    let again = standby.following(&told).expect("the standing one again");
    assert!(locked(), "held by an event that changes nothing");
    again.land(None).expect("nothing to land");
    assert!(!locked());
    yaml(&standby, LEAST_LOAD).expect("its own second generation");
    assert!(standby.following(&told).is_err(), "under its own");
    assert!(!locked());
}

#[test]
fn a_hand_waits_for_the_lock_a_generation_enters_under() {
    let (_, door) = generations();
    let entry = door.held_lock().lock();
    thread::scope(|scope| {
        let (done, lands) = mpsc::channel();
        let door = &door;
        scope.spawn(move || {
            door.shown(Some(RANDOM.as_bytes()), Format::Yaml);
            done.send(()).expect("the case waits");
        });
        let early = lands.recv_timeout(Duration::from_millis(200));
        assert!(early.is_err(), "the hand waits for the lock");
        assert!(door.source_stood(), "nothing is written ahead of it");
        drop(entry);
        lands
            .recv_timeout(Duration::from_secs(30))
            .expect("the hand lands behind the entry");
    });
    assert!(!door.source_stood());
}

#[test]
fn a_refused_generation_sent_again_is_refused_from_memory() {
    thread_local! {
        static PASSES: Cell<u32> = const { Cell::new(0) };
    }
    fn counting(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        PASSES.with(|passes| passes.set(passes.get() + 1));
        faulting(document, digest, catalog, denied_headers)
    }
    let (_, leader) = generations();
    yaml(&leader, RANDOM).expect("a valid document");
    let store = Arc::new(MemoryStore::new());
    let standby = Generations::validating(Arc::clone(&store), stock(), counting, None);
    let told = sent(&leader);
    let first = followed(&standby, &told).expect_err("a fault of this build's validator");
    assert_eq!(first.path, "generation.document");
    assert_eq!(PASSES.with(Cell::get), 1);
    assert_eq!(followed(&standby, &told), Err(first));
    assert_eq!(PASSES.with(Cell::get), 1, "no second pass");
    yaml(&leader, LEAST_LOAD).expect("a changed document");
    followed(&standby, &sent(&leader)).expect("a document that runs");
    assert_eq!(PASSES.with(Cell::get), 2);
    assert_eq!(standing(&store).0, 2);
}

fn warnings() -> (
    impl Fn() -> usize,
    (tracing::Dispatch, tracing::subscriber::DefaultGuard),
) {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    // With one dispatcher alive, tracing caches a callsite's interest from the
    // first thread to meet it; with two, each thread asks its own.
    let second = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let kept = tracing::subscriber::set_default(subscriber);
    let said = move || {
        String::from_utf8_lossy(&lines.0.lock())
            .matches("this replica's spec file differs from the spec its leader runs")
            .count()
    };
    (said, (second, kept))
}

fn synced(door: &Generations, term: u64) {
    door.streams_under(term);
    door.compare_now();
}

fn differs(door: &Generations) -> bool {
    door.file_differs(door.lead().is_none())
}

fn following_with(elector: &Elector, leader: &Generations, file: &[u8]) -> Generations {
    let (_, door) = generations_under(elector.fence());
    door.shown(Some(file), Format::Yaml);
    followed(&door, &sent(leader)).expect("above no generation");
    synced(&door, 9);
    door
}

#[test]
fn a_file_that_moves_is_compared_with_the_leaders_spec_once_it_rests() {
    let (_journal, door, lag) = synced_door();
    lag.of_one_take();
    let (said, _kept) = warnings();
    Door::restless(&door, true);
    lag.applied(Instant::now());
    synced(&door, 3);
    assert_eq!(said(), 0, "its last document may be gone");
    Door::restless(&door, false);
    assert_eq!(said(), 1, "at rest, it is the one that differs");
    Door::restless(&door, false);
    assert_eq!(said(), 1);
}

#[test]
fn a_file_differs_by_its_generation_line_alone() {
    let (_, leader) = generations();
    yaml(&leader, LEAST_LOAD).expect("a valid document");
    let door = following_with(&election(), &leader, &with_line(LEAST_LOAD, 9));
    assert!(differs(&door), "the leader runs it under 1");
    door.shown(Some(&with_line(LEAST_LOAD, 1)), Format::Yaml);
    assert!(!differs(&door));
}

#[test]
fn a_file_under_its_leaders_number_with_another_document_differs() {
    let (_, leader) = generations();
    yaml(&leader, RANDOM).expect("a valid document");
    let file = with_line(LEAST_LOAD, 1);
    let door = following_with(&election(), &leader, &file);
    assert!(differs(&door), "the file, then the generation");
    door.shown(Some(&file), Format::Yaml);
    assert!(differs(&door), "a look again");

    let (_, door) = generations_under(election().fence());
    followed(&door, &sent(&leader)).expect("above no generation");
    synced(&door, 9);
    door.shown(Some(&file), Format::Yaml);
    assert!(differs(&door), "the generation, then the file");
    yaml(&leader, LEAST_LOAD).expect("a changed document");
    followed(&door, &sent(&leader)).expect("above its own");
    assert!(differs(&door), "the file names 1, the leader runs 2");
}

#[test]
fn a_leaders_scrape_waits_for_no_entry() {
    let mut elector = election();
    let (_, leader) = generations();
    yaml(&leader, RANDOM).expect("a valid document");
    let door = following_with(&elector, &leader, LEAST_LOAD.as_bytes());
    elector.tick(Instant::now()).expect("a take");
    let held = door.held_lock().lock();
    let (told, answer) = mpsc::channel();
    let door = &door;
    thread::scope(|scope| {
        scope.spawn(move || told.send(differs(door)));
        assert_eq!(answer.recv_timeout(Duration::from_secs(5)), Ok(false));
        drop(held);
    });
}

#[test]
fn a_file_refused_under_its_line_while_leading_is_compared_once_it_follows() {
    let mut elector = election();
    let (_, leader) = generations();
    yaml(&leader, RANDOM).expect("a valid document");
    let (store, _, _) = journaled(&LeasePlace::File("shared".into()), 1);
    let door = Generations::validating(
        Arc::clone(&store),
        stock(),
        one_switch,
        Some(elector.fence()),
    );
    door.shown(Some(RANDOM.as_bytes()), Format::Yaml);
    followed(&door, &sent(&leader)).expect("above no generation");
    synced(&door, 1);
    let now = Instant::now();
    elector.step_down(Some(1), now).expect("a term said");
    match elector.tick(now) {
        Ok(TickOutcome::Acquired { term }) => store.set_term(term),
        other => panic!("no take: {other:?}"),
    }
    door.at_take();
    let read = door.apply_under(door.lead(), with_line(LEAST_LOAD, 1), Format::Yaml);
    assert!(matches!(
        read,
        Err(SpecRejected::ChangedUnderItsLine { .. })
    ));
    elector.release().expect("a release");
    assert!(!differs(&door), "the last leader's sync counts for nothing");
    synced(&door, elector.fence().term() + 1);
    assert!(differs(&door), "the file names 1 under another document");
}

#[test]
fn a_comparison_reads_the_term_it_led_once() {
    let (_, leader) = generations();
    yaml(&leader, RANDOM).expect("a valid document");
    let journal = Arc::new(TakesAfterARead::default());
    let store = Arc::new(MemoryStore::journaled(Arc::clone(&journal) as _));
    let (lag, read) = Lag::new(Duration::from_secs(3_600));
    lag.of_one_take();
    let door = Generations {
        lag: read,
        ..Generations::validating(store, stock(), one_switch, Some(election().fence()))
    };
    followed(&door, &sent(&leader)).expect("above no generation");
    door.shown(Some(LEAST_LOAD.as_bytes()), Format::Yaml);
    door.restored_without_generation(1);
    journal.led.store(2, Ordering::Relaxed);
    let (said, _kept) = warnings();
    let warned = |compare: &dyn Fn()| {
        let before = said();
        compare();
        said() - before
    };
    lag.applied(Instant::now());
    let first = warned(&|| synced(&door, 3));
    journal.takes.store(true, Ordering::Relaxed);
    let inside = warned(&|| door.compare_now());
    let stale = warned(&|| door.compare_now());
    lag.forget();
    lag.applied(Instant::now());
    let successor = warned(&|| synced(&door, 4));
    assert_eq!(
        [first, inside, stale, successor],
        [1, 0, 0, 1],
        "once, not inside the take, not on the last leader's sync, again at the successor's"
    );
}

#[test]
fn a_file_is_reported_by_the_rule_in_every_case() {
    for (led, lost, stream, differs) in cases() {
        let (journal, door, lag) = synced_door();
        lag.of_one_take();
        if !differs {
            door.shown(Some(RANDOM.as_bytes()), Format::Yaml);
        }
        door.restored_without_generation(lost);
        journal.led.store(led, Ordering::Relaxed);
        lag.applied(Instant::now());
        synced(&door, stream);
        let rule = differs && stream > led && (lost == 0 || lost < led);
        let case = (led, lost, stream, differs);
        assert_eq!(
            door.file_differs(true),
            rule,
            "led, lost, synced, differs: {case:?}"
        );
    }
}

fn cases() -> impl Iterator<Item = (u64, u64, u64, bool)> {
    (0..4).flat_map(|led| {
        (0..4).flat_map(move |lost| {
            (0..4).flat_map(move |synced| [true, false].map(|differs| (led, lost, synced, differs)))
        })
    })
}

#[test]
fn a_frame_of_a_stream_before_a_take_counts_for_no_sync_after_it() {
    let (journal, door, lag) = synced_door();
    lag.of_one_take();
    let (said, _kept) = warnings();
    let warned = |compare: &dyn Fn()| {
        let before = said();
        compare();
        said() - before
    };
    lag.applied(Instant::now());
    journal.led.store(4, Ordering::Relaxed);
    let behind = warned(&|| synced(&door, 3));
    let next = Take {
        holder: "leader@case".to_owned(),
        stamp: 2,
    };
    door.lag.tell(Some((&next, 5)));
    lag.follow_take(&next, 5);
    lag.applied(Instant::now());
    let successor = warned(&|| synced(&door, 5));
    assert_eq!(
        [behind, successor],
        [0, 1],
        "silent behind the take, once at term 5's frame"
    );
}

#[test]
fn a_same_term_replacement_reports_file_drift_while_stale_frames_stay_silent() {
    let (journal, door, lag) = synced_door();
    lag.of_one_take();
    let (said, _kept) = warnings();
    let warned = |compare: &dyn Fn()| {
        let before = said();
        compare();
        said() - before
    };
    journal.led.store(4, Ordering::Relaxed);
    lag.applied(Instant::now());

    // Without a confirmed replacement, a stale same-term sync stays silent.
    assert_eq!(warned(&|| synced(&door, 4)), 0);
    assert!(!door.file_differs(true));

    // A same-term replacement restore without a generation also stays silent until a policy lands.
    door.lead_replaced(4);
    door.restored_without_generation(4);
    assert_eq!(warned(&|| synced(&door, 4)), 0);
    assert!(!door.file_differs(true));

    // Once the replacement supplies a policy, both the warning and file_differs fire under term 4.
    door.restored_without_generation(0);
    assert_eq!(warned(&|| synced(&door, 4)), 1);
    assert!(door.file_differs(true));

    // Taking a higher term silences term 4's sync again.
    journal.led.store(5, Ordering::Relaxed);
    assert!(!door.file_differs(true));
    assert_eq!(warned(&|| door.compare_now()), 0);
}

#[test]
fn a_sync_the_leases_take_starts_compares_the_file() {
    for polled_before in [true, false] {
        let (_journal, door, lag) = synced_door();
        let door = Arc::new(door);
        let (said, _kept) = warnings();
        let (_stop, stopped) = watch::channel(false);
        let mut compare = pin!(Arc::clone(&door).compares_at_syncs(stopped));
        let mut context = Context::from_waker(Waker::noop());
        let take = Take {
            holder: "leader@case".to_owned(),
            stamp: 1,
        };
        lag.follow_take(&take, 9);
        door.streams_under(9);
        lag.applied(Instant::now());
        if polled_before {
            assert!(compare.as_mut().poll(&mut context).is_pending());
        }
        assert_eq!(said(), 0, "the lease has not been read");
        door.lag.tell(Some((&take, 9)));
        assert!(compare.as_mut().poll(&mut context).is_pending());
        assert_eq!(said(), 1, "polled before the lease read: {polled_before}");
    }
}

fn synced_door() -> (Arc<TakesAfterARead>, Generations, LagWriter) {
    let (_, leader) = generations();
    yaml(&leader, RANDOM).expect("a valid document");
    let journal = Arc::new(TakesAfterARead::default());
    let store = Arc::new(MemoryStore::journaled(Arc::clone(&journal) as _));
    let (lag, read) = Lag::new(Duration::from_secs(3_600));
    let door = Generations {
        lag: read,
        ..Generations::validating(store, stock(), one_switch, Some(election().fence()))
    };
    followed(&door, &sent(&leader)).expect("above no generation");
    door.shown(Some(LEAST_LOAD.as_bytes()), Format::Yaml);
    (journal, door, lag)
}

#[derive(Default)]
struct TakesAfterARead {
    led: AtomicU64,
    takes: AtomicBool,
}

impl Journal for TakesAfterARead {
    fn member(
        &self,
        _: Option<Position>,
        _: Option<u64>,
        _: u64,
        _: MembershipChange,
        _: Option<&WorkerRow>,
        _: Option<&WorkerRow>,
    ) -> bool {
        true
    }

    fn status(
        &self,
        _: Option<Position>,
        _: Option<u64>,
        _: u64,
        _: WorkerId,
        _: WorkerStatus,
        _: WorkerStatus,
        _: bool,
        _: Arc<[String]>,
    ) -> bool {
        true
    }

    fn generation(&self, _: Option<Position>, _: u64) {}

    fn term_rose(&self, _: u64) {}

    fn term_followed(&self, _: Position) {}

    fn head(&self) -> Position {
        Position::default()
    }

    fn followed(&self) -> Option<u64> {
        None
    }

    fn led(&self) -> Option<u64> {
        let led = self.led.load(Ordering::Relaxed);
        if self.takes.swap(false, Ordering::Relaxed) {
            self.led.store(led + 1, Ordering::Relaxed);
        }
        Some(led)
    }

    fn restart(&self, _: Position) -> bool {
        true
    }
}

#[test]
fn a_standby_reports_its_file_only_against_its_present_leaders_generation() {
    use Event::*;
    use State::*;

    let (no, warns, reads) = (Some((0, 0)), Some((1, 1)), Some((0, 1)));
    let events = [
        FileChanged,
        FileRefused,
        TermChanged,
        Restore,
        RestoreStating,
        RestoreConfirming,
        SyncGained,
        SyncLost,
        DocumentLands,
        NumberOnly,
        Confirmed,
        Refused,
        Take,
        Release,
        Scrape,
    ];
    let n = None;
    #[rustfmt::skip]
    let table = [
        (Leads, [no, no, no, n, n, n, n, no, n, n, n, no, n, no, no]),
        (NotSynced, [no, no, no, no, no, no, warns, no, no, no, no, no, no, no, no]),
        (Synced, [warns, no, no, no, warns, reads, reads, no, warns, reads, reads, reads, no, reads, reads]),
        (LedThenSynced, [warns, no, no, no, warns, reads, reads, no, warns, reads, reads, reads, no, reads, reads]),
        (RestoredWithoutGeneration, [no, no, no, no, warns, warns, no, no, warns, no, warns, no, no, no, no]),
        (RestoredTookReleased, [warns, no, no, no, warns, reads, reads, no, warns, reads, reads, reads, no, reads, reads]),
        (TermJustChanged, [no, no, no, no, no, no, reads, no, no, no, no, no, no, no, no]),
        (RestoredThenNewerLeader, [no, no, no, no, warns, warns, no, no, warns, no, warns, no, no, no, no]),
        (RestoredInTakeWindow, [warns, no, no, no, warns, reads, reads, no, warns, reads, reads, reads, no, reads, reads]),
        (RestoredTakeRejected, [no, no, no, no, warns, warns, no, no, warns, no, warns, no, no, no, no]),
        (WarnedThenLed, [no, no, no, no, no, no, warns, no, no, no, no, no, no, no, no]),
    ];
    let mut wrong = Vec::new();
    for (state, cells) in table {
        for (event, expected) in events.into_iter().zip(cells) {
            let Some(expected) = expected else { continue };
            let (said, _kept) = warnings();
            let mut standby = Standby::in_state(state);
            let before = said();
            standby.event(event);
            let read = (said() - before, standby.scrape());
            if read != expected {
                wrong.push(format!(
                    "{state:?} x {event:?}: read {read:?}, expected {expected:?}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    Leads,
    NotSynced,
    Synced,
    LedThenSynced,
    RestoredWithoutGeneration,
    RestoredTookReleased,
    TermJustChanged,
    RestoredThenNewerLeader,
    RestoredInTakeWindow,
    RestoredTakeRejected,
    WarnedThenLed,
}

#[derive(Clone, Copy, Debug)]
enum Event {
    FileChanged,
    FileRefused,
    TermChanged,
    Restore,
    RestoreStating,
    RestoreConfirming,
    SyncGained,
    SyncLost,
    DocumentLands,
    NumberOnly,
    Confirmed,
    Refused,
    Take,
    Release,
    Scrape,
}

struct Standby {
    elector: Elector,
    store: Arc<MemoryStore>,
    leader: (Arc<MemoryStore>, Arc<Log>, Generations),
    door: Arc<Generations>,
    follower: Follower,
    lag: (LagWriter, Arc<Lag>),
    syncs: watch::Receiver<u64>,
}

impl Standby {
    fn in_state(state: State) -> Self {
        use State::*;
        let mut standby = Self::new();
        let restored = [
            RestoredWithoutGeneration,
            RestoredTookReleased,
            RestoredThenNewerLeader,
            RestoredTakeRejected,
        ]
        .contains(&state);
        if restored || state == LedThenSynced {
            standby.take();
            yaml(&standby.door, RANDOM).expect("its own generation");
            standby.event(Event::Release);
        } else {
            standby.stream(false).expect("the leader's log");
        }
        standby
            .door
            .shown(Some(LEAST_LOAD.as_bytes()), Format::Yaml);
        if restored {
            standby.successor();
            standby.restore(None);
        }
        match state {
            RestoredTookReleased => {
                standby.take();
                standby.event(Event::Release);
            }
            RestoredThenNewerLeader => {
                standby.successor();
                let place = standby.follower.place();
                let mut entries = Vec::new();
                standby.leader.1.read(place, 1, &mut entries).expect("held");
                standby.send(&entries, true).expect("a term's start");
            }
            RestoredInTakeWindow => {
                let term = standby.stamp(true);
                standby.restore(None);
                standby.store.set_term(term);
                standby.event(Event::Release);
            }
            RestoredTakeRejected => {
                let term = standby.stamp(false);
                standby.store.set_term(term);
                standby.event(Event::Release);
            }
            WarnedThenLed => {
                standby.event(Event::SyncGained);
                standby.event(Event::FileChanged);
                standby.take();
                standby.event(Event::Release);
            }
            _ => {}
        }
        if ![NotSynced, WarnedThenLed].contains(&state) {
            standby.event(Event::SyncGained);
        }
        match state {
            TermJustChanged => standby.event(Event::TermChanged),
            Leads => standby.take(),
            _ => {}
        }
        standby
    }

    fn new() -> Self {
        let mut elector = election();
        let (store, log, _) = journaled(&LeasePlace::File("shared".into()), 1);
        let lag = Lag::new(Duration::from_secs(3_600));
        lag.0.of_one_take();
        let door = Generations::validating(
            Arc::clone(&store),
            stock(),
            one_switch,
            Some(elector.fence()),
        );
        let door = Arc::new(Generations {
            lag: Arc::clone(&lag.1),
            ..door
        });
        let hooked = Arc::clone(&door);
        elector.at_take(move || hooked.at_take());
        let objects = WorkerObjects::new(Arc::clone(&store)).holder();
        let follower = Follower::new(Arc::clone(&store), log, objects).through(Arc::clone(&door));
        let (leader_store, leader_log, _) = journaled(&LeasePlace::File("shared".into()), 1);
        leader_store.set_term(1);
        let leader = Generations::new(Arc::clone(&leader_store), stock());
        yaml(&leader, RANDOM).expect("a valid document");
        Self {
            elector,
            store,
            leader: (leader_store, leader_log, leader),
            door,
            follower,
            syncs: lag.1.syncs(),
            lag,
        }
    }

    fn event(&mut self, event: Event) {
        self.on(event);
        if self.syncs.has_changed().unwrap_or(false) {
            self.syncs.borrow_and_update();
            self.door.compare_now();
        }
    }

    fn on(&mut self, event: Event) {
        let file = |file: &[u8]| self.door.shown(Some(file), Format::Yaml);
        match event {
            Event::FileChanged => file(&with_line(LEAST_LOAD, 9)),
            Event::FileRefused => file(b"{ no policy"),
            Event::TermChanged | Event::SyncLost => self.lag.0.forget(),
            Event::Restore => {
                self.successor();
                self.restore(None);
            }
            Event::RestoreStating => {
                yaml(&self.leader.2, switched(Some(false), Some(false))).expect("a valid document");
                self.successor();
                self.restore(Some(&sent(&self.leader.2)));
            }
            Event::RestoreConfirming => {
                self.successor();
                self.restore(Some(&sent(&self.leader.2)));
            }
            Event::SyncGained => {
                if self.leader.1.term() <= self.store.led() {
                    self.successor();
                }
                let term = self.leader.1.term();
                self.follower.at_head(&self.lag.0, term, Instant::now());
            }
            Event::DocumentLands => {
                yaml(&self.leader.2, switched(Some(false), Some(false))).expect("a valid document");
                self.stream(false).expect("above its own");
            }
            Event::NumberOnly | Event::Confirmed => {
                self.successor();
                let bare = matches!(event, Event::NumberOnly);
                self.stream(bare).expect("the generation it runs");
            }
            Event::Refused => {
                let refused = self.door.following(&proto::GenerationEvent::default());
                assert!(refused.is_err(), "no number");
            }
            Event::Take => self.take(),
            Event::Release => {
                if self.elector.release().expect("a release") {
                    self.lag.0.forget();
                }
            }
            Event::Scrape => {}
        }
    }

    fn take(&mut self) {
        let term = self.stamp(true);
        self.store.set_term(term);
        self.lag.0.forget();
    }

    fn stamp(&mut self, above: bool) -> u64 {
        let now = Instant::now();
        if above {
            let said = Some(self.leader.1.term());
            self.elector.step_down(said, now).expect("a term said");
        }
        match self.elector.tick(now) {
            Ok(TickOutcome::Acquired { term }) => term,
            other => panic!("no take: {other:?}"),
        }
    }

    fn successor(&self) {
        let term = self.elector.fence().term().max(self.leader.1.term()) + 1;
        self.leader.0.set_term(term);
    }

    fn restore(&self, told: Option<&proto::GenerationEvent>) {
        let cut = self.leader.0.checkpoint();
        let at = cut.at;
        let restored = self.follower.restore(cut, told, Default::default());
        assert_eq!(restored, Ok(true), "a cut at {at:?}");
    }

    fn stream(&self, bare: bool) -> Result<(), Halt> {
        let place = match self.follower.place() {
            nothing if nothing == Position::default() => {
                self.leader.1.first().expect("every write is retained")
            }
            place => place,
        };
        let mut entries = Vec::new();
        if self.leader.1.read(place, 64, &mut entries).is_err() {
            self.successor();
            self.restore(Some(&sent(&self.leader.2)));
            return Ok(());
        }
        self.send(&entries, bare)
    }

    fn send(&self, entries: &[Entry], bare: bool) -> Result<(), Halt> {
        let held = (!bare).then(|| self.leader.2.standing_sent());
        let number = |told: &proto::GenerationEvent| told.status.as_ref().map(|s| s.generation);
        for entry in entries {
            let mut event = worker_wire::replication(entry);
            if let Some(Sent::Generation(told)) = &mut event.event {
                if let Some(held) = held.clone().filter(|held| number(held) == number(told)) {
                    *told = held;
                }
            }
            let batch = proto::ReplicationBatch {
                first_seq: entry.at.seq,
                term: entry.at.term,
                events: vec![event],
                resync_required: false,
                snapshot: None,
                head_seq: entry.at.seq,
                acquired_at_micros: 0,
                acquired_by: String::new(),
                acquired_term: 0,
            };
            self.follower.apply(&batch, Instant::now())?;
        }
        Ok(())
    }

    fn scrape(&self) -> u8 {
        let synced = self.door.lead().is_none()
            && self
                .lag
                .1
                .read(Instant::now())
                .is_some_and(|(_, lapse)| lapse.synced());
        u8::from(self.door.file_differs(synced))
    }
}

#[test]
fn a_file_is_held_to_the_base_of_the_audit_its_replica_follows() {
    const AUDITED: &str = "\
apiVersion: smg.policy/v1
generation: 2
profiles:
  default:
    filter: [healthy]
    score: [least-load]
    pick: best
  audit/default:
    filter: [healthy]
    pick: random
bindings:
  - profile: default
    compare: audit/default
";
    let spec: PolicySpec = serde_yaml::from_str(AUDITED).expect("valid audit fixture");
    let digest = spec.digest().expect("digest").to_string();
    let told = proto::GenerationEvent {
        status: Some(proto::SpecStatus {
            generation: 2,
            digest: digest.clone(),
            applied_unix_micros: 1_700_000_000_000_000,
            mode: proto::ApplyMode::Audit.into(),
            ..proto::SpecStatus::default()
        }),
        document: Some(proto::SpecPush {
            generation: 2,
            digest,
            document: AUDITED.as_bytes().to_vec(),
            format: Format::Yaml.as_str().to_owned(),
            needs: None,
        }),
    };
    let written = format!("{LEAST_LOAD}bindings:\n  - profile: default\n");
    let files: [(Vec<u8>, bool, &str); 6] = [
        (LEAST_LOAD.into(), true, "the base, under no line"),
        (
            written.into(),
            true,
            "the base, its one binding written out",
        ),
        (
            with_line(LEAST_LOAD, 1),
            true,
            "the base, under a lower number",
        ),
        (
            with_line(LEAST_LOAD, 2),
            false,
            "the base, under the audit's own",
        ),
        (
            with_line(LEAST_LOAD, 9),
            false,
            "the base, under a higher number",
        ),
        (RANDOM.into(), false, "another document"),
    ];
    for (file, stood, what) in files {
        let (store, door) = generations_under(election().fence());
        door.defer(file.clone(), Format::Yaml)
            .expect("a file that runs");
        assert!(!door.source_stood(), "passed, never applied: {what}");
        followed(&door, &told).expect("above no generation");
        synced(&door, 9);
        assert_eq!(door.source_stood(), stood, "at the entry: {what}");
        assert_eq!(differs(&door), !stood, "file_differs at the entry: {what}");
        assert_eq!(standing(&store).0, 2);
        assert!(door.status().expect("a source").audit, "a standby says it");
        assert_eq!(
            wire::spec_status(door.status().expect("a source")).mode,
            proto::ApplyMode::Audit as i32
        );
        assert_eq!(
            door.read(0).expect("held").mode,
            proto::ApplyMode::Audit as i32
        );
        assert_eq!(
            door.standing_sent().status.expect("status").mode,
            proto::ApplyMode::Audit as i32
        );

        let (store, door) = generations_under(election().fence());
        followed(&door, &told).expect("above no generation");
        synced(&door, 9);
        door.shown(None, Format::Yaml);
        assert!(!door.source_stood(), "a file no look could read");
        let before = (door.status(), door.apply_counts());
        door.shown(Some(file.as_slice()), Format::Yaml);
        assert_eq!(door.source_stood(), stood, "at a showing: {what}");
        assert_eq!(differs(&door), !stood, "file_differs at a showing: {what}");
        assert_eq!((door.status(), door.apply_counts()), before, "{what}");
        assert_eq!(standing(&store).0, 2, "a hand applies nothing");
    }
}
