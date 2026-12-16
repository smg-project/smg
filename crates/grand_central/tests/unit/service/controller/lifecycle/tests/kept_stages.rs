//! As in the controller, generations share a stage registry. Factory numbers distinguish
//! retained pickers from replacements. After publication, only retained pickers here hear
//! events for leases from the preceding generation.

use std::{
    mem,
    sync::{
        atomic::{AtomicU32, Ordering},
        mpsc, Arc,
    },
    thread::{self, ThreadId},
    time::{Duration, Instant},
};

use parking_lot::Mutex;

use super::{
    super::{dispatched, released, told},
    a_completed, a_dispatched, a_released, completed, counted, issued, issued_on, keyed, open,
    worker, A, IDLES, KEY,
};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{Decision, Pair, Target, Targets},
        framework::{Picker, TieBand},
        sticky_sessions::{Claim, SessionVerdict},
        view::{Candidate, RequestFacts, Session, WorkerId},
    },
    policies::random::Random,
    service::proto::{self, released::Reason},
    stages::{lifecycle::Lifecycle, registry::StageRegistry},
    store::{
        memory::seam, DecodeSide, LeaseRecord, LeaseState, MemoryStore, PickRecord, Position,
        StoreSnapshot,
    },
    tracking::lease::{
        Dispatch, EventKind, EventSet, Lease, LeaseId, Membership, Outcome, ReleaseReason, Said,
        Side,
    },
};

const FILTERED: &str = r#""healthy""#;

#[derive(Clone, Debug, PartialEq)]
enum Word {
    Members(Vec<WorkerId>),
    Joined(WorkerId),
    /// A late dispatch can refile a lease and trigger another issue.
    Issued(u64),
    Dispatched(u64, WorkerId),
    Completed(u64),
    Released(u64, Side),
}

impl Word {
    fn of_a_lease(&self) -> bool {
        !matches!(self, Self::Members(_) | Self::Joined(_))
    }
}

type Log = Arc<Mutex<Vec<(u32, Word)>>>;

#[derive(Debug)]
struct Notes {
    name: &'static str,
    made: u32,
    log: Log,
}

impl Notes {
    fn note(&self, word: Word) {
        self.log.lock().push((self.made, word));
    }
}

impl Lifecycle for Notes {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.note(Word::Issued(lease.id.0));
    }

    fn on_dispatched(&self, lease: &Lease, target: &Target, _: Side, _: u32) {
        self.note(Word::Dispatched(lease.id.0, target.id));
    }

    fn on_completed(&self, lease: &Lease, _: &Outcome) {
        self.note(Word::Completed(lease.id.0));
    }

    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        self.note(Word::Released(lease.id.0, lease.side));
    }

    fn on_membership(&self, change: &Membership<'_>) {
        match change {
            Membership::Snapshot(members) => self.note(Word::Members(members.to_vec())),
            Membership::Added(joined) => self.note(Word::Joined(*joined)),
            _ => {}
        }
    }

    fn hears(&self) -> EventSet {
        EventSet::of([
            EventKind::Issued,
            EventKind::Dispatched,
            EventKind::Completed,
            EventKind::Released,
        ])
    }
}

impl Picker for Notes {
    fn name(&self) -> &'static str {
        self.name
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

struct Bed {
    store: Arc<MemoryStore>,
    catalog: StageRegistry,
    kept: Log,
    moved: Log,
    now: Instant,
}

impl Bed {
    fn new() -> Self {
        let mut catalog = StageRegistry::builtin();
        let (kept, moved) = (Log::default(), Log::default());
        for (name, log) in [("keeper", &kept), ("mover", &moved)] {
            let (log, built) = (Arc::clone(log), AtomicU32::new(0));
            let build = move || -> Box<dyn Picker> {
                let made = built.fetch_add(1, Ordering::Relaxed);
                let log = Arc::clone(&log);
                Box::new(Notes { name, made, log })
            };
            catalog.picker(name, build).expect("a free name");
        }
        Self {
            store: Arc::new(MemoryStore::new()),
            catalog,
            kept,
            moved,
            now: Instant::now(),
        }
    }

    /// Changing filters rebuilds `moved`. A view change rebuilds both profiles unless only
    /// the header list differs.
    fn spec_under(&self, generation: u64, filters: &str, view: &str) -> AppliedSpec {
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "view": {{ {view} }},
              "profiles": {{
                "kept": {{ "pick": "keeper" }},
                "moved": {{ "filter": [{filters}], "pick": "mover" }}
              }},
              "bindings": [
                {{ "match": {{ "model": "m" }}, "profile": "moved" }},
                {{ "match": {{ "model": "*" }}, "profile": "kept" }}
              ]
            }}"#
        );
        let mut document: PolicySpec = serde_json::from_str(&text).expect("a document");
        document.generation = generation;
        let digest = document.digest().expect("the document digests");
        AppliedSpec::validate_digested(&document, digest, &self.catalog, &[])
            .expect("the table holds both stages")
    }

    fn spec(&self, generation: u64, filters: &str) -> AppliedSpec {
        self.spec_under(generation, filters, "")
    }

    fn applied_twice(&self, between: impl FnOnce(&Self)) {
        self.store.apply(self.spec(1, "")).expect("the first");
        between(self);
        let next = self.spec(2, FILTERED);
        self.store.apply(next).expect("a later generation");
    }

    fn pair(&self, id: u64, generation: u64, (p, d): (WorkerId, WorkerId)) {
        let pair = Pair {
            decode_id: d,
            ..Pair::default()
        };
        let mut targets = Targets::new();
        targets.push(Target {
            id: p,
            pair: Some(pair),
            ..Target::default()
        });
        let side = DecodeSide {
            target: d,
            picked: PickRecord::of_decodes(&targets),
            session: Session::NONE,
            session_verdict: SessionVerdict::None,
            state: LeaseState::ISSUED,
            tokens: 0,
            target_index: 0,
            untold: false,
        };
        let lease = Lease {
            id: LeaseId(id),
            side: Side::Prefill,
            generation,
            ..Lease::default()
        };
        let record = LeaseRecord {
            lease,
            gateway: A,
            request: id,
            target: p,
            picked: PickRecord::of(&targets),
            decode: None,
            untold: false,
            term: 0,
            issued_at: self.now,
            dispatch_deadline: self.now + Duration::from_secs(5),
            state: LeaseState::ISSUED,
        };
        MemoryStore::issue_pair(&self.store, record, side).expect("the key is free");
    }

    fn dispatched(&self, id: u64, side: proto::Side) {
        let frame = proto::Dispatched {
            side: side.into(),
            ..a_dispatched(id)
        };
        dispatched(&self.store, &open(&self.store, A), &frame, self.now).expect("the frame reads");
    }

    fn completed(&self, id: u64, side: proto::Side, served: WorkerId) {
        let frame = proto::Completed {
            side: side.into(),
            ..a_completed(id, served)
        };
        completed(&self.store, &open(&self.store, A), &frame).expect("the frame reads");
    }

    fn released(&self, id: u64) {
        released(&self.store, &open(&self.store, A), &a_released(id)).expect("the frame reads");
    }
}

/// Distinct object numbers in order of first notification.
fn objects(log: &Log) -> Vec<u32> {
    let mut made = Vec::new();
    for (object, _) in log.lock().iter() {
        if !made.contains(object) {
            made.push(*object);
        }
    }
    made
}

fn heard(log: &Log, made: u32) -> Vec<Word> {
    let words = log.lock();
    let own = words.iter().filter(|(object, _)| *object == made);
    own.map(|(_, word)| word.clone()).collect()
}

fn lease_words(log: &Log, made: u32) -> Vec<Word> {
    let mut words = heard(log, made);
    words.retain(Word::of_a_lease);
    words
}

fn kept_replaced_built(bed: &Bed) -> (u32, u32, u32) {
    let (kept, moved) = (objects(&bed.kept), objects(&bed.moved));
    assert_eq!((kept.len(), moved.len()), (1, 2), "{kept:?} and {moved:?}");
    (kept[0], moved[0], moved[1])
}

/// Retained stages already know the members from the initial list and joins. Skip a second list.
#[test]
fn an_apply_keeps_an_unchanged_profiles_stage_and_lists_the_members_to_a_stage_built_new() {
    let bed = Bed::new();
    let first = worker(&bed.store, "http://a:8000");
    let mut both = Vec::new();
    bed.applied_twice(|bed| both = vec![first, worker(&bed.store, "http://b:8000")]);
    let (kept, replaced, built) = kept_replaced_built(&bed);
    let before = [Word::Members(vec![first]), Word::Joined(both[1])];
    assert_eq!(heard(&bed.kept, kept), before);
    assert_eq!(heard(&bed.moved, replaced), before);
    both.sort_unstable();
    assert_eq!(heard(&bed.moved, built), [Word::Members(both)]);
    let third = worker(&bed.store, "http://c:8000");
    assert_eq!(heard(&bed.kept, kept)[2..], [Word::Joined(third)]);
    assert_eq!(heard(&bed.moved, built)[1..], [Word::Joined(third)]);
    assert_eq!(heard(&bed.moved, replaced), before, "it hears no more");
}

#[test]
fn a_singles_lease_of_an_earlier_document_is_told_to_the_stage_kept_and_to_none_built_new() {
    let bed = Bed::new();
    let served = worker(&bed.store, "http://a:8000");
    bed.applied_twice(|bed| {
        for id in 1..=2 {
            issued(&bed.store, id, 1, bed.now);
        }
    });
    issued(&bed.store, 3, 2, bed.now);
    bed.dispatched(1, proto::Side::Single);
    bed.completed(1, proto::Side::Single, served);
    bed.released(2);
    bed.dispatched(3, proto::Side::Single);
    let (kept, replaced, built) = kept_replaced_built(&bed);
    let words = [
        Word::Dispatched(1, WorkerId(7)),
        Word::Completed(1),
        Word::Released(2, Side::Single),
        Word::Dispatched(3, WorkerId(7)),
    ];
    assert_eq!(lease_words(&bed.kept, kept), words);
    assert_eq!(lease_words(&bed.moved, built), words[3..]);
    assert!(lease_words(&bed.moved, replaced).is_empty());
}

#[test]
fn a_lease_filed_again_under_a_later_document_is_told_to_the_stage_kept_and_to_none_built_new() {
    let bed = Bed::new();
    let served = worker(&bed.store, "http://a:8000");
    // Open a hand before expiry so the sweep can notify the controller's stages.
    let _ = open(&bed.store, A);
    let end = bed.now + Duration::from_secs(6);
    bed.applied_twice(|bed| {
        issued(&bed.store, 1, 1, bed.now);
        assert_eq!(MemoryStore::expire(&bed.store, end).len(), 1);
    });
    let late = end + Duration::from_secs(30);
    let hand = open(&bed.store, A);
    dispatched(&bed.store, &hand, &a_dispatched(1), late).expect("the frame reads");
    bed.completed(1, proto::Side::Single, served);
    let (kept, replaced, built) = kept_replaced_built(&bed);
    let words = [
        Word::Released(1, Side::Single),
        Word::Issued(1),
        Word::Dispatched(1, WorkerId(7)),
        Word::Completed(1),
    ];
    assert_eq!(lease_words(&bed.kept, kept), words);
    assert_eq!(lease_words(&bed.moved, replaced), words[..1]);
    assert!(lease_words(&bed.moved, built).is_empty());
}

/// All generations share the engine's session table. As in the gateway, refusing all targets
/// withdraws a claim and dispatch to another worker pins the actual target.
#[test]
fn a_keyed_lease_of_an_earlier_document_is_told_to_the_stage_kept_and_to_the_session_table() {
    let bed = Bed::new();
    let claimed = SessionVerdict::Claimed(WorkerId(7));
    let pins = || {
        bed.store
            .with_snapshot(|world| world.spec().engine().sessions().pins(KEY))
    };
    bed.applied_twice(|bed| {
        let made = bed.store.with_snapshot(|world| {
            let table = world.spec().engine().sessions();
            table.claim(KEY, [WorkerId(0); 2], WorkerId(7), 0, &IDLES)
        });
        assert_eq!(made, Claim::Made(WorkerId(7)));
        keyed(&bed.store, 1, 7, claimed, bed.now);
        keyed(&bed.store, 2, 8, claimed, bed.now);
    });
    let claim = Some([WorkerId(7), WorkerId(0)]);
    assert_eq!(pins(), claim, "the claim stands across the apply");
    let refused = proto::Released {
        reason: Reason::CommitFailed.into(),
        ..a_released(1)
    };
    released(&bed.store, &open(&bed.store, A), &refused).expect("the frame reads");
    let none = Some([WorkerId(0), WorkerId(0)]);
    assert_eq!(pins(), none, "the refusal took the claim back");
    bed.dispatched(2, proto::Side::Single);
    let served = Some([WorkerId(8), WorkerId(0)]);
    assert_eq!(pins(), served, "the dispatch pinned the key where it went");
    let (kept, replaced, built) = kept_replaced_built(&bed);
    let words = [
        Word::Released(1, Side::Single),
        Word::Dispatched(2, WorkerId(8)),
    ];
    assert_eq!(lease_words(&bed.kept, kept), words);
    assert!(lease_words(&bed.moved, built).is_empty());
    assert!(lease_words(&bed.moved, replaced).is_empty());
}

#[test]
fn a_pairs_lease_of_an_earlier_document_is_told_by_side_to_the_stage_kept() {
    let bed = Bed::new();
    let sides = ["http://p:8000", "http://d:8000"].map(|key| worker(&bed.store, key));
    let (p, d) = (sides[0], sides[1]);
    bed.applied_twice(|bed| {
        for id in 1..=2 {
            bed.pair(id, 1, (p, d));
        }
    });
    bed.dispatched(1, proto::Side::Prefill);
    bed.dispatched(1, proto::Side::Decode);
    bed.completed(1, proto::Side::Prefill, p);
    // A release without a side ends all remaining sides.
    bed.released(1);
    bed.released(2);
    let (kept, replaced, built) = kept_replaced_built(&bed);
    let words = [
        Word::Dispatched(1, p),
        Word::Dispatched(1, d),
        Word::Completed(1),
        Word::Released(1, Side::Decode),
        Word::Released(2, Side::Prefill),
        Word::Released(2, Side::Decode),
    ];
    assert_eq!(lease_words(&bed.kept, kept), words);
    assert!(lease_words(&bed.moved, built).is_empty());
    assert!(lease_words(&bed.moved, replaced).is_empty());
}

/// A block size change follows the same rebuild rule as in-process placement.
#[test]
fn a_document_of_another_view_keeps_no_stage() {
    let bed = Bed::new();
    bed.store.apply(bed.spec(1, "")).expect("the first");
    issued(&bed.store, 1, 1, bed.now);
    let other = bed.spec_under(2, "", r#""block_size": 32"#);
    bed.store.apply(other).expect("a later generation");
    bed.dispatched(1, proto::Side::Single);
    bed.released(1);
    for log in [&bed.kept, &bed.moved] {
        let made = objects(log);
        assert_eq!(made.len(), 2, "one object a document");
        assert_eq!(heard(log, made[1]), [Word::Members(Vec::new())]);
        assert!(lease_words(log, made[0]).is_empty());
    }
}

#[test]
fn a_document_that_changes_its_header_list_alone_keeps_its_stages() {
    let bed = Bed::new();
    let listing = |generation: u64, headers: &str| {
        let view = format!(r#""headers": [{headers}]"#);
        bed.spec_under(generation, "", &view)
    };
    bed.store.apply(listing(1, r#""x-a""#)).expect("the first");
    issued(&bed.store, 1, 1, bed.now);
    let later = [r#""x-a", "x-b""#, r#""x-a""#, r#""x-b", "x-a""#, r#""x-c""#];
    for (generation, headers) in (2..).zip(later) {
        let applied = bed.store.apply(listing(generation, headers));
        applied.expect("a later generation");
    }
    bed.dispatched(1, proto::Side::Single);
    bed.released(1);
    for log in [&bed.kept, &bed.moved] {
        assert_eq!(objects(log).len(), 1, "one object over five documents");
    }
    let words = [
        Word::Dispatched(1, WorkerId(7)),
        Word::Released(1, Side::Single),
    ];
    assert_eq!(lease_words(&bed.kept, objects(&bed.kept)[0]), words);
}

/// As on the leader, retained stages on a standby still hear events for earlier leases.
#[test]
fn a_generation_a_standby_follows_keeps_as_an_apply_does() {
    let bed = Bed::new();
    bed.store.apply(bed.spec(1, "")).expect("the first");
    issued(&bed.store, 1, 1, bed.now);
    let next = bed.spec(2, FILTERED);
    let followed = bed.store.follow_generation(Position::default(), next);
    followed.expect("a later generation");
    bed.released(1);
    let (kept, replaced, built) = kept_replaced_built(&bed);
    assert_eq!(
        lease_words(&bed.kept, kept),
        [Word::Released(1, Side::Single)]
    );
    assert!(lease_words(&bed.moved, built).is_empty());
    assert!(lease_words(&bed.moved, replaced).is_empty());
}

/// The store checks source admission under both locks before rejecting a stale generation.
#[test]
fn a_refused_document_leaves_the_standing_stages_as_they_were() {
    let bed = Bed::new();
    bed.store.apply(bed.spec(1, "")).expect("the first");
    issued(&bed.store, 1, 1, bed.now);
    let stale = bed.store.apply(bed.spec(1, FILTERED));
    assert!(
        stale.is_err(),
        "a number that is not above the standing one"
    );
    let admitted = bed.store.apply_admitted(bed.spec(2, FILTERED), || false);
    assert_eq!(admitted.ok(), Some(false));
    let both = bed.store.apply_admitted(bed.spec(1, FILTERED), || false);
    assert_eq!(both.ok(), Some(false), "its source has the last word");
    let joined = worker(&bed.store, "http://a:8000");
    bed.released(1);
    let told = [Word::Members(Vec::new()), Word::Joined(joined)];
    for log in [&bed.kept, &bed.moved] {
        let made = objects(log);
        assert_eq!(
            made.len(),
            1,
            "no object of a refused document heard a word"
        );
        assert_eq!(heard(log, made[0])[..2], told);
        assert_eq!(lease_words(log, made[0]), [Word::Released(1, Side::Single)]);
    }
}

/// Choose stages under the apply lock. Choosing earlier could resurrect generation 1's
/// `moved` when generation 3 restores its filters.
#[test]
fn an_apply_that_waited_for_another_keeps_from_the_document_that_one_applied() {
    let bed = Bed::new();
    bed.store.apply(bed.spec(1, "")).expect("the first");
    let (second, third) = (bed.spec(2, FILTERED), bed.spec(3, ""));
    let (holds, held) = mpsc::channel();
    let (go, gone) = mpsc::channel::<()>();
    let store = &bed.store;
    thread::scope(|scope| {
        scope.spawn(move || {
            // Hold generation 2 inside the admission check under the store locks.
            let admit = || {
                holds.send(()).expect("the case waits for it");
                gone.recv().is_ok()
            };
            let applied = store.apply_admitted(second, admit);
            assert_eq!(applied.ok(), Some(true));
        });
        held.recv().expect("the second apply holds the locks");
        let later = scope.spawn(move || store.apply(third));
        // Give the third apply time to reach the lock. Correctness does not depend on the delay.
        thread::sleep(Duration::from_millis(50));
        go.send(()).expect("the second apply waits for it");
        let applied = later.join().expect("the third apply's thread");
        applied.expect("a later generation");
    });
    let joined = worker(&bed.store, "http://a:8000");
    let told = [Word::Members(Vec::new()), Word::Joined(joined)];
    let (kept, moved) = (objects(&bed.kept), objects(&bed.moved));
    assert_eq!((kept.len(), moved.len()), (1, 3), "{kept:?} and {moved:?}");
    assert_eq!(heard(&bed.kept, kept[0]), told, "kept by both");
    assert_eq!(heard(&bed.moved, moved[2]), told, "built new at the third");
    assert_eq!(
        heard(&bed.moved, moved[0]),
        told[..1],
        "it left at the second"
    );
}

fn a_dispatch(at: Instant) -> Said {
    let dispatch = Dispatch {
        side: Side::Single,
        target_index: 0,
        since_decision_micros: 0,
    };
    Said::Dispatched(dispatch, at)
}

/// A batch loads one world, but each event must use the generation in force at that event.
#[test]
fn a_word_handed_a_world_of_the_generation_before_is_told_by_the_generation_in_force() {
    let bed = Bed::new();
    bed.store.apply(bed.spec(1, "")).expect("the first");
    let older = bed.store.snapshot();
    let next = bed.spec(2, FILTERED);
    bed.store.apply(next).expect("a later generation");
    issued(&bed.store, 1, 2, bed.now);
    let found = MemoryStore::sides(&bed.store, A, LeaseId(1)).expect("a lease on file");
    told(
        &bed.store,
        &older,
        &found,
        a_dispatch(bed.now),
        None,
        |_, _| true,
    );
    let (kept, replaced, built) = kept_replaced_built(&bed);
    let word = [Word::Dispatched(1, WorkerId(7))];
    assert_eq!(lease_words(&bed.kept, kept), word);
    assert_eq!(lease_words(&bed.moved, built), word);
    assert!(lease_words(&bed.moved, replaced).is_empty());
}

/// Publication determines the active generation even after the engine turns. The new
/// generation cannot issue a lease before its world is published.
#[test]
fn a_word_said_inside_an_apply_is_told_by_the_generation_the_standing_world_holds() {
    let bed = Bed::new();
    let served = worker(&bed.store, "http://a:8000");
    bed.store.apply(bed.spec(1, "")).expect("the first");
    issued(&bed.store, 1, 1, bed.now);
    let (store, at) = (Arc::clone(&bed.store), bed.now);
    seam::on_turn(move || {
        let turned = store.deciding(|world| !world.front().still_in_force());
        assert!(
            turned,
            "the engine holds the generation, the world does not"
        );
        dispatched(&store, &open(&store, A), &a_dispatched(1), at).expect("the frame reads");
    });
    let next = bed.spec(2, FILTERED);
    bed.store.apply(next).expect("a later generation");
    bed.completed(1, proto::Side::Single, served);
    let (kept, replaced, built) = kept_replaced_built(&bed);
    let words = [Word::Dispatched(1, WorkerId(7)), Word::Completed(1)];
    assert_eq!(lease_words(&bed.kept, kept), words);
    assert_eq!(lease_words(&bed.moved, replaced), words[..1]);
    assert!(lease_words(&bed.moved, built).is_empty());
}

#[derive(Debug, Default)]
struct Left {
    dropped: Mutex<Vec<(u32, ThreadId)>>,
    /// The first dispatch reports its object number from inside the callback, then waits.
    gate: Mutex<Option<(mpsc::Sender<u32>, mpsc::Receiver<()>)>>,
}

impl Left {
    fn dropped_on(&self, made: u32) -> Option<ThreadId> {
        let dropped = self.dropped.lock();
        let own = dropped.iter().find(|(object, _)| *object == made);
        own.map(|&(_, thread)| thread)
    }
}

#[derive(Debug)]
struct Leaves {
    made: u32,
    left: Arc<Left>,
}

impl Drop for Leaves {
    fn drop(&mut self) {
        let thread = thread::current().id();
        self.left.dropped.lock().push((self.made, thread));
    }
}

impl Lifecycle for Leaves {
    fn on_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {
        let gate = self.left.gate.lock().take();
        if let Some((inside, go)) = gate {
            inside.send(self.made).expect("the case waits for it");
            // A case that failed lets the gate go by dropping its end.
            let _gone = go.recv();
        }
    }

    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Dispatched])
    }
}

impl Picker for Leaves {
    fn name(&self) -> &'static str {
        "leaves"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

/// Given a stale snapshot, dispatch loads the current world. The writer retains it through
/// both applies and drops the stage on the first publication after the last reader leaves.
#[test]
fn a_telling_that_outlasts_two_applies_lets_no_stage_go_on_its_own_thread() {
    let left = Arc::new(Left::default());
    let mut catalog = StageRegistry::builtin();
    let (built, kept) = (AtomicU32::new(0), Arc::clone(&left));
    let build = move || -> Box<dyn Picker> {
        let made = built.fetch_add(1, Ordering::Relaxed);
        let left = Arc::clone(&kept);
        Box::new(Leaves { made, left })
    };
    catalog.picker("leaves", build).expect("a free name");
    // Alternate filters to force a fresh stage each generation.
    let spec = |generation: u64| {
        let filters = if generation.is_multiple_of(2) {
            FILTERED
        } else {
            ""
        };
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "profiles": {{ "only": {{ "filter": [{filters}], "pick": "leaves" }} }},
              "bindings": [ {{ "match": {{ "model": "*" }}, "profile": "only" }} ]
            }}"#
        );
        let mut document: PolicySpec = serde_json::from_str(&text).expect("a document");
        document.generation = generation;
        let digest = document.digest().expect("the document digests");
        AppliedSpec::validate_digested(&document, digest, &catalog, &[])
            .expect("the table holds the stage")
    };
    let (store, now) = (MemoryStore::new(), Instant::now());
    store.apply(spec(1)).expect("the first");
    let older = store.snapshot();
    store.apply(spec(2)).expect("a later generation");
    issued(&store, 1, 2, now);
    let found = MemoryStore::sides(&store, A, LeaseId(1)).expect("a lease on file");
    let (inside, entered) = mpsc::channel();
    let (go, gone) = mpsc::channel();
    *left.gate.lock() = Some((inside, gone));
    let (third, fourth) = (spec(3), spec(4));
    let (stage, telling) = thread::scope(|scope| {
        // Dropped where this closure unwinds: a stage at the gate goes on.
        let go = go;
        let telling = scope.spawn(|| {
            told(&store, &older, &found, a_dispatch(now), None, |_, _| true);
            thread::current().id()
        });
        let entered = entered.recv_timeout(Duration::from_secs(30));
        let stage = entered.expect("a stage of the standing generation hears the word");
        store.apply(third).expect("a later generation");
        store.apply(fourth).expect("a later generation");
        go.send(()).expect("the stage waits for it");
        (stage, telling.join().expect("the telling's thread"))
    });
    let freed = left.dropped_on(stage);
    assert_eq!(freed, None, "the telling's end freed no stage");
    store.apply(spec(5)).expect("a later generation");
    assert_eq!(left.dropped_on(stage), Some(thread::current().id()));
    let dropped = left.dropped.lock();
    let on_the_telling = dropped.iter().filter(|(_, thread)| *thread == telling);
    assert_eq!(on_the_telling.count(), 0, "{dropped:?}");
}

/// A stale world or the gap between engine switch and publication costs one extra world load.
/// Timings in nanoseconds include two clock reads and exclude the file's turn.
#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn a_words_cost_in_its_three_states_measured() {
    use std::io::Write as _;

    const WORDS: u64 = 2_000;
    fn timed(store: &MemoryStore, world: &StoreSnapshot, lease: u64, at: Instant) -> u128 {
        let found = MemoryStore::sides(store, A, LeaseId(lease)).expect("a lease on file");
        let began = Instant::now();
        told(store, world, &found, a_dispatch(at), None, |_, _| true);
        began.elapsed().as_nanos()
    }
    let (store, now) = (Arc::new(MemoryStore::new()), Instant::now());
    let served = worker(&store, "http://a:8000");
    store.apply(counted(1)).expect("the first");
    for lease in 1..=3 * WORDS {
        issued_on(&store, lease, 1, served, now);
    }
    let current = store.snapshot();
    let in_force = (1..=WORDS).map(|lease| timed(&store, &current, lease, now));
    let in_force: Vec<u128> = in_force.collect();
    let window = Arc::new(Mutex::new(Vec::new()));
    let (inside, kept) = (Arc::clone(&store), Arc::clone(&window));
    seam::on_turn(move || {
        let standing = inside.snapshot();
        let leases = WORDS + 1..=2 * WORDS;
        let spans = leases.map(|lease| timed(&inside, &standing, lease, now));
        kept.lock().extend(spans);
    });
    store.apply(counted(2)).expect("a later generation");
    let behind = (2 * WORDS + 1..=3 * WORDS).map(|lease| timed(&store, &current, lease, now));
    let behind: Vec<u128> = behind.collect();
    let window = mem::take(&mut *window.lock());
    let states = [
        (
            "handed a world that holds the generation in force",
            in_force,
        ),
        ("handed a world of the generation before", behind),
        ("said inside an apply", window),
    ];
    let mut out = std::io::stdout();
    for (state, mut spans) in states {
        assert_eq!(spans.len() as u64, WORDS, "{state}");
        spans.sort_unstable();
        let (middle, ninth) = (spans[spans.len() / 2], spans[spans.len() * 9 / 10]);
        writeln!(
            out,
            "a word {state}, {WORDS} dispatches, ns (middle, ninth tenth): {middle} {ninth}"
        )
        .expect("stdout");
    }
}
