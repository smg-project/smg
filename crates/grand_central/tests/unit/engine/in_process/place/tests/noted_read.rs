use super::*;

const NAME: &str = "turns-its-pick";

type Words = Arc<Mutex<Vec<&'static str>>>;

#[derive(Debug)]
struct TurnsItsPick {
    list: Arc<[Arc<dyn Worker>]>,
    heard: Words,
}

impl Lifecycle for TurnsItsPick {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, _: &Lease, _: &Decision) {
        self.heard.lock().push("issued");
        self.list[0].set_status(WorkerStatus::NotReady);
    }

    fn on_released(&self, _: &Lease, _: ReleaseReason) {
        self.heard.lock().push("released");
    }
}

impl Picker for TurnsItsPick {
    fn name(&self) -> &'static str {
        NAME
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn picks_alone(&self) -> bool {
        true
    }

    fn pick_alone(&self, _: &PoolWord<'_>, keep: &mut dyn FnMut(usize) -> bool) -> Option<usize> {
        keep(0).then_some(0)
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        push_drawn(candidates, kept, out);
    }
}

fn turning(list: &Arc<[Arc<dyn Worker>]>) -> (&'static InProcess, Words) {
    let heard = Words::default();
    let (workers, kept) = (Arc::clone(list), Arc::clone(&heard));
    let mut stages = StageRegistry::builtin();
    let added = stages.picker(NAME, move || {
        Box::new(TurnsItsPick {
            list: Arc::clone(&workers),
            heard: Arc::clone(&kept),
        })
    });
    added.expect("a free picker name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("random");
    profile.expect("the random profile").pick = NAME.into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]).expect("a valid document");
    let engine = hosted(InProcess::new(spec));
    let in_force = engine.spec();
    let place = in_force.place_for(MODEL, Phase::Single);
    assert!(matches!(place, Place::Alone(_)), "{place:?}");
    (engine, heard)
}

#[test]
fn a_noted_pick_is_placed_on_its_one_read_of_its_worker() {
    let list = pool(4);
    let (engine, heard) = turning(&list);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let placement = engine.place(&request).expect("a placement");
    assert!(placement.owes_events(), "the pick has a lease");
    let read = Arc::ptr_eq(&placement.worker, &list[0]);
    assert!(read, "the worker the pick read");
    assert_eq!(*heard.lock(), ["issued"], "one lease, kept");
}

#[test]
fn a_ruled_requests_noted_pick_is_read_again_at_its_walk() {
    let list = pool(4);
    let (engine, heard) = turning(&list);
    let members = PublishedList::new(Arc::clone(&list));
    let admits = |_: &dyn Worker| true;
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    let read = Arc::ptr_eq(&placement.worker, &list[0]);
    assert!(!read, "the walk read the worker again");
    assert_eq!(*heard.lock(), ["issued", "released", "issued"]);
}
