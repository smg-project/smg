use smg_worker::registry::Generation;

use super::*;

#[derive(Debug)]
struct Lists(Arc<[Arc<dyn Worker>]>);

impl Generation for Lists {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        Self(members)
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.0
    }
}

fn by_none<'a>(
    engine: &'static InProcess,
    request: &PlaceRequest<'a>,
) -> (Result<Placement<'a>, Unplaced>, Option<GivenUp>) {
    engine.place_by(request, None::<Asked<'_, Lists>>)
}

#[test]
fn with_no_answer_the_one_call_places_as_the_engines_own_call() {
    let engine = hosted(preset("round_robin"));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let mut before = None;
    for turn in 0..12 {
        let placed = if turn % 2 == 0 {
            engine.place(&request)
        } else {
            let (placed, gave_up) = by_none(engine, &request);
            assert_eq!(gave_up, None, "no answer was held");
            placed
        };
        let placement = placed.expect("a placement");
        assert!(!placement.owes_events() && placement.decode.is_none());
        assert_eq!(
            (placement.profile, placement.routing_key),
            ("round_robin", None)
        );
        let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = list.iter().position(taken).expect("a worker of the list");
        if let Some(before) = before {
            assert_eq!(at, (before + 1) % 4, "turn {turn} takes one turn");
        }
        before = Some(at);
    }
}

#[test]
fn with_no_answer_the_one_call_refuses_as_the_engines_own_call() {
    let engine = hosted(preset("round_robin"));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    let refused = |request: &PlaceRequest<'_>, emptied: &str| {
        let own = engine.place(request).err();
        let named = matches!(own, Some(Unplaced::Shed { emptied_by, .. }) if emptied_by == emptied);
        assert!(named, "the engine's own refusal: {own:?}");
        let (placed, gave_up) = by_none(engine, request);
        assert_eq!(placed.err(), own);
        assert_eq!(gave_up, None, "no answer was held");
    };
    refused(&PlaceRequest::of(MODEL, WorkerLists::None), "none");
    let demands = Demands {
        vision: true,
        ..Demands::default()
    };
    let demanding = PlaceRequest {
        demands,
        ..PlaceRequest::of(MODEL, lists)
    };
    refused(&demanding, "vision");
    let encoding = PlaceRequest {
        encode: Some(EncodeItems::default()),
        ..PlaceRequest::of(MODEL, lists)
    };
    refused(&encoding, "encode-items");
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    refused(&PlaceRequest::of(MODEL, lists), "healthy");
}
