//! The cases of the one placing call where its host holds no answer
//! ([`InProcess::place_by`] with `None`): it is the engine's own call
//! ([`InProcess::place`]) over the same request, placed and refused, and
//! it says no word. Every build of the engine in process runs them: where
//! no client of a controller is built, the answer's type has no value. The
//! cases of an answer held stand with the asked call's.

use smg_worker::registry::Generation;

use super::*;

/// A host's value of a generation of workers: the answer's type is named
/// over it. No case here holds an answer, and none makes such a value.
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

/// `request` placed by the one call of a host that holds no answer for it.
/// A `None` written by hand names the answer's type.
fn by_none<'a>(
    engine: &'static InProcess,
    request: &PlaceRequest<'a>,
) -> (Result<Placement<'a>, Unplaced>, Option<GivenUp>) {
    engine.place_by(request, None::<Asked<'_, Lists>>)
}

/// With no answer held, the one call places as the engine's own call does.
/// The two calls are made by turns over one list, and each takes one turn
/// of it: every call is answered the worker behind the one before. Each
/// placement names the profile that picked and owes nothing, and the one
/// call says no word.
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

/// With no answer held, the one call refuses as the engine's own call
/// does, and says no word: a request over no list, one whose demand no
/// worker of its list meets, one that states items over a single list,
/// and one over a list none of whose workers is ready.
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
