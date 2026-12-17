//! For these in-process pairs, call `Placement::decode_again` while `decode_chosen` is true,
//! after reporting the prefill send and before reporting its end. The same prefill object
//! must still be listed, though its position may change.
//! A successful call issues the decode. Sending a pending choice directly issues it at send
//! time. Ending prefill with the choice still pending discards it without issuing it.
//! In sequential dispatch, report prefill completion when it answers, then decode dispatch
//! at its own send and completion on the worker that took it.
//! Classic sequential dispatch sends the original decode after adding the prefill answer
//! (`model_gateway/src/routers/grpc/sequential_pd.rs`).

use super::*;
use crate::{
    engine::{
        decision_engine::DecodeRefused,
        in_process::{encode::EncodeLists, sheds::tests::rows as shed_rows},
        view::Session,
    },
    tracking::lease::TransportClass,
};

fn later(pair: PairLists<'_>) -> PlaceRequest<'_> {
    PlaceRequest {
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    }
}

/// The placement fills in the actual side and worker.
const SERVED: Outcome = Outcome {
    side: Side::Single,
    served: WorkerId(0),
    status: 200,
    class: TransportClass::Ok,
    ttft_micros: 0,
    tokens_in: 0,
    tokens_out: 0,
    duration_micros: 0,
    tokens_cached: 0,
};

fn word(heard: &str, worker: WorkerId) -> (String, WorkerId) {
    (heard.to_owned(), worker)
}

fn asked_again() -> (&'static InProcess, HeardBy) {
    paired_picking(false, DecodePick::AfterPrefill)
}

/// A failed call must preserve the decision, workers, IDs, pending choice and events still owed.
fn untaken(lists: &Lists, placement: &mut Placement<'_>, request: &PlaceRequest<'_>) -> Unplaced {
    let read = |placement: &Placement<'_>| {
        let ids = (placement.id(), placement.decode_id());
        let says = (placement.owes_events(), placement.decode_chosen());
        let shown = format!("{placement:?}");
        (lists.places(placement), ids, says, shown)
    };
    let before = read(placement);
    let answer = placement.decode_again(request);
    assert_eq!(read(placement), before, "the placement stands as it stood");
    answer.expect_err("no decode is taken")
}

/// As the decode picker, `Stated` records issue and release for both sides. Omitting `healthy`
/// lets an unready decode reach issue so the walk can reject it and expose its release data.
#[derive(Debug)]
struct Stated<T>(Arc<Mutex<Vec<(&'static str, T)>>>, fn(&Lease) -> T);

impl<T: fmt::Debug + Send> Lifecycle for Stated<T> {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.0.lock().push(("issued", (self.1)(lease)));
    }

    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        self.0.lock().push(("released", (self.1)(lease)));
    }
}

impl<T: fmt::Debug + Send> Picker for Stated<T> {
    fn name(&self) -> &'static str {
        "stated"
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

#[test]
fn a_decode_decided_again_is_picked_on_the_records_of_its_own_call() {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    for first in [0, 1] {
        let (named, other) = (&lists.decodes[first], &lists.decodes[1 - first]);
        other.increment_load();
        let mut placement = engine.place(&request).expect("a placement");
        let (prefill, decode) = lists.places(&placement);
        assert_eq!(decode, first, "the decode that holds no request");
        placement.sent(Side::Prefill);
        other.decrement_load();
        named.increment_load();
        assert_eq!(placement.decode_again(&request), Ok(()));
        assert_eq!(lists.places(&placement), (prefill, 1 - first));
        let ids = (lists.prefill_id(prefill), Some(lists.decode_id(1 - first)));
        assert_eq!((placement.id(), placement.decode_id()), ids);
        named.decrement_load();
    }
}

/// Issue names the top pick. Dispatch names the first ready decode its circuit breaker allows.
#[test]
fn a_decode_decided_again_passes_over_a_decode_that_cannot_be_sent_to() {
    for by_breaker in [false, true] {
        let (engine, heard) = asked_again();
        let lists = Lists::of(1, 3);
        let classes = lists.every();
        let request = later(lists.under(&classes, &Open));
        let mut placement = engine.place(&request).expect("a placement");
        assert_eq!(lists.places(&placement), (0, 0));
        placement.sent(Side::Prefill);

        let first = &lists.decodes[0];
        if by_breaker {
            for _ in 0..64 {
                if !first.circuit_breaker_can_execute() {
                    break;
                }
                first.record_circuit_breaker_outcome(false);
            }
            assert!(first.routing_state().healthy && !ready(first.as_ref()));
        } else {
            first.set_status(WorkerStatus::NotReady);
        }
        assert_eq!(placement.decode_again(&request), Ok(()));
        assert_eq!(lists.places(&placement), (0, 1));
        assert_eq!(placement.decode_id(), Some(lists.decode_id(1)));
        placement.sent(Side::Decode);
        let (prefill, passed, taken) =
            (lists.prefill_id(0), lists.decode_id(0), lists.decode_id(1));
        assert_eq!(
            said(&heard),
            [
                word("issued at 0", prefill),
                word("dispatched at 0", prefill),
                word("issued at 0", passed),
                word("dispatched at 1", taken),
            ],
            "by the breaker: {by_breaker}"
        );
    }
}

/// After release on `NoWorkers`, callers may retry, send the original decode or end prefill.
#[test]
fn a_decode_call_none_of_whose_decodes_holds_gives_its_side_up_and_may_be_asked_again() {
    let (engine, heard) = asked_again();
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let (prefill, lead, chosen) = (lists.prefill_id(0), lists.decode_id(0), lists.decode_id(1));
    let missed = || {
        let from = said(&heard).len();
        lists.decodes[0].set_status(WorkerStatus::NotReady);
        lists.decodes[1].set_status(WorkerStatus::Ready);
        let mut placement = engine.place(&request).expect("a placement");
        assert_eq!(lists.places(&placement), (0, 1));
        placement.sent(Side::Prefill);
        lists.decodes[1].set_status(WorkerStatus::NotReady);
        let answer = untaken(&lists, &mut placement, &request);
        assert_eq!(answer, Unplaced::NoWorkers);
        assert_eq!(
            said(&heard)[from..],
            [
                word("issued at 0", prefill),
                word("dispatched at 1", prefill),
                word("issued at 0", lead),
                word("released CommitFailed", lead),
            ]
        );
        placement
    };

    let mut asked = missed();
    lists.decodes[0].set_status(WorkerStatus::Ready);
    let from = said(&heard).len();
    assert_eq!(asked.decode_again(&request), Ok(()));
    assert_eq!(lists.places(&asked), (0, 0));
    asked.sent(Side::Decode);
    assert_eq!(
        said(&heard)[from..],
        [word("issued at 0", lead), word("dispatched at 0", lead)]
    );
    drop(asked);

    let mut sent = missed();
    lists.decodes[1].set_status(WorkerStatus::Ready);
    let from = said(&heard).len();
    sent.sent(Side::Decode);
    assert_eq!(lists.places(&sent), (0, 1));
    assert_eq!(
        said(&heard)[from..],
        [word("issued at 1", chosen), word("dispatched at 1", chosen)]
    );
    drop(sent);

    let mut ended = missed();
    let from = said(&heard).len();
    ended.ended(Side::Prefill, SERVED);
    assert!(!ended.owes_events());
    drop(ended);
    assert_eq!(said(&heard)[from..], [word("completed Ok", prefill)]);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// After issue and release at the failed call's size, a direct send uses the original token count.
#[test]
fn a_decode_call_that_takes_no_decode_leaves_the_first_calls_size_stated() {
    let sizes = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&sizes);
    let mut stages = StageRegistry::builtin();
    let size = |lease: &Lease| lease.tokens;
    let added = stages.picker("stated", move || Box::new(Stated(Arc::clone(&kept), size)));
    added.expect("a free name");
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    for (name, profile) in &mut document.profiles {
        let healthy = FilterSpec::Name("healthy".to_owned());
        profile.filter.retain(|filter| *filter != healthy);
        if name == "decode" {
            profile.pick = "stated".into();
        }
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the picker")));

    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let sized = |tokens: &'static [u32]| PlaceRequest {
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        ..later(lists.under(&classes, &Open))
    };
    let mut placement = engine.place(&sized(&[0; 8])).expect("a placement");
    placement.sent(Side::Prefill);
    lists.decodes[0].set_status(WorkerStatus::NotReady);
    let answer = untaken(&lists, &mut placement, &sized(&[0; 64]));
    assert_eq!(answer, Unplaced::NoWorkers);
    lists.decodes[0].set_status(WorkerStatus::Ready);
    placement.sent(Side::Decode);
    assert_eq!(
        *sizes.lock(),
        [
            ("issued", 8),
            ("issued", 64),
            ("released", 64),
            ("issued", 8)
        ]
    );
}

/// Issue and release use the later ID's session. A direct send reverts to the first session.
#[test]
fn a_decode_call_that_takes_no_decode_leaves_the_first_calls_session_stated() {
    let sessions = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&sessions);
    let mut stages = StageRegistry::builtin();
    let session = |lease: &Lease| (lease.side, lease.session);
    let added = stages.picker("stated", move || {
        Box::new(Stated(Arc::clone(&kept), session))
    });
    added.expect("a free name");
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let rid = KeySourceSpec {
        rid: true,
        ..KeySourceSpec::default()
    };
    document.view.routing_key = Some(RoutingKeySpec {
        sources: vec![rid],
        strip_lineage: false,
    });
    for (name, profile) in &mut document.profiles {
        let healthy = FilterSpec::Name("healthy".to_owned());
        profile.filter.retain(|filter| *filter != healthy);
        if name == "decode" {
            profile.pick = "stated".into();
        }
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the picker")));

    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let keyed = |id: &'static str| PlaceRequest {
        request_id: Some(id),
        ..later(lists.under(&classes, &Open))
    };
    let of_the_decode = |from: usize| -> Vec<(&'static str, Session)> {
        let heard = sessions.lock();
        let decode = heard[from..]
            .iter()
            .filter(|(_, stated)| stated.0 == Side::Decode);
        decode
            .map(|&(word, (_, session))| (word, session))
            .collect()
    };
    // Use a direct send to identify each request's original decode session.
    let stated = |id: &'static str| {
        let from = sessions.lock().len();
        let mut placement = engine.place(&keyed(id)).expect("a placement");
        placement.sent(Side::Prefill);
        placement.sent(Side::Decode);
        let words = of_the_decode(from);
        let [("issued", session)] = words[..] else {
            panic!("one issue of the decode side: {words:?}");
        };
        session
    };
    let (first, second) = (stated("first"), stated("second"));
    assert_ne!(first, Session::NONE, "a keyed request states a session");
    assert_ne!(first, second, "each request its own session");

    let from = sessions.lock().len();
    let mut placement = engine.place(&keyed("first")).expect("a placement");
    placement.sent(Side::Prefill);
    lists.decodes[0].set_status(WorkerStatus::NotReady);
    let answer = untaken(&lists, &mut placement, &keyed("second"));
    assert_eq!(answer, Unplaced::NoWorkers);
    lists.decodes[0].set_status(WorkerStatus::Ready);
    placement.sent(Side::Decode);
    assert_eq!(
        of_the_decode(from),
        [("issued", second), ("released", second), ("issued", first)]
    );
}

/// `decode_again_keyed` borrows a new or changed key from the request only if it's in the clear.
#[test]
fn a_decode_call_names_its_key_row_by_row_and_places_as_the_call_that_names_none() {
    /// The two request IDs and whether the later call supplies `x-hid`.
    type Row = (Option<&'static str>, Option<&'static str>, bool);
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let hidden = KeySourceSpec {
        header: Some("x-hid".to_owned()),
        ..KeySourceSpec::default()
    };
    let rid = KeySourceSpec {
        rid: true,
        ..KeySourceSpec::default()
    };
    document.view.routing_key = Some(RoutingKeySpec {
        sources: vec![hidden, rid],
        strip_lineage: false,
    });
    let hid = [("x-hid", "h-2")];
    // `x-hid` takes precedence over the request ID but stays hidden because the view omits it.
    // The keyed and plain calls must agree on refusal and placement.
    let order = |(first, again, by_header): Row, keyed: bool, sent: bool| {
        let engine = hosted(engine_of(&document));
        let lists = Lists::of(1, 2);
        let classes = lists.every();
        let (held, other) = (&lists.decodes[0], &lists.decodes[1]);
        other.increment_load();
        let asked = PlaceRequest {
            request_id: first,
            ..later(lists.under(&classes, &Open))
        };
        let mut placement = engine.place(&asked).expect("a placement");
        assert_eq!(lists.places(&placement), (0, 0));
        if sent {
            placement.sent(Side::Prefill);
        }
        other.decrement_load();
        held.increment_load();
        let mut called = PlaceRequest {
            request_id: again,
            ..later(lists.under(&classes, &Open))
        };
        if by_header {
            called.headers = &hid;
        }
        let answer = if keyed {
            let named = placement.decode_again_keyed(&called);
            if let (Ok(Some(key)), Some(id)) = (&named, again) {
                assert!(ptr::eq(*key, id), "the request's own text");
            }
            named.map(|key| key.map(str::to_owned))
        } else {
            placement.decode_again(&called).map(|()| None)
        };
        (answer, lists.places(&placement))
    };
    let rows: [(Row, Option<&str>); 4] = [
        ((Some("one"), Some("one"), false), None),
        ((Some("one"), Some("two"), false), Some("two")),
        ((None, Some("two"), false), Some("two")),
        ((Some("one"), Some("two"), true), None),
    ];
    for (row, named) in rows {
        let keyed = order(row, true, true);
        assert_eq!(keyed, (Ok(named.map(str::to_owned)), (0, 1)), "{row:?}");
        let plain = order(row, false, true);
        assert_eq!(plain, (Ok(None), (0, 1)), "{row:?}, with no key named");
        let out_of_turn = DecisionRefused::Decode(DecodeRefused::PrefillNotHeld);
        let refused = (Err(Unplaced::Refused(out_of_turn)), (0, 0));
        assert_eq!(order(row, true, false), refused, "{row:?}");
        assert_eq!(order(row, false, false), refused, "{row:?}");
    }
}

/// A rule panic during the walk propagates after one release and leaves the original choice open.
#[test]
fn a_rule_that_panics_inside_a_decode_decided_again_loses_no_lease() {
    let (engine, heard) = asked_again();
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let fails = Cell::new(false);
    let admits = |_: &dyn Worker| -> bool {
        assert!(!fails.get(), "the route's rule failed");
        true
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..later(lists.under(&classes, &Open))
    };
    let (prefill, decode) = (lists.prefill_id(0), lists.decode_id(0));
    let met = || {
        let from = said(&heard).len();
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Prefill);
        let read = |placement: &Placement<'_>| {
            let ids = (placement.id(), placement.decode_id());
            let shown = format!("{placement:?}");
            (lists.places(placement), ids, placement.owes_events(), shown)
        };
        let before = read(&placement);
        fails.set(true);
        let asked = catch_unwind(AssertUnwindSafe(|| {
            placement.decode_again(&request).is_ok()
        }));
        fails.set(false);
        assert!(asked.is_err(), "the rule's panic reaches the caller");
        assert_eq!(read(&placement), before, "the placement stands as it stood");
        assert_eq!(
            said(&heard)[from..],
            [
                word("issued at 0", prefill),
                word("dispatched at 0", prefill),
                word("issued at 0", decode),
                word("released CommitFailed", decode),
            ]
        );
        placement
    };

    let mut asked = met();
    let from = said(&heard).len();
    assert_eq!(asked.decode_again(&request), Ok(()));
    asked.sent(Side::Decode);
    asked.ended(Side::Prefill, SERVED);
    asked.ended(Side::Decode, SERVED);
    assert!(!asked.owes_events());
    assert_eq!(
        said(&heard)[from..],
        [
            word("issued at 0", decode),
            word("dispatched at 0", decode),
            word("completed Ok", prefill),
            word("completed Ok", decode),
        ]
    );
    drop(asked);

    let dropped = met();
    let from = said(&heard).len();
    drop(dropped);
    assert_eq!(said(&heard)[from..], [word("completed Cancelled", prefill)]);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The engine catches this admission panic before issue, so the refusal produces no lease event.
#[test]
fn a_decode_decision_that_panics_is_refused_and_leaves_the_first_decode_chosen() {
    let (engine, heard) = asked_again();
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Prefill);
    let at_send = said(&heard);

    let failing = Gates(|_| true, |_| panic!("the caller's admission failed"));
    let again = later(lists.under(&classes, &failing));
    let answer = untaken(&lists, &mut placement, &again);
    assert_eq!(answer, Unplaced::Refused(DecisionRefused::Faulted));
    assert_eq!(engine.faults(), 1);
    assert_eq!(said(&heard), at_send, "a refused call issues nothing");

    placement.sent(Side::Decode);
    let decode = lists.decode_id(0);
    assert_eq!(
        said(&heard)[at_send.len()..],
        [word("issued at 0", decode), word("dispatched at 0", decode)]
    );
}

/// A shed on the later call refuses no new request, so it leaves the refusal count unchanged.
#[test]
fn a_decode_call_that_sheds_is_answered_by_name_and_leaves_the_first_decode_chosen() {
    let (engine, heard) = asked_again();
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Prefill);
    let (prefill, decode) = (lists.prefill_id(0), lists.decode_id(0));
    let at_send = [
        word("issued at 0", prefill),
        word("dispatched at 0", prefill),
    ];

    // The later call uses its own partner classes.
    let alone = PartnerClasses::number(1, [&[0_u32; 0][..]]);
    let again = later(lists.under(&alone, &Open));
    let answer = untaken(&lists, &mut placement, &again);
    let by_name = matches!(
        answer,
        Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "partners",
            ..
        }
    );
    assert!(by_name, "{answer:?}");
    assert_eq!(said(&heard), at_send, "a shed issues nothing");
    assert!(shed_rows(engine).is_empty(), "the call refused no request");

    placement.sent(Side::Decode);
    placement.ended(Side::Prefill, SERVED);
    placement.ended(Side::Decode, SERVED);
    assert!(!placement.owes_events());
    assert_eq!(
        said(&heard)[at_send.len()..],
        [
            word("issued at 0", decode),
            word("dispatched at 0", decode),
            word("completed Ok", prefill),
            word("completed Ok", decode),
        ]
    );

    let refused = engine.place(&again).map(|_| ());
    assert!(matches!(refused, Err(Unplaced::Shed { .. })), "{refused:?}");
    let shed = r#"smg_policy_sheds_total{reason="no-endpoints",name="partnered"} 1"#;
    assert_eq!(shed_rows(engine), [shed]);
}

fn prefill_at(url: &str) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::from_spec(WorkerSpec {
        worker_type: WorkerType::Prefill,
        ..WorkerSpec::new(url)
    })
    .health_config(no_health_check())
    .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

/// Republish both lists while preserving the decode objects.
fn relisted(first: &Lists, prefills: Vec<Arc<dyn Worker>>) -> Lists {
    let prefills: Arc<[Arc<dyn Worker>]> = prefills.into();
    let decodes = Arc::clone(&first.decodes);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    Lists {
        prefills,
        decodes,
        published,
    }
}

/// Reuse the address and ID with a fresh worker object.
fn registered_again(first: &Lists) -> Lists {
    relisted(first, vec![prefill_at(first.prefills[0].url())])
}

fn prefill_gone(answer: Unplaced) -> bool {
    matches!(
        answer,
        Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "prefill-gone",
            side: Some(PairSide::Prefill),
            ..
        }
    )
}

/// A replacement prefill has its own pairing facts even if its partner happens to match.
#[test]
fn a_decode_call_behind_a_prefill_registered_again_takes_no_worker() {
    for partner in [1_u32, 0] {
        let (engine, heard) = asked_again();
        let lists = Lists::of(1, 2);
        let first = PartnerClasses::number(2, [&[0_u32][..]]);
        let request = later(lists.under(&first, &Open));
        let mut placement = engine.place(&request).expect("a placement");
        assert_eq!(lists.places(&placement), (0, 0));
        placement.sent(Side::Prefill);
        let (prefill, decode) = (lists.prefill_id(0), lists.decode_id(0));
        let at_send = [
            word("issued at 0", prefill),
            word("dispatched at 0", prefill),
        ];

        let again = registered_again(&lists);
        assert_eq!(again.prefill_id(0), prefill, "one address, one id");
        let classes = PartnerClasses::number(2, [&[partner][..]]);
        let call = later(again.under(&classes, &Open));
        let answer = untaken(&lists, &mut placement, &call);
        assert!(prefill_gone(answer), "partner {partner}: {answer:?}");
        assert_eq!(said(&heard), at_send, "a shed issues nothing");
        assert!(placement.decode_chosen(), "partner {partner}");

        placement.sent(Side::Decode);
        assert_eq!(
            said(&heard)[at_send.len()..],
            [word("issued at 0", decode), word("dispatched at 0", decode)],
            "partner {partner}"
        );
    }
}

#[test]
fn a_decode_call_finds_its_prefills_object_at_another_place() {
    let (engine, _) = asked_again();
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let mut placement = engine.place(&request).expect("a placement");
    assert_eq!(lists.places(&placement), (0, 0));
    placement.sent(Side::Prefill);
    lists.decodes[0].set_status(WorkerStatus::NotReady);

    let ahead = prefill_at("grpc://prefill-ahead:9000");
    let grown = relisted(&lists, vec![ahead, Arc::clone(&lists.prefills[0])]);
    let both = grown.every();
    let call = later(grown.under(&both, &Open));
    assert_eq!(placement.decode_again(&call), Ok(()));
    assert_eq!(lists.places(&placement), (0, 1));
}

#[test]
fn a_decode_call_behind_a_prefill_that_left_its_list_names_it_gone() {
    let (engine, _) = asked_again();
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Prefill);

    let other = relisted(&lists, vec![prefill_at("grpc://prefill-other:9000")]);
    let call = later(other.under(&classes, &Open));
    let answer = untaken(&lists, &mut placement, &call);
    assert!(prefill_gone(answer), "{answer:?}");
}

/// Identity checks match the engine's held-prefill order: the held slot first, then the first ID match.
#[test]
fn a_decode_call_over_a_list_that_holds_an_id_twice_reads_the_row_its_decision_reads() {
    let (engine, _) = asked_again();
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let mut placement = engine.place(&request).expect("a placement");
    assert_eq!(lists.places(&placement), (0, 0));
    placement.sent(Side::Prefill);
    lists.decodes[0].set_status(WorkerStatus::NotReady);

    let other = prefill_at("grpc://prefill-other:9000");
    let again = prefill_at(lists.prefills[0].url());
    // Duplicating an unrelated ID disables unique-ID indexing for the whole list.
    let doubled = relisted(&lists, vec![again, Arc::clone(&other), Arc::clone(&other)]);
    let all = doubled.every();
    let call = later(doubled.under(&all, &Open));
    let answer = untaken(&lists, &mut placement, &call);
    assert!(prefill_gone(answer), "{answer:?}");

    let own = Arc::clone(&lists.prefills[0]);
    let moved = relisted(&lists, vec![Arc::clone(&other), other, own]);
    let all = moved.every();
    let call = later(moved.under(&all, &Open));
    assert_eq!(placement.decode_again(&call), Ok(()));
    assert_eq!(lists.places(&placement), (0, 1));
}

/// If a replacement with the same ID takes the held slot while the original moves, shed instead of using the replacement's partners.
#[test]
fn a_decode_call_sheds_when_a_replacement_takes_the_held_prefills_slot_while_the_original_moves() {
    let (engine, _) = asked_again();
    let lists = Lists::of(2, 3);
    let initial = PartnerClasses::number(3, [&[][..], &[0u32, 1][..]]);
    let request = later(lists.under(&initial, &Open));
    let mut placement = engine.place(&request).expect("a placement");
    assert_eq!(lists.places(&placement), (1, 0));
    placement.sent(Side::Prefill);

    let original = Arc::clone(&lists.prefills[1]);
    let replacement = prefill_at(original.url());
    assert!(!Arc::ptr_eq(&original, &replacement));
    // `[P0, P0']` puts `P0` at slot 0 and its replacement at held slot 1 with disjoint partners.
    let shifted = relisted(
        &lists,
        vec![Arc::clone(&original), Arc::clone(&replacement)],
    );
    let disjoint = PartnerClasses::number(3, [&[0u32][..], &[2u32][..]]);
    let call = later(shifted.under(&disjoint, &Open));
    let answer = untaken(&lists, &mut placement, &call);
    assert!(prefill_gone(answer), "{answer:?}");

    // Mirror case: `[P0', P0]` leaves `P0` at held slot 1, so decode uses `P0`'s partners.
    lists.decodes[0].set_status(WorkerStatus::NotReady);
    let ahead = relisted(&lists, vec![replacement, original]);
    let mirror = PartnerClasses::number(3, [&[2u32][..], &[0u32, 1][..]]);
    let call = later(ahead.under(&mirror, &Open));
    assert_eq!(placement.decode_again(&call), Ok(()));
    assert_eq!(lists.places(&placement), (1, 1));
}

/// The turn check precedes the prefill identity check, even on a list with a replacement.
#[test]
fn every_decode_call_of_a_placement_is_held_to_its_prefills_object() {
    let (engine, _) = asked_again();
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let again = registered_again(&lists);
    let pair = again.under(&classes, &Open);
    let call = later(pair);

    let mut placement = engine.place(&request).expect("a placement");
    let waits = DecisionRefused::Decode(DecodeRefused::PrefillNotHeld);
    let answer = untaken(&lists, &mut placement, &call);
    assert_eq!(answer, Unplaced::Refused(waits));
    placement.sent(Side::Prefill);
    let answer = placement.decode_again_keyed(&call);
    let answer = answer.expect_err("no decode is taken");
    assert!(prefill_gone(answer), "the keyed call: {answer:?}");

    let encoders = PublishedList::new(pool(0));
    let three = EncodeLists {
        pair,
        encoders: encoders.lent(),
        encoders_places: None,
        encoders_stalled: &[],
        encoders_held: &[],
        facts: &[],
        prefill_classes: &[],
        prepared_input: false,
    };
    let encode = PlaceRequest {
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let answer = untaken(&lists, &mut placement, &encode);
    assert!(
        prefill_gone(answer),
        "an encode request's lists: {answer:?}"
    );

    let split = engine.place(&request).expect("a placement");
    let (mut prefill, decode) = split.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    prefill.sent();
    let answer = decode.decode_again(&call).err();
    let answer = answer.expect("no decode is taken");
    assert!(prefill_gone(answer), "the decode side's call: {answer:?}");
}

/// `decode_chosen` alone cannot rule out an early call. Out-of-turn calls make no decision.
#[test]
fn a_decode_call_out_of_turn_is_refused_by_name_and_says_nothing() {
    let (engine, heard) = asked_again();
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let refused = |placement: &mut Placement<'_>, why: DecodeRefused| {
        let before = said(&heard);
        let waits = why == DecodeRefused::PrefillNotHeld;
        assert_eq!(placement.decode_chosen(), waits, "{why:?}");
        let answer = untaken(&lists, placement, &request);
        assert_eq!(answer, Unplaced::Refused(DecisionRefused::Decode(why)));
        assert_eq!(said(&heard), before, "{why:?}");
    };

    let mut placement = engine.place(&request).expect("a placement");
    refused(&mut placement, DecodeRefused::PrefillNotHeld);
    placement.sent(Side::Prefill);
    assert!(placement.decode_chosen(), "across the prefill's send");
    assert_eq!(placement.decode_again(&request), Ok(()));
    refused(&mut placement, DecodeRefused::DecodeStands);
    placement.sent(Side::Decode);
    placement.ended(Side::Decode, SERVED);
    refused(&mut placement, DecodeRefused::DecodeStands);
    placement.ended(Side::Prefill, SERVED);
    refused(&mut placement, DecodeRefused::NoLease);
    drop(placement);

    let mut sent = engine.place(&request).expect("a placement");
    sent.sent(Side::Prefill);
    sent.sent(Side::Decode);
    refused(&mut sent, DecodeRefused::DecodeStands);
    drop(sent);

    let mut ended = engine.place(&request).expect("a placement");
    ended.sent(Side::Prefill);
    ended.ended(Side::Prefill, SERVED);
    refused(&mut ended, DecodeRefused::NoLease);
}

/// Dropping between sends cancels an outstanding prefill and releases the decode only if issued.
#[test]
fn the_stages_hear_a_decode_decided_again_at_its_call_its_send_and_its_end() {
    let (engine, heard) = asked_again();
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let (prefill, lead, taken) = (lists.prefill_id(0), lists.decode_id(0), lists.decode_id(1));
    let at_send = [
        word("issued at 0", prefill),
        word("dispatched at 0", prefill),
    ];

    let mut dropped = engine.place(&request).expect("a placement");
    dropped.sent(Side::Prefill);
    drop(dropped);
    let mut expected = at_send.to_vec();
    expected.push(word("completed Cancelled", prefill));
    assert_eq!(said(&heard), expected);

    let mut dropped = engine.place(&request).expect("a placement");
    dropped.sent(Side::Prefill);
    assert_eq!(dropped.decode_again(&request), Ok(()));
    drop(dropped);
    expected.extend(at_send.iter().cloned());
    expected.extend([
        word("issued at 0", lead),
        word("completed Cancelled", prefill),
        word("released Abandoned", lead),
    ]);
    assert_eq!(said(&heard), expected);

    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Prefill);
    lists.decodes[0].set_status(WorkerStatus::NotReady);
    expected.extend(at_send.iter().cloned());
    assert_eq!(said(&heard), expected);

    assert_eq!(placement.decode_again(&request), Ok(()));
    expected.push(word("issued at 0", lead));
    assert_eq!(said(&heard), expected, "the issue, at the call");

    placement.ended(Side::Prefill, SERVED);
    expected.push(word("completed Ok", prefill));
    assert_eq!(said(&heard), expected, "the prefill's end, at its answer");
    assert!(placement.owes_events(), "the decode is still owed");

    placement.sent(Side::Decode);
    expected.push(word("dispatched at 1", taken));
    assert_eq!(said(&heard), expected, "the dispatch, at the send");

    placement.ended(Side::Decode, SERVED);
    expected.push(word("completed Ok", taken));
    assert_eq!(said(&heard), expected, "the end, on the decode taken");
    assert!(!placement.owes_events());
    drop(placement);
    assert_eq!(said(&heard), expected, "a drop says nothing more");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A decode booked with prefill never stands chosen. A single has no decode even with a lease.
#[test]
fn a_decode_that_never_stood_chosen_takes_no_decode_call() {
    let not_chosen = Unplaced::Refused(DecisionRefused::Decode(DecodeRefused::NotChosen));
    for (pick, asks) in [
        (DecodePick::AfterPrefill, false),
        (DecodePick::WithPrefill, true),
    ] {
        let (engine, heard) = paired_picking(false, pick);
        let lists = Lists::of(1, 2);
        let classes = lists.every();
        let pair = lists.under(&classes, &Open);
        let first = PlaceRequest {
            decode_again: asks,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        let mut placement = engine.place(&first).expect("a placement");
        assert!(!placement.decode_chosen(), "{pick:?}");
        placement.sent(Side::Prefill);
        let answer = untaken(&lists, &mut placement, &later(pair));
        assert_eq!(answer, not_chosen, "{pick:?}");
        placement.sent(Side::Decode);
        let (prefill, decode) = (lists.prefill_id(0), lists.decode_id(0));
        assert_eq!(
            said(&heard),
            [
                word("issued at 0", prefill),
                word("issued at 0", decode),
                word("dispatched at 0", prefill),
                word("dispatched at 0", decode),
            ],
            "{pick:?}"
        );
    }

    let workers = pool(1);
    let engines = [
        (in_order(false).0, true),
        (hosted(preset("round_robin")), false),
    ];
    for (engine, leased) in engines {
        let members = PublishedList::new(Arc::clone(&workers));
        let single = PlaceRequest {
            decode_again: true,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let mut placement = engine.place(&single).expect("a placement");
        placement.sent(Side::Single);
        assert_eq!(placement.owes_events(), leased);
        assert!(!placement.decode_chosen());
        assert_eq!(placement.decode_again(&single).err(), Some(not_chosen));
        assert_eq!(placement.owes_events(), leased);
        assert!(placement.decode.is_none());
    }
}

/// The soft filter avoids tried decodes only while an untried one remains.
#[test]
fn a_decode_decided_again_reads_what_its_request_tried() {
    for tries in [false, true] {
        let (engine, _) = asked_again();
        let lists = Lists::of(1, 2);
        let classes = lists.every();
        let request = later(lists.under(&classes, &Open));
        let mut placement = engine.place(&request).expect("a placement");
        assert_eq!(lists.places(&placement), (0, 0));
        placement.sent(Side::Prefill);
        let tried = [lists.decode_id(0)];
        let again = PlaceRequest {
            tried: if tries { &tried[..] } else { &[] },
            attempt: u8::from(tries),
            ..later(lists.under(&classes, &Open))
        };
        assert_eq!(placement.decode_again(&again), Ok(()));
        assert_eq!(lists.places(&placement), (0, usize::from(tries)));
    }
}

#[test]
fn a_decode_decided_again_over_an_encode_requests_lists_reads_its_pairs_decodes() {
    let (engine, _) = asked_again();
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let mut placement = engine.place(&later(pair)).expect("a placement");
    assert_eq!(lists.places(&placement), (0, 0));
    placement.sent(Side::Prefill);
    lists.decodes[0].set_status(WorkerStatus::NotReady);
    let encoders = PublishedList::new(pool(0));
    let three = EncodeLists {
        pair,
        encoders: encoders.lent(),
        encoders_places: None,
        encoders_stalled: &[],
        encoders_held: &[],
        facts: &[],
        prefill_classes: &[],
        prepared_input: false,
    };
    let again = PlaceRequest {
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    assert_eq!(placement.decode_again(&again), Ok(()));
    assert_eq!(lists.places(&placement), (0, 1));
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "sent behind the end of both its sides")]
fn a_chosen_decode_sent_behind_its_prefills_end_stops_a_debug_build() {
    let (engine, _) = asked_again();
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Prefill);
    placement.ended(Side::Prefill, SERVED);
    placement.sent(Side::Decode);
}

/// A repeated send is harmless here because booking both sides left no pending choice to lose.
#[test]
fn a_decode_send_said_again_behind_both_ends_of_a_pair_booked_whole_says_nothing() {
    for (pick, asks) in [
        (DecodePick::AfterPrefill, false),
        (DecodePick::WithPrefill, true),
    ] {
        let (engine, heard) = paired_picking(false, pick);
        let lists = Lists::of(1, 1);
        let classes = lists.every();
        let request = PlaceRequest {
            decode_again: asks,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Prefill);
        placement.sent(Side::Decode);
        placement.ended(Side::Prefill, SERVED);
        placement.ended(Side::Decode, SERVED);
        let ended = said(&heard);
        assert_eq!(ended.len(), 6, "{pick:?}");
        placement.sent(Side::Decode);
        assert_eq!(said(&heard), ended, "{pick:?}");
        assert!(!placement.owes_events());
    }
}

/// Callers must leave worker IDs to `place` on both calls.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the decode stands at the target's position")]
fn a_decode_list_that_states_worker_ids_is_told_at_its_decode_call_in_a_debug_build() {
    let (engine, _) = asked_again();
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Prefill);
    let stated = PublishedList::with_facts(Arc::clone(&lists.decodes), |_| FixedFacts {
        id: Some(WorkerId(7)),
        ..FixedFacts::default()
    });
    let again = later(PairLists {
        decode: stated.lent(),
        ..lists.under(&classes, &Open)
    });
    let _ = placement.decode_again(&again);
}

/// The sent-prefix record must include the decode reached after the rule rejected the first choice.
#[test]
fn a_prompt_whose_decode_was_decided_past_a_refused_decode_goes_to_it_again() {
    let mut document = PolicySpec::pair_presets("cache_aware", "cache_aware").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let engine = hosted(InProcess::new(spec));
    let lists = Lists::of(1, 3);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let tokens: Vec<u32> = (1_000..5_096).collect();
    let prompt = Prompt {
        tokens: Some(&tokens),
        ..Prompt::NONE
    };
    let first = PlaceRequest {
        prompt,
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let mut placement = engine.place(&first).expect("a placement");
    let chosen = lists.places(&placement);
    placement.sent(Side::Prefill);
    let refused = lists.decodes[chosen.1].url().to_owned();
    let rule = |worker: &dyn Worker| worker.url() != refused;
    let again = PlaceRequest {
        prompt,
        decode_again: true,
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    assert_eq!(placement.decode_again(&again), Ok(()));
    let to = lists.places(&placement);
    assert_ne!(to.1, chosen.1, "past the refused decode");
    placement.sent(Side::Decode);
    placement.ended(Side::Prefill, SERVED);
    placement.ended(Side::Decode, SERVED);
    drop(placement);
    // Exclude the first choice because it retains the entry from the initial decision.
    let sent = Arc::clone(&lists.decodes[to.1]);
    let stays = |decode: &&Arc<dyn Worker>| decode.url() != refused;
    let decodes: Arc<[Arc<dyn Worker>]> = lists.decodes.iter().filter(stays).cloned().collect();
    let rest = Lists {
        published: [&lists.prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list))),
        prefills: Arc::clone(&lists.prefills),
        decodes,
    };
    let partners = rest.every();
    let two = rest.under(&partners, &Open);
    let other = |worker: &dyn Worker| worker.url() != sent.url();
    let leading = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens[..3_072]),
            ..Prompt::NONE
        },
        admits: Some(&other),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(two))
    };
    drop(engine.place(&leading).expect("a placement"));
    let stated = PlaceRequest {
        prompt,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(two))
    };
    let went: Vec<_> = (0..16)
        .map(|_| rest.places(&engine.place(&stated).expect("a placement")))
        .collect();
    let to = (0, usize::from(!Arc::ptr_eq(&rest.decodes[0], &sent)));
    assert_eq!(went, [to; 16], "the decode the prompt was sent to");

    // A panic inside the decision must reach the caller even though a second check would admit.
    let mut placement = engine.place(&first).expect("a placement");
    let stood = lists.places(&placement);
    placement.sent(Side::Prefill);
    let asked = Cell::new(false);
    let once = |_: &dyn Worker| -> bool {
        if asked.replace(true) {
            return true;
        }
        panic!("the route's rule failed")
    };
    let failing = PlaceRequest {
        prompt,
        decode_again: true,
        admits: Some(&once),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let raised = catch_unwind(AssertUnwindSafe(|| {
        placement.decode_again(&failing).is_ok()
    }));
    assert!(raised.is_err(), "the rule's panic reaches the caller");
    assert_eq!(
        lists.places(&placement),
        stood,
        "on the decode first chosen"
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}
