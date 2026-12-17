//! Binding labels restrict the host's places before demands apply. If labels empty a required
//! list, `binding-labels` sheds in prefill, decode, then encoder order. An encoder label shed
//! names no side. With no items, only the pair needs a match.
//!
//! Decode numbers start at zero among the host's places that meet demand and any image
//! requirement. Labels do not renumber them. At lookup, a decode excluded by labels gives
//! the same `target-worker` miss as a number past the end.

use std::collections::BTreeSet;

use super::*;

const MODEL: &str = "model-a";

const NONE_CARRIES: Option<&str> = Some("binding-labels");

/// Only `model` requires `tier=gold`. Other models use the unrestricted binding.
fn gold(model: &str) -> AppliedSpec {
    let preset = "round_robin";
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    let rest = document.bindings[0].clone();
    let mut held = rest.clone();
    held.matcher.model = model.into();
    held.labels = vec!["tier=gold".into()];
    document.bindings = vec![held, rest];
    document.view.labels = vec!["tier=gold".into()];
    let catalog = StageRegistry::builtin().holding_labels();
    AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document")
}

/// `carries` marks gold workers in prefill, decode, encoder order.
fn carrying(spec: AppliedSpec, carries: [&[bool]; 3]) -> Host {
    let [prefills, decodes, encoders] = carries.map(<[bool]>::len);
    let mut host = Host::under(spec, prefills, decodes, encoders);
    for (list, carries) in carries.into_iter().enumerate() {
        let made = |(place, &gold): (usize, &bool)| {
            let made = <BasicWorkerBuilder>::new(url(list, place))
                .model(ModelCard::new(MODEL))
                .health_config(no_health_check());
            let made = if gold {
                made.label("tier", "gold")
            } else {
                made
            };
            let worker = made.build();
            worker.set_status(WorkerStatus::Ready);
            Arc::new(worker) as Arc<dyn Worker>
        };
        let workers = carries.iter().enumerate().map(made).collect();
        host.lists[list] = PublishedList::with_facts(workers, |_| FixedFacts::default());
    }
    host
}

/// One class lets every encoder hand off to every prefill.
fn one_class(encoders: usize, prefills: usize) -> (Vec<EncoderFacts>, Vec<u32>) {
    (vec![of(1); encoders], vec![1; prefills])
}

fn taken(host: &mut Host, keys: &[Identity<'_>]) -> [BTreeSet<usize>; 3] {
    let [prefills, _, encoders] = [0, 1, 2].map(|list| host.lists[list].workers().len());
    let said = one_class(encoders, prefills);
    let said = (said.0.as_slice(), said.1.as_slice());
    let mut lists = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
    let mut placed = EncodePlaced::new();
    for seed in 0..32 {
        host.seed = seed;
        let (decision, prefill, encoders) = host.decide(said, keys, None, &mut placed);
        lists[0].extend(prefill);
        lists[1].extend(decode_of(&decision));
        lists[2].extend(encoders);
    }
    lists
}

type Refusal = Option<(ShedReason, &'static str, Option<PairSide>)>;

/// Returns the refusal, if any, and the number of encoders left placed.
fn refused(host: &Host, hint: Option<u32>, number: Option<u32>) -> (Refusal, usize) {
    let (decision, encoders) = decided(host, hint, number, false);
    let refusal = match &decision {
        Decision::Shed(shed) => Some((shed.reason, shed.emptied_by, shed.side)),
        _ => None,
    };
    (refusal, encoders.len())
}

/// `Err(None)` means the decision neither shed nor returned a complete placement.
fn named(host: &Host, number: u32, images: bool) -> Result<[usize; 3], Refusal> {
    let (decision, encoders) = decided(host, None, Some(number), images);
    let first = decision.pick().and_then(|pick| pick.targets.first());
    let pair = first.and_then(|first| Some((first.position, first.pair?.decode_position)));
    match (&decision, pair, encoders.as_slice()) {
        (Decision::Shed(shed), ..) => Err(Some((shed.reason, shed.emptied_by, shed.side))),
        (_, Some((prefill, decode)), &[encoder]) => {
            Ok([prefill as usize, decode as usize, encoder])
        }
        _ => Err(None),
    }
}

fn decided(
    host: &Host,
    hint: Option<u32>,
    number: Option<u32>,
    images: bool,
) -> (Decision, Vec<usize>) {
    let [prefills, _, encoders] = [0, 1, 2].map(|list| host.lists[list].workers().len());
    let said = one_class(encoders, prefills);
    let lists = host.lists((said.0.as_slice(), said.1.as_slice()));
    let facts = RequestFacts {
        model: MODEL,
        phase: Phase::Prefill,
        ..RequestFacts::default()
    };
    let constraints = Constraints {
        subset_hint: hint,
        demands: host.demands,
        target_worker: number,
        ..Constraints::default()
    };
    let mut request = Request {
        id: b"",
        facts,
        constraints,
    };
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        decode_images: images,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let (engine, now) = (&host.engine, Instant::now());
    let decision = lists.decide(engine, None, now, &mut request, items, &mut placed);
    let encoders = placed.encoders().iter();
    let encoders = encoders.map(|target| target.position as usize).collect();
    (decision, encoders)
}

fn none_carries(side: Option<PairSide>) -> (Refusal, usize) {
    let stage = NONE_CARRIES.expect("the labels' name");
    (Some((ShedReason::NoEndpoints, stage, side)), 0)
}

#[test]
fn a_labelled_encode_request_is_decided_among_the_workers_of_each_list_that_carry_its_labels() {
    let carries: [&[bool]; 3] = [
        &[true, false, true, false],
        &[false, true, false, true],
        &[false, true, true],
    ];
    let keys = [Identity::plain("item-a"), Identity::plain("item-b")];
    let mut host = carrying(gold(MODEL), carries);
    let held = taken(&mut host, &keys);
    let labelled = [
        BTreeSet::from([0, 2]),
        BTreeSet::from([1, 3]),
        BTreeSet::from([1, 2]),
    ];
    assert_eq!(held, labelled);
    host.places = [Some(vec![1, 2]), Some(vec![0, 1])];
    host.encoder_places = Some(vec![0, 1]);
    let one = [2, 1, 1].map(|place| BTreeSet::from([place]));
    assert_eq!(taken(&mut host, &keys), one);

    let mut plain = carrying(gold("model-b"), carries);
    let all = [4, 4, 3].map(|workers| BTreeSet::from_iter(0..workers));
    assert_eq!(taken(&mut plain, &keys), all);
}

#[test]
fn a_labelled_encode_request_with_no_item_is_shed_by_no_encoders_labels() {
    let carries: [&[bool]; 3] = [&[true, false], &[false, true], &[false, false]];
    let mut host = carrying(gold(MODEL), carries);
    let pair = [BTreeSet::from([0]), BTreeSet::from([1]), BTreeSet::new()];
    assert_eq!(taken(&mut host, &[]), pair);
    assert_eq!(refused(&host, None, None), none_carries(None));
}

#[test]
fn the_labels_shed_of_an_encode_request_names_the_prefills_then_the_decodes_then_the_encoders() {
    let (some, none): (&[bool], &[bool]) = (&[true, false], &[false, false]);
    let on_seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let asked = |model, carries: [&[bool]; 3], demands| {
        let mut host = carrying(gold(model), carries);
        host.demands = demands;
        refused(&host, None, None)
    };
    for demands in [Demands::default(), on_seven] {
        let shed = |carries| asked(MODEL, carries, demands);
        assert_eq!(shed([none; 3]), none_carries(Some(PairSide::Prefill)));
        let decodes = none_carries(Some(PairSide::Decode));
        assert_eq!(shed([some, none, none]), decodes);
        assert_eq!(shed([some, none, some]), decodes);
        assert_eq!(shed([some, some, none]), none_carries(None));
    }
    let demanded = asked(MODEL, [some; 3], on_seven);
    assert_eq!(demanded, asked("model-b", [some; 3], on_seven));
    assert_ne!(demanded.0.map(|(_, stage, _)| stage), NONE_CARRIES);
}

#[test]
fn a_labelled_encode_requests_demand_is_judged_among_the_workers_that_carry_its_labels() {
    let carries: [&[bool]; 3] = [&[true, true, false]; 3];
    let mut host = carrying(gold(MODEL), carries);
    for list in 0..3 {
        host.says(list, |place| on(if place == 0 { 8 } else { 7 }));
    }
    host.demands = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let second = [1, 1, 1].map(|place| BTreeSet::from([place]));
    assert_eq!(taken(&mut host, &[Identity::plain("item")]), second);
    host.says(0, |place| on(if place == 2 { 7 } else { 8 }));
    let wires = (ShedReason::NoEndpoints, "wires", Some(PairSide::Prefill));
    assert_eq!(refused(&host, None, None), (Some(wires), 0));
}

/// An empty decode list, a subset hint or a number without host places preempts the label shed.
#[test]
fn what_stands_ahead_of_an_encode_requests_labels_shed_reads_as_under_any_binding() {
    let none: &[bool] = &[false, false];
    let both = |carries: [&[bool]; 3], hint, number| {
        let held = refused(&carrying(gold(MODEL), carries), hint, number);
        let plain = refused(&carrying(gold("model-b"), carries), hint, number);
        assert_eq!(held, plain);
        held.0.map(|(reason, stage, _)| (reason, stage))
    };
    let alone = both([none, &[], none], None, None);
    assert_eq!(alone, Some((ShedReason::NoEndpoints, "partnered")));
    let hinted = both([none; 3], Some(1), None);
    assert_eq!(hinted, Some((ShedReason::PolicyDeclined, SUBSET_HINT)));
    let numbered = both([none; 3], None, Some(1));
    assert_eq!(
        numbered,
        Some((ShedReason::PolicyDeclined, "target-worker"))
    );
    assert_eq!(
        refused(&carrying(gold(MODEL), [none; 3]), None, None).0,
        none_carries(Some(PairSide::Prefill)).0
    );
}

const SOME_CARRY: [&[bool]; 3] = [&[false, true], &[false, true, false, true], &[false, true]];

fn missed() -> Result<[usize; 3], Refusal> {
    let side = Some(PairSide::Decode);
    Err(Some((ShedReason::NoEndpoints, "target-worker", side)))
}

#[test]
fn a_labelled_encode_requests_number_counts_the_decodes_its_labels_leave_out() {
    let mut held = carrying(gold(MODEL), SOME_CARRY);
    let mut plain = carrying(gold("model-b"), SOME_CARRY);
    for host in [&mut held, &mut plain] {
        host.places = [None, Some(vec![0, 1, 2, 3])];
    }
    assert_eq!(named(&held, 0, false), missed());
    assert_eq!(named(&held, 1, false), Ok([1, 1, 1]));
    assert_eq!(named(&held, 2, false), missed());
    assert_eq!(named(&held, 3, false), Ok([1, 3, 1]));
    assert_eq!(named(&held, 4, false), missed());
    for number in 0..4 {
        let decode = named(&plain, number, false).map(|[_, decode, _]| decode);
        assert_eq!(decode, Ok(number as usize), "no label: {number}");
    }
    assert_eq!(named(&plain, 4, false), missed());

    held.places = [None, Some(vec![1, 2, 3])];
    assert_eq!(named(&held, 0, false), Ok([1, 1, 1]));
    assert_eq!(named(&held, 1, false), missed());
    assert_eq!(named(&held, 2, false), Ok([1, 3, 1]));
    assert_eq!(named(&held, 3, false), missed());
}

#[test]
fn a_labelled_encode_requests_number_passes_over_a_decode_its_demand_refuses() {
    let hosts = [MODEL, "model-b"].map(|model| {
        let mut host = carrying(gold(model), SOME_CARRY);
        for list in [0, 2] {
            host.says(list, |_| on(7));
        }
        host.says(1, |place| on(if place == 0 { 8 } else { 7 }));
        host.demands = Demands {
            runtime: 7,
            ..Demands::default()
        };
        host.places = [None, Some(vec![0, 1, 2, 3])];
        host
    });
    let [held, plain] = &hosts;
    assert_eq!(named(held, 0, false), Ok([1, 1, 1]));
    assert_eq!(named(held, 1, false), missed());
    assert_eq!(named(held, 2, false), Ok([1, 3, 1]));
    assert_eq!(named(held, 3, false), missed());
    for number in 0..3 {
        let decode = named(plain, number, false).map(|[_, decode, _]| decode);
        assert_eq!(decode, Ok(number as usize + 1), "no label: {number}");
    }
    assert_eq!(named(plain, 3, false), missed());
}

#[test]
fn a_labelled_encode_requests_number_counts_no_decode_that_takes_no_images() {
    let hosts = [MODEL, "model-b"].map(|model| {
        let mut host = carrying(gold(model), SOME_CARRY);
        host.says(1, |place| FixedFacts {
            vision: place != 0,
            ..FixedFacts::default()
        });
        host.places = [None, Some(vec![0, 1, 2, 3])];
        host
    });
    let [held, plain] = &hosts;
    assert_eq!(named(held, 0, true), Ok([1, 1, 1]));
    assert_eq!(named(held, 1, true), missed());
    assert_eq!(named(held, 2, true), Ok([1, 3, 1]));
    assert_eq!(named(held, 3, true), missed());
    for number in 0..3 {
        let decode = named(plain, number, true).map(|[_, decode, _]| decode);
        assert_eq!(decode, Ok(number as usize + 1), "no label: {number}");
    }
    assert_eq!(named(plain, 3, true), missed());
}

#[test]
fn a_labelled_encode_requests_number_stands_behind_the_labels_shed_and_its_demands() {
    let (some, none): (&[bool], &[bool]) = (&[true, false], &[false, false]);
    let numbered = |carries: [&[bool]; 3], number| {
        let mut host = carrying(gold(MODEL), carries);
        host.places = [None, Some(vec![0, 1])];
        refused(&host, None, Some(number))
    };
    for number in 0..3 {
        let decodes = none_carries(Some(PairSide::Decode));
        assert_eq!(numbered([some, none, some], number), decodes, "{number}");
        let prefills = none_carries(Some(PairSide::Prefill));
        assert_eq!(numbered([none; 3], number), prefills, "{number}");
        let encoders = none_carries(None);
        assert_eq!(numbered([some, some, none], number), encoders, "{number}");
    }

    // With host places, if demand empties a pair side, the pass gets no decode number.
    // Even an out-of-range number cannot preempt the demand failure.
    let theirs = (ShedReason::NoEndpoints, "encoders", None);
    for (model, lacking) in [(MODEL, 0), ("model-b", 0), (MODEL, 1), ("model-b", 1)] {
        let side = [PairSide::Prefill, PairSide::Decode][lacking];
        let mut host = carrying(gold(model), [&[true, true, false]; 3]);
        for list in 0..3 {
            let runtime = if list == lacking { 8 } else { 7 };
            host.says(list, |_| on(runtime));
        }
        host.places = [None, Some(vec![0, 1, 2])];
        host.demands = Demands {
            runtime: 7,
            ..Demands::default()
        };
        let wires = (ShedReason::NoEndpoints, "wires", Some(side));
        for number in [None, Some(0), Some(1), Some(3)] {
            let answer = refused(&host, None, number);
            assert_eq!(answer, (Some(wires), 0), "{model}, {side:?}: {number:?}");
        }
        // If no encoder matches the runtime, the encoder failure takes precedence.
        host.says(2, |_| on(8));
        for number in [None, Some(0)] {
            let answer = refused(&host, None, number);
            assert_eq!(answer, (Some(theirs), 0), "{model}, {side:?}: {number:?}");
        }
        host.says(2, |_| on(7));
        // Without host places the pass gets the number and declines it before the demand failure.
        host.places = [None, None];
        let declined = (ShedReason::PolicyDeclined, "target-worker", None);
        let answer = refused(&host, None, Some(0));
        assert_eq!(answer, (Some(declined), 0), "{model}, {side:?}: no places");
    }

    // An empty pair list takes precedence over demand on the other side. With a number,
    // the pass declines it unless the encoders fail first.
    for model in [MODEL, "model-b"] {
        let mut host = carrying(gold(model), [&[], &[true, true], &[true]]);
        host.says(1, |_| on(8));
        host.says(2, |_| on(7));
        host.places = [None, Some(vec![0, 1])];
        host.demands = Demands {
            runtime: 7,
            ..Demands::default()
        };
        let none = (ShedReason::NoEndpoints, "none", Some(PairSide::Prefill));
        assert_eq!(refused(&host, None, None), (Some(none), 0), "{model}");
        let declined = (ShedReason::PolicyDeclined, "target-worker", None);
        let answer = refused(&host, None, Some(0));
        assert_eq!(answer, (Some(declined), 0), "{model}: a number");
        host.says(2, |_| on(8));
        for number in [None, Some(0)] {
            let answer = refused(&host, None, number);
            assert_eq!(answer, (Some(theirs), 0), "{model}: no encoder, {number:?}");
        }
    }
}

/// Places created by filtering for demand cannot substitute for places lent by the host.
#[test]
fn a_labelled_encode_requests_number_beside_no_places_is_declined() {
    let all: &[bool] = &[true, true];
    let declined = Some((ShedReason::PolicyDeclined, "target-worker"));
    let on_seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    for model in [MODEL, "model-b"] {
        let mut host = carrying(gold(model), [all; 3]);
        for list in 0..3 {
            host.says(list, |_| on(7));
        }
        host.places = [None, None];
        for demands in [Demands::default(), on_seven] {
            host.demands = demands;
            let answer = refused(&host, None, Some(1)).0;
            let said = answer.map(|(reason, stage, _)| (reason, stage));
            assert_eq!(said, declined, "{model}: beside no places");
        }
        host.demands = on_seven;
        host.says(1, |place| on(if place == 0 { 8 } else { 7 }));
        for number in [0, 1] {
            let answer = refused(&host, None, Some(number)).0;
            let said = answer.map(|(reason, stage, _)| (reason, stage));
            assert_eq!(said, declined, "{model}: {number} beside a cut");
        }
    }
}
