mod decode_alone;

use smg_worker::{
    identity::builder::BasicWorkerBuilder, model_card::ModelCard, test_support::no_health_check,
};

use super::{
    super::target::{missed_on, Counted, MISSED, TARGET},
    *,
};
use crate::{document::spec::Bounds, engine::References};

const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

fn stock_of(
    [encode, prefill, decode]: [&str; 3],
    edit: impl FnOnce(&mut PolicySpec),
) -> &'static InProcess {
    let presets = PolicySpec::epd_presets(encode, prefill, decode);
    let mut document = presets.expect("presets");
    document.generation = 1;
    edit(&mut document);
    hosted(engine_of(&document))
}

fn stock(prefill: &str, decode: &str) -> &'static InProcess {
    stock_of(["power_of_two", prefill, decode], |_| {})
}

fn keeps_its_encoders(document: &mut PolicySpec) {
    let encode = document.profiles.get_mut("encode");
    let encode = encode.expect("the encode profile");
    let healthy = FilterSpec::Name("healthy".to_owned());
    encode.filter.retain(|filter| *filter != healthy);
    encode.pick = "count-first".into();
}

fn rings() -> &'static InProcess {
    stock("consistent_hashing", "consistent_hashing")
}

fn gold_rings() -> &'static InProcess {
    let ring = "consistent_hashing";
    gold_of(ring, ring)
}

fn gold_of(prefill: &str, decode: &str) -> &'static InProcess {
    let presets = PolicySpec::epd_presets("power_of_two", prefill, decode);
    let mut document = presets.expect("presets");
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].labels = vec!["tier=gold".to_owned()];
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

pub(super) fn gold_lists(carries: [&[bool]; 3]) -> Three {
    let mut three = Three::of(carries.map(<[bool]>::len), |_, _| false);
    for (list, carries) in carries.into_iter().enumerate() {
        let ready = |(at, &gold): (usize, &bool)| -> Arc<dyn Worker> {
            let made = <BasicWorkerBuilder>::new(format!("http://gold-{list}-{at}:8000"))
                .model(ModelCard::new(MODEL))
                .health_config(no_health_check());
            let made = if gold {
                made.label("tier", "gold")
            } else {
                made
            };
            let worker = made.build();
            worker.set_status(WorkerStatus::Ready);
            Arc::new(worker)
        };
        three.workers[list] = carries.iter().enumerate().map(ready).collect();
        let listed = Arc::clone(&three.workers[list]);
        three.published[list] = PublishedList::with_facts(listed, |_| FixedFacts::default());
    }
    three
}

fn carrying<'a>(lists: EncodeLists<'a>, headers: &'a dyn HeaderRead) -> PlaceRequest<'a> {
    let items = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    PlaceRequest {
        headers,
        ..asking(lists, items)
    }
}

fn placed(
    engine: &'static InProcess,
    three: &Three,
    request: &PlaceRequest<'_>,
    items: usize,
) -> Result<(usize, usize), Unplaced> {
    let placement = engine.place(request)?;
    let (prefill, decode, encoders) = three.places(&placement);
    assert_eq!(encoders.len(), items, "an encoder an item");
    Ok((prefill, decode))
}

fn named(
    engine: &'static InProcess,
    three: &Three,
    lists: EncodeLists<'_>,
    number: &str,
) -> Result<(usize, usize), Unplaced> {
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
    placed(engine, three, &carrying(lists, &headers), 1)
}

fn counted_first(answered: [(Option<Unplaced>, u32); 3]) {
    let [.., (past, _)] = answered;
    assert_eq!(past, Some(missed_on(PairSide::Prefill)), "said first");
    let reads = answered.map(|(_, reads)| reads);
    assert_eq!(reads, [1; 3], "the header is looked for once a call");
}

#[derive(Debug)]
struct NotTheItem;

impl Filter for NotTheItem {
    fn name(&self) -> &'static str {
        "item-only"
    }

    fn keep(&self, facts: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        facts.session_key != KEYS[0]
    }
}

fn keeping_no_encoder() -> &'static InProcess {
    let mut stages = StageRegistry::builtin();
    let added = stages.filter("item-only", || Box::new(NotTheItem));
    added.expect("a free name");
    let ring = "consistent_hashing";
    let presets = PolicySpec::epd_presets("power_of_two", ring, ring);
    let mut document = presets.expect("presets");
    document.generation = 1;
    let encode = document.profiles.get_mut("encode");
    let encode = encode.expect("the encode profile");
    encode.filter.push(FilterSpec::Name("item-only".to_owned()));
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    hosted(InProcess::new(spec.expect("the stages hold the filter")))
}

#[test]
fn an_encode_request_that_names_its_worker_goes_to_that_worker_on_each_side() {
    let engine = rings();
    assert!(engine.spec().names_target());
    let three = Three::of([3, 3, 2], |_, _| false);
    let asked = |carried: &[(&str, &str)]| {
        let headers = Counted::of(carried);
        let request = carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers);
        let pair = placed(engine, &three, &request, 1).expect("a placement");
        (headers.reads.get(), pair)
    };
    let mut owners = BTreeSet::new();
    for key in ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"] {
        let (reads, owned) = asked(&[(MANUAL_SESSION_HEADER, key)]);
        assert_eq!(reads, 1, "{key}: the header is looked for once");
        owners.insert(owned);
        for place in 0..3 {
            let number = place.to_string();
            let named = asked(&[(MANUAL_SESSION_HEADER, key), (TARGET, number.as_str())]);
            assert_eq!(named, (1, (place, place)), "{key}, names {place}");
        }
    }
    assert!(
        owners.len() > 1,
        "the keys have more than one pair of owners"
    );
    for place in 0..3 {
        let number = format!("+{place}");
        let named = asked(&[(TARGET, number.as_str())]);
        assert_eq!(named, (1, (place, place)), "no key, names {place}");
    }
}

#[test]
fn an_encode_request_whose_number_reaches_no_worker_is_shed_on_that_side() {
    let engine = rings();
    let three = Three::of([3, 2, 2], |_, _| false);
    let at = |number: &str| named(engine, &three, three.lists((&[PLAIN; 2], &[1; 3])), number);
    assert_eq!(at("1"), Ok((1, 1)));
    assert_eq!(at("one"), Err(missed_on(PairSide::Prefill)));
    assert_eq!(at("3"), Err(missed_on(PairSide::Prefill)), "three prefills");
    assert_eq!(at("2"), Err(missed_on(PairSide::Decode)), "two decodes");
    assert!(at("").is_ok(), "an empty text names no worker");

    let bare = Three::of([3, 2, 0], |_, _| false);
    let at = |number: &str| named(engine, &bare, bare.lists((&[], &[1; 3])), number);
    assert_eq!(at("3"), Err(missed_on(PairSide::Prefill)), "said first");
    let lacking = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "encoders",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(at("1"), Err(lacking), "its encoders' answer");
}

#[test]
fn where_no_prefill_is_counted_an_encode_request_leaves_its_hold() {
    let engine = rings();
    let three = Three::of([2, 2, 2], |_, _| false);
    for prefill in three.workers[0].iter() {
        prefill.set_overloaded(true);
    }
    three.workers[0][1].increment_load();
    let prefill_of = |carried: &[(&str, &str)]| {
        let headers = Counted::of(carried);
        let request = carrying(three.lists((&[PLAIN; 2], &[1; 2])), &headers);
        let (prefill, _) = placed(engine, &three, &request, 1).expect("a placement");
        (headers.reads.get(), prefill)
    };
    for number in ["1", "7", "one"] {
        let (read, _) = prefill_of(&[(TARGET, number)]);
        assert_eq!(read, 1, "names {number}: read once");
    }
    for key in ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"] {
        let keyed = (MANUAL_SESSION_HEADER, key);
        let (read, alone) = prefill_of(&[keyed]);
        assert_eq!(read, 1, "{key}, no named worker");
        let named = prefill_of(&[keyed, (TARGET, "1")]);
        assert_eq!(named, (1, alone), "{key}, names 1");
    }
    let to_images = EncodeItems {
        keys: &KEYS,
        decode_images: true,
        ..EncodeItems::default()
    };
    let gap_of = |carried: &[(&str, &str)]| {
        let headers = Counted::of(carried);
        let request = PlaceRequest {
            headers: &headers,
            ..asking(three.lists((&[PLAIN; 2], &[1; 2])), to_images)
        };
        gap(engine.place(&request))
    };
    assert_eq!(gap_of(&[]), Some("decode-vision"), "no worker named");
    assert_eq!(gap_of(&[(TARGET, "1")]), Some("decode-vision"), "names 1");
}

#[test]
fn three_lists_with_no_item_are_held_to_the_worker_their_request_names() {
    let engine = rings();
    let three = Three::of([3, 3, 2], |_, _| false);
    for encode in [None, Some(EncodeItems::default())] {
        let at = |number: &str| {
            let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
            let lists = three.lists((&[PLAIN; 2], &[1; 3]));
            let request = PlaceRequest {
                headers: &headers,
                encode,
                ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
            };
            placed(engine, &three, &request, 0)
        };
        for place in 0..3 {
            assert_eq!(at(&place.to_string()), Ok((place, place)));
        }
        assert_eq!(at("3"), Err(missed_on(PairSide::Prefill)));
        assert_eq!(at("one"), Err(missed_on(PairSide::Prefill)));
    }
}

#[test]
fn a_number_that_reaches_a_prefill_no_encoder_serves_is_shed_under_the_targets_name() {
    let engine = rings();
    let three = Three::of([3, 3, 2], |_, _| false);
    let lists = || three.lists((&[PLAIN; 2], &[1, 2, 1]));
    assert_eq!(named(engine, &three, lists(), "0"), Ok((0, 0)));
    assert_eq!(named(engine, &three, lists(), "1"), Err(MISSED));
    assert_eq!(named(engine, &three, lists(), "2"), Ok((2, 2)));
    for key in ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"] {
        let headers = [(MANUAL_SESSION_HEADER, key)];
        let pair = placed(engine, &three, &carrying(lists(), &headers), 1);
        let (prefill, _) = pair.expect("a placement");
        assert_ne!(prefill, 1, "{key}: no encoder serves the second prefill");
    }
}

#[test]
fn a_shed_made_for_the_encoders_of_a_named_pair_stands() {
    let three = Three::of([2, 2, 2], |_, _| false);
    let lists = || three.lists((&[PLAIN; 2], &[1; 2]));
    let answers = |engine: &'static InProcess| {
        let answer = |carried: &[(&str, &str)]| {
            let headers = Counted::of(carried);
            let answer = engine.place(&carrying(lists(), &headers)).err();
            (answer, headers.reads.get())
        };
        let key = (MANUAL_SESSION_HEADER, "talk-1");
        [&[key][..], &[key, (TARGET, "1")], &[key, (TARGET, "7")]].map(answer)
    };
    let ring = "consistent_hashing";
    let shedding = stock_of(["power_of_two", ring, ring], |document| {
        for binding in &mut document.bindings {
            binding.overload = Some(OverloadSpec {
                shed_when_all_vetoed: true,
                ..OverloadSpec::default()
            });
        }
    });
    for encoder in three.workers[2].iter() {
        encoder.set_overloaded(true);
    }
    let answered = answers(shedding);
    let [(unnamed, _), (named, _), _] = answered;
    let saturated = matches!(
        unnamed,
        Some(Unplaced::Shed {
            reason: ShedReason::Saturated,
            side: None,
            ..
        })
    );
    assert!(saturated, "{unnamed:?}");
    assert_eq!(named, unnamed, "as with no worker named");
    counted_first(answered);

    let emptied_by = |stage: &'static str| Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: stage,
        retry_after_secs: 1,
        side: None,
    };
    for encoder in three.workers[2].iter() {
        encoder.set_overloaded(false);
    }
    let answered = answers(keeping_no_encoder());
    let [(unnamed, _), (named, _), _] = answered;
    assert_eq!(unnamed, Some(emptied_by("item-only")), "no worker named");
    assert_eq!(named, unnamed, "as with no worker named");
    counted_first(answered);

    for encoder in three.workers[2].iter() {
        trip(encoder);
    }
    let answered = answers(rings());
    let [(unnamed, _), (named, _), _] = answered;
    assert_eq!(unnamed, Some(emptied_by("encoders")), "no worker named");
    assert_eq!(named, unnamed, "as with no worker named");
    counted_first(answered);
}

#[test]
fn a_gap_the_encode_pass_says_over_the_lists_whole_stands_for_a_named_request() {
    let engine = rings();
    let three = Three::of([2, 2, 2], |_, _| false);
    let answers = |said: Said<'_>, demands: Demands, items: EncodeItems<'_>| {
        let answer = |carried: &[(&str, &str)]| {
            let headers = Counted::of(carried);
            let request = PlaceRequest {
                headers: &headers,
                demands,
                ..asking(three.lists(said), items)
            };
            (engine.place(&request).err(), headers.reads.get())
        };
        let key = (MANUAL_SESSION_HEADER, "talk-1");
        [&[key][..], &[key, (TARGET, "1")], &[key, (TARGET, "7")]].map(answer)
    };
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let references = EncodeItems {
        references: true,
        ..item
    };
    let to_images = EncodeItems {
        decode_images: true,
        ..item
    };
    let none = Demands::default();
    let vision = Demands {
        vision: true,
        ..none
    };
    let served: Said<'_> = (&[PLAIN; 2], &[1; 2]);
    let unserved: Said<'_> = (&[PLAIN; 2], &[2; 2]);
    let gaps = [
        ("encode-vision", answers(served, vision, item)),
        ("encode-media", answers(served, none, references)),
        ("ec-compatible", answers(unserved, none, item)),
        ("decode-vision", answers(served, none, to_images)),
    ];
    for (stage, answered) in gaps {
        let [(unnamed, _), (named, _), _] = answered;
        let shed = Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: stage,
            retry_after_secs: 1,
            side: None,
        };
        assert_eq!(unnamed, Some(shed), "{stage}: no worker named");
        assert_eq!(named, unnamed, "{stage}: as with no worker named");
        counted_first(answered);
    }
}

#[test]
fn a_decode_that_takes_no_images_takes_a_number_under_no_rule() {
    let engine = rings();
    let three = Three::of([3, 3, 2], |list, place| (list, place) != (1, 0));
    let items = EncodeItems {
        keys: &KEYS,
        decode_images: true,
        ..EncodeItems::default()
    };
    let rule = |worker: &dyn Worker| worker_id(worker) != three.id(1, 0);
    let at = |number: &str, admits: Option<WorkerRule<'_>>| {
        let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
        let request = PlaceRequest {
            headers: &headers,
            admits,
            ..asking(three.lists((&[PLAIN; 2], &[1; 3])), items)
        };
        placed(engine, &three, &request, 1)
    };
    assert_eq!(at("0", None), Err(MISSED), "the first decode takes none");
    assert_eq!(at("1", None), Ok((1, 1)));
    assert_eq!(
        at("0", Some(&rule)),
        Ok((0, 1)),
        "the first that takes them"
    );
    assert_eq!(at("1", Some(&rule)), Ok((1, 2)));
    let third = at("2", Some(&rule));
    assert_eq!(third, Err(missed_on(PairSide::Decode)), "two decodes");
}

#[test]
fn the_number_counts_among_the_workers_the_gateways_rule_takes() {
    let engine = rings();
    let three = Three::of([3, 3, 2], |_, _| false);
    let (facts, classes) = ([PLAIN; 2], [1, 2, 1]);
    let of_encoders = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        let id = worker_id(worker);
        let at = |list: usize| (0..3).find(|&place| three.id(list, place) == id);
        if (0..2).any(|place| three.id(2, place) == id) {
            of_encoders.set(of_encoders.get() + 1);
        }
        at(0).is_none_or(|prefill| {
            let mut encoders = three.workers[2].iter().zip(&facts);
            encoders.any(|(encoder, of)| encoder.is_available() && of.class == classes[prefill])
        })
    };
    let at = |number: &str| {
        let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
        let request = PlaceRequest {
            admits: Some(&rule),
            ..carrying(three.lists((&facts, &classes)), &headers)
        };
        placed(engine, &three, &request, 1)
    };
    assert_eq!(at("0"), Ok((0, 0)));
    assert_eq!(at("1"), Ok((2, 1)), "the second prefill the rule takes");
    assert_eq!(at("2"), Err(missed_on(PairSide::Prefill)), "two prefills");
    assert_eq!(of_encoders.get(), 0, "the rule is asked of no encoder");
}

#[test]
fn a_retry_that_names_its_encode_requests_pair_is_handed_it_again() {
    let three = Three::of([3, 3, 2], |_, _| false);
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "1")];
    let retry = |engine: &'static InProcess, tried: &[WorkerId]| {
        let request = PlaceRequest {
            attempt: 1,
            tried,
            ..carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers)
        };
        placed(engine, &three, &request, 1)
    };
    let tried = [three.id(0, 1), three.id(1, 1)];
    assert_eq!(retry(rings(), &tried), Ok((1, 1)));

    let ring_prefill = stock("consistent_hashing", "round_robin");
    for _ in 0..6 {
        let (prefill, decode) = retry(ring_prefill, &tried).expect("a placement");
        assert_eq!(prefill, 1, "the named prefill, though tried");
        assert_ne!(decode, 1, "the decode steps aside");
    }
}

#[test]
fn a_named_pairs_item_is_placed_past_an_encoder_that_cannot_be_sent_to() {
    let ring = "consistent_hashing";
    let engine = stock_of(["power_of_two", ring, ring], keeps_its_encoders);
    let three = Three::of([3, 3, 4], |_, _| false);
    for (held, encoder) in three.workers[2].iter().enumerate() {
        for _ in 0..held {
            encoder.increment_load();
        }
    }
    trip(&three.workers[2][0]);
    trip(&three.workers[2][1]);
    let rule = |_: &dyn Worker| true;
    let asked = |number: &str, admits: Option<WorkerRule<'_>>| {
        let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
        let request = PlaceRequest {
            admits,
            ..carrying(three.lists((&[PLAIN; 4], &[1; 3])), &headers)
        };
        let placement = engine.place(&request);
        placement.map(|placement| three.places(&placement))
    };
    for place in 0..3 {
        let third = Ok((place, place, vec![2]));
        let number = place.to_string();
        assert_eq!(asked(&number, None), third, "the third encoder");
        assert_eq!(asked(&number, Some(&rule)), third, "under a rule");
    }

    let behind = |worker: &dyn Worker| worker_id(worker) != three.id(1, 0);
    let kept = Ok((0, 1, vec![2]));
    assert_eq!(asked("0", Some(&behind)), kept, "the decode's own place");

    trip(&three.workers[2][2]);
    let no_worker = Err(Unplaced::NoWorkers);
    assert_eq!(asked("1", None), no_worker, "its encoders, not its pair");
    assert_eq!(asked("1", Some(&rule)), no_worker, "under a rule");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn a_named_pair_one_side_of_which_cannot_be_sent_to_is_asked_no_second_time() {
    let engine = rings();
    let three = Three::of([3, 3, 2], |_, _| false);
    let of_prefill = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        if worker_id(worker) != three.id(0, 1) {
            return true;
        }
        of_prefill.set(of_prefill.get() + 1);
        of_prefill.get() != 2
    };
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "1")];
    let request = PlaceRequest {
        admits: Some(&rule),
        ..carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers)
    };
    assert_eq!(placed(engine, &three, &request, 1), Err(MISSED));
    assert_eq!(of_prefill.get(), 2, "the count's ask and one decision's");
}

#[test]
fn a_side_refused_behind_an_encoder_that_could_not_be_sent_to_ends_the_call() {
    let ring = "consistent_hashing";
    let engine = stock_of(["power_of_two", ring, ring], keeps_its_encoders);
    let three = Three::of([3, 3, 2], |_, _| false);
    three.workers[2][1].increment_load();
    trip(&three.workers[2][0]);
    let of_prefill = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        if worker_id(worker) != three.id(0, 1) {
            return true;
        }
        of_prefill.set(of_prefill.get() + 1);
        of_prefill.get() != 3
    };
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "1")];
    let request = PlaceRequest {
        admits: Some(&rule),
        ..carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers)
    };
    assert_eq!(placed(engine, &three, &request, 1), Err(MISSED));
    assert_eq!(of_prefill.get(), 3, "the count's ask and two decisions'");
}

#[test]
fn a_side_and_an_encoder_lost_in_one_walk_end_a_named_pairs_call() {
    let ring = "consistent_hashing";
    let presets = PolicySpec::epd_presets("power_of_two", ring, ring);
    let mut document = presets.expect("presets");
    keeps_its_encoders(&mut document);
    let (engine, heard) = hearing(document);
    let three = Three::of([3, 3, 2], |_, _| false);
    three.workers[2][1].increment_load();
    trip(&three.workers[2][0]);
    let of_prefill = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        if worker_id(worker) != three.id(0, 1) {
            return true;
        }
        of_prefill.set(of_prefill.get() + 1);
        of_prefill.get() != 2
    };
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "1")];
    let request = PlaceRequest {
        admits: Some(&rule),
        ..carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers)
    };
    assert_eq!(placed(engine, &three, &request, 1), Err(MISSED));
    assert_eq!(of_prefill.get(), 2, "the count's ask and one decision's");
    let (prefill, decode) = (three.id(0, 1), three.id(1, 1));
    let released = |worker| ("released CommitFailed".to_owned(), worker);
    let one = [
        issued(prefill),
        issued(decode),
        released(prefill),
        released(decode),
    ];
    assert_eq!(*heard.lock(), one, "one decision");
}

#[test]
fn a_rule_that_refuses_the_named_prefill_behind_an_encoder_misses_the_target() {
    let ring = "consistent_hashing";
    let presets = PolicySpec::epd_presets("power_of_two", ring, "round_robin");
    let mut document = presets.expect("presets");
    keeps_its_encoders(&mut document);
    let (engine, heard) = hearing(document);
    // One decode: a decision has one pair to send to.
    let three = Three::of([3, 1, 2], |_, _| false);
    three.workers[2][1].increment_load();
    trip(&three.workers[2][0]);
    let of_prefill = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        if worker_id(worker) != three.id(0, 1) {
            return true;
        }
        of_prefill.set(of_prefill.get() + 1);
        of_prefill.get() <= 2
    };
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "1")];
    let request = PlaceRequest {
        admits: Some(&rule),
        ..carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers)
    };
    let on_prefills = Err(missed_on(PairSide::Prefill));
    assert_eq!(placed(engine, &three, &request, 1), on_prefills);
    assert_eq!(of_prefill.get(), 3, "the count's ask, a send's, the list's");
    let (prefill, decode) = (three.id(0, 1), three.id(1, 0));
    let released = |worker| ("released CommitFailed".to_owned(), worker);
    let one = [
        issued(prefill),
        issued(decode),
        released(prefill),
        released(decode),
    ];
    assert_eq!(*heard.lock(), one, "one decision");
}

#[test]
fn a_named_worker_that_cannot_take_an_encode_request_after_all_is_missed_on_its_side() {
    let changing = |engine: &'static InProcess, list: usize, change: fn(&dyn Worker)| {
        let three = Three::of([2, 2, 2], |_, _| false);
        let changed = three.id(list, 1);
        let rule = |worker: &dyn Worker| {
            if worker_id(worker) == changed {
                change(worker);
            }
            true
        };
        let headers = [(TARGET, "1")];
        let request = PlaceRequest {
            admits: Some(&rule),
            ..carrying(three.lists((&[PLAIN; 2], &[1; 2])), &headers)
        };
        placed(engine, &three, &request, 1)
    };
    let leaves = |worker: &dyn Worker| {
        worker.set_status(WorkerStatus::NotReady);
    };
    let on_prefills = Err(missed_on(PairSide::Prefill));
    assert_eq!(
        changing(rings(), 0, leaves),
        on_prefills,
        "the prefill left"
    );
    let on_decodes = Err(missed_on(PairSide::Decode));
    assert_eq!(changing(rings(), 1, leaves), on_decodes, "the decode left");

    let ring = "consistent_hashing";
    let shedding = stock_of(["power_of_two", ring, ring], |document| {
        for binding in &mut document.bindings {
            binding.overload = Some(OverloadSpec {
                shed_when_all_vetoed: true,
                ..OverloadSpec::default()
            });
        }
    });
    let fills = |worker: &dyn Worker| {
        worker.set_overloaded(true);
    };
    assert_eq!(
        changing(shedding, 0, fills),
        on_prefills,
        "the prefill is over"
    );
    assert_eq!(
        changing(shedding, 1, fills),
        on_decodes,
        "the decode is over"
    );
}

#[test]
fn a_rule_that_refuses_the_named_prefill_behind_the_count_misses_the_target() {
    let engine = stock("consistent_hashing", "round_robin");
    let three = Three::of([3, 3, 2], |_, _| false);
    let of_prefill = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        if worker_id(worker) != three.id(0, 1) {
            return true;
        }
        of_prefill.set(of_prefill.get() + 1);
        of_prefill.get() == 1
    };
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "1")];
    let request = PlaceRequest {
        admits: Some(&rule),
        ..carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers)
    };
    let on_prefills = Err(missed_on(PairSide::Prefill));
    assert_eq!(placed(engine, &three, &request, 1), on_prefills);
    assert!(of_prefill.get() > 2, "asked again at the one place");

    // The rule keeps the named prefill and refuses every decode behind the count: it takes a decode
    // until that prefill was asked a second time, where the first decision's walk reads it.
    let decodes_left = {
        let three = Three::of([3, 3, 2], |_, _| false);
        let of_prefill = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            let id = worker_id(worker);
            if id == three.id(0, 1) {
                of_prefill.set(of_prefill.get() + 1);
                return true;
            }
            let decode = (0..3).any(|at| id == three.id(1, at));
            !decode || of_prefill.get() < 2
        };
        let mut request = carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers);
        request.admits = Some(&rule);
        placed(engine, &three, &request, 1)
    };
    let on_decodes = Err(missed_on(PairSide::Decode));
    assert_eq!(decodes_left, on_decodes, "the request with its item");

    let left = |encode: Option<Option<EncodeItems<'static>>>| {
        let three = Three::of([3, 3, 2], |_, _| false);
        let of_prefill = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            if worker_id(worker) != three.id(0, 1) {
                return true;
            }
            worker.set_status(WorkerStatus::NotReady);
            of_prefill.set(of_prefill.get() + 1);
            of_prefill.get() == 1
        };
        let mut request = carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers);
        request.admits = Some(&rule);
        if let Some(stated) = encode {
            request.encode = stated;
        }
        let answer = placed(engine, &three, &request, usize::from(encode.is_none()));
        (answer, of_prefill.get())
    };
    for encode in [None, Some(None), Some(Some(EncodeItems::default()))] {
        let on_prefills = Err(missed_on(PairSide::Prefill));
        assert_eq!(left(encode), (on_prefills, 2));
    }
}

#[test]
fn a_request_that_names_no_worker_is_placed_as_before_under_a_target_source() {
    let ring = "consistent_hashing";
    let mut document = PolicySpec::pair_presets(ring, ring).expect("presets");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    assert!(engine.spec().names_target());
    let three = Three::of([2, 2, 0], |_, _| false);
    let asked = |carried: &[(&str, &str)], encode: Option<EncodeItems<'_>>| {
        let headers = Counted::of(carried);
        let lists = three.lists((&[], &[1; 2]));
        let request = PlaceRequest {
            headers: &headers,
            encode,
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        let answer = placed(engine, &three, &request, 0);
        assert_eq!(headers.reads.get(), 1, "the header is looked for once");
        answer
    };
    let key = (MANUAL_SESSION_HEADER, "talk-1");
    let empty = Some(EncodeItems::default());
    for carried in [&[key][..], &[key, (TARGET, "")]] {
        assert!(asked(carried, None).is_ok(), "no items: as its pair");
        let answer = asked(carried, empty);
        let declined = matches!(
            answer,
            Err(Unplaced::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: "binding",
                ..
            })
        );
        assert!(declined, "an empty list: the entry for three lists");
    }
    let named = [key, (TARGET, "1")];
    assert_eq!(asked(&named, None), Ok((1, 1)), "its pair's alone");
    assert_eq!(asked(&named, empty), Ok((1, 1)), "its pair's alone");
}

#[test]
fn places_stated_for_the_encoders_stand_beside_a_named_pair() {
    let engine = rings();
    let three = Three::of([2, 2, 2], |list, place| (list, place) != (2, 0));
    three.workers[2][1].increment_load();
    let asked = |carried: &[(&str, &str)], demands: Demands, places: &[u32]| {
        let headers = Counted::of(carried);
        let mut lists = three.lists((&[PLAIN; 2], &[1; 2]));
        lists.encoders_places = Some(places);
        let request = PlaceRequest {
            demands,
            ..carrying(lists, &headers)
        };
        let placement = engine.place(&request);
        placement.map(|placement| three.places(&placement))
    };
    let key = (MANUAL_SESSION_HEADER, "talk-1");
    let named = [key, (TARGET, "1")];
    let none = Demands::default();
    assert_eq!(asked(&named, none, &[0]), Ok((1, 1, vec![0])));
    let second = Ok((1, 1, vec![1]));
    assert_eq!(asked(&named, none, &[1]), second, "the place, not the load");

    let vision = Demands {
        vision: true,
        ..none
    };
    let held_off = Err(Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "places",
        retry_after_secs: 1,
        side: None,
    });
    assert_eq!(asked(&[key], vision, &[0]), held_off, "no worker named");
    assert_eq!(asked(&named, vision, &[0]), held_off, "as with none named");
    assert_eq!(asked(&named, vision, &[1]), second, "the one that sees");

    let alone = stock("consistent_hashing", "round_robin");
    let mut lists = three.lists((&[PLAIN; 2], &[1; 2]));
    lists.encoders_places = Some(&[0]);
    let request = PlaceRequest {
        demands: vision,
        ..carrying(lists, &named)
    };
    let answer = alone
        .place(&request)
        .map(|placement| three.places(&placement));
    assert_eq!(answer, held_off, "held on its prefill alone");

    let mut lists = three.lists((&[PLAIN; 2], &[1; 2]));
    lists.encoders_stalled = &[0];
    let request = carrying(lists, &named);
    let placement = engine.place(&request);
    let past = placement.map(|placement| three.places(&placement));
    assert_eq!(past, second, "past the masked encoder");
}

#[test]
fn a_place_its_host_masks_takes_no_number_in_an_encode_requests_call() {
    let engine = rings();
    let three = Three::of([2, 2, 2], |_, _| false);
    let mut lists = three.lists((&[PLAIN; 2], &[1; 2]));
    lists.pair.decode_stalled = &[0];
    assert_eq!(named(engine, &three, lists, "0"), Ok((0, 1)));
    let missed = Err(missed_on(PairSide::Decode));
    assert_eq!(named(engine, &three, lists, "1"), missed, "one decode");

    let mut lists = three.lists((&[PLAIN; 2], &[1; 2]));
    lists.pair.prefill_stalled = &[0];
    assert_eq!(named(engine, &three, lists, "0"), Ok((1, 0)), "the mask");
    let mut lists = three.lists((&[PLAIN; 2], &[1; 2]));
    lists.pair.prefill_places = Some(&[1]);
    assert_eq!(named(engine, &three, lists, "0"), Ok((1, 0)), "its places");
    let mut lists = three.lists((&[PLAIN; 2], &[1; 2]));
    lists.pair.decode_places = Some(&[1]);
    assert_eq!(
        named(engine, &three, lists, "0"),
        Ok((0, 1)),
        "the decode's"
    );
}

#[test]
fn a_pair_held_on_its_prefill_alone_stays_on_it_behind_an_encoder() {
    let sides = ["power_of_two", "consistent_hashing", "round_robin"];
    let engine = stock_of(sides, keeps_its_encoders);
    let three = Three::of([3, 3, 2], |_, _| false);
    three.workers[2][1].increment_load();
    trip(&three.workers[2][0]);
    let rule = |_: &dyn Worker| true;
    for key in ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"] {
        let headers = [(MANUAL_SESSION_HEADER, key), (TARGET, "1")];
        let request = PlaceRequest {
            admits: Some(&rule),
            ..carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers)
        };
        let placement = engine.place(&request).expect("a placement");
        let (prefill, _, encoders) = three.places(&placement);
        assert_eq!((prefill, encoders), (1, vec![1]), "{key}");
    }

    trip(&three.workers[2][1]);
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "1")];
    let request = PlaceRequest {
        admits: Some(&rule),
        ..carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers)
    };
    let answer = engine.place(&request).err();
    assert_eq!(answer, Some(Unplaced::NoWorkers), "its encoders' answer");
}

#[test]
fn an_encode_request_held_to_the_decode_it_names_books_it_with_its_prefill() {
    let later = |prefill: &str, decode: &str| {
        stock_of(["power_of_two", prefill, decode], |document| {
            document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        })
    };
    let three = Three::of([3, 3, 2], |_, _| false);
    let again = |engine: &'static InProcess, carried: &[(&str, &str)]| {
        let headers = Counted::of(carried);
        let request = PlaceRequest {
            decode_again: true,
            ..carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers)
        };
        let mut placement = engine.place(&request).expect("a placement");
        let (prefill, decode, _) = three.places(&placement);
        placement.sent(Side::Prefill);
        let chosen = placement.decode_chosen();
        let answer = placement.decode_again(&request);
        assert_eq!(chosen, answer.is_ok(), "the placement's word ahead of it");
        let (_, then, _) = three.places(&placement);
        ((prefill, decode), answer, then)
    };
    const BOOKED: Unplaced = Unplaced::Refused(DecisionRefused::Decode(DecodeRefused::NotChosen));
    let ring = "consistent_hashing";
    let key = (MANUAL_SESSION_HEADER, "talk-1");
    let both = later(ring, ring);
    let named = again(both, &[key, (TARGET, "2")]);
    assert_eq!(named, ((2, 2), Err(BOOKED), 2), "the pair it names");
    let (_, answer, _) = again(both, &[key]);
    assert_eq!(
        answer,
        Ok(()),
        "no worker named: its decode is decided again"
    );
    let prefill_alone = later(ring, "round_robin");
    let ((prefill, _), answer, _) = again(prefill_alone, &[key, (TARGET, "2")]);
    assert_eq!((prefill, answer), (2, Ok(())), "no decode named");
    let decode_alone = later("round_robin", ring);
    let ((_, decode), answer, then) = again(decode_alone, &[key, (TARGET, "2")]);
    assert_eq!(
        (decode, answer, then),
        (2, Err(BOOKED), 2),
        "its decode alone"
    );
}

#[test]
fn a_named_encode_requests_items_are_lent_the_ring_their_request_states() {
    let ring = "consistent_hashing";
    let engine = stock_of([ring; 3], |_| {});
    let three = Three::of([2, 2, 8], |_, _| false);
    let order = [6usize, 1, 4, 0, 7, 2, 5, 3];
    let reversed = [3usize, 5, 2, 7, 0, 4, 1, 6];
    let of = |order: &[usize]| {
        let url = |&at: &usize| three.workers[2][at].url().to_owned();
        Lent(order.iter().map(url).collect())
    };
    let (stated, turned) = (of(&order), of(&reversed));
    let texts = ["a0", "a1", "a2", "a3", "a4", "a5"];
    let keys = texts.map(Identity::plain);
    let headers = [(TARGET, "1")];
    let items = EncodeItems {
        keys: &keys,
        ring: Some(&turned),
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&stated),
        ..asking(three.lists((&[PLAIN; 8], &[1; 2])), items)
    };
    let placement = engine.place(&request).expect("a placement");
    let (prefill, decode, encoders) = three.places(&placement);
    let walked = |order: &[usize]| -> Vec<usize> {
        let first = |text: &&str| order[(stated.position(text) % 8) as usize];
        texts.iter().map(first).collect()
    };
    let by_the_call = walked(&order);
    assert_ne!(
        walked(&reversed),
        by_the_call,
        "the two rings place the items alike"
    );
    assert_eq!(encoders, by_the_call, "the call's ring, not the items' own");
    assert_eq!((prefill, decode), (1, 1), "the pair the number reaches");

    let pushing = [EncoderFacts {
        handoff: EncodeHandoff::Push,
        ..PLAIN
    }; 8];
    let as_one = EncodeItems {
        one: Some(Identity::plain("a0-to-a5")),
        ..items
    };
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&stated),
        ..asking(three.lists((&pushing, &[1; 2])), as_one)
    };
    let placement = engine.place(&request).expect("a placement");
    assert!(placement.encoders.one(), "the items are placed as one");
    let (prefill, decode, encoders) = three.places(&placement);
    assert_eq!((prefill, decode, encoders.len()), (1, 1, 1));
}

#[test]
fn a_header_reader_that_panics_on_the_target_costs_its_encode_request_alone() {
    struct Panics;

    impl HeaderRead for Panics {
        fn header(&self, name: &str) -> Option<&[u8]> {
            assert_ne!(name, TARGET, "the case's reader panics here");
            None
        }
    }

    let engine = rings();
    let three = Three::of([2, 2, 2], |_, _| false);
    let lists = || three.lists((&[PLAIN; 2], &[1; 2]));
    let item = carrying(lists(), &Panics).encode;
    for encode in [item, None, Some(EncodeItems::default())] {
        let request = PlaceRequest {
            encode,
            ..carrying(lists(), &Panics)
        };
        let faults = engine.faults();
        let answer = engine.place(&request).err();
        let faulted = Unplaced::Refused(DecisionRefused::Faulted);
        assert_eq!(answer, Some(faulted), "the reader's panic is caught");
        assert_eq!(engine.faults(), faults + 1, "counted as a decision's");
    }
    assert_eq!(named(engine, &three, lists(), "1"), Ok((1, 1)), "the next");
}

#[test]
fn the_numbers_count_among_the_workers_that_meet_the_pairs_part_of_a_demand() {
    let engine = rings();
    let mut three = Three::of([3, 3, 2], |_, _| false);
    three.published = [0, 1, 2].map(|list| {
        let (first, third) = (
            Arc::clone(&three.workers[list][0]),
            three.workers[list].get(2).map(Arc::clone),
        );
        PublishedList::with_facts(Arc::clone(&three.workers[list]), |worker| {
            let apart = third
                .as_ref()
                .is_some_and(|third| Arc::ptr_eq(worker, third));
            let behind = !Arc::ptr_eq(worker, &first);
            let mut facts = FixedFacts {
                vision: list == 2 || behind,
                ..FixedFacts::default()
            };
            facts.demands.runtime = if apart { 1 } else { 2 };
            facts.demands.decoding = if list == 1 && behind { 3 } else { 0 };
            facts.demands.references = list == 2;
            facts.demands.window = if list == 2 || behind { 0 } else { 64 };
            facts
        })
    });
    let asked = |number: &str, demands: Demands, items: EncodeItems<'_>| {
        let headers = [(TARGET, number)];
        let request = PlaceRequest {
            headers: &headers,
            demands,
            ..asking(three.lists((&[PLAIN; 2], &[1; 3])), items)
        };
        placed(engine, &three, &request, items.keys.len())
    };
    let at = |number: &str, demands: Demands, keys: &[Identity<'static>]| {
        let items = EncodeItems {
            keys,
            ..EncodeItems::default()
        };
        asked(number, demands, items)
    };
    let media = Demands {
        vision: true,
        ..Demands::default()
    };
    let wire = Demands {
        runtime: 2,
        ..media
    };
    let missed = Err(missed_on(PairSide::Prefill));

    let item = &KEYS[..];
    for place in 0..3 {
        let number = place.to_string();
        assert_eq!(at(&number, media, item), Ok((place, place)), "{place}");
    }
    assert_eq!(at("0", wire, item), Ok((0, 0)), "the first on the wire");
    assert_eq!(at("1", wire, item), Ok((1, 1)));
    assert_eq!(at("2", wire, item), missed, "two a side on the wire");

    let none: &[Identity<'static>] = &[];
    assert_eq!(at("0", media, none), Ok((1, 1)), "the first that sees");
    assert_eq!(at("1", media, none), Ok((2, 2)));
    assert_eq!(at("2", media, none), missed, "two a side take images");
    assert_eq!(at("0", wire, none), Ok((1, 1)), "the one that meets both");
    assert_eq!(at("1", wire, none), missed, "one a side meets both");

    let to_images = EncodeItems {
        decode_images: true,
        ..EncodeItems::default()
    };
    assert_eq!(
        asked("0", media, to_images),
        Ok((1, 1)),
        "the first that sees"
    );
    assert_eq!(asked("1", media, to_images), Ok((2, 2)));
    assert_eq!(
        asked("2", media, to_images),
        missed,
        "two a side take images"
    );

    let decided = Demands {
        decoding: 3,
        ..Demands::default()
    };
    assert_eq!(
        at("0", decided, item),
        Ok((0, 1)),
        "the first that decides so"
    );
    assert_eq!(at("1", decided, item), Ok((1, 2)));
    let on_decodes = Err(missed_on(PairSide::Decode));
    assert_eq!(at("2", decided, item), on_decodes, "two decodes decide so");

    let input = Demands {
        input_window: 128,
        ..Demands::default()
    };
    assert_eq!(at("0", input, item), Ok((1, 1)), "the first that holds it");
    assert_eq!(at("2", input, item), missed, "two a side hold the input");
    let completion = Demands {
        output_window: 128,
        ..Demands::default()
    };
    assert_eq!(at("0", completion, item), Ok((0, 1)), "the decodes alone");
    assert_eq!(at("2", completion, item), on_decodes, "two decodes hold it");

    let by_reference = Demands {
        references: References::Any,
        ..Demands::default()
    };
    for place in 0..3 {
        let number = place.to_string();
        let pair = at(&number, by_reference, item);
        assert_eq!(pair, Ok((place, place)), "by reference, {place}");
    }
}

#[test]
fn an_encode_request_whose_number_counts_no_prefill_is_not_held_ahead_of_its_first_ask() {
    let engine = stock("consistent_hashing", "round_robin");
    let three = Three::of([1, 1, 1], |_, _| false);
    let asked = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker_id(worker) != three.id(0, 0)
    };
    let headers = [(TARGET, "0")];
    let request = PlaceRequest {
        admits: Some(&rule),
        ..carrying(three.lists((&[PLAIN; 1], &[1; 1])), &headers)
    };
    let ruled = Err(Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    });
    assert_eq!(
        (placed(engine, &three, &request, 1), asked.get()),
        (ruled, 5)
    );
}

#[test]
fn a_named_encode_request_whose_rule_leaves_no_prefill_to_count_takes_no_turn_of_a_list() {
    fn asked<'a>(
        lists: EncodeLists<'a>,
        headers: &'a dyn HeaderRead,
        item: bool,
    ) -> PlaceRequest<'a> {
        let carries = carrying(lists, headers);
        PlaceRequest {
            encode: carries.encode.filter(|_| item),
            ..carries
        }
    }
    for item in [true, false] {
        let engine = stock("consistent_hashing", "round_robin");
        let three = Three::of([3, 3, 2], |_, _| false);
        let no_prefill = |worker: &dyn Worker| {
            let id = worker_id(worker);
            (0..3).all(|place| three.id(0, place) != id)
        };
        let key = [(MANUAL_SESSION_HEADER, "talk-1")];
        let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "0")];
        let ruled = Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "admits",
            retry_after_secs: 1,
            side: None,
        });
        let items = usize::from(item);
        let mut decodes = [0_usize; 3];
        for _ in 0..600 {
            for _ in 0..2 {
                let plain = asked(three.lists((&[PLAIN; 2], &[1, 1, 1])), &key, item);
                let (_, decode) = placed(engine, &three, &plain, items).expect("a placement");
                decodes[decode] += 1;
            }
            let request = PlaceRequest {
                admits: Some(&no_prefill),
                ..asked(three.lists((&[PLAIN; 2], &[1, 1, 1])), &headers, item)
            };
            assert_eq!(
                placed(engine, &three, &request, items),
                ruled,
                "item: {item}"
            );
        }
        assert_eq!(decodes, [400; 3], "item: {item}");
    }
}

#[test]
fn a_labelled_encode_requests_number_counts_the_workers_its_labels_leave_out() {
    let engine = gold_rings();
    let three = gold_lists([&[true, true, false], &[false, true, true], &[false, true]]);
    let at = |number: &str| named(engine, &three, three.lists((&[PLAIN; 2], &[1; 3])), number);
    assert_eq!(at("1"), Ok((1, 1)));
    assert_eq!(at("0"), Err(missed_on(PairSide::Decode)));
    assert_eq!(at("2"), Err(missed_on(PairSide::Prefill)));
    for key in ["talk-1", "talk-2", "talk-3", "talk-4"] {
        let headers = [(MANUAL_SESSION_HEADER, key)];
        let request = carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers);
        let placement = engine.place(&request).expect("a placement");
        let (prefill, decode, encoders) = three.places(&placement);
        assert!(prefill < 2 && decode > 0, "{key}: ({prefill}, {decode})");
        assert_eq!(encoders, [1], "{key}: the encoder that carries the label");
    }
}

fn rings_by_size() -> &'static InProcess {
    let ring = "consistent_hashing";
    let presets = PolicySpec::epd_presets("power_of_two", ring, ring);
    let mut document = presets.expect("presets");
    document.generation = 1;
    let rest = document.bindings[0].clone();
    document.bindings[0].matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    document.bindings.push(rest);
    let catalog = StageRegistry::builtin().keying_by_binding();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

#[test]
fn an_encode_requests_number_is_read_under_either_binding_its_request_takes() {
    let engine = rings_by_size();
    assert!(engine.spec().names_target());
    let three = Three::of([3, 3, 2], |_, _| false);
    let asked = |tokens: &'static [u32], carried: &[(&str, &str)]| {
        let headers = Counted::of(carried);
        let mut request = carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers);
        request.prompt.tokens = Some(tokens);
        let pair = placed(engine, &three, &request, 1).expect("a placement");
        (headers.reads.get(), pair)
    };
    let prompts: [&[u32]; 2] = [&[7; 8], &[7; 7]];
    for key in ["talk-1", "talk-2", "talk-3", "talk-4"] {
        let keyed = (MANUAL_SESSION_HEADER, key);
        for place in 0..3 {
            let number = place.to_string();
            for tokens in prompts {
                let named = asked(tokens, &[keyed, (TARGET, number.as_str())]);
                assert_eq!(named, (1, (place, place)), "{key}, names {place}");
            }
        }
    }
}
