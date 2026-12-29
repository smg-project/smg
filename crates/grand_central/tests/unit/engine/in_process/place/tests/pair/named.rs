use super::{
    super::target::{missed_on, names_target, Counted, MISSED, TARGET},
    *,
};
use crate::{document::spec::Override, engine::DecodeRefused};

mod by_request;
mod decode_alone;

fn stock(prefill: &str, decode: &str) -> &'static InProcess {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("presets");
    document.generation = 1;
    hosted(engine_of(&document))
}

fn rings() -> &'static InProcess {
    stock("consistent_hashing", "consistent_hashing")
}

pub(super) fn gold(prefill: &str, decode: &str) -> &'static InProcess {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("presets");
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].labels = vec!["tier=gold".to_owned()];
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

pub(super) fn carrying(carries: [&[bool]; 2]) -> Lists {
    let side = |name: &str, worker_type, carries: &[bool]| -> Arc<[Arc<dyn Worker>]> {
        let ready = |(at, &gold): (usize, &bool)| -> Arc<dyn Worker> {
            let made = <BasicWorkerBuilder>::from_spec(WorkerSpec {
                worker_type,
                ..WorkerSpec::new(format!("grpc://{name}-{at}:9000"))
            });
            let made = if gold {
                made.label("tier", "gold")
            } else {
                made
            };
            let worker = made.health_config(no_health_check()).build();
            worker.set_status(WorkerStatus::Ready);
            Arc::new(worker)
        };
        carries.iter().enumerate().map(ready).collect()
    };
    let prefills = side("prefill", WorkerType::Prefill, carries[0]);
    let decodes = side("decode", WorkerType::Decode, carries[1]);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    Lists {
        prefills,
        decodes,
        published,
    }
}

fn placed(
    engine: &'static InProcess,
    lists: &Lists,
    request: &PlaceRequest<'_>,
) -> Result<(usize, usize), Unplaced> {
    let placement = engine.place(request)?;
    Ok(lists.places(&placement))
}

fn named(
    engine: &'static InProcess,
    lists: &Lists,
    pair: PairLists<'_>,
    number: &str,
) -> Result<(usize, usize), Unplaced> {
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
    let request = PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    placed(engine, lists, &request)
}

#[test]
fn a_pair_that_names_its_worker_goes_to_that_worker_on_each_side() {
    let engine = rings();
    assert!(engine.spec().names_target());
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let asked = |carried: &[(&str, &str)]| {
        let headers = Counted::of(carried);
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let places = placed(engine, &lists, &request).expect("a placement");
        (headers.reads.get(), places)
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
fn a_side_is_held_where_its_profile_is_the_plain_ring() {
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let six = |engine: &'static InProcess| {
        let mut sides = [BTreeSet::new(), BTreeSet::new()];
        let mut reads = BTreeSet::new();
        for _ in 0..6 {
            let headers = Counted::of(&[(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "1")]);
            let request = PlaceRequest {
                headers: &headers,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
            };
            let (prefill, decode) = placed(engine, &lists, &request).expect("a placement");
            sides[0].insert(prefill);
            sides[1].insert(decode);
            reads.insert(headers.reads.get());
        }
        (sides, reads)
    };
    let (named, once) = (BTreeSet::from([1_usize]), BTreeSet::from([1_u32]));

    let ([prefills, decodes], reads) = six(stock("consistent_hashing", "round_robin"));
    assert_eq!(
        (prefills, reads),
        (named.clone(), once.clone()),
        "the prefill is held"
    );
    assert_eq!(decodes.len(), 3, "the decode takes its turns");

    let ring_decode = stock("round_robin", "consistent_hashing");
    assert!(ring_decode.spec().names_target());
    let ([prefills, decodes], reads) = six(ring_decode);
    assert_eq!(prefills.len(), 3, "the prefill takes its turns");
    assert_eq!(
        (decodes, reads),
        (named, once),
        "the decode is the one named"
    );

    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    names_target(&mut document);
    let no_ring = hosted(engine_of(&document));
    assert!(no_ring.spec().names_target());
    let ([prefills, decodes], reads) = six(no_ring);
    assert_eq!((prefills.len(), decodes.len()), (3, 3), "no side is held");
    let never = BTreeSet::from([0_u32]);
    assert_eq!(reads, never, "no read where no side reads the number");

    let unnamed = stock("round_robin", "round_robin");
    assert!(!unnamed.spec().names_target());
    let (_, reads) = six(unnamed);
    assert_eq!(reads, never, "no read under a document that names none");
}

#[test]
fn a_host_reads_which_sides_a_number_holds() {
    let sides = |engine: &'static InProcess, profile: &[u8], number: Option<&'static str>| {
        let header = |name: &str| number.filter(|_| name == TARGET).map(str::as_bytes);
        engine.spec().numbered_sides(MODEL, profile, header)
    };
    let (ring, turns) = ("consistent_hashing", "round_robin");
    for (prefill, decode) in [(ring, ring), (ring, turns), (turns, ring), (turns, turns)] {
        let engine = stock(prefill, decode);
        let held = [prefill == ring, decode == ring];
        for number in ["1", "+1", "one"] {
            assert_eq!(
                sides(engine, b"", Some(number)),
                held,
                "{prefill}, {decode}"
            );
        }
        assert_eq!(sides(engine, b"", None), [false; 2], "no number");
    }

    let mut document = PolicySpec::pair_presets(turns, turns).expect("presets");
    document.generation = 1;
    names_target(&mut document);
    assert_eq!(
        sides(hosted(engine_of(&document)), b"", Some("1")),
        [false; 2]
    );

    let rings = PolicySpec::pair_presets(ring, ring).expect("presets");
    let on_a_ring = rings.profiles["prefill"].clone();
    document.profiles.insert("ringed".to_owned(), on_a_ring);
    document.bindings[0].profile_override = Override::Allowed;
    let catalog = StageRegistry::builtin().naming_profiles();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(applied.expect("the document validates")));
    assert_eq!(
        sides(engine, b"", Some("1")),
        [false; 2],
        "the binding's own"
    );
    assert_eq!(
        sides(engine, b"ringed", Some("1")),
        [true; 2],
        "the named one"
    );
}

#[test]
fn the_numbers_count_the_workers_that_can_be_sent_to() {
    let engine = rings();
    let at = |lists: &Lists, number: &str| {
        let classes = lists.every();
        named(engine, lists, lists.under(&classes, &Open), number)
    };

    let lists = Lists::of(3, 3);
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    assert_eq!(
        at(&lists, "1"),
        Ok((2, 1)),
        "past the prefill that is not ready"
    );
    assert_eq!(
        at(&lists, "2"),
        Err(missed_on(PairSide::Prefill)),
        "two prefills are counted"
    );

    let lists = Lists::of(3, 3);
    lists.decodes[0].set_overloaded(true);
    assert_eq!(
        at(&lists, "0"),
        Ok((0, 1)),
        "past the decode over its thresholds"
    );

    let lists = Lists::of(3, 3);
    trip(&lists.prefills[0]);
    assert_eq!(
        at(&lists, "0"),
        Ok((1, 0)),
        "past the prefill behind its breaker"
    );

    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let refused = [lists.prefills[0].url(), lists.decodes[2].url()];
    let rule = |worker: &dyn Worker| !refused.contains(&worker.url());
    let ruled = |number: &str| {
        let headers = [(TARGET, number)];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        placed(engine, &lists, &request)
    };
    assert_eq!(ruled("0"), Ok((1, 0)));
    assert_eq!(ruled("1"), Ok((2, 1)));
    assert_eq!(
        ruled("2"),
        Err(missed_on(PairSide::Prefill)),
        "the rule takes two workers a side"
    );
}

#[test]
fn a_prefill_is_counted_where_one_of_its_partners_can_be_sent_to() {
    let engine = rings();
    let lists = Lists::of(2, 3);
    let classes = PartnerClasses::number(3, [&[0_u32][..], &[1, 2][..]]);
    let at = |number: &str| named(engine, &lists, lists.under(&classes, &Open), number);
    assert_eq!(
        (at("0"), at("1")),
        (Ok((0, 0)), Ok((1, 2))),
        "each among its own"
    );
    lists.decodes[0].set_status(WorkerStatus::NotReady);
    assert_eq!(at("0"), Ok((1, 1)), "the one prefill with a partner left");
    assert_eq!(at("1"), Err(missed_on(PairSide::Prefill)));
}

#[test]
fn first_partners_are_counted_alone_while_one_can_be_sent_to() {
    let engine = rings();
    let lists = Lists::of(2, 2);
    let both: &[u32] = &[0, 1];
    let classes = PartnerClasses::number_first(2, [(both, &[][..]), (both, &[1][..])]);
    let at = |number: &str| named(engine, &lists, lists.under(&classes, &Open), number);
    assert_eq!(at("0"), Ok((1, 1)), "the one pair that goes first");
    assert_eq!(
        at("1"),
        Err(missed_on(PairSide::Prefill)),
        "no second prefill has a first partner"
    );
    lists.decodes[1].set_status(WorkerStatus::NotReady);
    assert_eq!(at("0"), Ok((0, 0)), "every prefill with a partner");
    assert_eq!(
        at("1"),
        Err(missed_on(PairSide::Decode)),
        "prefill 1 has one partner left"
    );
}

#[test]
fn a_named_prefill_at_its_limit_is_waited_for_and_a_full_decode_is_taken() {
    let engine = rings();
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let full_prefill = Gates(|prefill| prefill != 1, |_| true);
    let at = |number: &str| named(engine, &lists, lists.under(&classes, &full_prefill), number);
    assert_eq!(at("1"), Err(Unplaced::PrefillsFull));
    assert_eq!(at("0"), Ok((0, 0)));
    let full_decode = Gates(|_| true, |decode| decode != 1);
    let at = |number: &str| named(engine, &lists, lists.under(&classes, &full_decode), number);
    assert_eq!(at("1"), Ok((1, 1)), "the decode with no free room");
}

#[test]
fn a_pair_that_names_a_worker_keeps_the_wait_with_no_rule_asked_behind_its_count() {
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let full = Gates(|prefill| prefill != 1, |_| true);
    // The count asks the rule of the four workers. Behind those four the
    // rule would refuse the workers `refused` names.
    let turning = |engine: &'static InProcess, refused: fn(&Lists, &dyn Worker) -> bool| {
        let asked = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            asked.get() <= 4 || !refused(&lists, worker)
        };
        let headers = [(TARGET, "1")];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &full)))
        };
        (placed(engine, &lists, &request), asked.get())
    };
    let nobody = |_: &Lists, _: &dyn Worker| false;
    let its_prefill = |lists: &Lists, worker: &dyn Worker| worker.url() == lists.prefills[1].url();
    let every_decode = |lists: &Lists, worker: &dyn Worker| {
        let mut decodes = lists.decodes.iter();
        decodes.any(|decode| decode.url() == worker.url())
    };
    let waits = || Err(Unplaced::PrefillsFull);
    let alone = stock("consistent_hashing", "round_robin");
    assert_eq!(turning(alone, nobody), (waits(), 4), "taken");
    assert_eq!(turning(alone, its_prefill), (waits(), 4), "its prefill");
    assert_eq!(turning(alone, every_decode), (waits(), 4), "every decode");
    assert_eq!(turning(rings(), its_prefill), (waits(), 4), "both named");
}

#[test]
fn a_retry_that_names_its_pair_is_handed_it_again() {
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "1")];
    let retry = |engine: &'static InProcess, tried: &[WorkerId]| {
        let request = PlaceRequest {
            headers: &headers,
            attempt: 1,
            tried,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        placed(engine, &lists, &request)
    };
    let tried = [lists.prefill_id(1), lists.decode_id(1)];
    assert_eq!(retry(rings(), &tried), Ok((1, 1)));

    let ring_prefill = stock("consistent_hashing", "round_robin");
    for _ in 0..6 {
        let (prefill, decode) = retry(ring_prefill, &tried).expect("a placement");
        assert_eq!(prefill, 1, "the named prefill, though tried");
        assert_ne!(decode, 1, "the decode steps aside");
    }
}

#[test]
fn a_pair_held_to_its_prefill_alone_takes_turns_over_the_decodes_its_rule_takes() {
    let engine = stock("consistent_hashing", "round_robin");
    let lists = Lists::of(3, 16);
    let classes = lists.every();
    let taken = lists.decodes[15].url();
    let prefills: Vec<_> = lists.prefills.iter().map(|prefill| prefill.url()).collect();
    let refused = Cell::new(0);
    let rule = |worker: &dyn Worker| {
        let accepts = worker.url() == taken || prefills.contains(&worker.url());
        if !accepts {
            refused.set(refused.get() + 1);
        }
        accepts
    };
    for key in ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"] {
        for number in ["0", "1", "2"] {
            let headers = [(MANUAL_SESSION_HEADER, key), (TARGET, number)];
            let request = PlaceRequest {
                headers: &headers,
                admits: Some(&rule),
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
            };
            let place: usize = number.parse().expect("a number");
            refused.set(0);
            let pair = placed(engine, &lists, &request);
            assert_eq!(pair, Ok((place, 15)), "{key}, names {number}");
            assert_eq!(refused.get(), 15, "each refused decode is read once");
        }
    }
}

#[test]
fn a_pair_held_to_places_is_counted_among_them() {
    let engine = rings();
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let at = |number: &str| {
        let pair = PairLists {
            prefill_places: Some(&[1, 2][..]),
            decode_places: Some(&[0, 2][..]),
            ..lists.under(&classes, &Open)
        };
        named(engine, &lists, pair, number)
    };
    assert_eq!((at("0"), at("1")), (Ok((1, 0)), Ok((2, 2))));
    assert_eq!(at("2"), Err(missed_on(PairSide::Prefill)));
}

#[test]
fn a_number_that_reaches_no_pair_is_shed_under_its_own_name() {
    let engine = rings();
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let at = |number: &str| named(engine, &lists, lists.under(&classes, &Open), number);
    assert_eq!(at("one"), Err(missed_on(PairSide::Prefill)));
    assert_eq!(at("2"), Err(missed_on(PairSide::Prefill)));
    assert!(at("").is_ok(), "an empty text names no worker");

    let asked = Cell::new(0_u32);
    let rule = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        asked.get() <= 4
    };
    let headers = [(TARGET, "1")];
    let request = PlaceRequest {
        headers: &headers,
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let on_prefills = Err(missed_on(PairSide::Prefill));
    assert_eq!(placed(engine, &lists, &request), on_prefills);
    assert_eq!(asked.get(), 6, "one decision's two picks");
}

#[test]
fn a_pair_shed_under_its_named_worker_names_the_side_it_was_missed_on() {
    let engine = rings();
    let lists = Lists::of(2, 3);
    let classes = PartnerClasses::number(3, [&[0_u32][..], &[1, 2][..]]);
    let at = |number: &str| named(engine, &lists, lists.under(&classes, &Open), number);
    assert_eq!((at("0"), at("1")), (Ok((0, 0)), Ok((1, 2))));
    let on_prefills = Err(missed_on(PairSide::Prefill));
    assert_eq!(at("one"), on_prefills, "no number: the prefills' first");
    assert_eq!(at("2"), on_prefills, "past the two prefills");
    lists.decodes[2].set_status(WorkerStatus::NotReady);
    let on_decodes = Err(missed_on(PairSide::Decode));
    assert_eq!(at("1"), on_decodes, "the prefill's one partner left");

    let leaving = |prefill: bool| {
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        let side = if prefill {
            &lists.prefills
        } else {
            &lists.decodes
        };
        let gone = side[1].url();
        let rule = |worker: &dyn Worker| {
            if worker.url() == gone {
                worker.set_status(WorkerStatus::NotReady);
            }
            true
        };
        let headers = [(TARGET, "1")];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        placed(engine, &lists, &request)
    };
    assert_eq!(leaving(true), on_prefills, "the named prefill left");
    assert_eq!(leaving(false), on_decodes, "the named decode left");
}

#[test]
fn a_named_pair_that_cannot_be_sent_to_after_all_names_the_side_its_walk_lost() {
    let engine = rings();
    let refusing = |prefill: bool, decode: bool| {
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        let named = (lists.prefills[1].url(), lists.decodes[1].url());
        let asked = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            let refused = [(prefill, named.0), (decode, named.1)];
            asked.get() <= 4 || !refused.contains(&(true, worker.url()))
        };
        let headers = [(TARGET, "1")];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let answer = placed(engine, &lists, &request);
        assert_eq!(asked.get(), 6, "the count's four, one decision's two picks");
        answer
    };
    let on_decodes = Err(missed_on(PairSide::Decode));
    assert_eq!(refusing(false, true), on_decodes, "the decode alone");
    let on_prefills = Err(missed_on(PairSide::Prefill));
    assert_eq!(refusing(true, false), on_prefills, "the prefill alone");
    assert_eq!(refusing(true, true), on_prefills, "the prefill, its decode");
    assert_eq!(refusing(false, false), Ok((1, 1)), "neither");
    assert_eq!(size_of::<Call>(), 200);
}

#[test]
fn a_pair_held_to_its_prefill_alone_names_the_side_of_the_list_its_rule_emptied() {
    let engine = stock("consistent_hashing", "round_robin");
    let turning = |on_prefill: bool, on_decodes: bool| {
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        let named = lists.prefills[1].url();
        let decodes: Vec<_> = lists.decodes.iter().map(|decode| decode.url()).collect();
        let asked = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            let turned = (on_prefill && worker.url() == named)
                || (on_decodes && decodes.contains(&worker.url()));
            asked.get() <= 4 || !turned
        };
        let headers = [(TARGET, "1")];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        (placed(engine, &lists, &request), asked.get())
    };
    let on_prefills = || Err(missed_on(PairSide::Prefill));
    let on_decodes = || Err(missed_on(PairSide::Decode));
    assert_eq!(turning(true, false), (on_prefills(), 9), "its prefill");
    assert_eq!(turning(false, true), (on_decodes(), 11), "every decode");
    let both = turning(true, true);
    assert_eq!(both, (on_prefills(), 9), "its prefill, every decode");

    // The first ask's walk reads the named prefill and a decode for each of its two targets, the
    // fifth to the eighth ask; there the rule refuses the prefill alone or the decodes alone.
    let apart = |walk_loses_prefill: bool| {
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        let named = lists.prefills[1].url();
        let asked = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            match asked.get() {
                1..=4 => true,
                5..=8 => (worker.url() == named) != walk_loses_prefill,
                9 => walk_loses_prefill,
                _ => false,
            }
        };
        let headers = [(TARGET, "1")];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        (placed(engine, &lists, &request), asked.get())
    };
    assert_eq!(apart(true), (on_decodes(), 11), "the rule's decodes");
    assert_eq!(apart(false), (on_prefills(), 9), "the rule's prefill");
}

#[test]
fn the_rules_list_is_the_side_behind_a_first_decision_that_shed() {
    let mut document =
        PolicySpec::pair_presets("consistent_hashing", "round_robin").expect("presets");
    document.generation = 1;
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let shedding = hosted(engine_of(&document));
    let plain = stock("consistent_hashing", "round_robin");
    let shed_first = |engine: &'static InProcess, over: bool, on_prefill: bool| {
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        let named = lists.prefills[1].url();
        let decodes: Vec<_> = lists.decodes.iter().map(|decode| decode.url()).collect();
        let asked = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            let decode = decodes.contains(&worker.url());
            if asked.get() <= 4 {
                if decode && over {
                    worker.set_overloaded(true);
                } else if decode {
                    worker.set_status(WorkerStatus::NotReady);
                }
                return true;
            }
            if on_prefill {
                worker.url() != named
            } else {
                !decode
            }
        };
        let headers = [(TARGET, "1")];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        (placed(engine, &lists, &request), asked.get())
    };
    let on_prefills = || Err(missed_on(PairSide::Prefill));
    let on_decodes = || Err(missed_on(PairSide::Decode));
    assert_eq!(shed_first(plain, false, true), (on_prefills(), 5));
    assert_eq!(shed_first(plain, false, false), (on_decodes(), 7));
    assert_eq!(shed_first(shedding, true, true), (on_prefills(), 5));
    assert_eq!(shed_first(shedding, true, false), (on_decodes(), 7));
}

#[test]
fn a_pair_that_names_no_worker_keeps_no_side_where_its_rule_empties_a_list() {
    let engine = stock("consistent_hashing", "round_robin");
    let refusing = |the_prefill: bool| {
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        let held = lists.prefills[1].url();
        let decodes: Vec<_> = lists.decodes.iter().map(|decode| decode.url()).collect();
        let rule = |worker: &dyn Worker| {
            if the_prefill {
                worker.url() != held
            } else {
                !decodes.contains(&worker.url())
            }
        };
        let pair = PairLists {
            prefill_places: Some(&[1][..]),
            ..lists.under(&classes, &Open)
        };
        let request = PlaceRequest {
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        placed(engine, &lists, &request)
    };
    let under_the_rule = Err(Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: ADMITS,
        retry_after_secs: 1,
        side: None,
    });
    assert_eq!(refusing(true), under_the_rule, "the prefill it is held to");
    assert_eq!(refusing(false), under_the_rule, "every decode");
}

#[test]
fn a_pair_held_to_its_prefill_alone_that_spends_its_asks_names_the_side_its_last_walk_lost() {
    let engine = stock("consistent_hashing", "round_robin");
    let spending = |last: [bool; 4]| {
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        let named = lists.prefills[1].url();
        let asked = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            match asked.get() {
                1..=4 | 9..=11 => true,
                5..=8 | 12..=15 => worker.url() != named,
                read => {
                    let at = usize::try_from(read - 16).unwrap_or(usize::MAX);
                    last.get(at).copied().unwrap_or(false)
                }
            }
        };
        let headers = [(TARGET, "1")];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let answer = placed(engine, &lists, &request);
        let asks = "the count's four, three walks' four each, the rule's three";
        assert_eq!(asked.get(), 19, "{asks}");
        answer
    };
    let on_decodes = Err(missed_on(PairSide::Decode));
    let differing = [false, true, true, false];
    assert_eq!(spending(differing), on_decodes, "rows of different sides");
    let turned = [true, false, false, true];
    assert_eq!(spending(turned), on_decodes, "the decode's row first");
    let on_prefills = Err(missed_on(PairSide::Prefill));
    assert_eq!(spending([false; 4]), on_prefills, "each row both workers");
    let prefills = [false, true, false, true];
    assert_eq!(spending(prefills), on_prefills, "each row its prefill");
}

#[test]
fn a_decode_pool_all_over_its_thresholds_keeps_the_prefills_number_alone() {
    let engine = rings();
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    for decode in lists.decodes.iter() {
        decode.set_overloaded(true);
    }
    lists.decodes[0].increment_load();
    let at = |number: &str| named(engine, &lists, lists.under(&classes, &Open), number);
    let prefill = |number| at(number).map(|(prefill, _)| prefill);
    assert_eq!((prefill("0"), prefill("1")), (Ok(0), Ok(1)));
    assert_eq!(
        at("2"),
        Err(missed_on(PairSide::Prefill)),
        "the prefills are counted"
    );

    let mut document =
        PolicySpec::pair_presets("consistent_hashing", "consistent_hashing").expect("presets");
    document.generation = 1;
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let shedding = hosted(engine_of(&document));
    let reason = |answer: Result<(usize, usize), Unplaced>| match answer {
        Err(Unplaced::Shed { reason, .. }) => Some(reason),
        _ => None,
    };
    let unnamed = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let saturated = Some(ShedReason::Saturated);
    assert_eq!(reason(placed(shedding, &lists, &unnamed)), saturated);
    for number in ["0", "1", "2", "one"] {
        let answer = named(shedding, &lists, lists.under(&classes, &Open), number);
        assert_ne!(answer, Err(MISSED), "names {number}");
        assert_eq!(reason(answer), saturated, "names {number}");
    }
}

#[test]
fn where_no_prefill_is_counted_the_pair_leaves_its_hold() {
    let engine = rings();
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    for prefill in lists.prefills.iter() {
        prefill.set_overloaded(true);
    }
    let at = |number: &str| named(engine, &lists, lists.under(&classes, &Open), number);
    let prefill_of = |carried: &[(&str, &str)]| {
        let headers = Counted::of(carried);
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        placed(engine, &lists, &request).expect("a placement").0
    };
    for number in ["1", "7", "one"] {
        assert!(at(number).is_ok(), "names {number}: a placement");
    }
    for key in ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"] {
        let keyed = (MANUAL_SESSION_HEADER, key);
        let alone = prefill_of(&[keyed]);
        assert_eq!(prefill_of(&[keyed, (TARGET, "1")]), alone, "{key}, names 1");
    }
}

#[test]
fn the_numbers_count_among_the_workers_that_meet_the_requests_demands() {
    let engine = rings();
    let mut lists = Lists::of(3, 3);
    let stating = |list: &Arc<[Arc<dyn Worker>]>, decoding: u8| {
        let (first, third) = (Arc::clone(&list[0]), Arc::clone(&list[2]));
        PublishedList::with_facts(Arc::clone(list), |worker| {
            let mut facts = FixedFacts::default();
            facts.demands.runtime = if Arc::ptr_eq(worker, &first) { 1 } else { 2 };
            if Arc::ptr_eq(worker, &third) {
                facts.demands.decoding = decoding;
            }
            facts
        })
    };
    lists.published = [stating(&lists.prefills, 0), stating(&lists.decodes, 3)];
    let classes = lists.every();
    let placed = |number: &str, demands: Demands| {
        let headers = [(TARGET, number)];
        let request = PlaceRequest {
            headers: &headers,
            demands,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request);
        placement.map(|placement| lists.places(&placement))
    };
    let none = Demands::default();
    assert_eq!(placed("0", none), Ok((0, 0)), "no demand: every worker");

    let wire = Demands { runtime: 2, ..none };
    assert_eq!(placed("0", wire), Ok((1, 1)), "the first on the wire");
    assert_eq!(placed("1", wire), Ok((2, 2)));
    assert_eq!(
        placed("2", wire),
        Err(missed_on(PairSide::Prefill)),
        "two a side"
    );
    let other = Demands { runtime: 1, ..none };
    assert_eq!(placed("0", other), Ok((0, 0)), "the other wire's one");
    assert_eq!(placed("1", other), Err(missed_on(PairSide::Prefill)));

    let decided = Demands {
        decoding: 3,
        ..none
    };
    assert_eq!(placed("0", decided), Ok((0, 2)), "any prefill");
    assert_eq!(
        placed("1", decided),
        Err(missed_on(PairSide::Decode)),
        "one decode"
    );

    let unmet = Demands {
        decoding: 4,
        ..none
    };
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "decoding",
        retry_after_secs: 1,
        side: Some(PairSide::Decode),
    };
    assert_eq!(placed("0", unmet), Err(shed));
}

#[test]
fn a_pair_that_names_its_worker_goes_to_that_worker_under_each_part_of_the_demands() {
    let engine = rings();
    let mut lists = Lists::of(3, 3);
    lists.published[1] = PublishedList::with_facts(Arc::clone(&lists.decodes), |_| {
        let mut facts = FixedFacts::default();
        facts.demands.decoding = 3;
        facts
    });
    let classes = lists.every();
    let answered = |demands: Demands| {
        let headers = [(TARGET, "1")];
        let request = PlaceRequest {
            headers: &headers,
            demands,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request);
        placement.map(|placement| lists.places(&placement))
    };
    let none = Demands::default();
    assert_eq!(answered(none), Ok((1, 1)), "no demand");

    let bound = Demands {
        output_window: 256,
        ..none
    };
    assert_eq!(answered(bound), Ok((1, 1)), "the completion's bound");
    let decided = Demands {
        decoding: 3,
        ..none
    };
    assert_eq!(answered(decided), Ok((1, 1)), "the way");
    let both = Demands {
        decoding: 3,
        ..bound
    };
    assert_eq!(answered(both), Ok((1, 1)), "the bound and the way");

    let input = Demands {
        input_window: 1_024,
        ..none
    };
    assert_eq!(answered(input), Ok((1, 1)), "the input's bound");
    let whole = Demands {
        input_window: 1_024,
        ..both
    };
    assert_eq!(answered(whole), Ok((1, 1)), "every bound and the way");
}

#[test]
fn a_prefill_list_lent_wrong_is_refused_at_the_count_under_a_demand_the_decodes_alone_hold() {
    use crate::engine::in_process::lists::ListCell;

    let engine = rings();
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let cell = ListCell::default();
    let short: [FixedFacts; 0] = [];
    let answered = |demands: Demands| {
        let prefill = LentList {
            workers: &lists.prefills,
            cell: &cell,
            facts: Some(&short),
        };
        let pair = PairLists {
            prefill,
            ..lists.under(&classes, &Open)
        };
        let headers = [(TARGET, "1")];
        let request = PlaceRequest {
            headers: &headers,
            demands,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        (engine.place(&request).err(), engine.faults())
    };
    let none = Demands::default();
    let missed = missed_on(PairSide::Prefill);
    assert_eq!(answered(none), (Some(missed), 0), "no demand: no list read");

    let bound = Demands {
        output_window: 256,
        ..none
    };
    let faulted = Unplaced::Refused(DecisionRefused::Faulted);
    assert_eq!(answered(bound), (Some(faulted), 1), "the count's read");
}

#[test]
fn a_place_its_host_masks_takes_no_number() {
    let engine = rings();
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let masking = |prefills: &'static [u32], decodes: &'static [u32]| PairLists {
        prefill_stalled: prefills,
        decode_stalled: decodes,
        ..lists.under(&classes, &Open)
    };
    let at = |pair: PairLists<'_>, number: &str| named(engine, &lists, pair, number);

    let pair = masking(&[0], &[]);
    assert_eq!(at(pair, "0"), Ok((1, 0)), "past the masked prefill");
    assert_eq!(at(pair, "1"), Ok((2, 1)));
    assert_eq!(
        at(pair, "2"),
        Err(missed_on(PairSide::Prefill)),
        "two prefills are counted"
    );
    let pair = masking(&[], &[0]);
    assert_eq!(at(pair, "0"), Ok((0, 1)), "past the masked decode");
    assert_eq!(at(pair, "1"), Ok((1, 2)));
    assert_eq!(
        at(pair, "2"),
        Err(missed_on(PairSide::Decode)),
        "two decodes are counted"
    );

    for list in [&lists.prefills, &lists.decodes] {
        list[0].increment_load();
        list[1].increment_load();
    }
    let pair = masking(&[], &[0, 1, 2]);
    let talk = [(MANUAL_SESSION_HEADER, "talk-1")];
    let unnamed = PlaceRequest {
        headers: &talk,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let unnamed = placed(engine, &lists, &unnamed);
    assert_eq!(unnamed, Ok((2, 2)), "no named worker");
    for number in ["0", "1", "2", "one"] {
        assert_eq!(at(pair, number), Ok((2, 2)), "names {number}");
    }

    let lists = Lists::of(2, 3);
    let classes = PartnerClasses::number(3, [&[0_u32][..], &[1, 2][..]]);
    for decode in lists.decodes.iter() {
        decode.set_overloaded(true);
    }
    lists.decodes[1].increment_load();
    let at = |number: &str| {
        let pair = PairLists {
            decode_stalled: &[0],
            ..lists.under(&classes, &Open)
        };
        named(engine, &lists, pair, number)
    };
    assert_eq!(at("0"), Ok((1, 2)), "its partners are not masked");
    assert_eq!(
        at("1"),
        Err(missed_on(PairSide::Prefill)),
        "one prefill is counted"
    );
}

#[test]
fn a_pair_that_names_its_worker_under_a_capped_sessions_rule_goes_there_or_nowhere() {
    let mut document =
        PolicySpec::pair_presets("consistent_hashing", "consistent_hashing").expect("presets");
    document.generation = 1;
    let stock = PolicySpec::preset("manual").expect("a built-in preset");
    let mut rule = stock.rule(0).cloned().expect("the stock rule");
    rule.inflight_cap = 1;
    document.set_rule(0, Some(rule));
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let sent = |number: &str| {
        let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        engine.place(&request).map(|mut placement| {
            placement.sent(Side::Prefill);
            placement.sent(Side::Decode);
            (lists.places(&placement), placement.kept())
        })
    };
    let pair_of = |number: &str| sent(number).map(|(pair, _)| pair);
    let (first, _in_flight) = sent("0").expect("a placement");
    assert_eq!(first, (0, 0), "the session's first pair");
    lists.prefills[0].increment_routing_key_load("talk-1");
    lists.decodes[0].increment_routing_key_load("talk-1");
    assert_eq!(pair_of("0"), Ok((0, 0)), "at the rule's cap");
    assert_eq!(pair_of("1"), Ok((1, 1)), "past the session's pins");
    assert_eq!(
        pair_of("3"),
        Err(missed_on(PairSide::Prefill)),
        "three workers a side"
    );
}

#[test]
fn a_pair_held_to_the_decode_it_names_books_it_with_its_prefill() {
    let later = |prefill: &str, decode: &str| {
        let mut document = PolicySpec::pair_presets(prefill, decode).expect("presets");
        document.generation = 1;
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        hosted(engine_of(&document))
    };
    let engine = later("consistent_hashing", "consistent_hashing");
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let again_under = |engine: &'static InProcess, carried: &[(&str, &str)]| {
        let headers = Counted::of(carried);
        let request = PlaceRequest {
            headers: &headers,
            decode_again: true,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let mut placement = engine.place(&request).expect("a placement");
        let first = lists.places(&placement);
        placement.sent(Side::Prefill);
        let chosen = placement.decode_chosen();
        let answer = placement.decode_again(&request);
        assert_eq!(chosen, answer.is_ok(), "the placement's word ahead of it");
        (first, answer, lists.places(&placement))
    };
    let again = |carried: &[(&str, &str)]| again_under(engine, carried);
    const BOOKED: Unplaced = Unplaced::Refused(DecisionRefused::Decode(DecodeRefused::NotChosen));
    let key = (MANUAL_SESSION_HEADER, "talk-1");
    assert_eq!(again(&[key, (TARGET, "2")]), ((2, 2), Err(BOOKED), (2, 2)));
    let (first, answer, then) = again(&[key]);
    assert_eq!(
        (answer, then),
        (Ok(()), first),
        "the routing value's owners"
    );
    let ring_prefill = later("consistent_hashing", "round_robin");
    let (first, answer, then) = again_under(ring_prefill, &[key, (TARGET, "2")]);
    assert_eq!((first.0, answer, then.0), (2, Ok(()), 2), "no decode named");
    let ring_decode = later("round_robin", "consistent_hashing");
    let (first, answer, then) = again_under(ring_decode, &[key, (TARGET, "2")]);
    assert_eq!(
        (first.1, answer, then.1),
        (2, Err(BOOKED), 2),
        "the decode named behind a prefill of another profile"
    );
}

#[test]
fn a_pair_whose_number_counts_no_prefill_is_not_held_ahead_of_its_first_ask() {
    let engine = stock("consistent_hashing", "round_robin");
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let prefill = lists.prefills[0].url();
    let asked = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker.url() != prefill
    };
    let headers = [(TARGET, "0")];
    let request = PlaceRequest {
        headers: &headers,
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let ruled = Err(Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    });
    // Five asks: a pair held ahead would ask the prefill a sixth time.
    assert_eq!((placed(engine, &lists, &request), asked.get()), (ruled, 5));
}

#[test]
fn a_named_pair_whose_rule_leaves_no_prefill_to_count_takes_no_turn_of_a_list() {
    let engine = stock("consistent_hashing", "round_robin");
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let prefills: Vec<&str> = lists.prefills.iter().map(|worker| worker.url()).collect();
    let no_prefill = |worker: &dyn Worker| !prefills.contains(&worker.url());
    let key = [(MANUAL_SESSION_HEADER, "talk-1")];
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "0")];
    let ruled = Err(Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    });
    let mut decodes = [0_usize; 3];
    for _ in 0..600 {
        for _ in 0..2 {
            let plain = PlaceRequest {
                headers: &key,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
            };
            let (_, decode) = placed(engine, &lists, &plain).expect("a placement");
            decodes[decode] += 1;
        }
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&no_prefill),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        assert_eq!(placed(engine, &lists, &request), ruled);
    }
    assert_eq!(decodes, [400; 3]);
}

#[test]
fn a_labelled_pairs_number_counts_the_workers_its_labels_leave_out() {
    let engine = gold("consistent_hashing", "consistent_hashing");
    let lists = carrying([&[true, true, false], &[false, true, true]]);
    let classes = lists.every();
    let asked = |number: &str| named(engine, &lists, lists.under(&classes, &Open), number);
    assert_eq!(asked("1"), Ok((1, 1)));
    assert_eq!(asked("0"), Err(missed_on(PairSide::Decode)));
    assert_eq!(asked("2"), Err(missed_on(PairSide::Prefill)));
    for key in ["talk-1", "talk-2", "talk-3", "talk-4"] {
        let headers = [(MANUAL_SESSION_HEADER, key)];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let (prefill, decode) = placed(engine, &lists, &request).expect("a placement");
        assert!(prefill < 2 && decode > 0, "{key}: ({prefill}, {decode})");
    }
}

#[test]
fn a_named_prefill_keeps_the_labelled_decode_its_host_masks() {
    let engine = gold("consistent_hashing", "round_robin");
    let lists = carrying([&[true], &[false, true]]);
    let classes = lists.every();
    let masked = || PairLists {
        decode_stalled: &[1],
        ..lists.under(&classes, &Open)
    };
    let held = PlaceRequest::of(
        MODEL,
        WorkerLists::Pair(PairLists {
            prefill_places: Some(&[0][..]),
            ..masked()
        }),
    );
    let unnamed = placed(engine, &lists, &held);
    assert_eq!(unnamed, Ok((0, 1)), "held to the prefill");
    assert_eq!(named(engine, &lists, masked(), "0"), unnamed);
}

#[test]
fn a_named_prefills_number_skips_a_prefill_whose_one_partner_is_masked() {
    let engine = stock("consistent_hashing", "round_robin");
    let lists = Lists::of(2, 2);
    let classes = PartnerClasses::number(2, [&[0_u32][..], &[1][..]]);
    let masked = || PairLists {
        decode_stalled: &[0],
        ..lists.under(&classes, &Open)
    };
    for overloaded in [false, true] {
        for decode in lists.decodes.iter() {
            decode.set_overloaded(overloaded);
        }
        let answer = named(engine, &lists, masked(), "0");
        assert_eq!(answer, Ok((1, 1)), "overloaded={overloaded}");
    }
}

#[test]
fn a_named_prefills_count_asks_the_rule_once_of_a_decode_over_its_thresholds() {
    let engine = stock("consistent_hashing", "round_robin");
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    assert!(lists.decodes[0].set_overloaded(true));
    let decode = lists.decodes[0].url();
    let asked = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        if worker.url() != decode {
            return true;
        }
        asked.set(asked.get() + 1);
        asked.get() > 1
    };
    let headers = [(TARGET, "0")];
    let request = PlaceRequest {
        headers: &headers,
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    assert_eq!(placed(engine, &lists, &request), Ok((0, 0)));
}

#[test]
fn a_named_prefill_keeps_the_labelled_decode_over_its_thresholds() {
    let engine = gold("consistent_hashing", "round_robin");
    let lists = carrying([&[true], &[false, true]]);
    assert!(lists.decodes[1].set_overloaded(true));
    let classes = lists.every();
    let asked = named(engine, &lists, lists.under(&classes, &Open), "0");
    assert_eq!(asked, Ok((0, 1)));
}
