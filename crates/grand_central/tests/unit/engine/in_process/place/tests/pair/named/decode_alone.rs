use smg_worker::runtime::StallReason;

use super::*;

fn ring_decode() -> &'static InProcess {
    stock("round_robin", "consistent_hashing")
}

fn asked(
    engine: &'static InProcess,
    lists: &Lists,
    pair: PairLists<'_>,
    number: &str,
    rounds: usize,
) -> (BTreeSet<(usize, usize)>, usize) {
    let mut pairs = BTreeSet::new();
    let mut missed = 0;
    for _ in 0..rounds {
        match named(engine, lists, pair, number) {
            Ok(placed) => {
                pairs.insert(placed);
            }
            Err(unplaced) => {
                assert_eq!(unplaced, missed_on(PairSide::Decode), "names {number}");
                missed += 1;
            }
        }
    }
    (pairs, missed)
}

fn decodes_of(pairs: &BTreeSet<(usize, usize)>) -> BTreeSet<usize> {
    pairs.iter().map(|&(_, decode)| decode).collect()
}

fn rule_asks(
    engine: &'static InProcess,
    lists: &Lists,
    pair: PairLists<'_>,
    number: Option<&str>,
) -> (Result<(usize, usize), Unplaced>, Vec<String>) {
    let asked = RefCell::new(Vec::new());
    let rule = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker.url().to_owned());
        true
    };
    let stated = number.map(|number| [(TARGET, number)]);
    let headers: &dyn HeaderRead = match &stated {
        Some(stated) => stated,
        None => &(),
    };
    let request = PlaceRequest {
        headers,
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let answer = placed(engine, lists, &request);
    (answer, asked.take())
}

#[test]
fn a_decode_named_alone_is_counted_behind_the_prefill_its_profile_picks() {
    let engine = ring_decode();
    assert!(engine.spec().names_target());
    let lists = Lists::of(2, 3);
    let classes = PartnerClasses::number(3, [&[0_u32, 1][..], &[1, 2][..]]);
    let pair = lists.under(&classes, &Open);
    let both = |first, second| (BTreeSet::from([first, second]), 0);
    assert_eq!(asked(engine, &lists, pair, "0", 4), both((0, 0), (1, 1)));
    assert_eq!(asked(engine, &lists, pair, "1", 4), both((0, 1), (1, 2)));
    let headers = Counted::of(&[(MANUAL_SESSION_HEADER, "talk-2"), (TARGET, "+1")]);
    let request = PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let (prefill, decode) = placed(engine, &lists, &request).expect("a placement");
    assert_eq!(decode, prefill + 1, "the second partner of the prefill");
    assert_eq!(headers.reads.get(), 1, "the header is looked for once");
}

#[test]
fn a_number_past_the_picks_partners_sheds_the_pair_behind_that_pick() {
    let engine = ring_decode();
    let lists = Lists::of(2, 3);
    let classes = PartnerClasses::number(3, [&[0_u32][..], &[1, 2][..]]);
    let pair = lists.under(&classes, &Open);
    let (pairs, missed) = asked(engine, &lists, pair, "1", 6);
    assert_eq!(pairs, BTreeSet::from([(1, 2)]), "behind prefill 1 alone");
    assert!(missed > 0, "prefill 0 has no second partner");
    assert_eq!(asked(engine, &lists, pair, "2", 4), (BTreeSet::new(), 4));
    assert_eq!(asked(engine, &lists, pair, "one", 4), (BTreeSet::new(), 4));
}

#[test]
fn the_decodes_number_counts_the_decodes_that_can_be_sent_to() {
    let engine = ring_decode();
    let decodes = |lists: &Lists, pair: PairLists<'_>, number: &str| {
        let (pairs, missed) = asked(engine, lists, pair, number, 2);
        (decodes_of(&pairs), missed)
    };
    let one = |decode: usize| (BTreeSet::from([decode]), 0);
    let none = (BTreeSet::new(), 2);

    let lists = Lists::of(2, 3);
    let classes = lists.every();
    lists.decodes[0].set_status(WorkerStatus::NotReady);
    let pair = lists.under(&classes, &Open);
    assert_eq!(decodes(&lists, pair, "0"), one(1), "past the one not ready");
    assert_eq!(decodes(&lists, pair, "1"), one(2));
    assert_eq!(decodes(&lists, pair, "2"), none, "two decodes are counted");

    let lists = Lists::of(2, 3);
    let classes = lists.every();
    lists.decodes[1].set_overloaded(true);
    let pair = lists.under(&classes, &Open);
    assert_eq!(decodes(&lists, pair, "1"), one(2), "past the one over");

    let lists = Lists::of(2, 3);
    let classes = lists.every();
    let held = PairLists {
        decode_places: Some(&[0, 2][..]),
        ..lists.under(&classes, &Open)
    };
    assert_eq!(decodes(&lists, held, "1"), one(2), "among the places");
    assert_eq!(decodes(&lists, held, "2"), none);

    let refused = lists.decodes[0].url();
    let rule_asked = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        rule_asked.set(rule_asked.get() + 1);
        worker.url() != refused
    };
    let headers = [(TARGET, "0")];
    let request = PlaceRequest {
        headers: &headers,
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let (_, decode) = placed(engine, &lists, &request).expect("a placement");
    assert_eq!(decode, 1, "past the decode the rule refuses");
    let asks = "three decodes, the prefill that opens the pair, two held, the pick's two";
    assert_eq!(rule_asked.get(), 8, "{asks}");
}

#[test]
fn a_decode_named_alone_is_placed_behind_a_prefill_the_rule_takes() {
    let engine = ring_decode();
    let lists = Lists::of(4, 2);
    let classes = lists.every();
    let taken = lists.prefills[3].url();
    let decodes: Vec<_> = lists.decodes.iter().map(|decode| decode.url()).collect();
    let rule = |worker: &dyn Worker| worker.url() == taken || decodes.contains(&worker.url());
    let headers = [(TARGET, "1")];
    for _ in 0..4 {
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        assert_eq!(placed(engine, &lists, &request), Ok((3, 1)));
    }
}

#[test]
fn a_decode_named_alone_is_counted_among_the_picks_first_partners() {
    let engine = ring_decode();
    let lists = Lists::of(2, 3);
    let all: &[u32] = &[0, 1, 2];
    let classes = PartnerClasses::number_first(3, [(all, &[][..]), (all, &[1, 2][..])]);
    let pair = lists.under(&classes, &Open);
    let only = |pair| (BTreeSet::from([pair]), 0);
    assert_eq!(asked(engine, &lists, pair, "0", 3), only((1, 1)));
    assert_eq!(asked(engine, &lists, pair, "1", 3), only((1, 2)));
    assert_eq!(asked(engine, &lists, pair, "2", 3), (BTreeSet::new(), 3));
    lists.decodes[1].set_status(WorkerStatus::NotReady);
    lists.decodes[2].set_status(WorkerStatus::NotReady);
    let either = (BTreeSet::from([(0, 0), (1, 0)]), 0);
    assert_eq!(asked(engine, &lists, pair, "0", 4), either);
}

#[test]
fn where_no_decode_can_be_sent_to_the_decodes_number_is_not_read() {
    let engine = ring_decode();
    let lists = Lists::of(2, 3);
    let classes = lists.every();
    for decode in lists.decodes.iter() {
        decode.set_overloaded(true);
    }
    let pair = lists.under(&classes, &Open);
    for number in ["0", "2", "7", "one"] {
        let (pairs, missed) = asked(engine, &lists, pair, number, 2);
        assert_eq!(missed, 0, "names {number}");
        assert!(!pairs.is_empty(), "names {number}");
    }
}

#[test]
fn a_decode_named_alone_is_taken_full_and_handed_to_a_retry_again() {
    let engine = ring_decode();
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let full = Gates(|_| true, |decode| decode != 1);
    let (pairs, missed) = asked(engine, &lists, lists.under(&classes, &full), "1", 2);
    assert_eq!((decodes_of(&pairs), missed), (BTreeSet::from([1]), 0));

    let headers = [(TARGET, "1")];
    let tried = [lists.prefill_id(0), lists.decode_id(1)];
    for _ in 0..2 {
        let request = PlaceRequest {
            headers: &headers,
            attempt: 1,
            tried: &tried,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let pair = placed(engine, &lists, &request);
        assert_eq!(pair, Ok((1, 1)), "the other prefill, the decode named");
    }
}

#[test]
fn a_decode_named_alone_that_cannot_take_the_request_after_all_is_never_replaced() {
    let racing = |engine: &'static InProcess, then: fn(&dyn Worker)| {
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        let named = lists.decodes[0].url();
        let rule = |worker: &dyn Worker| {
            if worker.url() == named {
                then(worker);
            }
            true
        };
        let headers = [(TARGET, "0")];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        placed(engine, &lists, &request).map(|(_, decode)| decode)
    };
    let leaves = |worker: &dyn Worker| worker.set_status(WorkerStatus::NotReady);
    let overloads = |worker: &dyn Worker| {
        worker.set_overloaded(true);
    };
    let steering = ring_decode();
    assert_eq!(racing(steering, leaves), Err(missed_on(PairSide::Decode)));
    assert_eq!(
        racing(steering, overloads),
        Ok(0),
        "taken over its thresholds"
    );

    let mut document =
        PolicySpec::pair_presets("round_robin", "consistent_hashing").expect("presets");
    document.generation = 1;
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let shedding = hosted(engine_of(&document));
    assert_eq!(
        racing(shedding, overloads),
        Err(missed_on(PairSide::Decode))
    );

    // The rule takes every worker while it is counted: two decodes and the first prefill, which
    // opens the pair. Behind that it refuses the named decode.
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let named = lists.decodes[0].url();
    let rule_asked = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        rule_asked.set(rule_asked.get() + 1);
        rule_asked.get() <= 3 || worker.url() != named
    };
    let headers = [(TARGET, "0")];
    let request = PlaceRequest {
        headers: &headers,
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let on_decodes = Err(missed_on(PairSide::Decode));
    assert_eq!(placed(steering, &lists, &request), on_decodes);
    let asks = "the count's three, the two prefills held, two decisions' picks";
    assert_eq!(rule_asked.get(), 9, "{asks}");
}

#[test]
fn a_decode_named_alone_is_shed_on_the_side_its_last_ask_lost() {
    let steering = ring_decode();
    let losing = |first: (bool, bool), second: (bool, bool)| {
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        let prefills = [lists.prefills[0].url(), lists.prefills[1].url()];
        let rule_asked = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            rule_asked.set(rule_asked.get() + 1);
            let (prefill, decode) = match rule_asked.get() {
                0..=5 => return true,
                6..=7 => first,
                _ => second,
            };
            if prefills.contains(&worker.url()) {
                !prefill
            } else {
                !decode
            }
        };
        let headers = [(TARGET, "0")];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let answer = placed(steering, &lists, &request);
        let asks = "the count's three, the two prefills held, two decisions' picks";
        assert_eq!(rule_asked.get(), 9, "{asks}");
        answer
    };
    let on_prefills = Err(missed_on(PairSide::Prefill));
    let on_decodes = Err(missed_on(PairSide::Decode));
    let (prefill, decode, both) = ((true, false), (false, true), (true, true));
    assert_eq!(losing(prefill, prefill), on_prefills, "each its prefill");
    assert_eq!(losing(both, both), on_prefills, "each both workers");
    assert_eq!(losing(decode, prefill), on_prefills, "the last its prefill");
    assert_eq!(losing(prefill, decode), on_decodes, "the last its decode");
}

#[test]
fn a_decode_named_alone_takes_no_number_behind_a_mask_or_a_demand() {
    let engine = ring_decode();
    let lists = Lists::of(2, 3);
    let classes = lists.every();
    let masked = PairLists {
        decode_stalled: &[0],
        ..lists.under(&classes, &Open)
    };
    let (pairs, missed) = asked(engine, &lists, masked, "0", 4);
    assert_eq!((decodes_of(&pairs), missed), (BTreeSet::from([1]), 0));
    let (pairs, missed) = asked(engine, &lists, masked, "1", 4);
    assert_eq!((decodes_of(&pairs), missed), (BTreeSet::from([2]), 0));
    let (pairs, missed) = asked(engine, &lists, masked, "2", 4);
    assert_eq!((pairs.len(), missed), (0, 4), "two decodes are counted");

    let mut lists = Lists::of(2, 3);
    let first = Arc::clone(&lists.decodes[0]);
    let stating = |list: &Arc<[Arc<dyn Worker>]>| {
        PublishedList::with_facts(Arc::clone(list), |worker| {
            let mut facts = FixedFacts::default();
            facts.demands.runtime = if Arc::ptr_eq(worker, &first) { 1 } else { 2 };
            facts
        })
    };
    lists.published = [stating(&lists.prefills), stating(&lists.decodes)];
    let classes = lists.every();
    let wire = Demands {
        runtime: 2,
        ..Demands::default()
    };
    let decode_of = |number: &str| {
        let headers = [(TARGET, number)];
        let request = PlaceRequest {
            headers: &headers,
            demands: wire,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request);
        placement.map(|placement| lists.places(&placement).1)
    };
    assert_eq!(decode_of("0"), Ok(1), "the first decode on the wire");
    assert_eq!(decode_of("1"), Ok(2));
    assert_eq!(
        decode_of("2"),
        Err(missed_on(PairSide::Decode)),
        "two decodes meet the demand"
    );

    lists.decodes[1].set_status(WorkerStatus::NotReady);
    lists.decodes[2].set_status(WorkerStatus::NotReady);
    let unnamed = PlaceRequest {
        demands: wire,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let refused = placed(engine, &lists, &unnamed).expect_err("no decode on the wire is ready");
    assert_ne!(refused, MISSED, "no header, no target's name");
    let headers = [(TARGET, "0")];
    let request = PlaceRequest {
        headers: &headers,
        ..unnamed
    };
    assert_eq!(placed(engine, &lists, &request), Err(refused));
}

#[test]
fn where_no_prefill_opens_the_pair_the_decodes_number_is_not_read() {
    let engine = ring_decode();
    let lists = Lists::of(2, 2);
    let classes = PartnerClasses::number(2, [&[0_u32][..], &[1][..]]);
    lists.prefills[0].set_overloaded(true);
    lists.decodes[0].set_overloaded(true);
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    let pair = lists.under(&classes, &Open);
    let ready = BTreeSet::from([(0, 0)]);
    for number in ["0", "1", "one"] {
        let (pairs, missed) = asked(engine, &lists, pair, number, 2);
        assert_eq!(missed, 0, "{number}");
        assert_eq!(pairs, ready, "{number}");
    }
}

#[test]
fn a_decode_named_alone_whose_number_is_not_read_asks_its_rule_ahead_of_the_wait() {
    let engine = ring_decode();
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let full = Gates(|_| false, |_| true);
    let (prefill, decode) = (lists.prefills[0].url(), lists.decodes[0].url());
    let waiting = |takes: [bool; 2]| {
        let asked = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            (takes[0] || worker.url() != prefill) && (takes[1] || worker.url() != decode)
        };
        let headers = [(TARGET, "0")];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &full)))
        };
        (placed(engine, &lists, &request), asked.get())
    };
    let ruled = || {
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "admits",
            retry_after_secs: 1,
            side: None,
        })
    };
    let waits = Err(Unplaced::PrefillsFull);
    assert_eq!(waiting([false, true]), (ruled(), 3), "no prefill taken");
    assert_eq!(waiting([true, false]), (ruled(), 4), "no decode taken");
    assert_eq!(waiting([true, true]), (waits, 3), "read");
}

#[test]
fn a_prefill_with_no_counted_partner_opens_no_pair() {
    let engine = ring_decode();
    let lists = Lists::of(2, 3);
    let classes = PartnerClasses::number(3, [&[0_u32][..], &[1, 2][..]]);
    lists.decodes[0].set_overloaded(true);
    lists.decodes[1].set_stall(Some(StallReason::Wedged));
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    let pair = lists.under(&classes, &Open);
    let unnamed = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
    let nobody = placed(engine, &lists, &unnamed);
    let doubted = Err(Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "healthy",
        retry_after_secs: 1,
        side: Some(PairSide::Decode),
    });
    assert_eq!(nobody, doubted, "a request that names nobody");
    for number in ["0", "1", "one"] {
        assert_eq!(named(engine, &lists, pair, number), nobody, "{number}");
    }
}

#[test]
fn a_prefill_over_its_thresholds_opens_the_pair_under_a_profile_that_weighs() {
    let engine = stock("cache_aware", "consistent_hashing");
    let lists = Lists::of(2, 3);
    let classes = lists.every();
    for prefill in lists.prefills.iter() {
        prefill.set_overloaded(true);
    }
    let pair = lists.under(&classes, &Open);
    for (number, decode) in [("0", 0), ("2", 2)] {
        let (pairs, missed) = asked(engine, &lists, pair, number, 2);
        let named = (BTreeSet::from([decode]), 0);
        assert_eq!((decodes_of(&pairs), missed), named, "names {number}");
    }
}

#[test]
fn a_prefill_over_its_thresholds_opens_no_pair_under_a_profile_that_does_not_weigh() {
    let engine = ring_decode();
    let lists = Lists::of(2, 2);
    let classes = PartnerClasses::number(2, [&[0_u32][..], &[1][..]]);
    for prefill in lists.prefills.iter() {
        prefill.set_overloaded(true);
    }
    lists.decodes[0].set_overloaded(true);
    for _ in 0..8 {
        lists.prefills[1].increment_load();
    }
    let pair = lists.under(&classes, &Open);
    let partnered = BTreeSet::from([(0, 0), (1, 1)]);
    for number in ["0", "1", "one"] {
        let (pairs, missed) = asked(engine, &lists, pair, number, 2);
        assert_eq!(missed, 0, "{number}");
        assert!(pairs.is_subset(&partnered) && !pairs.is_empty(), "{number}");
    }
}

#[test]
fn under_a_binding_that_sheds_a_prefill_over_its_thresholds_opens_no_pair() {
    let mut document =
        PolicySpec::pair_presets("cache_aware", "consistent_hashing").expect("presets");
    document.generation = 1;
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let shedding = hosted(engine_of(&document));
    let lists = Lists::of(2, 3);
    let classes = PartnerClasses::number(3, [&[0_u32][..], &[1, 2][..]]);
    lists.decodes[0].set_overloaded(true);
    lists.decodes[1].set_stall(Some(StallReason::Wedged));
    lists.prefills[1].set_overloaded(true);
    let pair = lists.under(&classes, &Open);
    let unnamed = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
    let nobody = placed(shedding, &lists, &unnamed);
    let doubted = Err(Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "healthy",
        retry_after_secs: 1,
        side: Some(PairSide::Decode),
    });
    assert_eq!(nobody, doubted, "a request that names nobody");
    for number in ["0", "1", "one"] {
        assert_eq!(named(shedding, &lists, pair, number), nobody, "{number}");
    }
}

#[test]
fn a_prefill_behind_a_mask_or_a_demand_opens_no_pair() {
    let engine = ring_decode();
    let classes = PartnerClasses::number(2, [&[0_u32][..], &[1][..]]);
    let over = |lists: &Lists| {
        lists.prefills[1].set_overloaded(true);
        lists.decodes[1].set_overloaded(true);
    };
    let by_load = (BTreeSet::from([(1, 1)]), 0);

    let lists = Lists::of(2, 2);
    over(&lists);
    let masked = PairLists {
        prefill_stalled: &[0],
        ..lists.under(&classes, &Open)
    };
    let unnamed = PlaceRequest::of(MODEL, WorkerLists::Pair(masked));
    assert_eq!(placed(engine, &lists, &unnamed), Ok((1, 1)), "by load");
    assert_eq!(asked(engine, &lists, masked, "0", 2), by_load, "a mask");

    let mut lists = Lists::of(2, 2);
    over(&lists);
    let first = Arc::clone(&lists.prefills[0]);
    let stating = |list: &Arc<[Arc<dyn Worker>]>| {
        PublishedList::with_facts(Arc::clone(list), |worker| {
            let mut facts = FixedFacts::default();
            facts.demands.runtime = if Arc::ptr_eq(worker, &first) { 1 } else { 2 };
            facts
        })
    };
    lists.published = [stating(&lists.prefills), stating(&lists.decodes)];
    let wire = Demands {
        runtime: 2,
        ..Demands::default()
    };
    let pinned = || PlaceRequest {
        demands: wire,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    assert_eq!(placed(engine, &lists, &pinned()), Ok((1, 1)), "by load");
    let headers = [(TARGET, "0")];
    let request = PlaceRequest {
        headers: &headers,
        ..pinned()
    };
    assert_eq!(placed(engine, &lists, &request), Ok((1, 1)), "a demand");
}

#[test]
fn the_prefills_are_read_as_far_as_the_first_that_opens_the_pair() {
    let engine = ring_decode();
    let lists = Lists::of(4, 2);
    let urls = |workers: &[Arc<dyn Worker>]| -> Vec<String> {
        let url = |worker: &Arc<dyn Worker>| worker.url().to_owned();
        workers.iter().map(url).collect()
    };
    let (prefills, decodes) = (urls(&lists.prefills), urls(&lists.decodes));

    let every = lists.every();
    let (pair, asks) = rule_asks(engine, &lists, lists.under(&every, &Open), Some("0"));
    assert_eq!(pair.map(|(_, decode)| decode), Ok(0), "the decode named");
    let counted = [&decodes[..], &prefills[..1], &prefills[..]].concat();
    assert_eq!(asks[..counted.len()], counted, "one prefill opens the pair");
    assert_eq!(asks.len(), counted.len() + 2, "the pick's two");

    let (zero, one): (&[u32], &[u32]) = (&[0], &[1]);
    let apart = PartnerClasses::number(2, [zero, zero, zero, one]);
    lists.decodes[0].set_overloaded(true);
    lists.prefills[3].set_status(WorkerStatus::NotReady);
    let pair = lists.under(&apart, &Open);
    let (unnamed, _) = rule_asks(engine, &lists, pair, None);
    let (named, asks) = rule_asks(engine, &lists, pair, Some("0"));
    assert_eq!(named, unnamed, "the header is not read");
    let read = [&decodes[1..], &prefills[..3]].concat();
    assert_eq!(asks[..read.len()], read, "no prefill opens the pair");
}

fn turns_beside_a_named_decode(
    rule: WorkerRule<'_>,
    overloaded: bool,
    lists: &Lists,
) -> [[usize; 3]; 2] {
    let engine = ring_decode();
    let classes = lists.every();
    if overloaded {
        for decode in lists.decodes.iter() {
            decode.set_overloaded(true);
        }
    }
    let key = [(MANUAL_SESSION_HEADER, "talk-1")];
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "0")];
    let mut prefills = [[0_usize; 3]; 2];
    for _ in 0..600 {
        for _ in 0..2 {
            let plain = PlaceRequest {
                headers: &key,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
            };
            let (prefill, _) = placed(engine, lists, &plain).expect("a placement");
            prefills[0][prefill] += 1;
        }
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        match placed(engine, lists, &request) {
            Ok((prefill, _)) => prefills[1][prefill] += 1,
            Err(unplaced) => {
                let ruled = Unplaced::Shed {
                    reason: ShedReason::NoEndpoints,
                    emptied_by: "admits",
                    retry_after_secs: 1,
                    side: None,
                };
                assert_eq!(unplaced, ruled, "shed under the rule's name");
            }
        }
    }
    prefills
}

#[test]
fn a_named_decode_whose_rule_leaves_no_prefill_that_opens_takes_no_turn_of_a_list() {
    for side in 0..2 {
        let lists = Lists::of(3, 3);
        let refused = [&lists.prefills, &lists.decodes][side];
        let refused: Vec<&str> = refused.iter().map(|worker| worker.url()).collect();
        let none_of_it = |worker: &dyn Worker| !refused.contains(&worker.url());
        let [plain, named] = turns_beside_a_named_decode(&none_of_it, false, &lists);
        assert_eq!((plain, named), ([400; 3], [0; 3]), "list {side}");
    }
}

#[test]
fn a_named_decode_a_later_decision_places_takes_the_lists_turn_once() {
    let lists = Lists::of(3, 3);
    lists.decodes[0].set_overloaded(true);
    let over = lists.decodes[0].url().to_owned();
    let prefills: Vec<&str> = lists.prefills.iter().map(|worker| worker.url()).collect();
    let rule = |worker: &dyn Worker| prefills.contains(&worker.url()) || worker.url() == over;
    let [plain, named] = turns_beside_a_named_decode(&rule, false, &lists);
    let both = [0, 1, 2].map(|prefill| plain[prefill] + named[prefill]);
    assert_eq!(both, [600; 3], "one turn of the list");
    let (mut plain, mut named) = (plain, named);
    plain.sort_unstable();
    named.sort_unstable();
    assert_eq!((plain, named), ([0, 600, 600], [0, 0, 600]));
}

#[test]
fn a_named_decode_no_decode_of_which_can_be_sent_to_takes_the_lists_turn() {
    let lists = Lists::of(3, 3);
    let everyone = |_: &dyn Worker| true;
    let [plain, named] = turns_beside_a_named_decode(&everyone, true, &lists);
    let both = [0, 1, 2].map(|prefill| plain[prefill] + named[prefill]);
    assert_eq!(both, [600; 3], "one turn of the list");
    let (mut plain, mut named) = (plain, named);
    plain.sort_unstable();
    named.sort_unstable();
    assert_eq!((plain, named), ([0, 600, 600], [0, 0, 600]));
}

#[test]
fn a_labelled_pair_whose_decode_alone_is_named_counts_the_decodes_its_labels_leave_out() {
    let engine = gold("round_robin", "consistent_hashing");
    let lists = carrying([&[true, true, false], &[false, true, true]]);
    let classes = lists.every();
    for (number, reached) in [("1", 1), ("2", 2)] {
        for _ in 0..4 {
            let answer = named(engine, &lists, lists.under(&classes, &Open), number);
            let (prefill, decode) = answer.expect("a placement");
            assert!(prefill < 2, "names {number}: prefill {prefill}");
            assert_eq!(decode, reached, "names {number}");
        }
    }
    for number in ["0", "3", "7"] {
        let answer = named(engine, &lists, lists.under(&classes, &Open), number);
        assert_eq!(answer, Err(missed_on(PairSide::Decode)), "names {number}");
    }
    for _ in 0..6 {
        let headers = [(MANUAL_SESSION_HEADER, "talk-1")];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let (prefill, decode) = placed(engine, &lists, &request).expect("a placement");
        assert!(prefill < 2 && decode > 0, "({prefill}, {decode})");
    }
}
