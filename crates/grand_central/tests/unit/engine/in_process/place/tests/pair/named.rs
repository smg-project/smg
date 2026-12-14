//! The cases of a pair that names its worker: a side at a time, by the
//! number its request carries under the view's target source.
//!
//! Every case names the lines of the classic router's pair selection it
//! answers as (`model_gateway/src/routers/common/placement.rs`, `P` below)
//! and of its hash policy (`model_gateway/src/policies/consistent_hashing.rs`,
//! `CH` below), on main `4b41f39a7`.

use super::{
    super::target::{missed_on, names_target, Counted, MISSED, TARGET},
    *,
};
use crate::engine::DecodeRefused;

mod by_request;
mod decode_alone;

/// The stock pair of the presets `prefill` and `decode`. A side that is
/// the hash ring sets the view's target source.
fn stock(prefill: &str, decode: &str) -> &'static InProcess {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("presets");
    document.generation = 1;
    hosted(engine_of(&document))
}

/// The stock pair of two hash rings: both sides read the target source.
fn rings() -> &'static InProcess {
    stock("consistent_hashing", "consistent_hashing")
}

/// The stock pair of the presets `prefill` and `decode` whose binding
/// holds its workers to those that carry `tier=gold`, under a host whose
/// catalog says that it holds a binding's labels.
pub(super) fn gold(prefill: &str, decode: &str) -> &'static InProcess {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("presets");
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].labels = vec!["tier=gold".to_owned()];
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

/// A caller's two lists of ready workers, which carry `tier=gold` where
/// `carries` says so: the prefills, then the decodes.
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

/// The places in `lists` of the pair `request` is placed on.
fn placed(
    engine: &'static InProcess,
    lists: &Lists,
    request: &PlaceRequest<'_>,
) -> Result<(usize, usize), Unplaced> {
    let placement = engine.place(request)?;
    Ok(lists.places(&placement))
}

/// The places of the pair a request that names `number` is placed on over
/// `pair`, under one routing value.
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

/// A pair that names its worker goes to the worker at that number on each
/// side, ahead of its routing value: under the stock pair of two hash
/// rings, over three prefills and three decodes that all pair and are all
/// available, each number takes the prefill and the decode at that place,
/// whichever workers own the request's routing value, and with no routing
/// value too. The header is read once a call. A pair that names no worker
/// goes to its routing value's owners, as before.
///
/// The classic router reads the header once a side, each side's policy
/// over its own workers (`P:2854-2855`, `P:2914-2920`; `CH:187-193`), and
/// holds a pair so on both sides (`P:3695`).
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

/// A side reads the name where its profile is the hash ring keyed by no
/// prefix. Under a ring prefill beside a round robin decode the prefill is
/// the one named and the decode takes its turns. Under a round robin
/// prefill beside a ring decode the prefill takes its turns and the decode
/// is the one named, whatever the request's routing value
/// ([`decode_alone`]). A pair none of whose sides is the ring never reads
/// the header, though the view names a target source: its sides are
/// asked ahead of the read. Under a document that names no target source
/// the header is never read either.
///
/// The classic router holds the side whose own policy reads the header and
/// no other: the prefill alone (`P:3695`, its second half), the decode
/// alone behind the prefill its policy picked (`P:3477`).
#[test]
fn a_side_is_held_where_its_profile_is_the_plain_ring() {
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    // The pairs six requests that name `1` are placed on, and how often
    // each read the header.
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

/// The numbers count the workers that can be sent to when the call reads
/// them, in each list's order: a prefill that is not ready, a decode over
/// its overload thresholds and a prefill behind an open breaker are each
/// passed over, and the number lands on the next. The route's rule is
/// counted the same way: a worker it refuses stands at no number, and a
/// number past the workers it takes is shed.
///
/// The classic router counts the candidates its policy is handed: the
/// workers the route's rule takes that are available (`P:2635-2640`,
/// `P:2676-2680`, `P:2818`; `CH:150-162`).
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

/// A prefill is counted where it has a partner that can be sent to, and a
/// decode where it is such a partner of the prefill the number reached.
/// Two classes pair apart here: the first prefill with the first decode,
/// the second with the other two. The decode's number counts its own
/// prefill's partners, so number 1 is the second prefill with the second
/// of its own decodes. With the first class's decode not ready, number 0
/// is the second prefill with the first of its decodes, and number 1
/// reaches nobody.
///
/// The classic router's candidates are the prefills with an open partner
/// (`P:2723-2728`, `P:2754-2771`), and its decode's number counts the
/// open partners of the prefill picked (`P:2884-2887`).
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

/// Where a prefill that can be sent to has a first partner that can, the
/// numbers count such prefills alone and each one's first partners alone,
/// as a pair's decision shows them alone. Where none has, they count
/// every prefill with a partner and every such partner.
///
/// The classic router's candidates are the prefills with an open partner
/// on their own known runtime while there is one, and the pick's decode is
/// one of its partners on that runtime (`P:2754-2771`, `P:2884-2887`).
#[test]
fn first_partners_are_counted_alone_while_one_can_be_sent_to() {
    let engine = rings();
    let lists = Lists::of(2, 2);
    // Both prefills pair with both decodes, and prefill 1 with decode 1
    // first.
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

/// A named worker that is full answers as its side's own gate does. Where
/// the number reaches a pair, a named prefill that stands but for its
/// caller's admission limit beside its open decode is waited for: the
/// call answers the word its caller waits on, though another prefill has
/// room. A named decode with no free room is taken, and the request waits
/// at that decode's gate.
///
/// The classic router runs neither admission filter under a named worker
/// (`P:2804-2814`, `P:2895`, `P:2978-2987`): the named prefill at its
/// limit makes the request wait for a slot (`P:2876-2881`), and the named
/// decode is picked full (`P:3477`).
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

/// A pair that names a worker keeps the wait for its named prefill's
/// room, and its route's rule is asked of no worker behind its count. The
/// count asks the rule of each available worker of both lists, ahead of
/// the call's first decision: the prefill the call waits for is one the
/// rule took there. So the wait that decision says answers the call, for
/// a pair held to its prefill alone and for one held on both sides alike.
/// A rule that turns behind the count is not heard: each call below asks
/// it of the four workers, at the count, and waits.
///
/// The classic router asks the rule where it counts a prefill, ahead of
/// the named prefill's limit, and answers that the prefill is at capacity
/// (`P:3469-3472`, `P:3669-3674` on main `9db3fdac9`).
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

/// A retry that names its pair is handed the pair again, though its failed
/// attempt was sent to both workers. A side that is not held steps aside
/// from the worker the request tried.
///
/// The classic router keeps the tried workers in a held side's candidates,
/// and narrows a side under another policy (`P:2826`, `P:2902`, `P:3695`).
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

/// Only the count sees the refused decodes (`P:2635-2640`, `P:2884-2887`).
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

/// A pair its caller holds to places of its lists, as a retry is held to
/// its wire, is counted among those places.
///
/// The classic router counts the workers on the retry's wire (`P:2635-2640`).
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

/// A pair whose number reaches no worker is shed with no endpoint under
/// `target-worker`, and moves to no other worker: a text that is no
/// number, a number past the workers counted, and a pair the rule takes
/// when it is counted and refuses as the pick. Behind that pick no second
/// decision is made: the rule is asked of the two picks and of no worker
/// more. The shed names the prefill side: both picks are refused, and a
/// pair that lost its prefill is the prefill's, with its decode or
/// without. An empty text names no worker.
///
/// The classic policy misses a text it cannot read as a number and a
/// number outside its workers, and names no other worker (`CH:155-161`,
/// `CH:191`): the pair is refused on that side (`P:3446`, `P:3492`). It
/// reads the health of the worker at the named place once more at its
/// pick, and one that is not healthy and eligible then is its miss: the
/// prefill's role, with no decode picked (`P:3427-3446`). The lines are
/// main `b896a65a8`'s.
#[test]
fn a_number_that_reaches_no_pair_is_shed_under_its_own_name() {
    let engine = rings();
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let at = |number: &str| named(engine, &lists, lists.under(&classes, &Open), number);
    assert_eq!(at("one"), Err(missed_on(PairSide::Prefill)));
    assert_eq!(at("2"), Err(missed_on(PairSide::Prefill)));
    assert!(at("").is_ok(), "an empty text names no worker");

    // The count asks the rule of the two decodes and the two prefills.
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
    // The pair the count reached is refused as the pick, its prefill and
    // its decode: a pair that lost both workers is the prefill's.
    let on_prefills = Err(missed_on(PairSide::Prefill));
    assert_eq!(placed(engine, &lists, &request), on_prefills);
    assert_eq!(asked.get(), 6, "one decision's two picks");
}

/// A pair shed under the worker it names says the side that worker was
/// missed on. The prefills are counted first: a text that is no number
/// and a number past the prefills counted miss on the prefill side, and a
/// number that reaches a prefill and none of its partners misses on the
/// decode side. A worker the count reached that stops being ready behind
/// it is missed on its own side: the decision held to the two places is
/// left nobody there, and its shed takes the target's name with that
/// side.
///
/// The classic router's hash policy answers nobody for such a number
/// (`CH:187-193`), and its pair selection refuses the pair for the role of
/// the policy that answered so: the prefill's (`P:3044`), which it asks
/// first, or the decode's (`P:3090`). The lines are main `d43c7b2a9`'s.
#[test]
fn a_pair_shed_under_its_named_worker_names_the_side_it_was_missed_on() {
    let engine = rings();
    let lists = Lists::of(2, 3);
    // The first prefill pairs with the first decode alone, the second
    // with the other two.
    let classes = PartnerClasses::number(3, [&[0_u32][..], &[1, 2][..]]);
    let at = |number: &str| named(engine, &lists, lists.under(&classes, &Open), number);
    assert_eq!((at("0"), at("1")), (Ok((0, 0)), Ok((1, 2))));
    let on_prefills = Err(missed_on(PairSide::Prefill));
    assert_eq!(at("one"), on_prefills, "no number: the prefills' first");
    assert_eq!(at("2"), on_prefills, "past the two prefills");
    lists.decodes[2].set_status(WorkerStatus::NotReady);
    let on_decodes = Err(missed_on(PairSide::Decode));
    assert_eq!(at("1"), on_decodes, "the prefill's one partner left");

    // The rule is asked of a worker as the count takes it: the worker it
    // names here stops being ready behind that.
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

/// A pair held to the two workers it names whose pick cannot be sent to
/// after all is shed on the side its call's walk could not send to: the
/// decode side where the pick's prefill could be sent to and its decode
/// could not, and the prefill side where its prefill could not, with its
/// decode or without. The route's rule takes every worker while the pair
/// is counted and refuses one, both or neither as the pick, so no stage
/// of the decision left a list with nobody.
///
/// The classic router's pair selection asks the prefill first. Its hash
/// policy reads the health of the worker at the named place once more at
/// its pick, and one that is not healthy and eligible then is that
/// policy's miss: the prefill's role, with no decode picked
/// (`CH:150-162`, `P:3427-3446`). Behind the prefill's pick it reads the
/// pick's partners a second time. Nobody open there is the decode's role
/// (`P:3455-3467`), and a number that reaches none of them is the decode
/// policy's decline (`P:3492`). The lines are main `b896a65a8`'s.
///
/// The side costs the call's record no byte: it stands in one the record
/// had spare.
#[test]
fn a_named_pair_that_cannot_be_sent_to_after_all_names_the_side_its_walk_lost() {
    let engine = rings();
    // The count asks the rule of the two prefills and the two decodes.
    // Behind those four it refuses the named prefill, the named decode,
    // both, or neither.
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

/// A pair held to its named prefill alone is shed on the side of the list
/// its route's rule emptied, where the rule takes every worker while the
/// pair is counted and turns behind that: on the named prefill, on every
/// decode, or on both. The call's first decision picks, and its walk can
/// send to no target. The rule is then asked of the named prefill's
/// place, and of the decodes where it takes that prefill. It takes no
/// worker of one list, and the call ends on the rule's refusal, which
/// takes the target's name on that list's side (`again` in
/// `place/pair.rs`). The named prefill is asked first, and no decode is
/// asked behind its refusal: a rule that refuses both names the prefill
/// side.
///
/// The side the walk wrote is not answered. In the last two legs the walk
/// and the rule lose different lists. The rule refuses the named prefill
/// while the first ask walks, takes it where it is asked of that place,
/// and refuses every decode behind that: the shed is on the decode side.
/// Or it refuses the decodes while that ask walks and the named prefill
/// behind it: the shed is on the prefill side.
///
/// The classic router's pair selection asks the route's rule where it
/// reads a list, at other reads than the engine's, and of every prefill.
/// A rule that refuses the named prefill alone at its one pass leaves
/// that number no open prefill here: the prefill's role (`P:3329-3344`,
/// `P:3427-3446`). One that refuses every decode there leaves no prefill
/// a partner: the decode's role (`P:3345-3372`). The engine's answer
/// names that role's side for each of the two. Where the rule refuses the
/// named prefill and every decode, that router finds the other prefill
/// open with no partner, and refuses for the decode's role by the same
/// lines: there the engine names the prefill side. The lines are main
/// `b896a65a8`'s.
#[test]
fn a_pair_held_to_its_prefill_alone_names_the_side_of_the_list_its_rule_emptied() {
    let engine = stock("consistent_hashing", "round_robin");
    // The count asks the rule of the four workers. Behind those four it
    // refuses the named prefill, every decode, or both.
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

    // The walk and the rule lose different lists. The first ask's walk
    // reads the named prefill and a decode for each of its two targets,
    // the fifth to the eighth ask: there the rule refuses that prefill
    // alone, or the decodes alone. Where the walk lost the prefill, the
    // rule takes it at the ninth, asked of its place, and refuses the
    // two decodes behind it. Where the walk lost the decodes, the rule
    // refuses the prefill at the ninth.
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

/// The rule's list is the side behind a first decision that shed the
/// request too, where no walk ran. Every decode stops being ready behind
/// the count, or goes over its thresholds under a binding that sheds such
/// a list: the decision held to the named prefill's place sheds the
/// request with no endpoint, or as saturated. Behind the rule that shed
/// with no endpoint loses the side it named, and the one as saturated
/// does not stand for a pair held to a place. So the rule's refusal
/// answers in both: on the prefill side where the rule then refuses the
/// named prefill, and on the decode side where it takes that prefill and
/// no decode. The rule is asked of the four workers at the count. Behind
/// the shed it is asked of the named prefill, five asks where it refuses
/// that prefill, and of the two decodes where it takes it, seven. No pick
/// was asked of it.
///
/// The classic router's pair selection reads a list's state where it asks
/// its filter (`P:3329-3372`), so a fleet that changes inside one call
/// meets it at other reads. Where the rule refuses every decode it
/// refuses for the decode's role, as the engine's answer names it. Where
/// the rule refuses the named prefill, that router finds the other
/// prefill open and no decode a partner: it refuses for the decode's role
/// there too, as unavailable or as its overload shed, and the engine
/// names the prefill side.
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
    // The count asks the rule of the four workers, and each decode leaves
    // as the count takes it: it stops being ready, or goes over its
    // thresholds. Behind those four the rule refuses the named prefill,
    // or every decode.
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

/// A pair that names no worker keeps no side where its rule empties a
/// list: held by its host to the same prefill's place, it ends on the
/// rule's own refusal, under the rule's name, where the rule refuses that
/// prefill and where it refuses every decode. No count runs for it, so
/// the rule refuses from its first ask here. Its caller judges the rule's
/// lists behind such a shed, as before: the case holds the side away from
/// a pair that names no worker.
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

/// A pair held to its prefill alone that spends its asks is shed on the
/// side its last walk lost. The route's rule takes every worker while the
/// pair is counted and where it is asked behind the first ask, so no
/// refusal of the rule's ends the call. Each of the call's three asks
/// walks two pairs of the named prefill, and the rule refuses a worker of
/// each. Where the last walk's rows lost different sides, one its prefill
/// alone and one its decode alone, the shed is on the decode side in
/// either order: a pair of that walk lost its decode alone. Where each
/// row lost its prefill, with its decode or without, the shed is on the
/// prefill side.
///
/// The classic router's pair selection asks the prefill first
/// (`CH:150-162`, `P:3427-3446`), and behind a prefill it picked it
/// refuses for the decode's role (`P:3455-3467`, `P:3492`). It asks the
/// rule of a prefill once in its pass (`P:3329-3344`). Rows that differ
/// on the named prefill need a rule that turns inside one walk, and
/// that selection's answer then follows the calls its own reads fall on.
/// The lines are main `b896a65a8`'s.
#[test]
fn a_pair_held_to_its_prefill_alone_that_spends_its_asks_names_the_side_its_last_walk_lost() {
    let engine = stock("consistent_hashing", "round_robin");
    // What the rule answers of the last walk's four reads, in their
    // order: a row's prefill, then its decode.
    let spending = |last: [bool; 4]| {
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        let named = lists.prefills[1].url();
        let asked = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            match asked.get() {
                // The count's four, and the rule asked behind the first ask.
                1..=4 | 9..=11 => true,
                // The first two walks lose the named prefill alone.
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

/// Where no decode can be sent to, a decode over its overload thresholds
/// alone counts as a prefill's partner: the prefill's number is read, and
/// the decode's is not. The decode goes by the binding's rule for decodes
/// that are all over them, to the one that holds the fewest requests.
/// Under a binding that sheds such a pool no decode counts so: no prefill
/// is counted, the header is not read, and the pair is shed as saturated,
/// as the same pair is with no named worker.
///
/// The classic router counts a prefill by a partner over its thresholds
/// alone where no decode at all is available and its shedding is off, and
/// takes the least-loaded of the pick's partners with no read of the
/// header (`P:2648`, `P:2653-2655`, `P:2675`, `P:2909-2912`). With its
/// shedding on it finds no prefill with a partner and refuses the pair for
/// the decode pool's overload (`P:2772-2799`).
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
    assert_eq!((at("0"), at("1")), (Ok((0, 1)), Ok((1, 1))));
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

/// Where no prefill is counted there is nobody to name: the pair leaves
/// its hold and is placed as one that names no worker, whatever its
/// header's text. Over prefills that are all over their thresholds it goes
/// to the one that holds the fewest requests, under each routing value,
/// as the same pair does with no named worker: a pair's routing value
/// keeps no prefill over a veto, so the pair is made with its own.
///
/// The classic router finds no prefill its policy could be handed, and
/// pairs by load with no read of the header (`P:2729-2747`).
#[test]
fn where_no_prefill_is_counted_the_pair_leaves_its_hold() {
    let engine = rings();
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    for prefill in lists.prefills.iter() {
        prefill.set_overloaded(true);
    }
    lists.prefills[1].increment_load();
    let at = |number: &str| named(engine, &lists, lists.under(&classes, &Open), number);
    for number in ["1", "7", "one"] {
        let (prefill, _) = at(number).expect("a placement");
        assert_eq!(prefill, 0, "names {number}: the prefill of the least load");
    }
    let prefill_of = |carried: &[(&str, &str)]| {
        let headers = Counted::of(carried);
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        placed(engine, &lists, &request).expect("a placement").0
    };
    for key in ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"] {
        let keyed = (MANUAL_SESSION_HEADER, key);
        assert_eq!(prefill_of(&[keyed]), 0, "{key}, no named worker");
        assert_eq!(prefill_of(&[keyed, (TARGET, "1")]), 0, "{key}, names 1");
    }
}

/// The numbers count among the workers that meet what each side's role is
/// held to of the request's hard demands: a worker that fails one takes
/// no number on its side, as none takes a single request's. A prefill is
/// not held to the way a constraint is decided, so that demand leaves the
/// prefills' count as it is. A number past the workers that meet the
/// demand sheds the pair under `target-worker`. Where a demand leaves a
/// side nobody there is none to count, and the pair is shed under the
/// demand's own stage, as any pair is.
///
/// The classic router narrows both pools of a pinned pair to its wire
/// ahead of its policies, which count in what is left (`P:2635-2640`, read
/// at `P:2677`).
#[test]
fn the_numbers_count_among_the_workers_that_meet_the_requests_demands() {
    let engine = rings();
    let mut lists = Lists::of(3, 3);
    // The first worker of each list states the runtime 1 and the others
    // the runtime 2. The third decode alone states a way to decide a
    // constraint.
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

    // A pinned pair's wire: two workers a side state its runtime.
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

    // The prefills are not held to the way: all three are counted, and
    // the one decode that states it is the reached prefill's one partner.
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

    // No decode states the way 4: there is no partner to count a prefill
    // by, and the pair is shed as one that names no worker is.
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

/// A pair that names its worker goes to the worker at that number on each
/// side under each part of the hard demands its request states: none, a
/// completion's bound, the way a constraint is decided, those two, the
/// input's bound, and all three. A prefill is held to no completion's
/// bound and to no way a constraint was decided ([`Demands::held_by`]),
/// and the input's bound holds both roles. No worker here states a
/// window, so each holds a request of any size, and every decode states
/// the way asked for.
///
/// The classic router picks a pair that names its worker by each side's
/// policy over its own workers (`P:2854-2855`, `P:2914-2920`;
/// `CH:187-193`): the pair at the number.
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
    // The pair a request that names the number 1 is placed on.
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

    // The decodes alone hold a completion's bound and the way.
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

    // Both sides run the input: its bound holds a prefill too, alone and
    // beside a demand the decodes alone hold.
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

/// The count reads a side's list ahead of the test of that side's part of
/// the demands, and a read that fills a list's cell holds the facts lent
/// with it to one a worker. So a prefill list lent wrong on an empty cell
/// is refused at the count under a demand that the decodes alone hold.
/// Over one prefill and one decode, the prefills lent on an empty cell
/// with facts of another count than their workers, the number 1 reaches
/// no worker. A request that states no demand has no list read by its
/// count, and is shed under `target-worker` with no fault. One that
/// states a completion's bound alone, which holds no prefill, has the
/// prefills' list read by its count all the same: that read starts the
/// cell's fill, which refuses the list, so the request is answered a
/// fault, and the fault is counted. No decision stands behind a number
/// that reaches no worker, so the count's own read is the one that
/// refuses the list.
///
/// The refusal is the engine's word to a host that lends it a list
/// ([`LentList::facts`]): the classic router's pair selection takes no
/// lent list, so the case answers as no line of it.
#[test]
fn a_prefill_list_lent_wrong_is_refused_at_the_count_under_a_demand_the_decodes_alone_hold() {
    use crate::engine::in_process::lists::ListCell;

    let engine = rings();
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let cell = ListCell::default();
    let short: [FixedFacts; 0] = [];
    // What a request that names the number 1 is answered over the
    // prefills lent wrong, and the faults the engine has counted by then.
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

/// A place a standing veto of the lists' host masks takes no number, on
/// either side: a host whose worker objects do not carry its vetoes states
/// them by place beside each list, and the numbers count as they do over
/// worker objects that carry them. A decode over its thresholds alone is a
/// partner at no masked place, so a prefill whose one partner stands there
/// is not counted. Where a side's every place is masked there is nobody to
/// count, and the pair is placed as one that names no worker, whatever its
/// header's text: that decision lifts a mask no hold stands on as its last
/// resort, and takes the pair of the least load.
///
/// Every worker the classic router counts on a side passes the worker's
/// own test, or is over its thresholds alone under the lift
/// (`P:2676-2679`): its worker objects carry each veto of its own.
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

    // Every decode is masked and none is held: nobody is counted, and the
    // pair goes where the same pair goes with no named worker, to the
    // pair of the least load.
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

    // Decodes all over their thresholds: the first prefill's one partner
    // is masked, so the second prefill alone is counted.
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

/// A pair that names its worker under a capped sessions rule goes to that
/// worker on each side, or to none. The rule takes the first pin the
/// decision's filters kept, and a decision held to the named places keeps
/// no other worker: a session pinned on another pair follows its request
/// to the pair it names, a pin at the rule's cap on a named worker has no
/// worker to hand the session on to, and a number past the workers sheds
/// the pair under `target-worker` whatever the session's pins.
///
/// The classic router's sticky override never runs on a side under
/// consistent hashing: a policy that reads the routing value itself is
/// not overridden (`sticky_for` in `model_gateway/src/policies/registry.rs`),
/// so its hash policy reads the header on each side as with no override.
#[test]
fn a_pair_that_names_its_worker_under_a_capped_sessions_rule_goes_there_or_nowhere() {
    let mut document =
        PolicySpec::pair_presets("consistent_hashing", "consistent_hashing").expect("presets");
    document.generation = 1;
    // The stock rule with a cap of one request a session on a worker. Its
    // own header names are left out: the view's sources name the key.
    let stock = PolicySpec::preset("manual").expect("a built-in preset");
    let mut rule = stock.rule(0).cloned().expect("the stock rule");
    rule.sticky_header.clear();
    rule.headers.clear();
    rule.inflight_cap = 1;
    document.set_rule(0, Some(rule));
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    // The pair a request of the session is sent to, and its placement.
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
    // The session's first pair is sent and stays in flight: its pins, and
    // one request of the session on each of its workers, the rule's cap.
    let (first, _in_flight) = sent("0").expect("a placement");
    assert_eq!(first, (0, 0), "the session's first pair");
    lists.prefills[0].increment_routing_key_load("talk-1");
    lists.decodes[0].increment_routing_key_load("talk-1");
    // At the cap the session has no other worker among the named places.
    assert_eq!(pair_of("0"), Ok((0, 0)), "at the rule's cap");
    // Pinned on the first pair, it goes to the pair it names all the same.
    assert_eq!(pair_of("1"), Ok((1, 1)), "past the session's pins");
    assert_eq!(
        pair_of("3"),
        Err(missed_on(PairSide::Prefill)),
        "three workers a side"
    );
}

/// A pair that names its decode is decided once. Under a document that
/// picks a pair's decode behind its prefill, such a pair's decision books
/// the decode with its prefill, whatever its caller states: a decode asked
/// again is refused as one that never stood chosen, with no decision made,
/// and the placement stands on the decode the request named. A pair that
/// names no worker is decided again as before, and so is one held to its
/// prefill alone: it names no decode. A pair whose decode alone is named,
/// behind a prefill of another profile, books it so as well. The placement
/// says which it is ahead of each call ([`Placement::decode_chosen`]).
///
/// The classic router picks a pair's decode once, with its prefill
/// (`P:2884-2920`), and sends that decode behind the prefill's answer.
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

/// A pair that names its worker is not held ahead of its first ask, under
/// a picker that takes turns too: its count asked the rule. Here the
/// prefills' side reads the number and the decodes turn, over one prefill
/// and one decode, and the rule refuses the prefill. The count asks the
/// rule of the two workers and counts no prefill, so the call goes on as
/// one that names no worker. Its first decision picks the two, the rule is
/// asked of both and refuses the prefill, and it is asked of the prefill
/// once more behind that decision: five calls, and the request is shed
/// under the rule's name. Held ahead, the prefill would be asked a sixth
/// time.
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
    assert_eq!((placed(engine, &lists, &request), asked.get()), (ruled, 5));
}

/// A ruled pair that names its worker takes no turn of a list where its
/// rule alone left no prefill to count. Here the prefills' side reads the
/// number and the decodes turn, over three prefills and three decodes that
/// all pair, and the rule refuses every prefill. Run 600 times, two pairs
/// with no rule and then one such pair: the pairs with no rule go 400, 400
/// and 400 on the decodes, and each such pair is shed under the rule's
/// name. Its first decision took a turn of the decodes before, and the
/// pairs with no rule went 600, 600 and 0.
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

/// A pair whose binding lists labels counts its workers as any pair does:
/// on each side the number counts the workers the labels leave out too. A
/// number that reaches a worker that carries them on both sides is placed
/// there. One that reaches a worker they leave out is shed under the
/// target's name, for the side of that worker, the prefills' first. A pair
/// that names no worker goes to workers that carry the labels.
#[test]
fn a_labelled_pairs_number_counts_the_workers_its_labels_leave_out() {
    let engine = gold("consistent_hashing", "consistent_hashing");
    // Prefills 0 and 1 carry the label, and decodes 1 and 2.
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

/// A pair that names its prefill alone goes where the same pair held to that prefill goes,
/// though its labels' one decode is masked by its host and one they leave out is not.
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

/// A pair that names its prefill alone does not count a prefill whose one partner is masked,
/// with its decodes available or all over their thresholds.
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

/// The count of a pair that names its prefill alone asks the rule once of each decode,
/// though every decode is over its thresholds: a decode it refused at its first ask is
/// not counted as the prefill's partner.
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

/// A pair that names its prefill alone keeps the decodes its labels take for placement,
/// though the one that carries them is over its thresholds and one they leave out is not.
#[test]
fn a_named_prefill_keeps_the_labelled_decode_over_its_thresholds() {
    let engine = gold("consistent_hashing", "round_robin");
    // The prefill and decode 1 carry the label.
    let lists = carrying([&[true], &[false, true]]);
    assert!(lists.decodes[1].set_overloaded(true));
    let classes = lists.every();
    let asked = named(engine, &lists, lists.under(&classes, &Open), "0");
    assert_eq!(asked, Ok((0, 1)));
}
