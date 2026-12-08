//! The cases of an admission's limits in `enforce` at the engine over
//! worker lists: a request over a budget is shed under the limits' name at
//! its call's first decision, with a retry hint, and charges no limit.

use std::num::NonZeroU32;

use super::*;
use crate::{
    document::spec::{ShareWritten, AUTO_SHARE},
    engine::{
        decision::{Decision, LimitAmount, Shed, ShedReason, Trace},
        framework::limits::NoRoom,
        in_process::{admitted::limited, unplaced::Unplaced},
    },
};

/// The answer for a request that a limit refused with the hint
/// `retry_after_secs`: a shed with the reason of a flow limit, under the
/// limits' name, that names no side.
fn shed(retry_after_secs: u16) -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::FlowLimit,
        emptied_by: "admission-limit",
        retry_after_secs,
        side: None,
    }
}

/// A limit's shed says the reason of a flow limit under the limits' name,
/// with the hint it is handed: a count of seconds, or zero where no retry
/// helps. It names the amount it is handed, no side, lets no host hold
/// the request, and its trace bears the request's seed and the generation
/// in force, and nothing more.
#[test]
fn a_limits_shed_says_its_name_and_the_hint_it_is_handed() {
    let amounts = [LimitAmount::Requests, LimitAmount::Tokens];
    for (hint, amount) in [0_u16, 1, 37, u16::MAX]
        .into_iter()
        .zip(amounts.into_iter().cycle())
    {
        let no_room = NoRoom {
            retry_after_secs: hint,
            amount: Some(amount),
        };
        assert_eq!(
            limited(no_room, None, 11, 4),
            Decision::Shed(Shed {
                reason: ShedReason::FlowLimit,
                emptied_by: "admission-limit",
                retry_after_secs: hint,
                wait_allowed: false,
                amount: Some(amount),
                side: None,
                trace: Trace {
                    seed: 11,
                    generation: 4,
                    ..Trace::default()
                },
            })
        );
    }
}

/// A request over a budget in `enforce` is shed at its call's first
/// decision: with the reason of a flow limit, under the limits' name, and
/// with the seconds until the budget has room for it. It charges no
/// limit. A limit beside it that is only counted takes nothing: it says
/// that it would refuse where it has no room either, and nothing where it
/// has. A later decision of a call is not judged.
#[test]
fn a_request_over_a_budget_in_enforce_is_shed_under_the_limits_name() {
    // Two requests a minute are enforced, and four tokens a tenant are
    // counted: one request of the cases' body.
    let limits = json!([
        { "by": "admission", "requests_per_minute": 2, "mode": "enforce" },
        { "by": "tenant", "tokens_per_minute": 4 },
    ]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |tenant: Option<&'static str>, attempt: u8| {
        let request = asked(tenant, attempt, WorkerLists::Single(members.lent()));
        engine.place(&request).map(drop)
    };
    assert_eq!(place(Some("a"), 0), Ok(()));
    assert_eq!(place(Some("b"), 0), Ok(()));
    assert_eq!(
        limits_of(engine),
        [([2, 0, 0, 0, 0], 1), ([2, 0, 0, 0, 0], 2)]
    );
    // The admission's two are spent. The third request waits for one
    // request's refill: half a minute, less the moment that passed.
    let Err(Unplaced::Shed {
        reason,
        emptied_by,
        retry_after_secs,
        side,
    }) = place(Some("a"), 0)
    else {
        panic!("a request over the budget is shed");
    };
    assert_eq!(
        (reason, emptied_by, side),
        (ShedReason::FlowLimit, "admission-limit", None)
    );
    assert!(
        (1..=30).contains(&retry_after_secs),
        "{retry_after_secs} seconds"
    );
    assert_eq!(
        limits_of(engine),
        [([2, 1, 0, 0, 0], 1), ([2, 0, 1, 0, 0], 2)],
        "refused by the one, and counted by the other, which has no room either"
    );
    // A tenant whose own limit has room: that limit counts nothing, and
    // keeps no counter for the tenant.
    assert!(place(Some("c"), 0).is_err());
    assert_eq!(
        limits_of(engine),
        [([2, 2, 0, 0, 0], 1), ([2, 0, 1, 0, 0], 2)]
    );
    // A later decision of a call is neither judged nor charged.
    assert_eq!(place(Some("a"), 1), Ok(()));
    assert_eq!(
        limits_of(engine),
        [([2, 2, 0, 0, 0], 1), ([2, 0, 1, 0, 0], 2)]
    );
}

/// A request that asks more than a whole budget in `enforce` is shed with
/// a hint of zero: no retry helps. Every road a single request takes to
/// its worker sheds it so, under each stock profile.
#[test]
fn a_request_over_a_whole_budget_is_shed_with_no_retry_under_each_stock_profile() {
    for name in ["round_robin", "random", "power_of_two", "least_load"] {
        // Three tokens a minute, and the cases' body is four.
        let limits = json!([{ "by": "admission", "tokens_per_minute": 3, "mode": "enforce" }]);
        let engine = hosted(&limiting(stock(name), 1, limits));
        let list = pool(3);
        let members = PublishedList::new(Arc::clone(&list));
        for _ in 0..2 {
            let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
            assert_eq!(engine.place(&request).err(), Some(shed(0)), "{name}");
        }
        assert_eq!(limits_of(engine), [([0, 2, 0, 0, 0], 1)], "{name}");
    }
}

/// A limit's seconds of burst hold at the engine over worker lists: each
/// bucket is that part of its budget. A wave of requests passes what the
/// bucket holds, and the next is shed with the seconds until the bucket has
/// room. A request larger than the bucket is placed from a full bucket,
/// and the one behind it waits its debt out. One over a minute's amount is
/// shed with no retry, whatever the bucket holds.
#[test]
fn a_request_is_judged_by_the_bucket_of_its_limits_seconds_of_burst() {
    let placing = |limit: Value| {
        let engine = hosted(&limiting(stock("round_robin"), 1, json!([limit])));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        move || {
            let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
            let placed = engine.place(&request).map(drop);
            (placed, limits_of(engine))
        }
    };
    let enforced = |amount: &str, a_minute: u32, seconds: u32| json!({ "by": "admission", amount: a_minute, "burst_s": seconds, "mode": "enforce" });
    // Sixty requests a minute under two seconds of burst: a bucket of two,
    // which fills one a second.
    let place = placing(enforced("requests_per_minute", 60, 2));
    assert_eq!(place().0, Ok(()));
    assert_eq!(place().0, Ok(()));
    assert_eq!(place(), (Err(shed(1)), vec![([2, 1, 0, 0, 0], 1)]));
    // Sixty tokens a minute under two seconds of burst: a bucket of two,
    // and the cases' body is four. It is placed from the full bucket, and
    // the next waits until the four are paid and the bucket is full again.
    let place = placing(enforced("tokens_per_minute", 60, 2));
    assert_eq!(place().0, Ok(()));
    assert_eq!(place(), (Err(shed(4)), vec![([1, 1, 0, 0, 0], 1)]));
    // Three tokens a minute are fewer than the body's four.
    let place = placing(enforced("tokens_per_minute", 3, 30));
    assert_eq!(place(), (Err(shed(0)), vec![([0, 1, 0, 0, 0], 1)]));
}

/// A plain request that a limit in `enforce` refuses at a place one pick
/// decides but for the charge is shed with no request made, and takes no
/// turn of its list: the pick behind it is the rotation's next. A request
/// that its host says it asks again is picked, and judged by no limit.
///
/// So it is beside a place of another kind, where the charge stands
/// inside the decision's pass: the limit's shed is that decision's answer.
/// And so it is beside a place whose stage takes a word on a lease.
#[test]
fn a_request_that_a_limit_refuses_ahead_of_its_pick_takes_no_turn() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]);
    let alone = limiting(stock("round_robin"), 1, limits.clone());
    refused_ahead(&alone, SingleFirst::Place);
    refused_ahead(&mixed(limits.clone()), SingleFirst::Decision);
    refused_ahead(&heard(limits), SingleFirst::Decision);
}

/// The requests of that case under `document`, whose call asks `first`.
fn refused_ahead(document: &PolicySpec, first: SingleFirst) {
    let engine = hosted(document);
    assert_eq!(engine.in_force().single_first, first);
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    let turn = |request: &PlaceRequest<'_>| {
        let placed = engine.place(request).expect("a placement");
        let at = list
            .iter()
            .position(|worker| Arc::ptr_eq(worker, &placed.worker));
        at.expect("a worker of the list")
    };
    let mut took = BTreeSet::from([0, 1].map(|_| turn(&asked(Some("a"), 0, lists))));
    let refused = engine.place(&asked(Some("a"), 0, lists)).err();
    let Some(Unplaced::Shed {
        retry_after_secs, ..
    }) = refused
    else {
        panic!("a request over the budget is shed");
    };
    assert_eq!(refused, Some(shed(retry_after_secs)));
    assert_eq!(limits_of(engine), [([2, 1, 0, 0, 0], 1)]);
    let own = engine.loaded().members_of(members.lent());
    assert!(own.load_limits[0].get().is_none(), "no whole decision ran");
    let again = PlaceRequest {
        asked_again: true,
        ..asked(Some("a"), 0, lists)
    };
    took.insert(turn(&again));
    assert_eq!(took, BTreeSet::from([0, 1, 2]), "the third worker's turn");
    assert_eq!(limits_of(engine), [([2, 1, 0, 0, 0], 1)]);
}

/// A pair over a budget in `enforce` is shed at its first decision, ahead
/// of its two sides, and its shed names no side. A pair that states no
/// tenant passes a limit by tenant uncounted, as a single request does.
#[test]
fn a_pair_over_a_budget_in_enforce_is_shed_ahead_of_its_two_sides() {
    // Two requests a minute for the admission, and three tokens a tenant:
    // less than the cases' body.
    let limits = json!([
        { "by": "admission", "requests_per_minute": 2, "mode": "enforce" },
        { "by": "tenant", "tokens_per_minute": 3, "mode": "enforce" },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&limiting(presets, 1, limits));
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let place = |tenant: Option<&'static str>, attempt: u8| {
        let lists = PairLists {
            prefill: published[0].lent(),
            decode: published[1].lent(),
            classes: &classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let request = asked(tenant, attempt, WorkerLists::Pair(lists));
        engine.place(&request).map(drop)
    };
    assert_eq!(place(None, 0), Ok(()));
    assert_eq!(place(None, 0), Ok(()));
    assert_eq!(
        limits_of(engine),
        [([2, 0, 0, 0, 0], 1), ([0, 0, 0, 2, 0], 0)],
        "one charge a pair, and no tenant to count it under"
    );
    // The admission's two are spent: a third pair waits for its refill.
    let Err(Unplaced::Shed {
        reason,
        emptied_by,
        retry_after_secs,
        side,
    }) = place(None, 0)
    else {
        panic!("a pair over the budget is shed");
    };
    assert_eq!(
        (reason, emptied_by, side),
        (ShedReason::FlowLimit, "admission-limit", None)
    );
    assert!(
        (1..=30).contains(&retry_after_secs),
        "{retry_after_secs} seconds"
    );
    // A tenant's pair asks more than its whole budget: no retry helps.
    assert_eq!(place(Some("a"), 0), Err(shed(0)));
    assert_eq!(
        limits_of(engine),
        [([2, 2, 0, 0, 0], 1), ([0, 1, 0, 2, 0], 0)],
        "refused pairs charge nothing, and a refused tenant keeps no counter"
    );
    // A later decision of a pair's call is not judged. It is decided whole
    // behind the refusals: the thread's rows stand as they stood.
    assert_eq!(place(Some("a"), 1), Ok(()));
    assert_eq!(
        limits_of(engine),
        [([2, 2, 0, 0, 0], 1), ([0, 1, 0, 2, 0], 0)]
    );
}

/// The budget comes first: a request that a rate limit refuses is not judged
/// against its admission's load limits, whatever its band.
#[test]
fn a_request_that_a_rate_limit_refuses_is_not_judged_against_the_load_limits() {
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 100 }]);
    let mut document = admitting(stock("round_robin"), 1, load_limits);
    let limits = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32| {
        let request = PlaceRequest {
            priority,
            ..asked(Some("a"), 0, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).map(drop)
    };
    assert_eq!(place(-100), Ok(()));
    assert_eq!(
        counted(engine, Some(-100)),
        (1, 0),
        "charged first, and judged then"
    );
    assert!(place(-100).is_err(), "the budget's one is spent");
    assert!(place(0).is_err(), "a limit counts every band");
    assert_eq!(limits_of(engine), [([1, 2, 0, 0, 0], 1)]);
    assert_eq!(
        counted(engine, Some(-100)),
        (1, 0),
        "the load limits were not asked of the refused request"
    );
}

/// A pushed document that turns a limit from `count-only` to `enforce`, at
/// its place and by its key, keeps what was spent: the limit refuses from
/// its next request on, and its counts go on.
#[test]
fn a_limit_that_a_pushed_document_turns_to_enforce_refuses_at_once() {
    let by_admission =
        |mode: &str| json!([{ "by": "admission", "requests_per_minute": 2, "mode": mode }]);
    let engine = hosted(&limiting(
        stock("round_robin"),
        1,
        by_admission("count-only"),
    ));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
        engine.place(&request).map(drop)
    };
    for _ in 0..3 {
        assert_eq!(place(), Ok(()), "counted alone");
    }
    assert_eq!(limits_of(engine), [([2, 0, 1, 0, 0], 1)]);
    let enforced = applied(&limiting(stock("round_robin"), 2, by_admission("enforce")));
    engine
        .apply(enforced)
        .expect("a number above the standing one");
    assert!(place().is_err(), "what was spent is spent");
    assert_eq!(
        limits_of(engine),
        [([2, 1, 1, 0, 0], 1)],
        "the counts go on"
    );
}

/// A pair that took its limit's last unit and waits for a prefill's room
/// is placed when the room opens. Its host asks it again at one attempt
/// and says so ([`PlaceRequest::asked_again`]): a limit in `enforce`
/// neither charges nor refuses that ask. A pair that does not say so is a
/// new request's, and is shed over the budget.
#[test]
fn a_pair_that_took_the_last_unit_is_placed_when_its_prefill_has_room() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&limiting(presets, 1, limits));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..], &[0][..]]);
    let room = Room(Cell::new(false));
    let ask = |again: bool| {
        let lists = PairLists {
            prefill: published[0].lent(),
            decode: published[1].lent(),
            classes: &classes,
            admission: &room,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let request = PlaceRequest {
            asked_again: again,
            ..asked(Some("a"), 0, WorkerLists::Pair(lists))
        };
        engine.place(&request).map(drop)
    };
    let waits = ask(false);
    assert!(
        matches!(waits, Err(Unplaced::PrefillsFull)),
        "charged the one unit, and no room yet: {waits:?}"
    );
    let waits = ask(true);
    assert!(
        matches!(waits, Err(Unplaced::PrefillsFull)),
        "asked again with the budget spent: it waits, and is not refused: {waits:?}"
    );
    room.0.set(true);
    ask(true).expect("asked again with room: neither charged nor refused");
    let refused = ask(false);
    assert!(
        matches!(refused, Err(Unplaced::Shed { .. })),
        "a new pair is over the budget: {refused:?}"
    );
}

/// Under `share: auto` a limit's budget follows the count of hosts that
/// the engine's host states, from the upkeep's next pass on. Until a
/// first count the limit sheds each request under its own name, with a
/// hint of one second. Four requests a minute are two a host at two
/// hosts: two pass and the third is shed.
/// Back at one host the part is the whole four: the counter keeps the two
/// that were spent, two more pass, and the next is shed.
#[test]
fn a_budget_under_auto_follows_the_count_of_hosts_at_the_upkeeps_pass() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 4, "mode": "enforce" }]);
    let mut document = limiting(stock("round_robin"), 1, limits);
    for admission in document.admissions.values_mut() {
        admission.share_written = ShareWritten::Word(AUTO_SHARE.to_owned());
    }
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities()
        .stating_hosts();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted_as(applied.expect("the document validates"));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
        engine.place(&request).map(drop)
    };
    let shed = |answer: Result<(), Unplaced>| {
        matches!(
            answer,
            Err(Unplaced::Shed {
                emptied_by: "admission-limit",
                ..
            })
        )
    };
    assert!(engine.awaits_hosts());
    let Err(Unplaced::Shed {
        emptied_by,
        retry_after_secs,
        ..
    }) = place()
    else {
        panic!("a request under a limit that awaits a count is shed");
    };
    assert_eq!((emptied_by, retry_after_secs), ("admission-limit", 1));
    engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));
    assert!(engine.awaits_hosts(), "ahead of the upkeep's pass");
    assert!(shed(place()), "and the limit still sheds");
    engine.admitted_swept(Instant::now());
    assert!(!engine.awaits_hosts());
    assert_eq!(place(), Ok(()));
    assert_eq!(place(), Ok(()));
    assert!(shed(place()), "two a host at two hosts");
    engine.set_hosts(NonZeroU32::new(1).expect("one host"));
    assert!(shed(place()), "ahead of the upkeep's pass");
    engine.admitted_swept(Instant::now());
    assert_eq!(place(), Ok(()));
    assert_eq!(place(), Ok(()));
    assert!(shed(place()), "the whole four, with two spent");
    // Four passed. Five were refused: two that met no count in force, and
    // three that met a budget spent.
    assert_eq!(limits_of(engine), [([4, 5, 0, 0, 0], 1)]);
}

/// A document put in force under `share: auto` takes the standing
/// document's counters over, and stands at the count from its first
/// request on. Four requests a minute at one host: three pass under the
/// first document. Under the second they are spent still: one more
/// passes, and the next is shed.
#[test]
fn a_later_document_under_auto_keeps_what_the_standing_one_spent() {
    let following = |number: u64| {
        let limits = json!([{ "by": "admission", "requests_per_minute": 4, "mode": "enforce" }]);
        let mut document = limiting(stock("round_robin"), number, limits);
        for admission in document.admissions.values_mut() {
            admission.share_written = ShareWritten::Word(AUTO_SHARE.to_owned());
        }
        let catalog = StageRegistry::builtin()
            .stating_tenants()
            .stating_priorities()
            .stating_hosts();
        let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
        applied.expect("the document validates")
    };
    let engine = hosted_as(following(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
        engine.place(&request).map(drop)
    };
    engine.set_hosts(NonZeroU32::new(1).expect("one host"));
    engine.admitted_swept(Instant::now());
    for _ in 0..3 {
        assert_eq!(place(), Ok(()));
    }
    engine.apply(following(2)).expect("a later generation");
    assert!(!engine.awaits_hosts(), "it stands at the count");
    assert_eq!(place(), Ok(()), "the fourth of the four");
    let shed = place();
    assert!(
        matches!(shed, Err(Unplaced::Shed { .. })),
        "the three of the standing document are spent under this one: {shed:?}"
    );
}
