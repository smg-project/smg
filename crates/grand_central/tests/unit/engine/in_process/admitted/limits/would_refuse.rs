//! The cases of the amount that a rate limit under `count-only` had no
//! room for, at the engine over worker lists: the limit refuses nothing,
//! and the placing call writes the amount in the cell its request lends
//! ([`PlaceRequest::would_refuse_kept`]). An ask that a controller decides
//! leaves the same word with the thread that decided it.

use super::*;
use crate::{
    engine::{
        decision::LimitAmount,
        in_process::{
            hold::{take_unfiled, take_would_refuse},
            single::tests::{request as stated, Asks},
            Asker,
        },
    },
    store::GatewayId,
    tracking::lease::LeaseId,
};

/// A request that a limit under `count-only` has no room for is placed,
/// and its host reads the amount in the cell it lent, on every road a
/// single request takes to its worker: its pick, its draw and its whole
/// decision. A request the limit has room for reads none. Neither does one
/// that a limit in `enforce` refuses: its refusal names the amount.
#[test]
fn a_counted_limit_with_no_room_tells_the_host_its_amount() {
    for name in ["round_robin", "random", "power_of_two", "least_load"] {
        for (mode, counted) in [("count-only", true), ("enforce", false)] {
            let limits = json!([{ "by": "admission", "requests_per_minute": 1, "mode": mode }]);
            let engine = hosted(&limiting(stock(name), 1, limits));
            let list = pool(2);
            let members = PublishedList::new(Arc::clone(&list));
            // A cell a request: nothing clears one.
            let kept: [Cell<Option<LimitAmount>>; 2] = Default::default();
            let request = |cell: usize| PlaceRequest {
                would_refuse_kept: Some(&kept[cell]),
                ..asked(None, 0, WorkerLists::Single(members.lent()))
            };
            drop(engine.place(&request(0)).expect("a placement"));
            assert_eq!(kept[0].get(), None, "{name}, {mode}: the limit had room");
            let placed = engine.place(&request(1)).map(drop);
            assert_eq!(placed.is_ok(), counted, "{name}, {mode}");
            let told = counted.then_some(LimitAmount::Requests);
            assert_eq!(kept[1].get(), told, "{name}, {mode}: the cell");
        }
    }
}

/// Where more than one limit under `count-only` has no room, the host
/// reads the first amount in the order a refusal names them, whichever
/// limit stands first in the list. A document that states a limit of
/// tokens charges by the step that keeps the word of a charge, and that
/// step tells the amount as the other does. A retry is charged nothing,
/// and is told nothing.
#[test]
fn several_counted_limits_tell_the_first_amount_in_a_refusals_order() {
    // Two requests a minute for the admission, and four tokens a tenant:
    // one request of the cases' body. Each is counted alone.
    let of_requests = json!({ "by": "admission", "requests_per_minute": 2 });
    let of_tokens = json!({ "by": "tenant", "tokens_per_minute": 4 });
    let orders = [
        json!([of_requests, of_tokens]),
        json!([of_tokens, of_requests]),
    ];
    for (order, limits) in orders.into_iter().enumerate() {
        let engine = hosted(&limiting(stock("round_robin"), 1, limits));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let told = |tenant: &'static str, attempt: u8| {
            let kept = Cell::new(None);
            let request = PlaceRequest {
                would_refuse_kept: Some(&kept),
                ..asked(Some(tenant), attempt, WorkerLists::Single(members.lent()))
            };
            drop(
                engine
                    .place(&request)
                    .expect("a counted limit refuses nothing"),
            );
            kept.get()
        };
        assert_eq!(told("a", 0), None, "{order}: room in both limits");
        // The tenant's four tokens are spent, and the admission has a
        // request left.
        assert_eq!(told("a", 0), Some(LimitAmount::Tokens), "{order}");
        // The admission's two requests are spent. Another tenant's request
        // lacks a request alone, and the first tenant's lacks both.
        assert_eq!(told("b", 0), Some(LimitAmount::Requests), "{order}");
        assert_eq!(told("a", 0), Some(LimitAmount::Requests), "{order}");
        assert_eq!(told("a", 1), None, "{order}: a retry is charged nothing");
    }
}

/// An admission that states no limit of tokens, under a document one of
/// whose admissions states one, is judged by the judge that keeps no word
/// inside the step that keeps one. That road tells the amount too.
#[test]
fn a_limit_of_requests_beside_another_admissions_tokens_tells_its_amount() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 1 }]);
    let mut document = limiting(stock("least_load"), 1, limits);
    let sized = json!({
        "enabled": true,
        "rate_limits": [{ "by": "admission", "tokens_per_minute": 9000 }],
    });
    let sized: Admission = serde_json::from_value(sized).expect("a well-formed admission");
    document.admissions.insert("sized".to_owned(), sized);
    let mut other = document.bindings[0].clone();
    other.matcher.model = "other".into();
    other.admission = Some(BindingAdmission::Named("sized".to_owned()));
    document.bindings.insert(0, other);
    let applied = applied(&document);
    assert!(
        applied.limits_tokens(),
        "the document states a limit of tokens"
    );
    let engine = hosted_as(applied);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let kept: [Cell<Option<LimitAmount>>; 2] = Default::default();
    for (cell, told) in [None, Some(LimitAmount::Requests)].into_iter().enumerate() {
        let request = PlaceRequest {
            would_refuse_kept: Some(&kept[cell]),
            ..asked(None, 0, WorkerLists::Single(members.lent()))
        };
        drop(
            engine
                .place(&request)
                .expect("a counted limit refuses nothing"),
        );
        assert_eq!(kept[cell].get(), told, "the request {cell}");
    }
}

/// A pair's request that a limit under `count-only` has no room for is
/// placed on its two sides, and reads its amount as a single request does.
#[test]
fn a_counted_pair_tells_its_host_the_amount() {
    // Three tokens a tenant, counted alone: less than the cases' body.
    let limits = json!([{ "by": "tenant", "tokens_per_minute": 3 }]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&limiting(presets, 1, limits));
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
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
    let kept = Cell::new(None);
    let request = PlaceRequest {
        would_refuse_kept: Some(&kept),
        ..asked(Some("a"), 0, WorkerLists::Pair(lists))
    };
    drop(
        engine
            .place(&request)
            .expect("a counted limit refuses nothing"),
    );
    assert_eq!(kept.get(), Some(LimitAmount::Tokens));
}

/// One spec and one request give one word in a host's own process and
/// under a controller. A limit under `count-only` that has no room tells
/// its amount by one teller. A placing call's request reads it in the cell
/// it lent. An ask that a controller decides leaves it with the thread
/// that decided it, and that thread takes it once, behind the decision.
/// Two engines run one document and are asked the same requests. The two
/// words are the same at each request: where no limit lacks, where one
/// does and where two do, whichever limit stands first in the list. A
/// host's own placing call leaves nothing with its thread.
#[test]
fn a_counted_limit_says_one_word_to_a_hosts_own_call_and_to_a_controllers_thread() {
    // Two requests and four tokens a minute for the admission, each
    // counted alone: one request of the cases' body fits the tokens.
    let of_requests = json!({ "by": "admission", "requests_per_minute": 2 });
    let of_tokens = json!({ "by": "admission", "tokens_per_minute": 4 });
    let orders = [
        json!([of_requests, of_tokens]),
        json!([of_tokens, of_requests]),
    ];
    for (order, limits) in orders.into_iter().enumerate() {
        let document = limiting(stock("round_robin"), 1, limits);
        // Two engines of the one document: a host's own, and a
        // controller's.
        let (own, served) = (hosted(&document), hosted(&document));
        let members = PublishedList::new(pool(2));
        let placed = || {
            let kept = Cell::new(None);
            let request = PlaceRequest {
                would_refuse_kept: Some(&kept),
                ..asked(None, 0, WorkerLists::Single(members.lent()))
            };
            let placed = own.place(&request);
            drop(placed.expect("a counted limit refuses nothing"));
            let left = take_would_refuse();
            assert_eq!(left, None, "{order}: a host's own call leaves none");
            kept.get()
        };
        let decided = |seed: u64| {
            let asker = Asker {
                ticket: None,
                wait_left: None,
                minted_under: 3 << LeaseId::MINTED_UNDER,
                holds: true,
                gateway: GatewayId(7),
                body_tokens: 4,
            };
            let mut request = stated();
            request.facts.seed = seed;
            let asks = Asks::of(request, Some(&members));
            let document = served.in_force();
            let front = served.under(&document);
            let now = Instant::now();
            let decided = front.decide_without_lease_beside(&asks, Some(&asker), now, None);
            let (decision, _) = decided.expect("a decision");
            assert!(decision.pick().is_some(), "{order}: {decision:?}");
            // The case files no lease: it takes the word of the charge,
            // as a filing does.
            let _unfiled = take_unfiled();
            let told = take_would_refuse();
            assert_eq!(take_would_refuse(), None, "{order}: taken once");
            told
        };
        let words = [None, Some(LimitAmount::Tokens), Some(LimitAmount::Requests)];
        for (seed, word) in (1..).zip(words) {
            let told = (placed(), decided(seed));
            assert_eq!(told, (word, word), "{order}: the request {seed}");
        }
    }
}
