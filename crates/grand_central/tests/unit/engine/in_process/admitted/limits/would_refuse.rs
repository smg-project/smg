//! A `count-only` limit with insufficient room reports its amount without refusing the request.
//! Local placement writes to `PlaceRequest::would_refuse_kept` and leaves no thread-local amount.
//! Use a fresh cell per request because nothing clears it. The controller's deciding thread takes
//! the same result once after the decision. Each request here declares four body tokens.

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

/// Picks, draws and full decisions leave the cell empty with room or on enforced refusal.
/// An enforced refusal carries the amount itself.
#[test]
fn a_counted_limit_with_no_room_tells_the_host_its_amount() {
    for name in ["round_robin", "random", "power_of_two", "least_load"] {
        for (mode, counted) in [("count-only", true), ("enforce", false)] {
            let limits = json!([{ "by": "admission", "requests_per_minute": 1, "mode": mode }]);
            let engine = hosted(&limiting(stock(name), 1, limits));
            let list = pool(2);
            let members = PublishedList::new(Arc::clone(&list));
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

/// With token limits the engine tracks charges but still reports in refusal order, regardless
/// of list order. Retries incur no charge and report no amount.
#[test]
fn several_counted_limits_tell_the_first_amount_in_a_refusals_order() {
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
        assert_eq!(told("a", 0), Some(LimitAmount::Tokens), "{order}");
        // Tenant b lacks only requests. Tenant a lacks both.
        assert_eq!(told("b", 0), Some(LimitAmount::Requests), "{order}");
        assert_eq!(told("a", 0), Some(LimitAmount::Requests), "{order}");
        assert_eq!(told("a", 1), None, "{order}: a retry is charged nothing");
    }
}

/// Another admission enables charge tracking, but this request-only check keeps no charge record.
#[test]
fn a_limit_of_requests_beside_another_admissions_tokens_tells_its_amount() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 1 }]);
    let mut document = limiting(stock("least_load"), 1, limits);
    let sized = json!({
        "rate_limits": [{ "by": "admission", "tokens_per_minute": 9000 }],
    });
    let sized: Admission = serde_json::from_value(sized).expect("a well-formed admission");
    document.admissions.insert("sized".to_owned(), sized);
    let mut other = document.bindings[0].clone();
    other.matcher.model = "other".into();
    other.admission = Some("sized".to_owned());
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

#[test]
fn a_counted_pair_tells_its_host_the_amount() {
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

#[test]
fn a_counted_limit_says_one_word_to_a_hosts_own_call_and_to_a_controllers_thread() {
    let of_requests = json!({ "by": "admission", "requests_per_minute": 2 });
    let of_tokens = json!({ "by": "admission", "tokens_per_minute": 4 });
    let orders = [
        json!([of_requests, of_tokens]),
        json!([of_tokens, of_requests]),
    ];
    for (order, limits) in orders.into_iter().enumerate() {
        let document = limiting(stock("round_robin"), 1, limits);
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
            // Take the charge here because no lease filing will consume it.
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
