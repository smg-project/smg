use std::{
    borrow::Cow,
    cell::Cell,
    num::NonZeroU32,
    sync::atomic::{AtomicU32, Ordering::Relaxed},
};

use smg_worker::identity::basic::Worker;

use super::{
    super::{
        counted, in_order_spec,
        put_out::{put_out, putting_out},
        validated,
    },
    *,
};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        decision::LimitAmount,
        framework::{
            admission::{booked::tests::charged as kept_words, AdmissionResult},
            limits::Limit,
        },
        in_process::single::tests::lending,
        Demands, Prompt, PromptEntry, TokenKey,
    },
    stages::registry::StageRegistry,
    tracking::{
        lease::{Outcome, ReleaseReason, TransportClass, DISPATCH_TTL},
        Placement,
    },
};

const PROMPT: u32 = 4_096;

/// Allow up to five seconds of refill on the engine clock at 12,000 tokens per minute.
const SLACK: f64 = 1_000.0;

fn prompt(first: u32) -> Vec<u32> {
    (first..first + PROMPT).collect()
}

struct Entry<'a> {
    tokens: &'a [u32],
    asked: AtomicU32,
}

impl<'a> Entry<'a> {
    fn of(tokens: &'a [u32]) -> Self {
        Self {
            tokens,
            asked: AtomicU32::new(0),
        }
    }

    fn asked(&self) -> u32 {
        self.asked.load(Relaxed)
    }
}

impl PromptEntry for Entry<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        self.asked.fetch_add(1, Relaxed);
        Some(TokenKey::of(Cow::Borrowed(self.tokens), 0))
    }
}

fn stating<'a>(
    priority: i32,
    ticket: Option<Ticket>,
    members: &'a PublishedList,
    entry: &'a Entry<'a>,
) -> PlaceRequest<'a> {
    PlaceRequest {
        body_tokens: PROMPT,
        prompt: Prompt {
            tokens: Some(entry.tokens),
            entry: Some(entry),
            ..Prompt::NONE
        },
        ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
    }
}

fn limiting(mut document: PolicySpec, limits: Value) -> PolicySpec {
    let written = json!({ "rate_limits": limits });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document
}

fn limited_by(mut document: PolicySpec, limits: &Value) -> PolicySpec {
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    document
}

fn by_kind(uncached: u32) -> Value {
    json!([{
        "by": "admission",
        "uncached_tokens_per_minute": uncached,
        "cached_tokens_per_minute": 12_000,
        "mode": "enforce"
    }])
}

fn lent(document: &PolicySpec) -> &'static InProcess {
    let (engine, _tree) = lending(validated(document));
    Box::leak(Box::new(engine))
}

/// Tokens spent under the first `batch` limit, uncached then cached.
fn inputs(engine: &InProcess) -> [f64; 2] {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let limit = &admitted.expect("an admission is on").limits_of(0)[0];
    let spent = |amount| limit.spent_of(0, amount);
    [LimitAmount::UncachedTokens, LimitAmount::CachedTokens]
        .map(|amount| spent(amount).expect("a limit by admission that states a kind"))
}

fn freeze_refill(engine: &InProcess) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    admitted.expect("an admission is on").limits_of(0)[0].freeze_refill();
}

#[track_caller]
fn stand(engine: &InProcess, uncached: f64, cached: f64) {
    let spent = inputs(engine);
    let about = |spent: f64, tokens: f64| (tokens - SLACK..=tokens).contains(&spent);
    let stands = about(spent[0], uncached) && about(spent[1], cached);
    assert!(
        stands,
        "{spent:?} are spent, not about [{uncached}, {cached}]"
    );
}

fn words(engine: &InProcess) -> usize {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    kept_words(admitted.expect("an admission is on"))
}

fn good(tokens_cached: u32) -> Outcome {
    Outcome {
        tokens_in: PROMPT,
        tokens_out: 1,
        tokens_cached,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

#[track_caller]
fn refused(engine: &'static InProcess, request: &PlaceRequest<'_>) -> (u16, Option<LimitAmount>) {
    let kept = Cell::new(None);
    let request = PlaceRequest {
        refusal_amount_kept: Some(&kept),
        made: Default::default(),
        ..*request
    };
    let unplaced = engine.place(&request).map(drop).expect_err("no placement");
    let Unplaced::Shed {
        emptied_by,
        retry_after_secs,
        ..
    } = unplaced
    else {
        panic!("a limit sheds it: {unplaced:?}");
    };
    assert_eq!(emptied_by, "admission-limit");
    (retry_after_secs, request.refusal_amount())
}

#[test]
fn a_decision_charges_its_holders_part_as_cached_and_its_end_corrects_by_it() {
    let engine = lent(&limiting(stock("cache_aware"), by_kind(6_000)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let place = || engine.place(&stating(0, None, &members, &entry));
    let whole = f64::from(PROMPT);
    let mut first = place().expect("room for one whole body");
    stand(engine, whole, 0.0);
    first.sent(Side::Single);

    let mut second = place().expect("its holder's part is charged as cached");
    stand(engine, whole, whole);
    second.sent(Side::Single);
    second.ended(Side::Single, good(PROMPT));
    first.ended(Side::Single, good(0));
    stand(engine, whole, whole);

    let mut third = place().expect("room in the cached budget");
    stand(engine, whole, 2.0 * whole);
    third.sent(Side::Single);
    third.ended(Side::Single, good(0));
    stand(engine, 2.0 * whole, whole);
}

#[test]
fn a_refusal_skips_the_cache_lookup_only_if_both_parts_can_take_the_whole_body() {
    use LimitAmount::{InputTokens, Requests, UncachedTokens};

    let (seen, other) = (prompt(0), prompt(1_000_000));
    let requests = ("requests_per_minute", 1);
    let input = ("input_tokens_per_minute", 60);
    for ((key, budget), uncached, cached, amount, seconds, named) in [
        (requests, 100, 100, Requests, 60, false),
        (requests, 100, 20, Requests, 60, true),
        (requests, 20, 100, Requests, 0, true),
        (requests, 20, 20, Requests, 0, true),
        (input, 100, 100, InputTokens, 10, false),
        (input, 100, 20, InputTokens, 10, true),
        (input, 20, 100, UncachedTokens, 0, true),
    ] {
        let limits = json!([{
            "by": "admission", "mode": "enforce", key: budget,
            "uncached_tokens_per_minute": uncached, "cached_tokens_per_minute": cached
        }]);
        let engine = lent(&limiting(stock("cache_aware"), limits));
        let admission = engine.standing_spec().engine().admitted().expect("batch");
        admission.limits_of(0)[0].freeze_refill();
        let members = PublishedList::new(pool(2));
        let (first, second) = (Entry::of(&seen), Entry::of(&other));
        let request = PlaceRequest {
            body_tokens: 10,
            ..stating(0, None, &members, &first)
        };
        let placed = engine.place(&request).expect("room for the first request");
        assert!(first.asked() > 0, "a request that passes the look is named");
        let next = PlaceRequest {
            body_tokens: 60,
            ..stating(0, None, &members, &second)
        };
        assert_eq!(refused(engine, &next), (seconds, Some(amount)), "{key}");
        assert_eq!(
            second.asked() > 0,
            named,
            "{key}, parts {uncached}/{cached}"
        );
        drop(placed);
    }
}

#[test]
fn a_counted_limit_of_a_kind_tells_the_host_the_amount_it_lacks() {
    let limits = json!([{
        "by": "admission",
        "uncached_tokens_per_minute": 6_000,
        "cached_tokens_per_minute": 12_000,
        "mode": "count-only"
    }]);
    let engine = lent(&limiting(stock("cache_aware"), limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (seen, other) = (prompt(0), prompt(1_000_000));
    let (first, second) = (Entry::of(&seen), Entry::of(&other));
    let kept: [Cell<Option<LimitAmount>>; 2] = Default::default();
    let whole = PlaceRequest {
        would_refuse_kept: Some(&kept[0]),
        ..stating(0, None, &members, &first)
    };
    let placed = engine.place(&whole).expect("room for one whole body");
    assert_eq!(kept[0].get(), None, "the limit had room");
    let over = PlaceRequest {
        would_refuse_kept: Some(&kept[1]),
        ..stating(0, None, &members, &second)
    };
    let counted = engine
        .place(&over)
        .expect("a counted limit refuses nothing");
    assert!(second.asked() > 0, "charged inside its decision");
    assert_eq!(kept[1].get(), Some(LimitAmount::UncachedTokens));
    drop((placed, counted));
}

#[test]
fn a_request_that_passes_the_look_is_refused_inside_its_decision() {
    let engine = lent(&limiting(stock("cache_aware"), by_kind(6_000)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (seen, other) = (prompt(0), prompt(1_000_000));
    let (first, second) = (Entry::of(&seen), Entry::of(&other));
    let placed = engine.place(&stating(0, None, &members, &first));
    let placed = placed.expect("room for one whole body");
    let (secs, amount) = refused(engine, &stating(0, None, &members, &second));
    assert_eq!(amount, Some(LimitAmount::UncachedTokens));
    // 2,192 tokens are missing, of 6,000 a minute.
    assert!((20..=22).contains(&secs), "{secs} seconds");
    assert!(second.asked() > 0, "it passed the look, and was named");
    stand(engine, f64::from(PROMPT), 0.0);
    assert_eq!(charged(engine), 1, "no limit passed the second request");
    drop(placed);
}

#[test]
fn a_request_kept_out_until_a_first_count_takes_its_estimate() {
    let stating_hosts = |number: u64, limits: Option<Value>| {
        let mut document = stock("cache_aware");
        if let Some(limits) = limits {
            document = limiting(document, limits);
        }
        document.generation = number;
        let catalog = StageRegistry::builtin().holding_requests().stating_hosts();
        let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
        applied.expect("the document validates")
    };
    let (engine, _tree) = lending(stating_hosts(1, None));
    let engine: &'static InProcess = Box::leak(Box::new(engine));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (seen, other) = (prompt(0), prompt(1_000_000));
    let (held, fresh) = (Entry::of(&seen), Entry::of(&other));
    let first = engine.place(&stating(0, None, &members, &held));
    let mut first = first.expect("no limit yet");
    first.sent(Side::Single);

    let limited = stating_hosts(2, Some(by_kind(1_000)));
    engine.apply(limited).expect("a later generation");
    assert!(engine.awaits_hosts());
    let named = held.asked();
    let (secs, amount) = refused(engine, &stating(0, None, &members, &held));
    assert_eq!((secs, amount), (1, Some(LimitAmount::UncachedTokens)));
    assert!(held.asked() > named, "it took its estimate");
    let (secs, _) = refused(engine, &stating(0, None, &members, &fresh));
    assert_eq!(secs, 0, "a whole body over the uncached amount");

    engine.set_hosts(NonZeroU32::MIN);
    engine.admitted_swept(Instant::now());
    let placed = engine.place(&stating(0, None, &members, &held));
    drop(placed.expect("its holder's part is charged as cached"));
    drop(first);
}

#[test]
fn a_cached_budgets_refusal_takes_no_ticket_and_no_pick() {
    let limits = json!([{
        "by": "admission",
        "cached_tokens_per_minute": 1_000,
        "mode": "enforce"
    }]);
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("cache_aware"), 1, load_limits, 8);
    let engine = lent(&limited_by(document, &limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let first = engine.place(&stating(0, None, &members, &entry));
    let mut first = first.expect("nothing is asked of the cached budget");
    first.sent(Side::Single);
    let (secs, amount) = refused(engine, &stating(-100, None, &members, &entry));
    assert_eq!((secs, amount), (0, Some(LimitAmount::CachedTokens)));
    assert_eq!(counted(engine, AdmissionResult::Passed), 0, "no step");
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no ticket");
    assert_eq!(held(engine).1, 0, "nothing booked");
}

fn held_under_a_full_load_limit(
    members: &PublishedList,
    entry: &Entry<'_>,
) -> (&'static InProcess, Ticket, Vec<Placement<'static>>) {
    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("cache_aware"), 1, load_limits, 8);
    let engine = lent(&limited_by(document, &by_kind(12_000)));
    freeze_refill(engine);
    let whole = f64::from(PROMPT);
    let warm = engine.place(&stating(0, None, members, entry));
    let mut warm = warm.expect("a placement");
    let holder = Arc::clone(&warm.worker);
    warm.sent(Side::Single);
    warm.ended(Side::Single, good(0));
    drop(warm);
    assert_eq!(
        held(engine),
        (vec![1.0], 0),
        "its send stands on the load limit"
    );
    stand(engine, whole, 0.0);
    let mut fitted = Vec::new();
    for worker in members.workers().iter() {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        let bare = PlaceRequest {
            admits: Some(&admits),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        };
        for _ in 0..2 {
            let placed = engine.place(&bare).expect("room on the requested worker");
            assert!(Arc::ptr_eq(&placed.worker, worker));
            fitted.push(placed.kept());
        }
    }
    assert_eq!(
        held(engine),
        (vec![5.0], 4),
        "one ended send and four picks"
    );
    let waits = engine
        .place(&stating(-100, None, members, entry))
        .map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    stand(engine, whole, whole);
    assert_eq!(charged(engine), 6, "charged where it took its ticket");
    let _ = holder;
    (engine, ticket, fitted)
}

#[tokio::test]
async fn a_held_request_is_charged_once_and_its_turn_ends_by_what_its_ticket_kept() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let (engine, ticket, fitted) = held_under_a_full_load_limit(&members, &entry);
    let whole = f64::from(PROMPT);

    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = engine.place(&stating(-100, Some(ticket), &members, &entry));
    let mut placed = placed.expect("its turn came");
    assert_eq!(charged(engine), 6, "a ticket's turn charges nothing");
    stand(engine, whole, whole);
    assert_eq!(words(engine), 1, "the word made again");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(PROMPT));
    assert_eq!(words(engine), 0);
    stand(engine, whole, whole);
}

#[tokio::test]
async fn a_turn_under_a_pushed_profile_that_names_no_holder_ends_by_what_its_ticket_kept() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let (engine, ticket, fitted) = held_under_a_full_load_limit(&members, &entry);
    let whole = f64::from(PROMPT);
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("round_robin"), 1, load_limits, 8);
    let mut next = limited_by(document, &by_kind(12_000));
    next.generation = 2;
    engine
        .apply(validated(&next))
        .expect("a number above the standing");
    stand(engine, whole, whole);

    let placed = engine.place(&stating(-100, Some(ticket), &members, &entry));
    let mut placed = placed.expect("its turn came");
    assert_eq!(words(engine), 1, "the word made again");
    stand(engine, whole, whole);
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(PROMPT));
    stand(engine, whole, whole);
}

#[tokio::test]
async fn a_turn_behind_a_push_gives_back_a_whole_uncached_charge_and_no_estimated_one() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let (engine, estimated, fitted) = held_under_a_full_load_limit(&members, &entry);
    let whole = f64::from(PROMPT);
    assert_eq!(inputs(engine), [whole, whole]);
    let cold_tokens = prompt(1_000_000);
    let cold_entry = Entry::of(&cold_tokens);
    let waits = engine.place(&stating(-100, None, &members, &cold_entry));
    let Err(Unplaced::Held(cold)) = waits.map(|_| ()) else {
        panic!("the load limit is full");
    };
    assert_eq!(inputs(engine), [2.0 * whole, whole], "no worker holds it");

    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("cache_aware"), 1, load_limits, 8);
    let mut next = limited_by(document, &by_kind(12_000));
    next.generation = 2;
    engine.apply(validated(&next)).expect("gen 2");
    drop(fitted);

    let short = |tokens_cached: u32| Outcome {
        tokens_in: 1_000,
        ..good(tokens_cached)
    };
    let turns = [
        (estimated, &entry, 1_000, [2.0 * whole, whole]),
        (cold, &cold_entry, 200, [whole + 800.0, whole + 200.0]),
    ];
    for (ticket, entry, cached, spent) in turns {
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let placed = engine.place(&stating(-100, Some(ticket), &members, entry));
        let mut placed = placed.expect("its turn came");
        placed.sent(Side::Single);
        placed.ended(Side::Single, short(cached));
        assert_eq!(inputs(engine), spent);
    }
}

#[tokio::test]
async fn a_ticket_asked_again_with_an_estimate_gives_nothing_back_behind_a_push() {
    let members = PublishedList::new(pool(2));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let (engine, ahead, fitted) = held_under_a_full_load_limit(&members, &entry);
    engine.give_up(ahead, ReleaseReason::ClientGone);
    let whole = f64::from(PROMPT);
    let later_tokens = prompt(1_000_000);
    let later = Entry::of(&later_tokens);
    let ask = |ticket| engine.place(&stating(-100, ticket, &members, &later));
    let Err(Unplaced::Held(ticket)) = ask(None).map(|_| ()) else {
        panic!("the load limit is full");
    };
    assert_eq!(inputs(engine), [2.0 * whole, whole], "no worker holds it");

    let small = PlaceRequest {
        body_tokens: 10,
        ..stating(0, None, &members, &later)
    };
    let mut warm = engine.place(&small).expect("no queue holds it");
    warm.sent(Side::Single);
    let ten = Outcome {
        tokens_in: 10,
        ..good(0)
    };
    warm.ended(Side::Single, ten);
    drop(warm);
    let Err(Unplaced::Held(again)) = ask(Some(ticket)).map(|_| ()) else {
        panic!("the load limit is full");
    };
    assert_eq!(again.id, ticket.id, "it keeps its ticket");
    let charged = [2.0 * whole + 10.0, 2.0 * whole];
    assert_eq!(inputs(engine), charged, "its second ask took an estimate");

    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("cache_aware"), 1, load_limits, 8);
    let kinds = json!({
        "by": "admission",
        "uncached_tokens_per_minute": 24_000,
        "cached_tokens_per_minute": 24_000,
        "mode": "enforce"
    });
    let mut limits = by_kind(24_000);
    limits.as_array_mut().expect("a list").push(kinds);
    let mut next = limited_by(document, &limits);
    next.generation = 2;
    engine.apply(validated(&next)).expect("gen 2");
    let added = || {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        let limit = &admitted.expect("an admission is on").limits_of(0)[1];
        [LimitAmount::UncachedTokens, LimitAmount::CachedTokens]
            .map(|amount| limit.spent_of(0, amount).expect("a kind"))
    };
    {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        admitted.expect("an admission is on").limits_of(0)[1].freeze_refill();
    }
    let small = PlaceRequest {
        body_tokens: 1_000,
        ..stating(0, None, &members, &later)
    };
    let _other = engine.place(&small).expect("no queue holds it");
    let charged = [charged[0], charged[1] + 1_000.0];
    assert_eq!([inputs(engine), added()], [charged, [0.0, 1_000.0]]);
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let mut placed = ask(Some(ticket)).expect("its turn came");
    placed.sent(Side::Single);
    let short = Outcome {
        tokens_in: 1_000,
        ..good(0)
    };
    placed.ended(Side::Single, short);
    // The whole estimate counts as uncached at an end that names no cached token: 4,096 - 3,096.
    assert_eq!(
        [inputs(engine), added()],
        [[charged[0] + 1_000.0, charged[1]], [1_000.0, 1_000.0]]
    );
}

/// Fills the workers with sends that no queue holds, so a ticket at its turn is held once more.
fn refilled(engine: &'static InProcess, members: &PublishedList) -> Vec<Placement<'static>> {
    let mut sends = Vec::new();
    for worker in members.workers().iter() {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        let bare = PlaceRequest {
            admits: Some(&admits),
            ..request(0, 0, None, WorkerLists::Single(members.lent()))
        };
        for _ in 0..2 {
            let mut send = engine.place(&bare).expect("no queue holds it").kept();
            send.sent(Side::Single);
            sends.push(send);
        }
    }
    sends
}

#[tokio::test]
async fn a_turn_that_waits_again_with_a_smaller_body_leaves_its_tickets_estimate() {
    let members = PublishedList::new(pool(2));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let (engine, ticket, fitted) = held_under_a_full_load_limit(&members, &entry);
    let whole = f64::from(PROMPT);
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    let sends = refilled(engine, &members);
    let smaller = PlaceRequest {
        body_tokens: 1_000,
        ..stating(-100, Some(ticket), &members, &entry)
    };
    let Err(Unplaced::Held(again)) = engine.place(&smaller).map(|_| ()) else {
        panic!("the workers took other sends since its turn came");
    };
    assert_eq!(again.id, ticket.id, "it keeps its ticket");
    assert_eq!(inputs(engine), [whole, whole], "and is charged once");

    drop(sends);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = engine.place(&stating(-100, Some(ticket), &members, &entry));
    let mut placed = placed.expect("its second turn came");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(PROMPT));
    assert_eq!(inputs(engine), [whole, whole], "the estimate was right");
}

#[tokio::test]
async fn a_ticket_swept_inside_its_turns_decision_hands_its_charge_to_the_next_one() {
    use crate::engine::in_process::tickets::tests::at_the_file;

    let whole = f64::from(PROMPT);
    let ends = [PROMPT, 0];
    let cases = [(false, false), (false, true), (true, false), (true, true)];
    for ((pushed, swept), cached) in cases.into_iter().flat_map(|c| ends.map(|end| (c, end))) {
        let case = format!("pushed {pushed}, swept {swept}, {cached} cached at the end");
        let members = PublishedList::new(pool(2));
        let tokens = prompt(0);
        let entry = Entry::of(&tokens);
        let (engine, ticket, fitted) = held_under_a_full_load_limit(&members, &entry);
        drop(fitted);
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(ticket).await, Turn::Now);

        if pushed {
            let load_limits =
                json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
            let document = holding(stock("cache_aware"), 1, load_limits, 8);
            let mut limits = by_kind(12_000);
            let added = by_kind(24_000)[0].clone();
            limits.as_array_mut().expect("a list").push(added);
            let mut next = limited_by(document, &limits);
            next.generation = 2;
            engine.apply(validated(&next)).expect("gen 2");
        }
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        let limits = admitted.expect("an admission is on").limits_of(0);
        limits.iter().for_each(|limit| limit.freeze_refill());
        let spent = || -> Vec<[f64; 2]> {
            let kinds = [LimitAmount::UncachedTokens, LimitAmount::CachedTokens];
            let of = |limit: &Limit| kinds.map(|kind| limit.spent_of(0, kind).expect("a kind"));
            limits.iter().map(of).collect()
        };
        let small = PlaceRequest {
            body_tokens: 1_000,
            ..stating(0, None, &members, &entry)
        };
        let mut other = engine.place(&small).expect("no queue holds it");
        other.sent(Side::Single);
        let mut charged = vec![[whole, whole + 1_000.0]];
        charged.extend(pushed.then_some([0.0, 1_000.0]));
        assert_eq!(spent(), charged, "{case}");

        let sends = refilled(engine, &members);
        if swept {
            at_the_file(move || engine.sweep(Instant::now() + DISPATCH_TTL));
        }
        let ask = PlaceRequest {
            body_tokens: if pushed { PROMPT } else { 1_000 },
            ..stating(-100, Some(ticket), &members, &entry)
        };
        let mut placed = match engine.place(&ask).map(Placement::kept) {
            Err(Unplaced::Held(next)) => {
                assert_eq!(next.id != ticket.id, swept, "{case}");
                assert_eq!(spent(), charged, "it is charged once: {case}");
                drop(sends);
                engine.sweep(Instant::now());
                assert_eq!(engine.turn(next).await, Turn::Now);
                let placed = engine.place(&stating(-100, Some(next), &members, &entry));
                placed.expect("its turn came").kept()
            }
            placed => {
                assert!(pushed && !swept, "a turn ahead of a push stands: {case}");
                placed.expect("its turn came")
            }
        };
        placed.sent(Side::Single);
        placed.ended(Side::Single, good(cached));
        if cached == 0 {
            // Behind a push the cached budgets keep what the end does not confirm.
            charged[0][0] += whole;
            charged[0][1] -= if pushed { 0.0 } else { whole };
            if let Some(added) = charged.get_mut(1) {
                added[0] += whole;
            }
        }
        assert_eq!(spent(), charged, "{case}");
    }
}

#[tokio::test]
async fn a_ticket_swept_under_no_limit_of_tokens_hands_its_charge_to_the_next_one() {
    use crate::engine::in_process::tickets::tests::at_the_file;

    let whole = f64::from(PROMPT);
    let requests = json!([{ "by": "admission", "requests_per_minute": 600, "mode": "enforce" }]);
    let none = json!([]);
    for (limits, elsewhere, swept, paid) in [
        (&requests, false, false, false),
        (&requests, false, true, false),
        (&requests, false, true, true),
        (&none, false, false, false),
        (&none, false, true, false),
        (&none, true, true, false),
    ] {
        let case = format!("{limits}, others limited {elsewhere}, swept {swept}, paid {paid}");
        let members = PublishedList::new(pool(2));
        let tokens = prompt(0);
        let entry = Entry::of(&tokens);
        let (engine, mut ticket, fitted) = held_under_a_full_load_limit(&members, &entry);
        drop(fitted);
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let push = |generation, limits: &Value, elsewhere: bool| {
            let load_limits =
                json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
            let mut next = limited_by(holding(stock("cache_aware"), 1, load_limits, 8), limits);
            next.generation = generation;
            if elsewhere {
                let other = json!({ "rate_limits": by_kind(12_000) });
                let other = serde_json::from_value(other).expect("a well-formed admission");
                next.admissions.insert("other".to_owned(), other);
                let mut binding = next.bindings[0].clone();
                binding.matcher.model = "other".to_owned();
                binding.admission = Some("other".to_owned());
                next.bindings.insert(0, binding);
            }
            engine.apply(validated(&next)).expect("a later generation");
        };

        push(2, limits, elsewhere);
        if swept {
            let sends = refilled(engine, &members);
            let before = charged(engine);
            at_the_file(move || engine.sweep(Instant::now() + DISPATCH_TTL));
            let named = Cell::new(paid.then(|| Arc::from("batch")));
            let ask = PlaceRequest {
                paid_admission: Some(&named),
                ..stating(-100, Some(ticket), &members, &entry)
            };
            let Err(Unplaced::Held(next)) = engine.place(&ask).map(|_| ()) else {
                panic!("the workers took other sends since its turn came: {case}");
            };
            assert_ne!(next.id, ticket.id, "the sweep took its ticket: {case}");
            assert_eq!(charged(engine), before, "it is charged once: {case}");
            ticket = next;
            drop(sends);
            engine.sweep(Instant::now());
            assert_eq!(engine.turn(ticket).await, Turn::Now);
        }

        push(3, &by_kind(12_000), false);
        freeze_refill(engine);
        let [uncached, cached] = inputs(engine);
        let placed = engine.place(&stating(-100, Some(ticket), &members, &entry));
        let mut placed = placed.expect("its turn came");
        placed.sent(Side::Single);
        placed.ended(Side::Single, good(0));
        assert_eq!(inputs(engine), [uncached + whole, cached], "{case}");
    }
}

#[tokio::test]
async fn a_ticket_swept_ahead_of_its_turns_decision_hands_nothing_to_the_next_one() {
    let members = PublishedList::new(pool(2));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let (engine, ticket, fitted) = held_under_a_full_load_limit(&members, &entry);
    let whole = f64::from(PROMPT);
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    let sends = refilled(engine, &members);
    engine.sweep(Instant::now() + DISPATCH_TTL);
    let waits = engine.place(&stating(-100, Some(ticket), &members, &entry));
    let Err(Unplaced::Held(next)) = waits.map(|_| ()) else {
        panic!("the workers took other sends since its turn came");
    };
    assert_ne!(next.id, ticket.id, "the sweep took its ticket");
    let charged = [whole, 2.0 * whole];
    assert_eq!(inputs(engine), charged, "charged as a new arrival");

    drop(sends);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(next).await, Turn::Now);
    let placed = engine.place(&stating(-100, Some(next), &members, &entry));
    let mut placed = placed.expect("its turn came");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(0));
    let spent = [charged[0] + whole, charged[1] - whole];
    assert_eq!(inputs(engine), spent, "its own estimate alone is corrected");
}

#[test]
fn a_hold_that_ends_with_no_turn_keeps_its_charge() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let (engine, ticket, fitted) = held_under_a_full_load_limit(&members, &entry);
    let whole = f64::from(PROMPT);

    assert_eq!(words(engine), 4, "one for each bodyless pick");
    engine.give_up(ticket, ReleaseReason::ClientGone);
    stand(engine, whole, whole);
    assert_eq!(words(engine), 4, "a ticket leaves no word");
    drop(fitted);
    engine.sweep(Instant::now());
    let again = engine.place(&stating(-100, None, &members, &entry));
    let again = again.expect("room on the load limit");
    assert_eq!(charged(engine), 7, "a new arrival");
    stand(engine, whole, 2.0 * whole);
    drop(again);
}

#[test]
fn a_calls_later_ask_settles_against_a_whole_body_behind_an_estimate() {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("cache_aware"), 1, load_limits, 8);
    let spec = in_order_spec(limited_by(document, &by_kind(12_000)));
    let engine: &'static InProcess = Box::leak(Box::new(lending(spec).0));
    let list = pool(14);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let place = || engine.place(&stating(-100, None, &members, &entry));
    let whole = f64::from(PROMPT);
    let mut warm = place().expect("a placement");
    assert!(Arc::ptr_eq(&warm.worker, &list[0]), "the list's first");
    warm.sent(Side::Single);
    warm.ended(Side::Single, good(0));
    stand(engine, whole, 0.0);
    for worker in &list[..8] {
        worker.set_status(WorkerStatus::NotReady);
    }

    let mut placed = place().expect("a placement");
    assert!(
        Arc::ptr_eq(&placed.worker, &list[8]),
        "the third decision's first target"
    );
    assert_eq!(charged(engine), 2, "one charge a call");
    stand(engine, 2.0 * whole, 0.0);
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(2_000));
    assert_eq!(words(engine), 0, "the end took the word");
    stand(engine, 2.0 * whole - 2_000.0, 2_000.0);
}

#[test]
fn an_end_that_failed_moves_its_estimate_to_the_uncached_budget() {
    let engine = lent(&limiting(stock("cache_aware"), by_kind(20_000)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let place = || engine.place(&stating(0, None, &members, &entry));
    let whole = f64::from(PROMPT);
    let mut warm = place().expect("a placement");
    warm.sent(Side::Single);
    warm.ended(Side::Single, good(0));
    stand(engine, whole, 0.0);

    let mut first = place().expect("its holder's part is charged as cached");
    stand(engine, whole, whole);
    first.sent(Side::Single);
    first.ended(
        Side::Single,
        Outcome::reported(502, TransportClass::ServerError),
    );
    assert_eq!(words(engine), 0, "the end took the word");
    stand(engine, 2.0 * whole, 0.0);

    let tried = [first.id()];
    let retry = PlaceRequest {
        attempt: 1,
        tried: &tried,
        ..stating(0, None, &members, &entry)
    };
    let mut again = engine.place(&retry).expect("a retry charges nothing");
    assert_eq!(charged(engine), 2, "a retry charges nothing");
    assert!(!Arc::ptr_eq(&again.worker, &first.worker), "another worker");
    again.sent(Side::Single);
    again.ended(Side::Single, good(0));
    stand(engine, 2.0 * whole, 0.0);

    let given_up = place().expect("its holder's part is charged as cached");
    stand(engine, 2.0 * whole, whole);
    drop(given_up);
    stand(engine, 3.0 * whole, 0.0);
}

#[test]
fn a_decision_declined_ahead_of_its_rows_charges_the_whole_body() {
    let engine = lent(&limiting(stock("cache_aware"), by_kind(12_000)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let whole = f64::from(PROMPT);
    let warm = engine.place(&stating(0, None, &members, &entry));
    let mut warm = warm.expect("a placement");
    warm.sent(Side::Single);
    stand(engine, whole, 0.0);

    let demands = Demands {
        vision: true,
        ..Demands::default()
    };
    let unmet = PlaceRequest {
        demands,
        ..stating(0, None, &members, &entry)
    };
    let declined = engine.place(&unmet).map(|_| ());
    assert!(declined.is_err(), "no worker takes images: {declined:?}");
    assert_eq!(charged(engine), 2, "charged once, behind its decline");
    stand(engine, 2.0 * whole, 0.0);

    let named = engine.place(&stating(0, None, &members, &entry));
    let named = named.expect("its holder's part is charged as cached");
    stand(engine, 2.0 * whole, whole);
    drop((warm, named));
}

#[test]
fn a_profile_that_names_no_holders_and_a_pair_charge_the_whole_body() {
    let engine = hosted(&limiting(stock("round_robin"), by_kind(12_000)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let place = || engine.place(&stating(0, None, &members, &entry));
    let placed: Vec<_> = (0..2).map(|_| place().expect("room")).collect();
    stand(engine, 2.0 * f64::from(PROMPT), 0.0);
    drop(placed);

    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&limiting(presets, by_kind(12_000)));
    let sides = Sides::two();
    let pair = PlaceRequest {
        body_tokens: PROMPT,
        ..sides.request(false)
    };
    let placed = engine.place(&pair).expect("a pair");
    stand(engine, f64::from(PROMPT), 0.0);
    drop(placed);
}

#[test]
fn a_limit_with_no_input_kind_charges_the_whole_body_as_it_did() {
    let plain = json!([{ "by": "admission", "tokens_per_minute": 12_000, "mode": "enforce" }]);
    let output = json!([{
        "by": "admission",
        "tokens_per_minute": 12_000,
        "output_tokens_per_minute": 1_000,
        "mode": "enforce"
    }]);
    for (limits, by_kind) in [(plain, false), (output, true)] {
        let engine = lent(&limiting(stock("cache_aware"), limits));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let tokens = prompt(0);
        let entry = Entry::of(&tokens);
        let place = || engine.place(&stating(0, None, &members, &entry));
        let mut first = place().expect("a placement");
        first.sent(Side::Single);
        let second = place().expect("room for two whole bodies");
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        let limit = &admitted.expect("an admission is on").limits_of(0)[0];
        let spent = limit.spent(0).expect("a limit by admission");
        let whole = f64::from(PROMPT);
        let stands = (2.0 * whole - SLACK..=2.0 * whole).contains(&spent);
        assert!(
            stands,
            "{spent} tokens are spent, not about two whole bodies"
        );
        if by_kind {
            assert_eq!(inputs(engine), [whole, 0.0], "no part as cached");
        }
        drop((first, second));
    }
}

#[tokio::test]
async fn a_put_out_requests_end_with_no_count_keeps_its_estimates_split() {
    for runs_again in [false, true] {
        let load_limits =
            json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
        let document = putting_out(holding(stock("cache_aware"), 1, load_limits, 8));
        let engine = lent(&limited_by(document, &by_kind(12_000)));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let tokens = prompt(0);
        let entry = Entry::of(&tokens);
        let whole = f64::from(PROMPT);
        let warm = engine.place(&stating(0, None, &members, &entry));
        let mut warm = warm.expect("a placement");
        let holder = Arc::clone(&warm.worker);
        warm.sent(Side::Single);
        warm.ended(Side::Single, good(0));
        drop(warm);
        stand(engine, whole, 0.0);

        let other = |worker: &dyn Worker| worker.url() != holder.url();
        let bare = |priority: i32, ticket: Option<Ticket>| {
            let request = PlaceRequest {
                admits: if priority == -100 { Some(&other) } else { None },
                ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
            };
            engine.preemptible(|| engine.place(&request))
        };
        let stating = |ticket: Option<Ticket>| {
            let request = stating(-100, ticket, &members, &entry);
            engine.preemptible(|| engine.place(&request))
        };
        let stays = [0, 1].map(|_| {
            let (placed, wait) = bare(-100, None);
            (placed.expect("room on the other worker"), wait)
        });
        let on_holder = |worker: &dyn Worker| worker.url() == holder.url();
        let holder_req = PlaceRequest {
            admits: Some(&on_holder),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        };
        let holder_stay = engine.place(&holder_req).expect("first slot on holder");
        let (out, out_wait) = stating(None);
        let mut out = out.expect("room");
        assert!(Arc::ptr_eq(&out.worker, &holder));
        let out_wait = out_wait.expect("a band under the queue is listed");
        stand(engine, whole, whole);
        out.sent(Side::Single);
        let (arrival, _) = bare(-5, None);
        let Err(Unplaced::Held(arrived)) = arrival.map(|_| ()) else {
            panic!("the load limit is full: the arrival takes a ticket");
        };

        out.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        assert!(!out_wait.first_byte(), "an arrival put it out first");
        stand(engine, whole, whole);
        if !runs_again {
            drop(out_wait);
            stand(engine, whole, whole);
            continue;
        }
        let Some(Unplaced::Held(back)) = put_out(&out_wait) else {
            panic!("a request that sent no byte is put back");
        };
        let turn = engine.turn(back);
        drop(out_wait);
        assert_eq!(engine.turn(arrived).await, Turn::Now);
        let (arrival, _) = bare(-5, Some(arrived));
        drop(arrival.expect("its turn came"));
        engine.sweep(Instant::now());
        assert_eq!(turn.await, Turn::Now);
        let (again, _) = stating(Some(back));
        let mut again = again.expect("its turn came");
        again.sent(Side::Single);
        again.ended(Side::Single, good(PROMPT));
        stand(engine, whole, whole);
        drop((stays, holder_stay, out));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn returning_turn_shed_when_requeue_cap_full_keeps_cached_and_uncached_budgets() {
    use crate::engine::decision::ShedReason;

    let whole = f64::from(PROMPT);
    for (label, load_limits) in [
        (
            "unsized",
            json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] }),
        ),
        (
            "sized",
            json!({ "single": [
                { "limit": 1.5, "metrics": [{ "name": "sent.requests" }] },
                { "limit": PROMPT * 4, "metrics": [{ "name": "sent.uncached_tokens" }] },
            ] }),
        ),
    ] {
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let tokens = prompt(0);
        let entry = Entry::of(&tokens);
        let document = holding(stock("cache_aware"), 1, load_limits, 1);
        let engine = lent(&limited_by(document, &by_kind(12_000)));
        let admission = engine.standing_spec().engine().admitted().expect("batch");
        admission.limits_of(0)[0].freeze_refill();

        let mut warm = engine
            .place(&stating(0, None, &members, &entry))
            .expect("warm placement");
        warm.sent(Side::Single);
        warm.ended(Side::Single, good(0));
        drop(warm);
        engine.sweep(Instant::now());
        stand(engine, whole, 0.0);

        let bare = request(-100, 0, None, WorkerLists::Single(members.lent()));
        let blocker1 = engine.place(&bare).expect("first blocker");
        let blocker2 = engine.place(&bare).expect("second blocker fills limit");
        let Err(Unplaced::Held(t1)) = engine.place(&stating(-100, None, &members, &entry)) else {
            panic!("{label}: t1 must wait behind full worker");
        };
        stand(engine, whole, whole);

        drop((blocker1, blocker2));
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(t1).await, Turn::Now);

        // Unheld bodyless sends refill w0 without changing token budgets, then t2 fills queue_size=1.
        let bare_unheld = request(0, 0, None, WorkerLists::Single(members.lent()));
        let mut refill1 = engine.place(&bare_unheld).expect("first unheld refill");
        refill1.sent(Side::Single);
        let mut refill2 = engine.place(&bare_unheld).expect("second unheld refill");
        refill2.sent(Side::Single);
        let Err(Unplaced::Held(t2)) = engine.place(&bare) else {
            panic!("{label}: t2 fills queue_size=1 while w0 is full");
        };

        let Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        }) = engine.place(&stating(-100, Some(t1), &members, &entry))
        else {
            panic!("{label}: stale turn must shed with FlowLimit when requeue cap is full");
        };
        stand(engine, whole, whole);
        drop((refill1, refill2));
        engine.give_up(t2, ReleaseReason::ClientGone);
    }
}
