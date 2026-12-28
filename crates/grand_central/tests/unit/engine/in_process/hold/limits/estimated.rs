use std::{
    borrow::Cow,
    cell::Cell,
    fmt,
    num::NonZeroU32,
    sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed},
    time::Duration,
};

use parking_lot::Mutex;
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
    document::spec::{AppliedSpec, FilterSpec},
    engine::{
        decision::LimitAmount,
        framework::{
            admission::{booked::tests::charged as kept_words, AdmissionResult},
            Filter,
        },
        in_process::{single::tests::lending, tickets::tests::at_the_file},
        view::{Candidate, Constraints},
        Demands, Prompt, PromptEntry, TokenKey,
    },
    stages::registry::StageRegistry,
    tracking::{
        lease::{Outcome, ReleaseReason, TransportClass},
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
async fn a_turn_under_a_pushed_profile_refunds_unused_cached_tokens() {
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
    placed.sent(Side::Single);
    placed.ended(
        Side::Single,
        Outcome {
            tokens_in: 1_000,
            tokens_out: 1,
            tokens_cached: 1_000,
            ..Outcome::reported(200, TransportClass::Ok)
        },
    );
    stand(engine, whole, 1_000.0);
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

#[tokio::test]
async fn a_turn_across_a_lineage_break_or_added_budget_keeps_its_cached_estimate() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let whole = f64::from(PROMPT);

    let (engine, ticket, fitted) = held_under_a_full_load_limit(&members, &entry);
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
    let mut added_input = limited_by(
        holding(stock("round_robin"), 1, load_limits.clone(), 8),
        &json!([{
            "by": "admission",
            "uncached_tokens_per_minute": 12_000,
            "cached_tokens_per_minute": 12_000,
            "input_tokens_per_minute": 12_000,
            "mode": "enforce"
        }]),
    );
    added_input.generation = 2;
    engine.apply(validated(&added_input)).expect("gen 2");
    let mut placed = engine
        .place(&stating(-100, Some(ticket), &members, &entry))
        .expect("its turn came");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(1_000));
    stand(engine, whole + 3_096.0, 1_000.0);

    for fail_end in [false, true] {
        let with_output = json!([{
            "by": "admission",
            "output_tokens_per_minute": 12_000,
            "uncached_tokens_per_minute": 12_000,
            "cached_tokens_per_minute": 12_000,
            "mode": "enforce"
        }]);
        let doc1 = limited_by(
            holding(stock("cache_aware"), 1, load_limits.clone(), 8),
            &with_output,
        );
        let engine = lent(&doc1);
        let mut warm = engine
            .place(&stating(0, None, &members, &entry))
            .expect("warm");
        warm.sent(Side::Single);
        warm.ended(Side::Single, good(0));
        drop(warm);
        let mut fitted = Vec::new();
        for worker in members.workers().iter() {
            let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
            let bare = PlaceRequest {
                admits: Some(&admits),
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            };
            for _ in 0..2 {
                fitted.push(engine.place(&bare).expect("room").kept());
            }
        }
        let Err(Unplaced::Held(ticket)) = engine
            .place(&stating(-100, None, &members, &entry))
            .map(|_| ())
        else {
            panic!("the load limit is full");
        };
        drop(fitted);
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(ticket).await, Turn::Now);

        let mut doc2 = limited_by(
            holding(stock("round_robin"), 1, load_limits.clone(), 8),
            &json!([{
                "by": "admission",
                "output_tokens_per_minute": 12_000,
                "mode": "enforce"
            }]),
        );
        doc2.generation = 2;
        engine.apply(validated(&doc2)).expect("gen 2");
        let mut doc3 = limited_by(
            holding(stock("round_robin"), 1, load_limits.clone(), 8),
            &with_output,
        );
        doc3.generation = 3;
        engine.apply(validated(&doc3)).expect("gen 3");

        let mut placed = engine
            .place(&stating(-100, Some(ticket), &members, &entry))
            .expect("its turn came");
        let before = inputs(engine);
        placed.sent(Side::Single);
        if fail_end {
            placed.ended(
                Side::Single,
                Outcome::reported(502, TransportClass::ServerError),
            );
            let after = inputs(engine);
            let moved = after[0] - before[0];
            assert!(
                (whole - SLACK..=whole).contains(&moved),
                "failed end must move cached estimate to uncached even without refund lineage: before {before:?}, after {after:?}"
            );
            assert!(
                after[1] <= before[1] + 1.0,
                "cached budget must not grow on failed end: before {before:?}, after {after:?}"
            );
        } else {
            placed.ended(Side::Single, good(1_000));
            let after = inputs(engine);
            let added = after[0] - before[0];
            assert!(
                (3_096.0 - SLACK..=3_096.0).contains(&added),
                "good end must charge 3,096 uncached overrun even without refund lineage: before {before:?}, after {after:?}"
            );
            assert!(
                after[1] <= before[1] + 1.0,
                "cached budget must not be charged +1,000: before {before:?}, after {after:?}"
            );
        }
    }
}

#[tokio::test]
async fn a_put_out_estimated_request_across_a_spec_push_preserves_its_split_until_untrued() {
    #[derive(Clone, Copy)]
    enum Order {
        PushThenPutOutThenEnd,
        PutOutThenPushThenEnd,
        EndFailedThenPushThenPutOut,
    }
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let whole = f64::from(PROMPT);
    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });

    for order in [
        Order::PushThenPutOutThenEnd,
        Order::PutOutThenPushThenEnd,
        Order::EndFailedThenPushThenPutOut,
    ] {
        let document = putting_out(holding(stock("cache_aware"), 1, load_limits.clone(), 8));
        let engine = lent(&limited_by(document, &by_kind(12_000)));
        let mut warm = engine
            .place(&stating(0, None, &members, &entry))
            .expect("warm");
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
        let stating_req = |ticket: Option<Ticket>| {
            let request = stating(-100, ticket, &members, &entry);
            engine.preemptible(|| engine.place(&request))
        };
        let stays = [0, 1].map(|_| {
            let (placed, wait) = bare(-100, None);
            (placed.expect("room on other"), wait)
        });
        let on_holder = |worker: &dyn Worker| worker.url() == holder.url();
        let holder_stay = engine
            .place(&PlaceRequest {
                admits: Some(&on_holder),
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
            .expect("first slot on holder");
        let (out, out_wait) = stating_req(None);
        let mut out = out.expect("room");
        assert!(Arc::ptr_eq(&out.worker, &holder));
        let out_wait = out_wait.expect("listed");
        stand(engine, whole, whole);
        out.sent(Side::Single);
        let (arrival, _) = bare(-5, None);
        let Err(Unplaced::Held(arrived)) = arrival.map(|_| ()) else {
            panic!("arrival takes a ticket");
        };
        assert!(!out_wait.first_byte(), "an arrival put it out first");

        let push_gen2 = || {
            let mut next = limited_by(
                putting_out(holding(stock("round_robin"), 1, load_limits.clone(), 8)),
                &by_kind(12_000),
            );
            next.generation = 2;
            engine.apply(validated(&next)).expect("gen 2");
        };
        let fail = || Outcome::reported(502, TransportClass::ServerError);

        let back = match order {
            Order::PushThenPutOutThenEnd => {
                push_gen2();
                let Some(Unplaced::Held(back)) = put_out(&out_wait) else {
                    panic!("put back");
                };
                out.ended(Side::Single, fail());
                back
            }
            Order::PutOutThenPushThenEnd => {
                let Some(Unplaced::Held(back)) = put_out(&out_wait) else {
                    panic!("put back");
                };
                push_gen2();
                out.ended(Side::Single, fail());
                back
            }
            Order::EndFailedThenPushThenPutOut => {
                out.ended(Side::Single, fail());
                stand(engine, 2.0 * whole, 0.0);
                push_gen2();
                let Some(Unplaced::Held(back)) = put_out(&out_wait) else {
                    panic!("put back");
                };
                back
            }
        };

        let turn = engine.turn(back);
        drop((out_wait, stays, holder_stay));
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(arrived).await, Turn::Now);
        let (arrival, _) = bare(-5, Some(arrived));
        drop(arrival.expect("arrival's turn"));
        engine.sweep(Instant::now());
        assert_eq!(turn.await, Turn::Now);

        let (again, _) = stating_req(Some(back));
        let mut again = again.expect("back's turn");
        // A failed end ahead of the put-back untrued the estimate; else the turn's lease holds it.
        if matches!(order, Order::EndFailedThenPushThenPutOut) {
            stand(engine, 2.0 * whole, 0.0);
        } else {
            stand(engine, whole, whole);
        }
        again.sent(Side::Single);
        again.ended(Side::Single, good(PROMPT));
        stand(engine, whole, whole);
        drop(out);
    }
}

#[derive(Clone, Copy)]
enum AbandonOrder {
    LeaseFailedThenDropWait,
    LeaseReleasedThenDropWait,
    DropWaitThenLeaseFailed,
    DropWaitThenLeaseReleased,
    LeaseFailedBeforePutBack,
    PutBackThenPushThenDropWait,
    PutBackThenTurnDropped,
    LeaseUncountedBeforePutBack,
    LeaseTruedBeforePutBack,
}

fn run_abandoned_put_back(order: AbandonOrder) {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let whole = f64::from(PROMPT);
    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
    let document = putting_out(holding(stock("cache_aware"), 1, load_limits.clone(), 8));
    let engine = lent(&limited_by(document, &by_kind(12_000)));
    let mut warm = engine
        .place(&stating(0, None, &members, &entry))
        .expect("warm");
    let holder = Arc::clone(&warm.worker);
    warm.sent(Side::Single);
    warm.ended(Side::Single, good(0));
    drop(warm);
    stand(engine, whole, 0.0);

    let other = |worker: &dyn Worker| worker.url() != holder.url();
    let bare = |priority: i32| {
        let request = PlaceRequest {
            admits: if priority == -100 { Some(&other) } else { None },
            ..request(priority, 0, None, WorkerLists::Single(members.lent()))
        };
        engine.preemptible(|| engine.place(&request))
    };
    let stays = [0, 1].map(|_| {
        let (placed, wait) = bare(-100);
        (placed.expect("room on other"), wait)
    });
    let on_holder = |worker: &dyn Worker| worker.url() == holder.url();
    let holder_stay = engine
        .place(&PlaceRequest {
            admits: Some(&on_holder),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("first slot on holder");
    let (out, out_wait) =
        engine.preemptible(|| engine.place(&stating(-100, None, &members, &entry)));
    let mut out = out.expect("room");
    assert!(Arc::ptr_eq(&out.worker, &holder));
    let out_wait = out_wait.expect("listed");
    stand(engine, whole, whole);
    out.sent(Side::Single);
    let (arrival, _) = bare(-5);
    assert!(matches!(arrival, Err(Unplaced::Held(_))));
    assert!(!out_wait.first_byte(), "an arrival put it out first");

    let fail = || Outcome::reported(502, TransportClass::ServerError);
    match order {
        AbandonOrder::LeaseFailedThenDropWait => {
            assert!(matches!(put_out(&out_wait), Some(Unplaced::Held(_))));
            out.ended(Side::Single, fail());
            stand(engine, whole, whole);
            drop(out_wait);
            stand(engine, 2.0 * whole, 0.0);
            drop(out);
        }
        AbandonOrder::LeaseReleasedThenDropWait => {
            assert!(matches!(put_out(&out_wait), Some(Unplaced::Held(_))));
            drop(out);
            stand(engine, whole, whole);
            drop(out_wait);
            stand(engine, 2.0 * whole, 0.0);
        }
        AbandonOrder::DropWaitThenLeaseFailed => {
            assert!(matches!(put_out(&out_wait), Some(Unplaced::Held(_))));
            drop(out_wait);
            stand(engine, 2.0 * whole, 0.0);
            out.ended(Side::Single, fail());
            stand(engine, 2.0 * whole, 0.0);
            drop(out);
        }
        AbandonOrder::DropWaitThenLeaseReleased => {
            assert!(matches!(put_out(&out_wait), Some(Unplaced::Held(_))));
            drop(out_wait);
            stand(engine, 2.0 * whole, 0.0);
            drop(out);
            stand(engine, 2.0 * whole, 0.0);
        }
        AbandonOrder::LeaseFailedBeforePutBack => {
            out.ended(Side::Single, fail());
            stand(engine, 2.0 * whole, 0.0);
            assert!(matches!(put_out(&out_wait), Some(Unplaced::Held(_))));
            drop(out_wait);
            stand(engine, 2.0 * whole, 0.0);
            drop(out);
        }
        AbandonOrder::PutBackThenPushThenDropWait => {
            assert!(matches!(put_out(&out_wait), Some(Unplaced::Held(_))));
            let mut next = limited_by(
                putting_out(holding(stock("round_robin"), 1, load_limits, 8)),
                &by_kind(12_000),
            );
            next.generation = 2;
            engine.apply(validated(&next)).expect("gen 2");
            drop(out_wait);
            stand(engine, 2.0 * whole, 0.0);
            out.ended(Side::Single, fail());
            stand(engine, 2.0 * whole, 0.0);
            drop(out);
        }
        AbandonOrder::PutBackThenTurnDropped => {
            let Some(Unplaced::Held(back)) = put_out(&out_wait) else {
                panic!("put back");
            };
            let turn = engine.turn(back);
            drop(out_wait);
            out.ended(Side::Single, fail());
            stand(engine, whole, whole);
            drop(turn);
            stand(engine, 2.0 * whole, 0.0);
            drop(out);
        }
        AbandonOrder::LeaseUncountedBeforePutBack => {
            out.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
            stand(engine, whole, whole);
            assert!(matches!(put_out(&out_wait), Some(Unplaced::Held(_))));
            drop(out_wait);
            stand(engine, whole, whole);
            drop(out);
        }
        AbandonOrder::LeaseTruedBeforePutBack => {
            out.ended(Side::Single, good(1_000));
            stand(engine, whole + 3_096.0, 1_000.0);
            assert!(matches!(put_out(&out_wait), Some(Unplaced::Held(_))));
            drop(out_wait);
            stand(engine, whole + 3_096.0, 1_000.0);
            drop(out);
        }
    }
    drop((stays, holder_stay));
}

#[test]
fn abandoned_put_back_moves_cached_to_uncached_when_lease_ends_first() {
    for order in [
        AbandonOrder::LeaseFailedThenDropWait,
        AbandonOrder::LeaseReleasedThenDropWait,
        AbandonOrder::LeaseFailedBeforePutBack,
        AbandonOrder::PutBackThenTurnDropped,
        AbandonOrder::LeaseUncountedBeforePutBack,
        AbandonOrder::LeaseTruedBeforePutBack,
    ] {
        run_abandoned_put_back(order);
    }
}

#[test]
fn abandoned_put_back_moves_cached_to_uncached_when_wait_drops_first() {
    for order in [
        AbandonOrder::DropWaitThenLeaseFailed,
        AbandonOrder::DropWaitThenLeaseReleased,
        AbandonOrder::PutBackThenPushThenDropWait,
    ] {
        run_abandoned_put_back(order);
    }
}

#[tokio::test]
async fn redeemed_put_back_after_removing_scheduler_is_not_untrued_by_sweep_or_drop() {
    #[derive(Clone, Copy)]
    enum AfterPick {
        Sweep,
        DropHold,
    }
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let whole = f64::from(PROMPT);
    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });

    for after in [AfterPick::Sweep, AfterPick::DropHold] {
        let document = putting_out(holding(stock("cache_aware"), 1, load_limits.clone(), 8));
        let engine = lent(&limited_by(document, &by_kind(12_000)));
        let mut warm = engine
            .place(&stating(0, None, &members, &entry))
            .expect("warm");
        let holder = Arc::clone(&warm.worker);
        warm.sent(Side::Single);
        warm.ended(Side::Single, good(0));
        drop(warm);
        stand(engine, whole, 0.0);

        let other = |worker: &dyn Worker| worker.url() != holder.url();
        let bare = |priority: i32| {
            let request = PlaceRequest {
                admits: if priority == -100 { Some(&other) } else { None },
                ..request(priority, 0, None, WorkerLists::Single(members.lent()))
            };
            engine.preemptible(|| engine.place(&request))
        };
        let stays = [0, 1].map(|_| {
            let (placed, wait) = bare(-100);
            (placed.expect("room on other"), wait)
        });
        let on_holder = |worker: &dyn Worker| worker.url() == holder.url();
        let holder_stay = engine
            .place(&PlaceRequest {
                admits: Some(&on_holder),
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
            .expect("first slot on holder");
        let (out, out_wait) =
            engine.preemptible(|| engine.place(&stating(-100, None, &members, &entry)));
        let mut out = out.expect("room");
        assert!(Arc::ptr_eq(&out.worker, &holder));
        let out_wait = out_wait.expect("listed");
        stand(engine, whole, whole);
        out.sent(Side::Single);
        let (arrival, _) = bare(-5);
        assert!(matches!(arrival, Err(Unplaced::Held(_))));
        assert!(!out_wait.first_byte(), "an arrival put it out first");

        let Some(Unplaced::Held(back)) = put_out(&out_wait) else {
            panic!("put back");
        };
        out.ended(
            Side::Single,
            Outcome::reported(502, TransportClass::ServerError),
        );
        stand(engine, whole, whole);

        let hold = engine.turn(back);
        let mut next = limiting(stock("round_robin"), by_kind(12_000));
        next.generation = 2;
        engine
            .apply(validated(&next))
            .expect("gen 2 without scheduler");

        let mut again = engine
            .place(&stating(-100, Some(back), &members, &entry))
            .expect("back's turn succeeds without scheduler");
        again.sent(Side::Single);
        again.ended(Side::Single, good(PROMPT));
        stand(engine, whole, whole);

        match after {
            AfterPick::Sweep => {
                assert_eq!(hold.await, Turn::Now);
                engine.sweep(Instant::now() + Duration::from_secs(6));
            }
            AfterPick::DropHold => {
                drop(hold);
            }
        }
        stand(engine, whole, whole);
        drop((out, out_wait, stays, holder_stay));
    }
}

#[tokio::test]
async fn sweeping_expired_turned_put_back_does_not_advance_refill_to_deadline() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let fresh_tokens = prompt(10_000);
    let fresh_entry = Entry::of(&fresh_tokens);
    let whole = f64::from(PROMPT);
    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = putting_out(holding(stock("cache_aware"), 1, load_limits, 8));
    let scheduler = document
        .admissions
        .get_mut("batch")
        .expect("batch")
        .scheduler
        .as_mut()
        .expect("scheduler");
    scheduler.queues[1].timeout_ms = Some(60_000);
    let engine = lent(&limited_by(document, &by_kind(12_000)));

    let mut warm = engine
        .place(&stating(0, None, &members, &entry))
        .expect("warm");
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
    let stays = [0, 1].map(|_| {
        let (placed, wait) = bare(-100, None);
        (placed.expect("room on other"), wait)
    });
    let on_holder = |worker: &dyn Worker| worker.url() == holder.url();
    let holder_stay = engine
        .place(&PlaceRequest {
            admits: Some(&on_holder),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("first slot on holder");
    let (out, out_wait) =
        engine.preemptible(|| engine.place(&stating(-100, None, &members, &entry)));
    let mut out = out.expect("room");
    assert!(Arc::ptr_eq(&out.worker, &holder));
    let out_wait = out_wait.expect("listed");
    stand(engine, whole, whole);
    out.sent(Side::Single);
    let (arrival, _) = bare(-5, None);
    let Err(Unplaced::Held(arrived)) = arrival.map(|_| ()) else {
        panic!("arrival takes a ticket");
    };
    assert!(!out_wait.first_byte(), "an arrival put it out first");

    let Some(Unplaced::Held(back)) = put_out(&out_wait) else {
        panic!("put back");
    };
    out.ended(
        Side::Single,
        Outcome::reported(502, TransportClass::ServerError),
    );

    let turn = engine.turn(back);
    drop((out_wait, stays, holder_stay));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(arrived).await, Turn::Now);
    let (arrival, _) = bare(-5, Some(arrived));
    drop(arrival.expect("arrival's turn"));
    engine.sweep(Instant::now());
    assert_eq!(turn.await, Turn::Now);

    // Spend unrelated uncached tokens while the turned put-back sits unredeemed.
    let mut other_req = engine
        .place(&stating(0, None, &members, &fresh_entry))
        .expect("unrelated request");
    other_req.sent(Side::Single);
    other_req.ended(Side::Single, good(0));
    drop(other_req);
    stand(engine, 2.0 * whole, whole);

    // Sweep 6 s after turn (past 5 s DISPATCH_TTL, 54 s before the 60 s deadline).
    engine.sweep(Instant::now() + Duration::from_secs(6));
    let spent = inputs(engine);
    assert!(
        spent[0] > 9_000.0 && spent[1] == 0.0,
        "sweep advanced refill to the 60 s deadline instead of now: {spent:?}"
    );
    drop(out);
}

#[tokio::test]
async fn shed_put_back_turn_moves_cached_estimate_to_uncached() {
    #[derive(Clone, Copy)]
    enum Mode {
        WithScheduler,
        SchedulerRemoved,
    }
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let whole = f64::from(PROMPT);
    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });

    for mode in [Mode::WithScheduler, Mode::SchedulerRemoved] {
        let document = putting_out(holding(stock("cache_aware"), 1, load_limits.clone(), 8));
        let engine = lent(&limited_by(document, &by_kind(12_000)));
        let mut warm = engine
            .place(&stating(0, None, &members, &entry))
            .expect("warm");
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
        let stays = [0, 1].map(|_| {
            let (placed, wait) = bare(-100, None);
            (placed.expect("room on other"), wait)
        });
        let on_holder = |worker: &dyn Worker| worker.url() == holder.url();
        let holder_stay = engine
            .place(&PlaceRequest {
                admits: Some(&on_holder),
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
            .expect("first slot on holder");
        let (out, out_wait) =
            engine.preemptible(|| engine.place(&stating(-100, None, &members, &entry)));
        let mut out = out.expect("room");
        assert!(Arc::ptr_eq(&out.worker, &holder));
        let out_wait = out_wait.expect("listed");
        stand(engine, whole, whole);
        out.sent(Side::Single);
        let (arrival, _) = bare(-5, None);
        let Err(Unplaced::Held(arrived)) = arrival.map(|_| ()) else {
            panic!("arrival takes a ticket");
        };
        assert!(!out_wait.first_byte(), "an arrival put it out first");

        let Some(Unplaced::Held(back)) = put_out(&out_wait) else {
            panic!("put back");
        };
        out.ended(
            Side::Single,
            Outcome::reported(502, TransportClass::ServerError),
        );

        let turn = engine.turn(back);
        match mode {
            Mode::WithScheduler => {
                drop((out_wait, stays, holder_stay));
                engine.sweep(Instant::now());
                assert_eq!(engine.turn(arrived).await, Turn::Now);
                let (arrival, _) = bare(-5, Some(arrived));
                drop(arrival.expect("arrival's turn"));
                engine.sweep(Instant::now());
                assert_eq!(turn.await, Turn::Now);
            }
            Mode::SchedulerRemoved => {
                let mut next = limiting(stock("round_robin"), by_kind(12_000));
                next.generation = 2;
                engine
                    .apply(validated(&next))
                    .expect("gen 2 without scheduler");
                assert_eq!(turn.await, Turn::Now);
                drop((out_wait, stays, holder_stay));
            }
        }

        let demands = Demands {
            vision: true,
            ..Demands::default()
        };
        let shed = engine.place(&PlaceRequest {
            demands,
            ..stating(-100, Some(back), &members, &entry)
        });
        assert!(matches!(shed, Err(Unplaced::Shed { .. })));
        stand(engine, 2.0 * whole, 0.0);
        engine.sweep(Instant::now() + Duration::from_secs(6));
        let spent = inputs(engine);
        assert!(
            spent[0] > 6_000.0 && spent[0] <= 2.0 * whole && spent[1] == 0.0,
            "follow-up sweep should not double-settle: {spent:?}"
        );
        drop(out);
    }
}

#[tokio::test]
async fn sweep_or_drop_during_redeemed_put_back_without_scheduler_does_not_double_settle() {
    type Hook = Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>;
    struct MidDecide {
        hook: Hook,
        fired: Arc<AtomicBool>,
        keep: bool,
    }
    impl fmt::Debug for MidDecide {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("MidDecide")
        }
    }
    impl Filter for MidDecide {
        fn name(&self) -> &'static str {
            "mid_decide"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            if let Some(run) = self.hook.lock().take() {
                self.fired.store(true, Relaxed);
                run();
            }
            self.keep
        }
    }
    #[derive(Clone, Copy)]
    enum Mid {
        Sweep,
        DropHold,
    }
    #[derive(Clone, Copy)]
    enum End {
        PickGood,
        PickFail,
        Shed,
    }
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let whole = f64::from(PROMPT);
    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });

    for mid in [Mid::Sweep, Mid::DropHold] {
        for end in [End::PickGood, End::PickFail, End::Shed] {
            let document = putting_out(holding(stock("cache_aware"), 1, load_limits.clone(), 8));
            let engine = lent(&limited_by(document, &by_kind(12_000)));
            {
                let doc = engine.in_force();
                let adm = doc.spec.engine().admitted().expect("admission on");
                adm.limits_of(0)[0].freeze_refill();
            }
            let mut warm = engine
                .place(&stating(0, None, &members, &entry))
                .expect("warm");
            let holder = Arc::clone(&warm.worker);
            warm.sent(Side::Single);
            warm.ended(Side::Single, good(0));
            drop(warm);
            assert_eq!(inputs(engine), [whole, 0.0]);

            let other = |worker: &dyn Worker| worker.url() != holder.url();
            let bare = |priority: i32| {
                let request = PlaceRequest {
                    admits: if priority == -100 { Some(&other) } else { None },
                    ..request(priority, 0, None, WorkerLists::Single(members.lent()))
                };
                engine.preemptible(|| engine.place(&request))
            };
            let stays = [0, 1].map(|_| {
                let (placed, wait) = bare(-100);
                (placed.expect("room on other"), wait)
            });
            let on_holder = |worker: &dyn Worker| worker.url() == holder.url();
            let holder_stay = engine
                .place(&PlaceRequest {
                    admits: Some(&on_holder),
                    ..request(-100, 0, None, WorkerLists::Single(members.lent()))
                })
                .expect("first slot on holder");
            let (out, out_wait) =
                engine.preemptible(|| engine.place(&stating(-100, None, &members, &entry)));
            let mut out = out.expect("room");
            assert!(Arc::ptr_eq(&out.worker, &holder));
            let out_wait = out_wait.expect("listed");
            assert_eq!(inputs(engine), [whole, whole]);
            out.sent(Side::Single);
            let (arrival, _) = bare(-5);
            assert!(matches!(arrival, Err(Unplaced::Held(_))));
            assert!(!out_wait.first_byte(), "an arrival put it out first");

            let Some(Unplaced::Held(back)) = put_out(&out_wait) else {
                panic!("put back");
            };
            out.ended(
                Side::Single,
                Outcome::reported(502, TransportClass::ServerError),
            );
            assert_eq!(inputs(engine), [whole, whole]);

            let hold = engine.turn(back);
            let mut hold_left = Some(hold);
            let hook: Hook = Arc::new(Mutex::new(Some(match mid {
                Mid::Sweep => Box::new(move || {
                    engine.sweep(Instant::now() + Duration::from_secs(6));
                }),
                Mid::DropHold => {
                    let taken = hold_left.take().expect("hold present");
                    Box::new(move || drop(taken))
                }
            })));
            let fired = Arc::new(AtomicBool::new(false));
            let mut next = limiting(stock("round_robin"), by_kind(12_000));
            next.generation = 2;
            for profile in next.profiles.values_mut() {
                profile
                    .filter
                    .push(FilterSpec::Name("mid_decide".to_owned()));
            }
            let mut catalog = StageRegistry::builtin().holding_requests();
            let hook_for_filter = Arc::clone(&hook);
            let fired_for_filter = Arc::clone(&fired);
            let keep = !matches!(end, End::Shed);
            catalog
                .filter("mid_decide", move || {
                    Box::new(MidDecide {
                        hook: Arc::clone(&hook_for_filter),
                        fired: Arc::clone(&fired_for_filter),
                        keep,
                    })
                })
                .expect("free filter name");
            let applied = AppliedSpec::validate_in(&next, &catalog, &[]).expect("gen 2 validates");
            engine.apply(applied).expect("gen 2 without scheduler");

            let placed = engine.place(&stating(-100, Some(back), &members, &entry));
            assert!(fired.load(Relaxed), "mid-decision filter must run");

            let expected = match end {
                End::PickGood => {
                    let mut again = placed.expect("pick succeeds");
                    again.sent(Side::Single);
                    again.ended(Side::Single, good(PROMPT));
                    [whole, whole]
                }
                End::PickFail => {
                    let mut again = placed.expect("pick succeeds");
                    again.sent(Side::Single);
                    again.ended(
                        Side::Single,
                        Outcome::reported(502, TransportClass::ServerError),
                    );
                    [2.0 * whole, 0.0]
                }
                End::Shed => {
                    assert!(matches!(placed, Err(Unplaced::Shed { .. })));
                    [2.0 * whole, 0.0]
                }
            };
            assert_eq!(inputs(engine), expected);
            if let Some(hold) = hold_left {
                assert_eq!(hold.await, Turn::Now);
                engine.sweep(Instant::now() + Duration::from_secs(6));
            }
            assert_eq!(inputs(engine), expected);
            drop((out, out_wait, stays, holder_stay));
        }
    }
}

#[tokio::test]
async fn sweep_ahead_of_a_redeemed_put_backs_take_does_not_double_settle() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let whole = f64::from(PROMPT);
    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
    let document = putting_out(holding(stock("cache_aware"), 1, load_limits, 8));
    let engine = lent(&limited_by(document, &by_kind(12_000)));
    {
        let doc = engine.in_force();
        let adm = doc.spec.engine().admitted().expect("admission on");
        adm.limits_of(0)[0].freeze_refill();
    }
    let mut warm = engine
        .place(&stating(0, None, &members, &entry))
        .expect("warm");
    let holder = Arc::clone(&warm.worker);
    warm.sent(Side::Single);
    warm.ended(Side::Single, good(0));
    drop(warm);

    let other = |worker: &dyn Worker| worker.url() != holder.url();
    let bare = |priority: i32, ticket: Option<Ticket>| {
        let request = PlaceRequest {
            admits: if priority == -100 { Some(&other) } else { None },
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        };
        engine.preemptible(|| engine.place(&request))
    };
    let stays = [0, 1].map(|_| {
        let (placed, wait) = bare(-100, None);
        (placed.expect("room on other"), wait)
    });
    let on_holder = |worker: &dyn Worker| worker.url() == holder.url();
    let holder_stay = engine
        .place(&PlaceRequest {
            admits: Some(&on_holder),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("first slot on holder");
    let (out, out_wait) =
        engine.preemptible(|| engine.place(&stating(-100, None, &members, &entry)));
    let mut out = out.expect("room");
    assert!(Arc::ptr_eq(&out.worker, &holder));
    let out_wait = out_wait.expect("listed");
    out.sent(Side::Single);
    let (arrival, _) = bare(-5, None);
    let Err(Unplaced::Held(arrived)) = arrival.map(|_| ()) else {
        panic!("arrival takes a ticket");
    };
    assert!(!out_wait.first_byte(), "an arrival put it out first");

    let Some(Unplaced::Held(back)) = put_out(&out_wait) else {
        panic!("put back");
    };
    out.ended(
        Side::Single,
        Outcome::reported(502, TransportClass::ServerError),
    );

    let turn = engine.turn(back);
    drop((out_wait, stays, holder_stay));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(arrived).await, Turn::Now);
    let (arrival, _) = bare(-5, Some(arrived));
    drop(arrival.expect("arrival's turn"));
    engine.sweep(Instant::now());
    assert_eq!(turn.await, Turn::Now);
    assert_eq!(inputs(engine), [whole, whole]);

    // The sweep ends the expired turn between the read of its word and the take of its ticket.
    let swept = Arc::new(AtomicBool::new(false));
    let ran = Arc::clone(&swept);
    at_the_file(move || {
        engine.sweep(Instant::now() + Duration::from_secs(6));
        ran.store(true, Relaxed);
    });
    let mut again = engine
        .place(&stating(-100, Some(back), &members, &entry))
        .expect("placed behind the sweep");
    assert!(swept.load(Relaxed), "the sweep ran at the file");
    assert_eq!(inputs(engine), [2.0 * whole, 0.0]);
    again.sent(Side::Single);
    again.ended(Side::Single, good(PROMPT));
    assert_eq!(inputs(engine), [whole, whole]);
    drop(out);
}

#[tokio::test]
async fn a_queued_tickets_estimate_stays_with_its_lease_behind_a_sweep_ahead_of_its_take() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let (engine, ticket, fitted) = held_under_a_full_load_limit(&members, &entry);
    let whole = f64::from(PROMPT);
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    // No end of such a ticket untrues its estimate, so the word its turn made keeps it.
    let swept = Arc::new(AtomicBool::new(false));
    let ran = Arc::clone(&swept);
    at_the_file(move || {
        engine.sweep(Instant::now() + Duration::from_secs(6));
        ran.store(true, Relaxed);
    });
    let mut placed = engine
        .place(&stating(-100, Some(ticket), &members, &entry))
        .expect("placed behind the sweep");
    assert!(swept.load(Relaxed), "the sweep ran at the file");
    stand(engine, whole, whole);
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(PROMPT));
    stand(engine, whole, whole);
}

/// Fills both workers with sends that no queue holds, so the request whose turn came waits again on
/// its ticket.
#[track_caller]
fn waits_again(
    engine: &'static InProcess,
    members: &PublishedList,
    entry: &Entry<'_>,
    turned: Ticket,
) -> Vec<Placement<'static>> {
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
    let again = engine.place(&stating(-100, Some(turned), members, entry));
    let Err(Unplaced::Held(again)) = again.map(|_| ()) else {
        panic!("the workers took other sends since its turn came");
    };
    assert_eq!(again.id, turned.id, "it keeps its ticket");
    sends
}

fn short() -> Outcome {
    Outcome {
        tokens_in: 1_000,
        tokens_out: 1,
        tokens_cached: 1_000,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

#[tokio::test]
async fn a_turn_that_waits_again_behind_a_push_refunds_unused_cached_tokens() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let (engine, ticket, fitted) = held_under_a_full_load_limit(&members, &entry);
    let whole = f64::from(PROMPT);
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    let sends = waits_again(engine, &members, &entry, ticket);
    stand(engine, whole, whole);
    let load_limits =
        json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("round_robin"), 1, load_limits, 8);
    let mut next = limited_by(document, &by_kind(12_000));
    next.generation = 2;
    engine.apply(validated(&next)).expect("gen 2");
    drop(sends);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    let placed = engine.place(&stating(-100, Some(ticket), &members, &entry));
    let mut placed = placed.expect("its second turn came");
    placed.sent(Side::Single);
    placed.ended(Side::Single, short());
    stand(engine, whole, 1_000.0);
}

#[tokio::test]
async fn a_put_back_that_waits_again_keeps_its_estimate_until_it_ends() {
    #[derive(Clone, Copy, Debug)]
    enum End {
        Good,
        PushedThenShort,
        Failed,
        GivenUp,
    }
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let whole = f64::from(PROMPT);
    let requests = json!({ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] });
    let sized = json!({ "limit": PROMPT * 4, "metrics": [{ "name": "sent.uncached_tokens" }] });
    let ends = [End::Good, End::PushedThenShort, End::Failed, End::GivenUp];
    for (rules, end) in [json!([requests]), json!([requests, sized])]
        .iter()
        .flat_map(|rules| ends.map(|end| (rules, end)))
    {
        let load_limits = json!({ "single": rules });
        let mut document = putting_out(holding(stock("cache_aware"), 1, load_limits, 8));
        let batch = document.admissions.get_mut("batch").expect("batch");
        for queue in &mut batch.scheduler.as_mut().expect("a scheduler").queues {
            queue.timeout_ms = Some(60_000);
        }
        let mut document = limited_by(document, &by_kind(12_000));
        let engine = lent(&document);
        let mut warm = engine
            .place(&stating(0, None, &members, &entry))
            .expect("warm");
        let holder = Arc::clone(&warm.worker);
        warm.sent(Side::Single);
        warm.ended(Side::Single, good(0));
        drop(warm);

        let bare = |priority: i32, ticket: Option<Ticket>, on: Option<bool>| {
            let admits = |worker: &dyn Worker| (worker.url() == holder.url()) == (on == Some(true));
            let request = PlaceRequest {
                admits: on.is_some().then_some(&admits),
                ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
            };
            let (placed, wait) = engine.preemptible(|| engine.place(&request));
            (placed.map(Placement::kept), wait)
        };
        let stays = [false, false, true].map(|on| bare(-100, None, Some(on)));
        assert!(stays.iter().all(|(placed, _)| placed.is_ok()));
        let (out, out_wait) =
            engine.preemptible(|| engine.place(&stating(-100, None, &members, &entry)));
        let (mut out, out_wait) = (out.expect("room"), out_wait.expect("listed"));
        out.sent(Side::Single);
        let (Err(Unplaced::Held(arrived)), _) = bare(-5, None, None) else {
            panic!("an arrival takes a ticket");
        };
        assert!(!out_wait.first_byte(), "an arrival put it out first");
        let Some(Unplaced::Held(back)) = put_out(&out_wait) else {
            panic!("put back");
        };
        let failed = || Outcome::reported(502, TransportClass::ServerError);
        out.ended(Side::Single, failed());
        let turn = engine.turn(back);
        drop((out_wait, stays));
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(arrived).await, Turn::Now);
        drop(bare(-5, Some(arrived), None).0.expect("the arrival's turn"));
        engine.sweep(Instant::now());
        assert_eq!(turn.await, Turn::Now);
        stand(engine, whole, whole);

        let sends = waits_again(engine, &members, &entry, back);
        stand(engine, whole, whole);
        if matches!(end, End::GivenUp) {
            engine.give_up(back, ReleaseReason::ClientGone);
            stand(engine, 2.0 * whole, 0.0);
            continue;
        }
        if matches!(end, End::PushedThenShort) {
            document.generation = 2;
            engine.apply(validated(&document)).expect("gen 2");
        }
        drop(sends);
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(back).await, Turn::Now);
        let placed = engine.place(&stating(-100, Some(back), &members, &entry));
        let mut placed = placed.expect("its second turn came");
        placed.sent(Side::Single);
        let (outcome, spent) = match end {
            End::Good => (good(PROMPT), [whole, whole]),
            End::PushedThenShort => (short(), [whole, 1_000.0]),
            End::Failed | End::GivenUp => (failed(), [2.0 * whole, 0.0]),
        };
        placed.ended(Side::Single, outcome);
        stand(engine, spent[0], spent[1]);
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
