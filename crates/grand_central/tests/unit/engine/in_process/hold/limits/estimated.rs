//! The estimate at the decision, in a host's own process: a made single
//! request under a limit that states a part of the input is charged inside its
//! decision, the part of its body that its deepest holder holds as cached
//! and the rest as uncached. The limits stand ahead of the hold, a held
//! request is charged once, and the end of its turn corrects each input
//! budget by what its first decision charged.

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
        framework::admission::{booked::tests::charged as kept_words, AdmissionResult},
        in_process::single::tests::lending,
        Demands, Prompt, PromptEntry, TokenKey,
    },
    stages::registry::StageRegistry,
    tracking::{
        lease::{Outcome, ReleaseReason, TransportClass},
        Placement,
    },
};

/// A prompt's tokens in these cases, and the size that its host states of
/// its body.
const PROMPT: u32 = 4_096;

/// What five seconds of the engine's own clock give back of a budget of
/// these cases, at the most: a twelfth of 12,000 tokens a minute.
const SLACK: f64 = 1_000.0;

/// A prompt of [`PROMPT`] tokens from `first` on: two that start 4,096
/// apart share no token.
fn prompt(first: u32) -> Vec<u32> {
    (first..first + PROMPT).collect()
}

/// A caller's entry for its prompt in the token tree it lends, under no
/// cache partition. It counts how often a decision's naming asks for it.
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

    /// How often a naming asked for the entry.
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

/// One request of the band `priority` over `members` for the prompt
/// `entry` names, of a body that its host sizes at [`PROMPT`] tokens, with
/// the ticket it waited on.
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

/// `document` under the generation 1, whose first binding names the
/// admission `batch`: on, with no load limit, under `limits`.
fn limiting(mut document: PolicySpec, limits: Value) -> PolicySpec {
    let written = json!({ "rate_limits": limits });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document
}

/// `document`, whose admissions each state `limits` beside their load limits.
fn limited_by(mut document: PolicySpec, limits: &Value) -> PolicySpec {
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    document
}

/// One limit by admission in `enforce`: 12,000 cached tokens a minute, and
/// `uncached` uncached ones.
fn by_kind(uncached: u32) -> Value {
    json!([{
        "by": "admission",
        "uncached_tokens_per_minute": uncached,
        "cached_tokens_per_minute": 12_000,
        "mode": "enforce"
    }])
}

/// The engine of `document` under a host that lends a token tree of sent
/// prefixes, as that host holds it: for the life of the process. A worker
/// holds a prompt there from the prompt's first send on.
fn lent(document: &PolicySpec) -> &'static InProcess {
    let (engine, _tree) = lending(validated(document));
    Box::leak(Box::new(engine))
}

/// What the first limit of the admission `batch` has spent of its two
/// parts of the input under the document `engine` runs, as its counter stands:
/// the uncached input's tokens, then the cached input's.
fn inputs(engine: &InProcess) -> [f64; 2] {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let limit = &admitted.expect("an admission is on").limits_of(0)[0];
    let spent = |amount| limit.spent_of(0, amount);
    [LimitAmount::UncachedTokens, LimitAmount::CachedTokens]
        .map(|amount| spent(amount).expect("a limit by admission that states a kind"))
}

/// Holds that the input budgets stand at `uncached` and `cached` tokens
/// spent ([`inputs`]), less what the refill gave back since: these cases
/// run on the engine's own clock.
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

/// How many requests `engine` keeps the word of a charge for.
fn words(engine: &InProcess) -> usize {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    kept_words(admitted.expect("an admission is on"))
}

/// A good end that states the whole prompt, `tokens_cached` of it from a
/// cache, and one token of its answer.
fn good(tokens_cached: u32) -> Outcome {
    Outcome {
        tokens_in: PROMPT,
        tokens_out: 1,
        tokens_cached,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

/// The limits' refusal of `request`: the call places nobody and is shed
/// under the limits' name, with its retry hint, and the request reads the
/// amount in the cell it lends here.
#[track_caller]
fn refused(engine: &'static InProcess, request: &PlaceRequest<'_>) -> (u16, Option<LimitAmount>) {
    let kept = Cell::new(None);
    let request = PlaceRequest {
        refusal_amount_kept: Some(&kept),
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

/// A decision charges the part of its request's body that its deepest
/// holder holds to the cached budget, and the rest to the uncached one.
/// The first request of a prompt finds no holder, and is charged whole as
/// uncached. Its worker holds the prompt from its send on. So a second
/// request of the prompt is charged as cached, and passes an uncached
/// budget that two whole bodies do not fit. An end corrects each input
/// budget by what its decision charged: one that states the estimate's own
/// count moves nothing, and one whose worker read nothing from its cache
/// moves the part from the cached budget to the uncached one.
#[test]
fn a_decision_charges_its_holders_part_as_cached_and_its_end_corrects_by_it() {
    // 6,000 uncached tokens a minute: one whole body, and no second.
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

/// A limit under `count-only` that states a part of the input refuses nothing.
/// A request that it has no room for is placed, and its host reads the
/// amount in the cell it lends ([`PlaceRequest::would_refuse_kept`]): the
/// charge inside the decision tells it, as the step ahead of one does.
#[test]
fn a_counted_limit_of_a_kind_tells_the_host_the_amount_it_lacks() {
    // 6,000 uncached tokens a minute, counted alone: one whole body, and
    // no second.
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
    // Another prompt has no holder: its whole body is charged as uncached.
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

/// Without a cached prefix the whole body exceeds the remaining uncached budget.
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

/// Until a first count of hosts a limit under `share: auto` keeps every
/// request out, whatever it asks. Such a request still takes its
/// estimate, so its refusal reads what it truly asks of each kind. A
/// worker holds the first prompt whole: its request asks nothing of the
/// uncached budget and is told one second, though its whole body is over
/// that budget's amount. Nobody holds the second prompt: its whole body is
/// uncached, and no retry helps. With a count the first one passes.
#[test]
fn a_request_kept_out_until_a_first_count_takes_its_estimate() {
    let stating_hosts = |number: u64, limits: Option<Value>| {
        let mut document = stock("cache_aware");
        if let Some(limits) = limits {
            document = limiting(document, limits);
        }
        document.generation = number;
        let catalog = StageRegistry::builtin()
            .stating_priorities()
            .holding_requests()
            .stating_hosts();
        let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
        applied.expect("the document validates")
    };
    // No admission yet: the prompt's first request is sent, and its worker
    // holds the prompt from there on.
    let (engine, _tree) = lending(stating_hosts(1, None));
    let engine: &'static InProcess = Box::leak(Box::new(engine));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (seen, other) = (prompt(0), prompt(1_000_000));
    let (held, fresh) = (Entry::of(&seen), Entry::of(&other));
    let first = engine.place(&stating(0, None, &members, &held));
    let mut first = first.expect("no limit yet");
    first.sent(Side::Single);

    // 1,000 uncached tokens a minute: under a quarter of one body.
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

/// A cached budget's refusal stands ahead of the hold: the request takes no
/// ticket, books nothing, is counted by no load limit, and takes no pick.
/// Its worker holds its whole prompt, which is over the cached budget's
/// whole amount: no retry helps.
#[test]
fn a_cached_budgets_refusal_takes_no_ticket_and_no_pick() {
    // A thousand cached tokens a minute: no prompt of these cases fits.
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
    // A request of a band that is not held. Nobody holds its prompt yet,
    // so it asks nothing of the cached budget.
    let first = engine.place(&stating(0, None, &members, &entry));
    let mut first = first.expect("nothing is asked of the cached budget");
    first.sent(Side::Single);
    let (secs, amount) = refused(engine, &stating(-100, None, &members, &entry));
    assert_eq!((secs, amount), (0, Some(LimitAmount::CachedTokens)));
    assert_eq!(counted(engine, AdmissionResult::Passed), 0, "no step");
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no ticket");
    assert_eq!(held(engine).1, 0, "nothing booked");
}

/// The engine behind a request that took a ticket while each worker stood
/// over its mark, with the ticket and the three requests that keep the
/// workers there. One request of a band that is not held was sent its
/// prompt and has ended, so its worker holds the prompt. The held request
/// of that prompt was charged where it took its ticket, inside its first
/// decision and by its estimate: its whole body as cached.
fn held_under_a_full_load_limit(
    members: &PublishedList,
    entry: &Entry<'_>,
) -> (&'static InProcess, Ticket, Vec<Placement<'static>>) {
    // Each worker has room at one send and closes at two.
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
    // One bodyless pick beside the warm send and two on the other worker
    // bring each to two, past its mark of 1.5.
    let mut fitted = Vec::new();
    for worker in members.workers().iter() {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        let bare = PlaceRequest {
            admits: Some(&admits),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        };
        let sent = usize::from(Arc::ptr_eq(worker, &holder));
        for _ in sent..2 {
            let placed = engine.place(&bare).expect("room on the requested worker");
            assert!(Arc::ptr_eq(&placed.worker, worker));
            fitted.push(placed.kept());
        }
    }
    assert_eq!(held(engine), (vec![4.0], 3), "one send and three picks");
    let waits = engine
        .place(&stating(-100, None, members, entry))
        .map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    stand(engine, whole, whole);
    // One warm request, three bodyless requests and the ticket's request.
    assert_eq!(charged(engine), 5, "charged where it took its ticket");
    (engine, ticket, fitted)
}

/// A held request is charged once across its hold: where it takes its
/// ticket, inside its first decision and by its estimate. Its turn's
/// decision charges nothing. The ticket keeps the part that was charged
/// as cached, so the end of the turn corrects each input budget by what
/// the first decision charged: its worker's count is the estimate itself
/// here, and the end moves neither budget.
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
    // The five charges include the ticket. The warm send cost 4,096
    // uncached tokens and the ticket cost 4,096 cached tokens.
    assert_eq!(charged(engine), 5, "a ticket's turn charges nothing");
    stand(engine, whole, whole);
    assert_eq!(words(engine), 1, "the word made again");
    placed.sent(Side::Single);
    placed.ended(Side::Single, good(PROMPT));
    assert_eq!(words(engine), 0);
    stand(engine, whole, whole);
}

/// A ticket's turn takes the part that its ticket kept whatever its
/// profile reads. A spec pushed while the ticket stands turned keeps the
/// admission and its limits, so the limit's counter crosses it, and names a
/// profile that reads no holder of a prompt. The turn's decision charges
/// nothing, as ever, and its end still corrects each input budget by what
/// the first decision charged: its worker's count is the estimate itself
/// here, and the end moves neither budget.
///
/// Asked behind the profile's word, the ticket's part was dropped under
/// such a profile, and that end charged the cached input a second time.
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

/// A hold that ends with no turn keeps its charge, as every charge is
/// kept: the request was charged where it took its ticket, its host gives
/// the ticket up, and no budget is given anything back. No word of the
/// charge is kept. The request that follows is a new arrival, and is
/// charged its own part.
#[test]
fn a_hold_that_ends_with_no_turn_keeps_its_charge() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry::of(&tokens);
    let (engine, ticket, fitted) = held_under_a_full_load_limit(&members, &entry);
    let whole = f64::from(PROMPT);

    assert_eq!(words(engine), 3, "one for each bodyless pick");
    engine.give_up(ticket, ReleaseReason::ClientGone);
    stand(engine, whole, whole);
    assert_eq!(words(engine), 3, "a ticket leaves no word");
    drop(fitted);
    engine.sweep(Instant::now());
    let again = engine.place(&stating(-100, None, &members, &entry));
    let again = again.expect("room on the load limit");
    // The sixth charge adds 4,096 to the ticket's 4,096 cached tokens.
    assert_eq!(charged(engine), 6, "a new arrival");
    stand(engine, whole, 2.0 * whole);
    drop(again);
}

/// A placing call that decides again charges its request once, at its
/// first ask, inside that decision: here by an estimate, its whole body as
/// cached, since a worker of the list holds the prompt. That worker cannot
/// be sent to, and the call gives the pick up. The estimate was confirmed
/// by no count, and a later ask is handed no word of it: it moves to the
/// uncached budget there. So the later ask settles as under any limit of
/// tokens, against a whole body charged as uncached: its end gives back
/// and takes by the worker's counts. A decision names four workers, and a
/// call makes three.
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
    // Its worker read 2,000 tokens of the prompt from a cache.
    placed.ended(Side::Single, good(2_000));
    assert_eq!(words(engine), 0, "the end took the word");
    stand(engine, 2.0 * whole - 2_000.0, 2_000.0);
}

/// An end that failed states no count, and its request keeps its charge.
/// The part that its decision charged as cached was an estimate, and the
/// request's retry is handed no word of it: at that end the part moves to
/// the uncached budget, and the charge stands as with no estimate. The
/// retry charges nothing. It lands on a worker that holds nothing of the
/// prompt, and its end moves no budget: the tokens that it read were
/// charged as uncached. A request that is given up moves its estimate the
/// same way.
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

/// A decision that reaches no naming charges its request's whole body as
/// uncached, behind it: a demand that no worker meets declines the request
/// ahead of its rows, though a worker holds its prompt. The same request
/// with no demand is named, and charged its holder's part as cached.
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

/// A request whose profile names no holders is charged its whole body as
/// uncached under the same limits, and so is a pair: neither takes an
/// estimate.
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

/// A limit that states no part of the input charges a request's whole body as
/// it did, though a worker holds its prompt: a limit of tokens with no kind,
/// and one that states the output's budget alone, which asks the whole
/// body of the uncached input and nothing of the cached one.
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
            // The second request's own ask of each part of the input: no budget
            // is stated for either, so nothing of an earlier ask stands.
            assert_eq!(inputs(engine), [whole, 0.0], "no part as cached");
        }
        drop((first, second));
    }
}

/// A request that an arrival puts out ahead of its first byte keeps the
/// split of its estimate at a good end that states no count, as any
/// request does: that end moves nothing. A worker holds the prompt, so
/// the request's whole body was charged as cached. Two hosts go on from
/// that end.
///
/// - One keeps the answer, and lets its wait go unasked: both input
///   budgets stand as the decision charged them.
/// - One runs the request again. The ticket of its put-back keeps the part
///   that was charged as cached, and the second run's end corrects each
///   input budget by it: its worker read the whole prompt from its cache,
///   so that end moves nothing either.
///
/// Ended untrued at that first end, the request moved its estimate to the
/// uncached budget, though its host kept the answer.
#[tokio::test]
async fn a_put_out_requests_end_with_no_count_keeps_its_estimates_split() {
    for runs_again in [false, true] {
        // Each worker closes at two requests.
        let load_limits =
            json!({ "single": [{ "limit": 1.5, "metrics": [{ "name": "sent.requests" }] }] });
        let document = putting_out(holding(stock("cache_aware"), 1, load_limits, 8));
        let engine = lent(&limited_by(document, &by_kind(12_000)));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let tokens = prompt(0);
        let entry = Entry::of(&tokens);
        let whole = f64::from(PROMPT);
        // A request of a band that no queue holds is sent the prompt and
        // ends: its worker holds the prompt, and its send stands on the
        // load limit.
        let warm = engine.place(&stating(0, None, &members, &entry));
        let mut warm = warm.expect("a placement");
        let holder = Arc::clone(&warm.worker);
        warm.sent(Side::Single);
        warm.ended(Side::Single, good(0));
        drop(warm);
        stand(engine, whole, 0.0);

        // Fill the other worker and leave one place beside the warm send.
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

        // The worker's answer ends good and states no count.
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
        drop((stays, out));
    }
}
