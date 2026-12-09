//! The cases of an encode request's true-up under a served controller. A
//! request with an item to encode is its pair's one request. A limit of
//! tokens charges it once, where its controller decides it, and the word of
//! the charge stands under its pair's lease from the filing on. Between its
//! decision and its filing the word waits with the thread that decides the
//! frame, as a pair's does. The good end of the pair's decode settles the
//! limits: that side states the request's tokens. The prefill's last word
//! ends the word of a request whose decode never went, and the request
//! keeps its charge.
//!
//! Each case decides an encode request's frame, files its pick as its
//! pair's and says the words of that lease a side at a time, as a deciding
//! thread and a gateway's session do.

use super::{
    pair::{band_counts, side_ended, side_sent},
    *,
};
use crate::{engine::decision::DECODE_LATER, service::controller::frame_decision::decide_encode};

/// A store under `spec` of the encode plan as a controller's store applies
/// it, with one encoder and `each` prefills and decodes of [`ENCODED`].
fn encode_bed_of(spec: &PolicySpec, each: u8) -> Bed {
    let store = store_serving(spec);
    let objects = holder(&store);
    member_of(&store, &objects, ENCODED, "e0", Role::Encode, PUSHING);
    for n in 0..each {
        for (side, role) in [("p", Role::Prefill), ("d", Role::Decode)] {
            let name = format!("{side}{n}");
            member_of(&store, &objects, ENCODED, &name, role, PUSHING);
        }
    }
    (store, objects)
}

/// [`encode_bed_of`] the encode plan's spec of generation 1 whose admission
/// holds no request and states `limits`, with two workers a side.
pub(super) fn encode_bed(limits: &Value) -> Bed {
    encode_bed_of(&encoding(1, limits), 2)
}

/// The `n`th encode request's frame of `size` tokens, which carries `keys`
/// items and sends its decode `later` where the case says so.
pub(super) fn encode_asking(n: u8, keys: u64, size: u32, later: bool) -> proto::DecideRequest {
    let mut frame = sized(frame_of(ENCODED, n, keys, WireModes::NONE, None), size, 0);
    frame.decode_later = later;
    frame
}

/// What the pair's filing answers an encode request's frame.
pub(super) type Filed = Result<Option<(Lease, Option<Lease>)>, LeaseRefused>;

/// An encode request's `frame` decided and filed under `term`, as a
/// deciding thread does both under one load of the world: the decision,
/// `between`, then what the pair's filing answers.
pub(super) fn asked_encode(
    (store, objects): &Bed,
    frame: proto::DecideRequest,
    term: u64,
    between: &dyn Fn(),
) -> (Decision, Filed) {
    let request = Checked::new(frame).expect("a frame the record holds");
    assert!(request.carries_items(), "an encode request's frame");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let decided = decide_encode(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        between();
        let filed = issue_pair(store, world, &taken, term, &decision, booked);
        (decision, filed)
    })
}

/// [`asked_encode`] for a frame that is answered a pick under term 1: the
/// prefill side's lease, and the decode side's where it was issued with
/// its prefill.
pub(super) fn filed_encode(bed: &Bed, frame: proto::DecideRequest) -> (Lease, Option<Lease>) {
    let (decision, filed) = asked_encode(bed, frame, 1, &|| ());
    let filed = filed.expect("the store's own term");
    filed.unwrap_or_else(|| panic!("no pick: {decision:?}"))
}

/// An encode request is charged once and trued up once, at the end of its
/// pair's decode: that side states the request's tokens. The word of the
/// charge stands under the pair's lease from the filing on, through both
/// dispatches and the prefill's end, which states no token of the request.
/// A request that carries no item is its pair alone, and is trued up the
/// same.
#[test]
fn an_encode_request_is_trued_up_at_its_decodes_end_and_never_at_its_prefills() {
    for keys in [1, 0] {
        let bed = encode_bed(&sixty());
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let (prefill, decode) = filed_encode(&bed, encode_asking(1, keys, 40, false));
        let decode = decode.expect("issued with its prefill");
        let (charged, at_filing) = stands(store);
        side_sent(store, &hand, &prefill, proto::Side::Prefill);
        side_sent(store, &hand, &prefill, proto::Side::Decode);

        let ended = (&prefill, proto::Side::Prefill);
        side_ended(store, &hand, ended, prefill.booked, (10, 0));
        let (at_prefill, kept_past_it) = stands(store);
        // A prompt of ten tokens and an answer of five: 25 under the charge.
        let ended = (&prefill, proto::Side::Decode);
        side_ended(store, &hand, ended, decode.booked, (10, 5));
        let (trued, at_end) = stands(store);

        about(charged, 40.0);
        about(at_prefill, 40.0);
        about(trued, 15.0);
        assert_eq!(
            [at_filing, kept_past_it, at_end],
            [1, 1, 0],
            "{keys} items: one word a request, to its decode's end"
        );
    }
}

/// An encode request whose decode never went ends untrued at its prefill's
/// last word, and keeps its charge. A decode that the request sends later
/// stands chosen at the filing, and the prefill's end takes the word.
#[test]
fn an_encode_request_whose_decode_never_went_keeps_its_charge() {
    let bed = encode_bed(&sixty());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (prefill, decode) = filed_encode(&bed, encode_asking(1, 1, 40, true));
    assert_eq!(decode, None, "the decode stands chosen");
    assert_eq!(kept(store), 1, "the word stands under the pair's lease");
    side_sent(store, &hand, &prefill, proto::Side::Prefill);
    let ended = (&prefill, proto::Side::Prefill);
    side_ended(store, &hand, ended, prefill.booked, (10, 5));
    let (spent, kept) = stands(store);
    about(spent, 40.0);
    assert_eq!(kept, 0, "the prefill's end takes the word untrued");
}

/// A later decode that a decode call issues settles at that decode's end:
/// the word waits behind the call for the pair's next word. The call's
/// frame carries no item, names the request's lease and is charged nothing.
#[test]
fn an_encode_requests_decode_that_a_call_issues_settles_at_its_end() {
    let bed = encode_bed(&sixty());
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);
    let (prefill, decode) = filed_encode(&bed, encode_asking(1, 1, 25, true));
    assert_eq!(decode, None, "the decode stands chosen");
    side_sent(store, &hand, &prefill, proto::Side::Prefill);
    let mut call = frame_of(ENCODED, 2, 0, WireModes::NONE, None);
    (call.encode, call.decode_of) = (None, Some(prefill.id.0));
    let (_, issued) = leased_call(store, objects, call, Instant::now());
    let (side, _) = issued.expect("the call issues the side");
    assert_eq!(kept(store), 1, "behind the call");

    side_sent(store, &hand, &prefill, proto::Side::Decode);
    // A prompt of ten tokens and an answer of five: ten under the charge.
    let ended = (&prefill, proto::Side::Decode);
    side_ended(store, &hand, ended, side.booked, (10, 5));
    let (trued, kept_past_it) = stands(store);
    about(trued, 15.0);
    assert_eq!(kept_past_it, 0, "the decode's end takes the word");
}

/// An encode request's pick that is filed no lease keeps no word of its
/// charge. The decision leaves the word with its thread, and the engine
/// keeps none under a key. The store refuses a lease under a term above
/// its own: the filing takes the word all the same, and the charge stands
/// as the frame stated it.
#[test]
fn an_encode_requests_pick_that_is_filed_no_lease_keeps_no_word() {
    let bed = encode_bed(&sixty());
    let store = &bed.0;
    let ahead = Cell::new(0);
    // Behind the decision no word stands under a key: it waits with this
    // thread.
    let frame = encode_asking(1, 1, 40, false);
    let (decision, refused) = asked_encode(&bed, frame, 9, &|| ahead.set(kept(store)));
    assert!(!pairs_of(&decision).is_empty(), "no pick: {decision:?}");
    assert!(
        matches!(refused, Err(LeaseRefused::TermAhead { .. })),
        "{refused:?}"
    );
    let (spent, behind) = stands(store);
    about(spent, 40.0);
    assert_eq!([ahead.get(), behind], [0, 0], "no word waits under a key");
    let waits = take_unfiled();
    assert!(!waits.any(), "the refused filing took the word: {waits:?}");
}

/// An encode request that its decision declines ahead of its pass is
/// charged nothing, as its admission is asked nothing of it. The frame
/// here states the later decode and holds its decode to the workers that
/// take images: the limits' step that keeps the word of a charge makes the
/// decision's own test, and no limit counts the request.
#[test]
fn an_encode_request_that_its_decision_declines_ahead_is_charged_nothing() {
    let bed = encode_bed(&sixty());
    let store = &bed.0;
    let mut frame = encode_asking(1, 1, 40, true);
    let items = frame.encode.as_mut().expect("the frame's items");
    items.decode_images = true;
    let (decision, filed) = asked_encode(&bed, frame, 1, &|| ());
    let stage = shed_of(&decision).map(|(_, stage)| stage);
    assert_eq!(stage, Some(DECODE_LATER), "{decision:?}");
    assert!(matches!(filed, Ok(None)), "a decline files no lease");
    let (spent, words) = stands(store);
    about(spent, 0.0);
    assert_eq!(words, 0, "a declined request keeps no word");
    assert!(!take_unfiled().any(), "and none waits with its thread");
}

/// The encode plan's spec of generation 1 whose `epd` binding names the
/// one admission `admission`.
fn encodes_admitting(admission: &Value) -> PolicySpec {
    let sides = json!({ "encode": "p", "prefill": "p", "decode": "p" });
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "max_report_age_ms": 60000 },
        "profiles": { "p": { "pick": "random" } },
        "admissions": { "batch": admission },
        "bindings": [{ "plan": "epd", "admission": "batch", "profile": sides }]
    });
    serde_json::from_value(written).expect("a well-formed document")
}

/// [`encodes_admitting`] an admission that holds band 0 under `enforce` on
/// one load limit a side of the pair, of one send a worker, and states the
/// rate limit of [`sixty`].
fn holding_encodes() -> PolicySpec {
    encodes_admitting(&json!({
        "load_limits": [
            { "pool": "prefill", "used": { "sent.requests": 1.0 }, "capacity_per_worker": 1.0 },
            { "pool": "decode", "used": { "sent.requests": 1.0 }, "capacity_per_worker": 1.0 }
        ],
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": { "min": 0, "max": 0 }, "size": 2, "timeout_ms": 60000 }],
        },
        "rate_limits": sixty()
    }))
}

/// The frame of the encode request `n` with one item, of `size` tokens,
/// which states `ticket` and says that its host holds requests.
fn held_encode(n: u8, size: u32, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = encode_asking(n, 1, size, false);
    frame.ticket = ticket;
    frame.holds_requests = true;
    frame
}

/// A held encode request that takes a ticket was charged there, and its
/// wait keeps no word. The ticket's turn charges nothing and takes the
/// word made again, from the size the frame states at its turn. The turn's
/// filing keeps that word under the pair's lease, where the request's
/// booking stands too, and the good end of the decode trues the limit up:
/// the spec that issued the ticket charged the request.
#[test]
fn a_held_encode_requests_turn_keeps_the_word_made_again_under_its_lease() {
    let bed = encode_bed_of(&holding_encodes(), 1);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    // A request of no size fills each side's line, and a request of forty
    // tokens takes a ticket.
    let (fitted, _) = filed_encode(&bed, held_encode(1, 0, None));
    let ahead = kept(store);
    let (waits, _) = asked_encode(&bed, held_encode(2, 40, None), 1, &|| ());
    let Decision::Queue(queue) = &waits else {
        panic!("the load limit is full: {waits:?}");
    };
    let (charged, waiting) = stands(store);
    say_given_up(store, &hand, &fitted);
    // Time is no event of a line: the controller's tick wakes the order.
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    let turn = held_encode(2, 40, Some(queue.ticket));
    let (prefill, decode) = filed_encode(&bed, turn);
    let decode = decode.expect("issued with its prefill");
    let (at_turn, at_filing) = stands(store);
    side_sent(store, &hand, &prefill, proto::Side::Prefill);
    side_sent(store, &hand, &prefill, proto::Side::Decode);
    // A prompt of ten tokens and an answer of five: 25 under the charge.
    let ended = (&prefill, proto::Side::Decode);
    side_ended(store, &hand, ended, decode.booked, (10, 5));
    let (spent, at_end) = stands(store);

    about(charged, 40.0);
    about(at_turn, 40.0);
    about(spent, 15.0);
    assert_eq!(waiting, ahead, "a ticket's wait keeps no word");
    assert_eq!(
        [at_filing, at_end],
        [1, 0],
        "the turn's word, which the decode's end takes"
    );
}

/// An encode request that a limit of tokens charges is judged as any
/// encode request is. The road that keeps the word of its charge asks its
/// admission's judge once behind the limits' step, by its asker's word.
/// The load limit here holds band 0 under `count-only`: it counts the
/// request `passed`, and the request is placed with its word kept.
#[test]
fn a_charged_encode_request_is_judged_once_behind_its_charge() {
    let admission = json!({
        "load_limits": [{ "pool": "prefill", "used": { "sent.requests": 1.0 }, "capacity_per_worker": 4.0 }],
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": { "min": 0, "max": 0 }, "size": 8, "timeout_ms": 1000 }],
        },
        "rate_limits": sixty()
    });
    let bed = encode_bed_of(&encodes_admitting(&admission), 2);
    let (decision, filed) = asked_encode(&bed, encode_asking(1, 1, 40, false), 1, &|| ());
    assert!(matches!(filed, Ok(Some(_))), "no pick: {decision:?}");
    assert_eq!(band_counts(&bed.0), [1, 0], "the judge counted it once");
    let (spent, words) = stands(&bed.0);
    about(spent, 40.0);
    assert_eq!(words, 1, "and its word is kept under its lease");
}

/// Two encode requests that state one seed, of two models, are decided on
/// two threads ahead of either filing, and are filed in the other order.
/// No word stands under a key between the decisions and the filings: each
/// waits with its own thread. So each filing keeps its own request's word
/// under its own pair's lease, and the good end of each decode trues up
/// its own tenant's counter by its own request's counts.
#[test]
fn two_encode_requests_of_one_seed_filed_crossed_each_true_up_their_own_tenant() {
    let limits = json!([{ "tokens_per_minute": 60 }]);
    let bed = encode_bed(&limits);
    let (store, objects) = (&bed.0, &bed.1);
    for (name, role) in [
        ("f0", Role::Encode),
        ("q0", Role::Prefill),
        ("g0", Role::Decode),
    ] {
        member_of(store, objects, SECOND, name, role, PUSHING);
    }
    // One deciding thread's turn with an encode request's frame of the id
    // and the seed 7: its decision, `between`, then its filing. The answer
    // is the prefill side's lease and the worker of its decode.
    let turn = |model: &str, size: u32, tenant: &str, between: &dyn Fn()| {
        let frame = sized(frame_of(model, 7, 1, WireModes::NONE, None), size, 0);
        let (decision, filed) = asked_encode(&bed, of_tenant(frame, tenant), 1, between);
        let filed = filed.expect("the store's own term");
        let (prefill, decode) = filed.unwrap_or_else(|| panic!("no pick: {decision:?}"));
        (prefill, decode.expect("issued with its prefill").booked)
    };
    // The first thread decides forty tokens of `acme` and waits. This
    // thread then decides and files twenty of `zeta`, of the same seed and
    // the second model, and the first files behind it.
    let (decided, deciding) = mpsc::channel::<()>();
    let (file, filing) = mpsc::channel::<()>();
    let wait = Duration::from_secs(30);
    let ahead = Cell::new(0);
    let (ours, theirs) = thread::scope(|scope| {
        let turn = &turn;
        let first = scope.spawn(move || {
            turn(ENCODED, 40, "acme", &|| {
                decided.send(()).expect("the case's thread listens");
                filing.recv_timeout(wait).expect("the case's thread filed");
            })
        });
        deciding
            .recv_timeout(wait)
            .expect("the first thread decided");
        let theirs = turn(SECOND, 20, "zeta", &|| ahead.set(kept(store)));
        file.send(()).expect("the first thread waits");
        (first.join().expect("the first thread files"), theirs)
    });
    let ahead = ahead.get();
    let spent = |tenant: &str| spent_of(store, fingerprint(tenant.as_bytes()));
    let both = kept(store);
    let hand = open(store, GATEWAY);
    for (lease, _) in [&ours, &theirs] {
        side_sent(store, &hand, lease, proto::Side::Prefill);
        side_sent(store, &hand, lease, proto::Side::Decode);
    }
    // The decode of `zeta` ends well, a prompt of five tokens and no
    // answer: fifteen under its charge, and nothing of the charge of
    // `acme`.
    let (lease, decode) = &theirs;
    side_ended(store, &hand, (lease, proto::Side::Decode), *decode, (5, 0));
    let one = kept(store);
    about(spent("zeta"), 5.0);
    about(spent("acme"), 40.0);
    // The decode of `acme` ends well, a prompt of ten tokens and an answer
    // of five: 25 under its charge.
    let (lease, decode) = &ours;
    side_ended(store, &hand, (lease, proto::Side::Decode), *decode, (10, 5));
    about(spent("acme"), 15.0);
    about(spent("zeta"), 5.0);
    assert_eq!(
        [ahead, both, one, kept(store)],
        [0, 2, 1, 0],
        "no word under the seed, and a word a lease"
    );
}

/// The prefill's end leaves the output count alone. The decodes' ends
/// spend the budget, and the next request reads an output refusal.
#[test]
fn an_encode_requests_decode_charges_the_output_budget_at_its_end() {
    let bed = encode_bed(&output());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    // The `n`th encode request, of one item and sixty tokens, decided and
    // filed, and both its sides said sent: its prefill side's lease and
    // its decode's worker.
    let out = |n: u8| {
        let (prefill, decode) = filed_encode(&bed, encode_asking(n, 1, 60, false));
        let decode = decode.expect("issued with its prefill").booked;
        side_sent(store, &hand, &prefill, proto::Side::Prefill);
        side_sent(store, &hand, &prefill, proto::Side::Decode);
        (prefill, decode)
    };
    // The amount that refuses the `n`th encode request, of `size` tokens.
    let lacks = |n: u8, size: u32| {
        let (decision, filed) = asked_encode(&bed, encode_asking(n, 1, size, false), 1, &|| ());
        assert!(matches!(filed, Ok(None)), "a refusal files no lease");
        lacking(&decision)
    };
    let (first, decode) = out(1);
    let ended = (&first, proto::Side::Prefill);
    side_ended(store, &hand, ended, first.booked, (60, 100));
    told_once(store, 1, 0, 0);
    side_ended(store, &hand, (&first, proto::Side::Decode), decode, (60, 5));
    let (second, decode) = out(2);
    side_ended(
        store,
        &hand,
        (&second, proto::Side::Decode),
        decode,
        (60, 100),
    );
    assert_eq!(lacks(3, 1), Some(LimitAmount::OutputTokens));
    assert_eq!(kept(store), 0, "each decode's end took its request's word");
    told_once(store, 2, 1, 105);
}
