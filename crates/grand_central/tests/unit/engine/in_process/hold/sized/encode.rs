//! For held priorities with a prefill profile that reads holders, admission sizes encode
//! requests like pairs during the decision, with or without an item. `sent.uncached_tokens`
//! counts the prefill estimate and the whole decode prompt. It excludes encoder sends,
//! so encoder limits do not read this metric.

use super::*;
use crate::{
    engine::{
        decision::BINDING,
        framework::{EncodeItems, EncodePlaced},
        EncodeLists, EncoderFacts,
    },
    store::EncodeHandoff,
};

/// One item, under a key its host holds as a fingerprint.
const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

/// The encoder shares both prefills' class and uses no push.
const PLAIN: EncoderFacts = EncoderFacts {
    class: 1,
    handoff: EncodeHandoff::Rendezvous,
    references: false,
};

fn item() -> EncodeItems<'static> {
    EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    }
}

/// Only the prefill profile reads who holds the prompt.
fn encode_presets() -> PolicySpec {
    let side = "round_robin";
    PolicySpec::epd_presets(side, "cache_aware", side).expect("the encode presets")
}

struct Three {
    sides: Sides,
    encoders: PublishedList,
}

impl Three {
    fn new() -> Self {
        Self {
            sides: Sides::two(),
            encoders: PublishedList::new(pool(1)),
        }
    }

    /// [`Self::new`] with one prefill that is ready ([`Sides::one_prefill`]).
    fn one_prefill() -> Self {
        Self {
            sides: Sides::one_prefill(),
            encoders: PublishedList::new(pool(1)),
        }
    }

    fn lists(&self) -> EncodeLists<'_> {
        EncodeLists {
            pair: self.sides.lists(),
            encoders: self.encoders.lent(),
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: &[PLAIN],
            prefill_classes: &[1, 1],
            prepared_input: false,
        }
    }
}

fn encoding<'a>(
    priority: i32,
    ticket: Option<Ticket>,
    three: &'a Three,
    entry: &'a Entry<'a>,
    encode: Option<EncodeItems<'a>>,
) -> PlaceRequest<'a> {
    PlaceRequest {
        prompt: Prompt {
            tokens: Some(entry.0),
            entry: Some(entry),
            ..Prompt::NONE
        },
        encode,
        ..request(priority, 0, ticket, WorkerLists::Encode(three.lists()))
    }
}

/// With a hash boundary at every block, a held priority books the floor on a full prefill
/// hit in the sent-prefix record. At the sole ready prefill's limit, a ticket records no
/// prefix and books no part. The turn holds no part until the pick applies the issue estimate.
async fn encode_told(encode: Option<EncodeItems<'static>>) {
    let engine = kept(InProcess::new(pair_sized(keyed_by_block(encode_presets()))));
    let three = Three::one_prefill();
    let prefills = Arc::clone(three.sides.published[0].workers());
    let stored = |tokens: &[u32]| -> u32 {
        let held = recorded_at(engine, &prefills, tokens, Phase::Prefill);
        held.iter().sum()
    };
    let place = |priority: i32, ticket: Option<Ticket>, tokens: &[u32]| {
        let entry = Entry(tokens);
        let placed = engine.place(&encoding(priority, ticket, &three, &entry, encode));
        placed.map(Placement::kept)
    };
    let items = usize::from(encode.is_some());
    let whole = f64::from(PROMPT);
    let (seen, other, unseen) = (prompt(0), prompt(1_000_000), prompt(2_000_000));

    let mut first = place(0, None, &seen).expect("a placement");
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![whole, whole], 0), "a miss counts whole");

    let mut again = place(-100, None, &seen).expect("room");
    let stated = again.overlap;
    assert!(stated.of != 0 && stated.blocks == stated.of, "{stated:?}");
    assert_eq!(again.encoders.workers().len(), items, "an encoder an item");
    assert_eq!(
        held(engine),
        (vec![whole + FLOOR, 2.0 * whole], 1),
        "its estimate on the prefills, its whole prompt on the decodes"
    );
    let booked = place(-100, None, &other).expect("room");
    let full = 2.0 * whole + FLOOR;
    assert_eq!(
        held(engine),
        (vec![full, 3.0 * whole], 2),
        "nobody holds this one"
    );
    assert_eq!(loads(engine), [full], "the one prefill that is counted");
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);

    let before = stored(&unseen);
    let waits = place(-100, None, &unseen).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the prefill stands at its limit: {waits:?}");
    };
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
    assert_eq!(stored(&unseen), before, "a ticket stores nothing");
    assert_eq!(
        held(engine),
        (vec![full, 3.0 * whole], 2),
        "and books nothing"
    );

    again.sent(Side::Prefill);
    assert_eq!(
        held(engine),
        (vec![full, 3.0 * whole], 1),
        "the prefill's send counts its part"
    );
    again.sent(Side::Decode);
    assert_eq!(
        held(engine),
        (vec![full, 3.0 * whole], 1),
        "the decode's send counts whole"
    );

    drop(booked);
    assert_eq!(
        held(engine),
        (vec![whole + FLOOR, 3.0 * whole], 0),
        "no word takes a counted decode back"
    );
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(
        (held(engine).0[0], stood(engine).1),
        (whole + FLOOR, 2),
        "the turn is out on both sides, and no prefill holds its part yet"
    );
    let mut turned = place(-100, Some(ticket), &unseen).expect("its turn came");
    assert_eq!(turned.overlap.blocks, 0, "nobody held its prompt");
    assert_eq!(turned.encoders.workers().len(), items, "an encoder an item");
    assert_eq!(
        (held(engine).0[0], stood(engine).1),
        (full, 0),
        "the pick ended the turn, and put on the part of its issue"
    );
    turned.sent(Side::Prefill);
    assert_eq!(held(engine).0[0], full, "the send counts that part");
    assert_ne!(stored(&unseen), before, "a placed request is kept");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        2,
        "a turn is the ticket's"
    );
}

#[tokio::test]
async fn an_encode_request_books_what_its_prefills_holder_leaves() {
    encode_told(Some(item())).await;
    encode_told(None).await;
}

/// When the prefill profile reads no holder, sizing uses the whole prompt before the
/// decision. The pick reports no overlap and the send counts the whole prompt.
#[test]
fn an_encode_request_whose_prefill_profile_reads_no_holder_is_sized_whole() {
    let side = "round_robin";
    let presets = PolicySpec::epd_presets(side, side, side).expect("presets");
    let engine = kept(InProcess::new(pair_sized(presets)));
    let three = Three::new();
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let whole = f64::from(PROMPT);
    let place = |priority: i32| {
        let placed = engine.place(&encoding(priority, None, &three, &entry, Some(item())));
        placed.map(Placement::kept)
    };

    let mut first = place(0).expect("a placement");
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![whole, whole], 0));
    let mut again = place(-100).expect("room");
    assert_eq!(again.overlap.of, 0, "no holding is stated");
    assert_eq!(held(engine), (vec![2.0 * whole, 2.0 * whole], 1), "whole");
    again.sent(Side::Prefill);
    assert_eq!(held(engine), (vec![2.0 * whole, 2.0 * whole], 0), "whole");
    assert_eq!(counted(engine, AdmissionResult::Passed), 1);
}

#[test]
fn an_encode_request_counts_at_its_estimate_under_count_only_as_under_enforce() {
    let presets = || keyed_by_block(encode_presets());
    let limits = || pair_limits_of(TRACED);
    let enforced = hosted(&holding(presets(), 1, limits(), 8));
    let logged = log_hosted(&logging(presets(), 1, limits(), 1.0));
    let whole = f64::from(PROMPT);
    for (engine, over) in [
        (enforced, AdmissionResult::Held),
        (logged, AdmissionResult::WouldHold),
    ] {
        let three = Three::one_prefill();
        let place = |priority: i32, tokens: &[u32]| {
            let entry = Entry(tokens);
            let asked = encoding(priority, None, &three, &entry, Some(item()));
            engine.place(&asked).map(Placement::kept)
        };
        let (seen, other, unseen) = (prompt(0), prompt(1_000_000), prompt(2_000_000));
        let mut sent = Vec::new();
        for (priority, tokens) in [(0, &seen), (-100, &other), (-100, &seen)] {
            let mut request = place(priority, tokens).expect("room");
            request.sent(Side::Prefill);
            sent.push(request);
        }
        assert_eq!(held(engine).0[0], 2.0 * whole + FLOOR, "{over:?}");
        assert_eq!(counted(engine, AdmissionResult::Passed), 2, "{over:?}");

        let mut fits = place(-100, &seen).expect("the prefill has room");
        assert_eq!(counted(engine, AdmissionResult::Passed), 3, "{over:?}");
        fits.sent(Side::Prefill);
        assert_eq!(held(engine).0[0], f64::from(TRACED), "{over:?}");

        let last = place(-100, &unseen).map(|_| ());
        assert_eq!(
            counted(engine, over),
            1,
            "{over:?}: the prefill has no room"
        );
        assert_eq!(counted(engine, AdmissionResult::Passed), 3, "{over:?}");
        match over {
            AdmissionResult::Held => assert!(matches!(last, Err(Unplaced::Held(_))), "{last:?}"),
            _ => assert!(last.is_ok(), "placed at once: {last:?}"),
        }
        drop((sent, fits));
    }
}

/// Use the held priority and one item through the lists' decision entry.
fn decided_by_the_lists(engine: &InProcess, three: &Three, tokens: &[u32]) -> (Decision, usize) {
    let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
    let mut request = stated();
    request.facts.phase = Phase::Prefill;
    request.facts.priority = -100;
    hashes.write_to(&mut request.facts);
    let mut placed = EncodePlaced::new();
    let lists = three.lists();
    let now = Instant::now();
    let decision = lists.decide(engine, None, now, &mut request, item(), &mut placed);
    (decision, placed.encoders().len())
}

#[test]
fn the_lists_own_decision_judges_an_encode_request_as_the_placing_call_does_under_count_only() {
    let (seen, unseen) = (prompt(0), prompt(1_000_000));
    let whole = f64::from(PROMPT);
    for (share, limit) in [(1.0, HOSTS_PART), (0.75, 2 * PROMPT)] {
        let presets = keyed_by_block(encode_presets());
        let engine = log_hosted(&logging(presets, 1, pair_limits_of(limit), share));
        let three = Three::one_prefill();
        let mut sent = Vec::new();
        let mut send = |priority: i32| {
            let entry = Entry(&seen);
            let asked = encoding(priority, None, &three, &entry, Some(item()));
            let placed = engine.place(&asked).map(Placement::kept);
            let mut request = placed.expect("the prefill has room");
            request.sent(Side::Prefill);
            sent.push(request);
        };
        send(0);
        send(-100);
        assert_eq!(
            loads(engine),
            [whole + FLOOR],
            "share {share}: a floor under this host's part"
        );
        let (before, passed) = (stood(engine), counted(engine, AdmissionResult::Passed));

        let decide = |tokens: &[u32]| {
            let (decision, encoders) = decided_by_the_lists(engine, &three, tokens);
            assert!(decision.pick().is_some(), "share {share}: {decision:?}");
            assert_eq!(encoders, 1, "share {share}: the item's encoder");
        };
        (0..3).for_each(|_| decide(&seen));
        assert_eq!(
            counted(engine, AdmissionResult::Passed),
            passed + 3,
            "share {share}: the prefill has room"
        );
        assert_eq!(
            stood(engine),
            before,
            "share {share}: nothing stays on the prefill, and no turn is out"
        );

        send(-100);
        decide(&seen);
        decide(&unseen);
        assert_eq!(
            counted(engine, AdmissionResult::WouldHold),
            2,
            "share {share}: the prefill has no room"
        );
        let passes = counted(engine, AdmissionResult::Passed);
        assert_eq!(passes, passed + 4, "share {share}: the one send more");
    }
}

/// The lists' entry issues no lease to end a booking, so `enforce` skips admission here
/// while still placing the item's encoder.
#[test]
fn the_lists_own_decision_takes_no_step_for_a_sized_encode_request_under_enforce() {
    let presets = keyed_by_block(encode_presets());
    let engine = hosted(&holding(presets, 1, pair_load_limits(), 8));
    let three = Three::new();
    let (decision, encoders) = decided_by_the_lists(engine, &three, &prompt(0));
    assert!(decision.pick().is_some(), "{decision:?}");
    assert_eq!(encoders, 1, "the item's encoder");
    assert_eq!(held(engine), (vec![0.0, 0.0], 0), "nothing is booked");
    let passed = counted(engine, AdmissionResult::Passed);
    assert_eq!(passed, 0, "and nothing is counted");
}

/// Under a token limit the pair's lease covers both the booking and the charge. The prefill
/// send ends the booking, but the charge word must survive until decode ends.
#[test]
fn a_charged_encode_request_books_its_estimate_and_keeps_its_word() {
    let presets = keyed_by_block(encode_presets());
    let engine = hosted(&charging(holding(presets, 1, pair_load_limits(), 8)));
    let three = Three::new();
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let place = |priority: i32| {
        let request = PlaceRequest {
            body_tokens: PROMPT,
            ..encoding(priority, None, &three, &entry, Some(item()))
        };
        engine.place(&request).map(Placement::kept).expect("room")
    };
    let whole = f64::from(PROMPT);

    // The unheld request seeds the prefill's record and keeps its charge until decode ends.
    let mut first = place(0);
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    assert_eq!((held(engine), words(engine)), ((vec![whole, whole], 0), 1));

    let mut again = place(-100);
    let sized = vec![whole + FLOOR, 2.0 * whole];
    assert_eq!(
        (held(engine), words(engine)),
        ((sized.clone(), 1), 2),
        "its estimate on the prefills, and its word"
    );
    again.sent(Side::Prefill);
    assert_eq!(
        (held(engine), words(engine)),
        ((sized, 0), 2),
        "the prefill's send ends the booking, and the word stands"
    );
    again.sent(Side::Decode);
    again.ended(Side::Prefill, good());
    assert_eq!(words(engine), 2, "the word waits for the decode's end");
    again.ended(Side::Decode, good());
    assert_eq!(words(engine), 1, "the decode's end takes the word");
}

/// Unheld priorities skip admission sizing. The pick still reports overlap, so a send to
/// the full prompt's holder counts the floor.
#[test]
fn an_encode_request_of_a_band_that_is_not_held_counts_what_its_prefill_leaves() {
    let whole = f64::from(PROMPT);
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    for encodes in [true, false] {
        let presets = if encodes {
            encode_presets()
        } else {
            pair_presets()
        };
        let engine = kept(InProcess::new(pair_sized(keyed_by_block(presets))));
        let three = Three::new();
        let mut sent = Vec::new();
        for _ in 0..2 {
            let asked = if encodes {
                encoding(0, None, &three, &entry, Some(item()))
            } else {
                pairing(0, None, three.sides.lists(), &entry, &())
            };
            let mut request = engine.place(&asked).map(Placement::kept).expect("placed");
            request.sent(Side::Prefill);
            sent.push(request);
        }
        assert!(Arc::ptr_eq(&sent[1].worker, &sent[0].worker), "its holder");
        let stated = sent[1].overlap;
        assert!(
            stated.of != 0 && stated.blocks == stated.of,
            "encodes: {encodes}: {stated:?}"
        );
        assert_eq!(held(engine).0[0], whole + FLOOR, "encodes: {encodes}");
    }
}

/// With an item, a pair binding declines before admission and leaves placement to the host.
/// Without an item the request can book as a pair.
#[test]
fn no_step_takes_a_request_with_an_item_of_a_pairs_binding() {
    let engine = kept(InProcess::new(pair_sized(keyed_by_block(pair_presets()))));
    let three = Three::new();
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let place = |encode| {
        let placed = engine.place(&encoding(-100, None, &three, &entry, encode));
        placed.map(Placement::kept)
    };

    let first = place(None).expect("room: the pair's own road");
    let stood = held(engine);
    assert_eq!(stood.1, 1, "the pair books its part");
    let declined = place(Some(item())).map(|_| ());
    let under_its_binding = matches!(
        declined,
        Err(Unplaced::Shed {
            emptied_by: BINDING,
            ..
        })
    );
    assert!(under_its_binding, "declined at once: {declined:?}");
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no ticket");
    assert_eq!(counted(engine, AdmissionResult::Passed), 1, "the pair's");
    assert_eq!(held(engine), stood, "nothing more is booked");
    drop(first);
}

#[tokio::test(start_paused = true)]
async fn an_overloaded_encoder_holds_no_sized_request() {
    let lines = json!({
        "prefill": [{ "limit": 1_000_000, "metrics": [{ "name": "sent.uncached_tokens" }] }],
        "decode": [{ "limit": 1_000_000, "metrics": [{ "name": "sent.uncached_tokens" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let mut document = keyed_by_block(encode_presets());
    document.view.max_report_age_ms = Some(15_000);
    let engine = hosted(&holding(document, 1, lines, 8));
    let three = Three::new();
    let encoder = three.encoders.workers()[0].url().to_owned();
    let queued = |waiting: i32| {
        let report = WorkerLoadResponse {
            sampled_at: Some(tokio::time::Instant::now().into_std()),
            ..one_rank_load_reqs_only(waiting, 0.0, 0.0)
        };
        HashMap::from([(encoder.clone(), report)])
    };
    publish_reports(engine, &queued(3));
    let seen = prompt(0);
    let entry = Entry(&seen);
    let place = |priority: i32, encode, ticket| {
        let placed = engine.place(&encoding(priority, ticket, &three, &entry, encode));
        placed.map(Placement::kept)
    };
    let whole = f64::from(PROMPT);

    let mut first = place(0, Some(item()), None).expect("a placement");
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    let with_an_item = place(-100, Some(item()), None).expect("three wait where four fit");
    assert_eq!(
        with_an_item.encoders.workers().len(),
        1,
        "the item's encoder"
    );
    let bare = place(-100, None, None).expect("three wait where four fit");
    let (used, booked) = held(engine);
    assert_eq!(
        (used[0], booked),
        (whole + 2.0 * FLOOR, 2),
        "each books the floor"
    );

    tokio::time::advance(Duration::from_millis(1)).await;
    publish_reports(engine, &queued(5));
    assert_eq!(held(engine).0[2], 5.0);
    let placed = place(-100, Some(item()), None).expect("no report wait");
    assert_eq!(placed.encoders.workers().len(), 1);
    let last = place(-100, None, None).expect("no item");
    assert_eq!(counted(engine, AdmissionResult::Held), 0);
    assert_eq!(
        (held(engine).0[0], stood(engine).1),
        (whole + 4.0 * FLOOR, 0),
        "each pick puts its request's estimate on its prefill"
    );
    drop((first, with_an_item, bare, placed, last));
}

/// These cases pass a preset whose first binding names no admission.
fn beside_another_model(mut document: PolicySpec, beside: PolicySpec) -> PolicySpec {
    let mut other = beside.bindings[0].clone();
    "other".clone_into(&mut other.matcher.model);
    for (name, profile) in beside.profiles {
        document.profiles.entry(name).or_insert(profile);
    }
    document.bindings.insert(0, other);
    document
}

/// `sizes_encode` requires an `epd` binding anywhere in the spec with both a sized admission
/// and a prefill profile that reads holders. A different binding cannot supply either half.
#[test]
fn the_documents_word_for_an_encode_request_is_of_its_epd_bindings() {
    let words = |document: PolicySpec| {
        let engine = kept(InProcess::new(validated(&document)));
        let in_force = engine.in_force();
        (in_force.sizes, in_force.sizes_encode)
    };
    let held = |presets: PolicySpec| holding(keyed_by_block(presets), 1, pair_load_limits(), 8);

    let encodes = held(encode_presets());
    assert_eq!(words(encodes), (true, true), "an `epd` binding's");
    assert_eq!(words(held(pair_presets())), (true, false), "a pair's alone");
    let pairs_sized = beside_another_model(held(pair_presets()), encode_presets());
    assert_eq!(words(pairs_sized), (true, false), "beside an `epd` binding");
    let encodes_sized = beside_another_model(held(encode_presets()), pair_presets());
    assert_eq!(words(encodes_sized), (true, true), "the second binding's");
    let unread = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let unread = held(unread.expect("presets of this build"));
    assert_eq!(words(unread.clone()), (true, false), "no side reads them");
    let reader = PolicySpec::preset("cache_aware").expect("a preset of this build");
    let beside = beside_another_model(unread, reader);
    assert_eq!(words(beside), (true, false), "another model's reads");
}

/// Without an admission, requests skip the sizing check on these lists. With a whole-send
/// limit, the lists cache false at first use and later requests still reach admission.
#[test]
fn a_lists_first_ask_says_whether_sized_load_limits_may_hold_its_requests() {
    let may = |engine: &InProcess, three: &Three| {
        let own = engine.loaded();
        let prefills = own.members_of(three.sides.published[0].lent());
        let decodes = own.members_of(three.sides.published[1].lent());
        (prefills.may_size(0), decodes.may_size(1))
    };
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let place = |engine: &'static InProcess, three: &Three| {
        let placed = engine.place(&encoding(-100, None, three, &entry, Some(item())));
        placed.map(|placed| placed.kept().overlap.of)
    };

    // Only the other model has an admission.
    let mut document = keyed_by_block(encode_presets());
    let mut other = document.bindings[0].clone();
    "other".clone_into(&mut other.matcher.model);
    document.bindings.insert(0, other);
    let mut document = holding(document, 1, pair_load_limits(), 8);
    let engine = kept(InProcess::new(validated(&document)));
    assert!(engine.in_force().sizes_encode, "an `epd` binding names it");
    let three = Three::new();
    assert_eq!(may(engine, &three), (true, true), "not asked yet");
    // Even without admission, the pick reports this prompt's miss.
    let first = place(engine, &three);
    assert!(matches!(first, Ok(1..)), "a miss is stated: {first:?}");
    assert_eq!(
        may(engine, &three),
        (true, true),
        "its lists are asked nothing"
    );

    let whole = json!({
        "load_limits": {
            "prefill": [{ "limit": 1000, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let whole: Admission = serde_json::from_value(whole).expect("a well-formed admission");
    document.admissions.insert("whole".to_owned(), whole);
    document.bindings[1].admission = Some("whole".to_owned());
    let engine = kept(InProcess::new(validated(&document)));
    assert!(engine.in_force().sizes_encode, "the other model's names it");
    let three = Three::new();
    let first = place(engine, &three);
    assert!(matches!(first, Ok(1..)), "a miss is stated: {first:?}");
    assert_eq!(may(engine, &three), (false, false), "none holds this model");
    let again = place(engine, &three);
    assert!(matches!(again, Ok(1..)), "asked as ever: {again:?}");

    let engine = kept(InProcess::new(pair_sized(keyed_by_block(encode_presets()))));
    let three = Three::new();
    let held = place(engine, &three);
    assert!(held.is_ok(), "room: {held:?}");
    assert_eq!(may(engine, &three), (true, true), "they read the metric");
}
