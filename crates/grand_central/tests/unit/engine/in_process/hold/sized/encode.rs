//! An encode request under an admission's load limits that read the tokens
//! left to prefill (`sent.uncached_tokens`), in a host's own process. It is
//! sized as its pair is, with an item as with none: by its prefills'
//! column, inside its decision. Its part is its pair's: its estimate on the
//! prefills, and its whole prompt on the decodes. No count takes an
//! encoder's send, so no load limit of the encoders reads the metric.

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

/// What the one encoder states: the encode class of both prefills, no push
/// and no references.
const PLAIN: EncoderFacts = EncoderFacts {
    class: 1,
    handoff: EncodeHandoff::Rendezvous,
    references: false,
};

/// A request's one item.
fn item() -> EncodeItems<'static> {
    EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    }
}

/// The encode preset of these cases: `cache_aware` on the prefills, whose
/// profile reads who holds the prompt, and `round_robin` on the decodes and
/// on the encoders.
fn encode_presets() -> PolicySpec {
    let side = "round_robin";
    PolicySpec::epd_presets(side, "cache_aware", side).expect("the encode presets")
}

/// An encode request's three lists as its host publishes them: a pair's two
/// ([`Sides::two`]) and one encoder.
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

    /// The lists as their caller hands them, with what it says of its one
    /// encoder and of the encode class of its two prefills.
    fn lists(&self) -> EncodeLists<'_> {
        EncodeLists {
            pair: self.sides.lists(),
            encoders: self.encoders.lent(),
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: &[PLAIN],
            prefill_classes: &[1, 1],
        }
    }
}

/// One request of the band `priority` over the lists of `three` for the
/// prompt `entry` names, with `encode` its items and the ticket it waited
/// on.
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

/// A pair's story ([`pair_told`]) over an encode request's three lists,
/// under the load limits of [`pair_load_limits`] and a hash index with a
/// boundary at every block, for a request that states `encode`: one item,
/// or none. The prefills' record of sent prefixes holds the whole prompt
/// for its prefill, so a held request of that prompt books the floor on
/// that prefill, and its whole prompt on the decodes. A request that finds
/// the one prefill that is ready at its limit takes a ticket: it leaves no
/// entry in the record, its turn holds no part, and the pick of its turn
/// puts on the prefill the part the ticket was issued for. Each placed
/// request names an encoder for its item, and none where it states no
/// item.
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

/// A held encode request is sized by its prefills' record of sent prefixes,
/// as its pair is, with an item as with none ([`encode_told`]).
#[tokio::test]
async fn an_encode_request_books_what_its_prefills_holder_leaves() {
    encode_told(Some(item())).await;
    encode_told(None).await;
}

/// An encode request whose prefill profile reads no holder has no estimate,
/// as such a pair has none: nothing is named for it, its pick states no
/// holding, and its send counts whole. It is sized at its whole prompt,
/// ahead of its decision.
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

/// One count, as a pair's: an admission that keeps no booking, under
/// `count-only` at the whole share, counts an encode request on its prefill
/// at the part that `enforce` books, its estimate off its prefills' column.
/// Over one trace the two count the same passes, and `count-only` counts
/// `would-hold` where `enforce` holds.
///
/// The one prefill that is ready is overloaded at two whole prompts and two
/// floors ([`TRACED`]). Three prefill sends stand first, of 9,216 tokens
/// together: two of prompts nobody held, and one to the holder of its
/// prompt at the floor. A held request of the prompt that the prefill holds
/// whole then passes, for the prefill stands a floor under its limit:
/// counted whole, the third send would have taken it over. Behind that
/// request the prefill has no room, for a request of any prompt.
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

/// One decision of the held band by the lists' own entry over the lists of
/// `three`, for the prompt `tokens` and one item: the decision, and how
/// many encoders it placed.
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

/// The lists' own decision judges an encode request as the placing call
/// does under `count-only`, at the whole `share` and at a `share` under 1,
/// as it judges a pair: the request passes while a prefill has room, and is
/// counted `would-hold` where none has. That decision issues no lease, so
/// what its step puts on a prefill ends behind it: three requests in a row
/// pass on the room that the part of one would take, and the load limits
/// read as they did. Each is decided with its item's encoder.
///
/// This host's part of the one prefill that is ready is 6,144 tokens at
/// either share ([`HOSTS_PART`]): the whole of a limit of as many, and
/// three quarters of a limit of two whole prompts. Two prefill sends stand
/// first, a miss and a send to its holder at the floor: the prefill stands
/// a floor under that part, and the floor is the part of a request whose
/// prompt it holds whole. Behind one more such send the prefill has no
/// room, and a request of either prompt is counted `would-hold`.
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

/// Under `enforce` the lists' own decision takes no step for such a
/// request, as for a pair: it issues no lease whose word would end a
/// booking. Nothing is booked and nothing is counted, and the request is
/// decided as ever, with its item's encoder.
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

/// Under a limit of tokens a host keeps the word of an encode request's
/// charge to the end of its decode, as a pair's. A request that is sized by
/// its prefills' column takes its step inside its decision there too: it
/// books its estimate on the prefills, and its word is kept beside that
/// booking, under its pair's lease. Its prefill's send ends the booking
/// while the word stands, and its decode's end takes the word.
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

    // A request of a band that is not held: its prefill holds the prompt
    // from here on, and its word stands to its decode's end.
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

/// An encode request of a band that its admission does not hold takes no
/// step, so nothing sizes it. Its pick states what its prefill holds all
/// the same, as a pair's does in every band: its prefill's send to the
/// holder of its prompt counts what that worker leaves, the floor.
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

/// No step inside a decision takes a request with an item whose own binding
/// states another plan: its decision declines it under the binding's name,
/// and its host places it. The model's binding here is a pair's, under the
/// load limits of these cases. A request with no item is the pair's, and
/// books its part. A request with an item is declined at once: it takes no
/// ticket, books nothing, and no answer counts it.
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

/// A load limit of the encoders beside two that read the tokens left to
/// prefill, under a view that reads a report for fifteen seconds: it reads
/// the requests that wait at the one encoder, four an encoder. A request
/// that is sized by its prefills' column is asked of its own road's pools:
/// its pair's two, and the encoders' too. While three wait there, a held
/// request of a prompt that a prefill holds whole books the floor, with an
/// item as with none. Once five wait, the encoder has no room, and each
/// such request takes a ticket and books nothing. A later report gives the
/// encoder room again: both tickets have their turn, and a turn holds no
/// part. A turn counts on the two sides whose load limits read a send, and
/// not among the encoders, whose load limit reads a report alone. Each
/// request's pick puts its estimate on its prefill, and the first one's
/// request is placed with its item's encoder.
#[tokio::test(start_paused = true)]
async fn an_encoder_with_no_room_holds_a_sized_request_with_an_item_and_one_with_none() {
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
    // One report of the encoder, with that many requests waiting.
    let queued = |waiting: i32| {
        let report = WorkerLoadResponse {
            sampled_at: Some(tokio::time::Instant::now().into_std()),
            ..one_rank_load_reqs_only(waiting, 0.0, 0.0)
        };
        HashMap::from([(encoder.clone(), report)])
    };
    let (feed, channel) = monitor(&queued(3));
    engine.set_loads(channel);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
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

    feed.publish(&queued(5));
    settle().await;
    let waits = place(-100, Some(item()), None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the encoder has no room: {waits:?}");
    };
    let none = place(-100, None, None).map(|_| ());
    let Err(Unplaced::Held(second)) = none else {
        panic!("a request with no item reads it: {none:?}");
    };
    assert_eq!(counted(engine, AdmissionResult::Held), 2);
    let (used, booked) = held(engine);
    assert_eq!(
        (used[0], booked),
        (whole + 2.0 * FLOOR, 2),
        "a held request books none"
    );

    feed.publish(&queued(1));
    settle().await;
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(engine.turn(second).await, Turn::Now);
    assert_eq!(
        (held(engine).0[0], stood(engine).1),
        (whole + 2.0 * FLOOR, 4),
        "two turns are out on the pair's two sides, and neither holds a part"
    );
    let placed = place(-100, Some(item()), Some(ticket)).expect("its turn came");
    assert_eq!(placed.encoders.workers().len(), 1, "the item's encoder");
    let last = place(-100, None, Some(second)).expect("its turn came");
    assert_eq!(
        (held(engine).0[0], stood(engine).1),
        (whole + 4.0 * FLOOR, 0),
        "each pick puts its request's estimate on its prefill"
    );
    drop((first, with_an_item, bare, placed, last));
    task.abort();
}

/// `document` with a binding of the model `other` ahead of its own: the
/// first binding of `beside`, with the profiles that binding names. It
/// names no admission, as its preset's does.
fn beside_another_model(mut document: PolicySpec, beside: PolicySpec) -> PolicySpec {
    let mut other = beside.bindings[0].clone();
    "other".clone_into(&mut other.matcher.model);
    for (name, profile) in beside.profiles {
        document.profiles.entry(name).or_insert(profile);
    }
    document.bindings.insert(0, other);
    document
}

/// The document's word for an encode request is of its `epd` bindings: it
/// stands where one of them names an admission one of whose load limits
/// reads the tokens left to prefill, wherever that binding stands in the
/// list. A document that sizes its pairs alone states the metric, and no
/// encode request of it runs the sized road: one of another model's `epd`
/// binding, which names no admission, pays the one test of the word. So
/// does a request of an `epd` binding whose prefill profile reads no holder
/// of a prompt: it has no estimate, whatever another model's `single`
/// binding reads.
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
    // A `single` binding of another model reads holders at every phase.
    let reader = PolicySpec::preset("cache_aware").expect("a preset of this build");
    let beside = beside_another_model(unread, reader);
    assert_eq!(words(beside), (true, false), "another model's reads");
}

/// What a list keeps of its first ask says whether load limits that read
/// the tokens left to prefill may hold a request over it. Beside another
/// model's `epd` binding that names such an admission, a model whose own
/// binding names no admission is asked nothing: its lists keep no word,
/// and no request of it reads one. Where its own binding names an
/// admission of whole sends, its lists say no from their first request on:
/// each later request of it is asked as ever behind those reads. The lists
/// of the model that the admission holds say yes.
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

    // The admission is another model's: this model's own binding names
    // none, and no request of it is asked.
    let mut document = keyed_by_block(encode_presets());
    let mut other = document.bindings[0].clone();
    "other".clone_into(&mut other.matcher.model);
    document.bindings.insert(0, other);
    let mut document = holding(document, 1, pair_load_limits(), 8);
    let engine = kept(InProcess::new(validated(&document)));
    assert!(engine.in_force().sizes_encode, "an `epd` binding names it");
    let three = Three::new();
    assert_eq!(may(engine, &three), (true, true), "not asked yet");
    // Its pick states what its prefill holds all the same: a miss of the
    // prompt's blocks.
    let first = place(engine, &three);
    assert!(matches!(first, Ok(1..)), "a miss is stated: {first:?}");
    assert_eq!(
        may(engine, &three),
        (true, true),
        "its lists are asked nothing"
    );

    // This model's own binding names an admission of whole sends.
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

    // The admission is this model's.
    let engine = kept(InProcess::new(pair_sized(keyed_by_block(encode_presets()))));
    let three = Three::new();
    let held = place(engine, &three);
    assert!(held.is_ok(), "room: {held:?}");
    assert_eq!(may(engine, &three), (true, true), "they read the metric");
}
