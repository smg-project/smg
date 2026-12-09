//! The cases of the true-up under a served controller. A frame that a
//! limit of tokens charges keeps the word of its charge: under its lease
//! from the filing on, to the last word the file tells of that lease.
//! Between its decision and its filing the word waits with the thread
//! that decides the frame, and none waits under the frame's seed. A
//! good end that states its counts settles the limits that charged the
//! request. Every other last word leaves the charge as the frame stated
//! it, and takes the word all the same.
//!
//! Each case decides a frame, files its pick and says its lease's words,
//! as a deciding thread and a gateway's session do. The cases of a host
//! that decides in its own process stand with the engine's
//! (tests/unit/engine/in_process/admitted/limits/trued.rs).

use std::{cell::Cell, sync::mpsc, thread};

use serde_json::{json, Value};

use super::*;
use crate::{
    engine::{
        framework::admission::booked::tests::charged as kept_words, in_process::take_unfiled,
        view::fingerprint,
    },
    service::{
        controller::{
            frame_decision::faulted,
            lifecycle::{
                tests::{a_completed, a_released, completed},
                OwnFailed,
            },
        },
        proto::completed::Class,
    },
    store::LeaseRefused,
};

mod encode_request;
mod pair;

/// A case's store, and the holder of its worker objects.
type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

/// A second model, whose requests another deciding thread may decide.
const SECOND: &str = "model-b";

/// One limit of sixty tokens a minute. A token
/// fills again in a second.
fn sixty() -> Value {
    json!([{ "tokens_per_minute": 60 }])
}

/// A store under `spec` as a controller's store applies it, with two ready
/// workers of [`MODEL`], which mints its leases under term 1.
fn bed_of(spec: &PolicySpec) -> Bed {
    let store = store_serving(spec);
    let objects = holder(&store);
    for name in ["w0", "w1"] {
        ready(&store, &objects, name, MODEL, Role::Single, WireModes::HTTP);
    }
    (store, objects)
}

/// [`bed_of`] a single request's spec of generation 1 whose admission
/// holds no request and states `limits`.
fn bed(limits: &Value) -> Bed {
    bed_of(&limiting(false, 1, 1.0, limits))
}

/// The row of the bed's worker `name`: written again where it stood.
fn worker((store, objects): &Bed, name: &str) -> WorkerId {
    ready(store, objects, name, MODEL, Role::Single, WireModes::HTTP)
}

/// A single request's frame of `size` tokens under the id `id`, which is
/// its seed too.
fn asking(id: u8, size: u32) -> proto::DecideRequest {
    sized(frame_for(MODEL, id, u64::from(id)), size, 0)
}

/// `frame` decided and filed as `gateway`'s under term 1, as a deciding
/// thread does both under one load of the world: the decision, and the
/// lease that [`issue`] files for a pick.
fn filed(
    (store, objects): &Bed,
    frame: proto::DecideRequest,
    gateway: GatewayId,
) -> (Decision, Option<Lease>) {
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, gateway, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        let lease = issue(store, world, &taken, 1, &decision, booked);
        (decision, lease.expect("the store files under its own term"))
    })
}

/// The lease of a frame that is answered a pick ([`filed`]).
fn leased(bed: &Bed, frame: proto::DecideRequest, gateway: GatewayId) -> Lease {
    let (decision, lease) = filed(bed, frame, gateway);
    lease.unwrap_or_else(|| panic!("no pick: {decision:?}"))
}

/// The tokens that the counter of `tenant` has spent in the first limit of
/// the admission `batch`, under the spec in force at `store`. The shared counter
/// reads under zero.
fn spent_of(store: &MemoryStore, tenant: u64) -> f64 {
    store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted();
        let limits = admitted.expect("an admission is on").limits_of(0);
        limits[0].spent(tenant).expect("a counter of the tenant")
    })
}

/// How many requests the engine of the spec in force at `store` keeps the
/// word of a charge for.
fn kept(store: &MemoryStore) -> usize {
    store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted();
        kept_words(admitted.expect("an admission is on"))
    })
}

/// What stands under the shared budget: the tokens it has spent
/// ([`spent_of`]), and the words kept ([`kept`]).
fn stands(store: &MemoryStore) -> (f64, usize) {
    (spent_of(store, 0), kept(store))
}

/// Holds that `spent` stands at `tokens`, less what the refill gave back
/// since: a case runs inside the seconds that give five tokens back.
#[track_caller]
fn about(spent: f64, tokens: f64) {
    let stands = (tokens - 5.0..=tokens).contains(&spent);
    assert!(stands, "{spent} tokens are spent, not about {tokens}");
}

/// A `Completed` frame of `lease` from the worker it books: an end of
/// `class` that states `tokens_in` tokens of its prompt and `tokens_out`
/// of its answer.
fn ending(lease: &Lease, class: Class, (tokens_in, tokens_out): (u32, u32)) -> proto::Completed {
    proto::Completed {
        class: class.into(),
        tokens_in,
        tokens_out,
        ..a_completed(lease.id.0, lease.booked)
    }
}

/// A good end of `lease` ([`ending`]).
fn good(lease: &Lease, tokens_in: u32, tokens_out: u32) -> proto::Completed {
    ending(lease, Class::Ok, (tokens_in, tokens_out))
}

/// Says the dispatch of `lease` through `hand`.
fn say_sent(store: &MemoryStore, hand: &Hand, lease: &Lease) {
    let frame = a_dispatched(lease.id.0);
    lifecycle::dispatched(store, hand, &frame, Instant::now()).expect("the frame reads");
}

/// Says the end `frame` through `hand`.
fn say_ended(store: &MemoryStore, hand: &Hand, frame: &proto::Completed) {
    completed(store, hand, frame).expect("the frame reads");
}

/// Says the release of `lease` through `hand`.
fn say_given_up(store: &MemoryStore, hand: &Hand, lease: &Lease) {
    lifecycle::released(store, hand, &a_released(lease.id.0)).expect("the frame reads");
}

/// A good end that states its counts gives back what the ask charged
/// beyond them: the prompt's true count and the answer's tokens, less the
/// charge. The next frame finds that room. The word of the charge stands
/// from the filing to the end, through the dispatch, and no longer.
#[test]
fn a_good_end_gives_back_what_the_ask_charged_beyond_its_counts() {
    let bed = bed(&sixty());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = leased(&bed, asking(1, 40), GATEWAY);
    let (charged, at_filing) = stands(store);
    say_sent(store, &hand, &lease);
    let at_dispatch = kept(store);
    // A prompt of ten tokens and an answer of five: 25 under the charge.
    say_ended(store, &hand, &good(&lease, 10, 5));
    let (trued, at_end) = stands(store);
    about(charged, 40.0);
    about(trued, 15.0);
    // Forty more fit the sixty now.
    let next = filed(&bed, asking(2, 40), GATEWAY).0;
    assert!(next.pick().is_some(), "the end gave room back: {next:?}");
    assert_eq!(
        [at_filing, at_dispatch, at_end],
        [1, 1, 0],
        "the word stands from the filing to the end"
    );
}

/// A long answer leaves a debt: the end takes the answer's tokens beyond
/// the charge, and the next frame is refused under the limits' name until
/// the refill has paid it.
#[test]
fn a_long_answer_leaves_a_debt_that_refuses_the_next_frame() {
    let bed = bed(&sixty());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = leased(&bed, asking(1, 40), GATEWAY);
    // The prompt held the forty that were stated, and the answer a hundred.
    say_ended(store, &hand, &good(&lease, 40, 100));
    about(stands(store).0, 140.0);
    // Ten tokens lack ninety of the sixty: as many seconds of refill.
    let refused = filed(&bed, asking(2, 10), GATEWAY).0;
    let hint = limited(&refused).expect("a budget in debt refuses the frame");
    assert!((85..=95).contains(&hint), "{hint} seconds");
}

/// The charge stands at every other last word, and each takes the word of
/// the charge. An end that failed keeps the charge, and so does one that
/// its client cancelled, whatever counts they state. A release keeps it
/// ahead of the dispatch and behind it.
#[test]
fn an_end_that_is_not_good_and_a_release_keep_the_charge_and_take_the_word() {
    // What stands behind one frame of forty tokens whose lease `says` its
    // words, on a store of its own: the spent tokens, and the words kept
    // ahead of those words and behind them.
    let after = |says: &dyn Fn(&MemoryStore, &Hand, &Lease)| {
        let bed = bed(&sixty());
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let lease = leased(&bed, asking(1, 40), GATEWAY);
        let ahead = kept(store);
        says(store, &hand, &lease);
        let (spent, behind) = stands(store);
        (spent, [ahead, behind])
    };
    let failed = after(&|store, hand, lease| {
        say_sent(store, hand, lease);
        let end = proto::Completed {
            status: 500,
            ..ending(lease, Class::ServerError, (10, 5))
        };
        say_ended(store, hand, &end);
    });
    let cancelled = after(&|store, hand, lease| {
        say_sent(store, hand, lease);
        say_ended(store, hand, &ending(lease, Class::Cancelled, (10, 5)));
    });
    let given_up = after(&|store, hand, lease| say_given_up(store, hand, lease));
    let given_up_sent = after(&|store, hand, lease| {
        say_sent(store, hand, lease);
        say_given_up(store, hand, lease);
    });
    for (spent, _) in [failed, cancelled, given_up, given_up_sent] {
        about(spent, 40.0);
    }
    assert_eq!(failed.1, [1, 0], "a failed end takes the word untrued");
    assert_eq!(cancelled.1, [1, 0], "and so does a cancelled end");
    assert_eq!(given_up.1, [1, 0], "a release takes the word untrued");
    assert_eq!(given_up_sent.1, [1, 0], "and so does one behind a dispatch");
}

/// A good end that states neither count corrects nothing, and takes the
/// word all the same. One that states its output and no prompt takes the
/// output, and the prompt's charge stands.
#[test]
fn an_end_that_states_no_count_corrects_nothing_and_its_output_alone_is_taken() {
    // What stands behind one frame of forty tokens whose good end states
    // the two counts, on a store of its own.
    let ended = |tokens_in: u32, tokens_out: u32| {
        let bed = bed(&sixty());
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let lease = leased(&bed, asking(1, 40), GATEWAY);
        let ahead = kept(store);
        say_ended(store, &hand, &good(&lease, tokens_in, tokens_out));
        let (spent, behind) = stands(store);
        (spent, [ahead, behind])
    };
    let (uncounted, words) = ended(0, 0);
    about(uncounted, 40.0);
    about(ended(0, 30).0, 70.0);
    assert_eq!(words, [1, 0], "an end that states no count takes the word");
}

/// `frame` as its request's retry: the decision at attempt 1, which names
/// the workers `tried`.
fn retrying(mut frame: proto::DecideRequest, tried: &[WorkerId]) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.attempt = 1;
    facts.tried = tried.iter().map(|id| id.0).collect();
    frame
}

/// A retry is charged nothing, and it is given nothing back: the engine is
/// told nothing of its first attempt but the worker it tried. It takes the
/// word made again where it names such a worker, and its end takes what
/// the request used beyond the size it states. A retry that names no
/// worker follows a refusal, which charged nothing: it takes no word, and
/// its end is not read.
#[test]
fn a_retry_is_given_nothing_back_and_its_end_takes_beyond_its_size() {
    // What stands around a retry of forty tokens whose good end states
    // `counts`, on a store of its own: the tokens spent behind its filing
    // and behind its end, and the words kept at the two. It names a worker
    // it tried where `named`.
    let retried = |named: bool, (tokens_in, tokens_out): (u32, u32)| {
        let bed = bed(&sixty());
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let tried: Vec<WorkerId> = named.then(|| worker(&bed, "w0")).into_iter().collect();
        let lease = leased(&bed, retrying(asking(1, 40), &tried), GATEWAY);
        let (charged, ahead) = stands(store);
        say_ended(store, &hand, &good(&lease, tokens_in, tokens_out));
        let (spent, behind) = stands(store);
        ([charged, spent], [ahead, behind])
    };
    // A prompt of ten tokens and an answer of five: 25 under the size.
    let ([charged, under], words) = retried(true, (10, 5));
    about(charged, 0.0);
    about(under, 0.0);
    // The prompt held its forty, and the answer thirty beyond them.
    let ([_, beyond], _) = retried(true, (40, 30));
    about(beyond, 30.0);
    assert_eq!(words, [1, 0], "the word made again, which the end takes");
    let ([_, unread], words) = retried(false, (40, 30));
    about(unread, 0.0);
    assert_eq!(words, [0, 0], "no word for a retry behind a refusal");
}

/// A single request's spec of generation `generation` whose admission
/// holds every band under zero on one load limit of one send a worker, and
/// states the rate limit of [`sixty`].
fn holding(generation: u64) -> PolicySpec {
    let admission = json!({
        "load_limits": [{ "used": { "sent.requests": 1.0 }, "capacity_per_worker": 1.0 }],
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000 }],
        },
        "rate_limits": sixty()
    });
    admitting(false, generation, &admission)
}

/// The frame of request `id` in the band -100, of `size` tokens, which
/// states `ticket` and says that its host holds requests.
fn held_frame(id: u8, size: u32, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = asking(id, size);
    frame.facts.as_mut().expect("the frame's facts").priority = -100;
    frame.ticket = ticket;
    frame.holds_requests = true;
    frame
}

/// What stands around one ticket's turn whose good end states `counts`,
/// on a store of its own. Two frames of no size fill the line, and a
/// frame of forty tokens takes a ticket. Where `pushed`, a spec of the
/// next generation, of the same line and the same limit, comes into force
/// while the ticket waits. The line then opens, and the frame states its
/// forty again with its ticket.
///
/// The tokens spent: behind the ticket, behind the turn's filing and
/// behind its end. The words kept: ahead of the ticket and behind it, and
/// behind the turn's filing and its end.
fn turned(pushed: bool, (tokens_in, tokens_out): (u32, u32)) -> ([f64; 3], [usize; 4]) {
    let bed = bed_of(&holding(1));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let fitted = [1, 2].map(|id| leased(&bed, held_frame(id, 0, None), GATEWAY));
    let ahead = kept(store);
    let waits = filed(&bed, held_frame(3, 40, None), GATEWAY).0;
    let Decision::Queue(queue) = &waits else {
        panic!("the load limit is full: {waits:?}");
    };
    let (charged, waiting) = stands(store);
    if pushed {
        let next = store.apply(served_spec(&holding(2)));
        next.expect("above the first spec");
    }
    for lease in &fitted {
        say_given_up(store, &hand, lease);
    }
    // Time is no event of a line: the controller's tick wakes the order.
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    let lease = leased(&bed, held_frame(3, 40, Some(queue.ticket)), GATEWAY);
    let (at_turn, at_filing) = stands(store);
    say_ended(store, &hand, &good(&lease, tokens_in, tokens_out));
    let (spent, at_end) = stands(store);
    (
        [charged, at_turn, spent],
        [ahead, waiting, at_filing, at_end],
    )
}

/// A request that takes a ticket was charged there, and its wait keeps no
/// word. The ticket's turn charges nothing and takes the word made again,
/// from the size the frame states at its turn. Under the spec that issued
/// the ticket its good end trues the limit up: that spec's limits charged
/// the request. A ticket that waited across a pushed spec takes the word
/// that takes alone: its end gives nothing back, and takes what the
/// request used beyond its size.
#[test]
fn a_tickets_turn_settles_under_the_spec_that_issued_its_ticket() {
    // A prompt of ten tokens and an answer of five: 25 under the charge.
    let ([charged, at_turn, spent], [ahead, waiting, at_filing, at_end]) = turned(false, (10, 5));
    about(charged, 40.0);
    about(at_turn, 40.0);
    about(spent, 15.0);
    assert_eq!(waiting, ahead, "a ticket's wait keeps no word");
    assert_eq!(
        [at_filing, at_end],
        [1, 0],
        "the turn's word, which the end takes"
    );

    let ([_, at_turn, spent], [.., at_filing, at_end]) = turned(true, (10, 5));
    about(at_turn, 40.0);
    about(spent, 40.0);
    // The prompt held its forty, and the answer thirty beyond them.
    let ([.., beyond], _) = turned(true, (40, 30));
    about(beyond, 70.0);
    assert_eq!([at_filing, at_end], [1, 0], "the word that takes alone");
}

/// A limit corrects its tenant's counter alone: what a request
/// gives back is room for that tenant's next one. A frame that states no
/// tenant charges the shared budget and keeps its own word.
#[test]
fn a_limit_corrects_its_tenants_counter_alone() {
    let limits = json!([{ "tokens_per_minute": 60 }]);
    let bed = bed(&limits);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    // The lease of a frame of forty tokens that states `tenant`.
    let of = |id: u8, tenant: &str| {
        let mut frame = asking(id, 40);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        let plain = proto::identity::Form::Plain(tenant.to_owned());
        facts.tenant = Some(proto::Identity { form: Some(plain) });
        leased(&bed, frame, GATEWAY)
    };
    let spent = |tenant: &str| spent_of(store, fingerprint(tenant.as_bytes()));
    let acme = of(1, "acme");
    let _zeta = of(2, "zeta");
    let both = kept(store);
    about(spent("acme"), 40.0);
    about(spent("zeta"), 40.0);
    // A prompt of ten tokens and an answer of five: 25 under the charge.
    say_ended(store, &hand, &good(&acme, 10, 5));
    let one = kept(store);
    about(spent("acme"), 15.0);
    about(spent("zeta"), 40.0);
    let _of_no_tenant = leased(&bed, asking(3, 40), GATEWAY);
    let unnamed = kept(store);
    about(spent_of(store, 0), 40.0);
    assert_eq!(
        [both, one, unnamed],
        [2, 1, 2],
        "one word for each outstanding frame"
    );
}

/// A lease of an earlier spec is not trued up: its charge stands as the
/// frame stated it. The counter crosses the pushed spec by its admission's
/// name and its limit's place, and the word of the charge went with the
/// earlier spec's engine. A frame that the next spec decides is trued up
/// under it.
#[test]
fn a_lease_of_an_earlier_spec_keeps_its_charge() {
    let bed = bed(&sixty());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = leased(&bed, asking(1, 40), GATEWAY);
    let at_filing = kept(store);
    say_sent(store, &hand, &lease);
    let next = store.apply(served_spec(&limiting(false, 2, 1.0, &sixty())));
    next.expect("above the first spec");
    let (crossed, under_next) = stands(store);
    about(crossed, 40.0);
    say_ended(store, &hand, &good(&lease, 10, 5));
    about(stands(store).0, 40.0);
    // Ten tokens more, and an answer of twenty beyond them.
    let lease = leased(&bed, asking(2, 10), GATEWAY);
    say_ended(store, &hand, &good(&lease, 10, 20));
    about(stands(store).0, 70.0);
    assert_eq!(
        [at_filing, under_next],
        [1, 0],
        "the next spec's engine keeps no word of the lease"
    );
}

/// An end under a gateway's own id trues nothing at its controller: the
/// gateway's own engine minted that id, for a request the gateway placed
/// itself. The frame bears the number of a lease on file under the bit of
/// a gateway's own ids, and the word of that lease's charge stands.
#[test]
fn an_end_under_a_gateways_own_id_trues_nothing_at_its_controller() {
    let bed = bed(&sixty());
    let (store, objects) = &bed;
    let hand = open(store, GATEWAY);
    let lease = leased(&bed, asking(1, 40), GATEWAY);
    let own = proto::Completed {
        lease_id: LeaseId::OWN | lease.id.0,
        ..good(&lease, 10, 5)
    };
    let mut said = OwnFailed::default();
    let ended = lifecycle::completed(store, &hand, objects, &mut said, &own);
    ended.expect("the frame reads");
    let (spent, words) = stands(store);
    about(spent, 40.0);
    assert_eq!(words, 1, "the word of the lease on file stands");
}

/// Two gateways that state one seed keep a word each, under their leases:
/// the file tells a lease's words by its number. Each good end trues the
/// limit up by its own request's counts, and takes its own word.
#[test]
fn two_gateways_that_state_one_seed_keep_a_word_each_under_their_leases() {
    let limits = json!([{ "tokens_per_minute": 100 }]);
    let bed = bed(&limits);
    let store = &bed.0;
    // One id and one seed, of twenty tokens, from each gateway.
    let [ours, theirs] = [GATEWAY, OTHER].map(|gateway| leased(&bed, asking(7, 20), gateway));
    let (charged, both) = stands(store);
    about(charged, 40.0);
    // A prompt of ten tokens and no answer: ten under the charge.
    say_ended(store, &open(store, GATEWAY), &good(&ours, 10, 0));
    let (spent, one) = stands(store);
    about(spent, 30.0);
    // A prompt of five tokens and no answer: fifteen under the charge.
    say_ended(store, &open(store, OTHER), &good(&theirs, 5, 0));
    let (spent, none) = stands(store);
    about(spent, 15.0);
    assert_eq!([both, one, none], [2, 1, 0], "a word a lease");
}

/// A pick that is filed no lease keeps no word of its charge. The decision
/// leaves the word with its thread, and the engine keeps none under a key.
/// The store refuses a lease under a term above its own: the filing takes
/// the word all the same, and the charge stands as the frame stated it.
#[test]
fn a_pick_that_is_filed_no_lease_keeps_no_word() {
    let bed = bed(&sixty());
    let (store, objects) = &bed;
    let request = Checked::new(asking(1, 40)).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let (ahead, refused) = store.deciding(|world| {
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        // Behind the decision no word stands under a key: it waits with
        // this thread.
        let ahead = kept(store);
        (ahead, issue(store, world, &taken, 9, &decision, booked))
    });
    assert!(
        matches!(refused, Err(LeaseRefused::TermAhead { .. })),
        "{refused:?}"
    );
    let (spent, behind) = stands(store);
    about(spent, 40.0);
    assert_eq!([ahead, behind], [0, 0], "no word waits under a key");
    let waits = take_unfiled();
    assert!(!waits.any(), "the refused filing took the word: {waits:?}");
}

/// `frame` as the request of `tenant`.
fn of_tenant(mut frame: proto::DecideRequest, tenant: &str) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    let plain = proto::identity::Form::Plain(tenant.to_owned());
    facts.tenant = Some(proto::Identity { form: Some(plain) });
    frame
}

/// A frame that faults between its decision and its filing leaves the
/// word of its charge with its thread. The thread takes it where it counts
/// the fault ([`faulted`]), and the request keeps its charge. The next frame
/// files its own charge and settles its own budget.
#[test]
fn a_frame_that_faults_ahead_of_its_filing_leaves_no_word_for_the_next() {
    let limits = json!([{ "tokens_per_minute": 60 }]);
    let bed = bed(&limits);
    let (store, objects) = &bed;
    // The decision of forty tokens of `acme`, and no filing behind it.
    let frame = of_tenant(asking(1, 40), "acme");
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let decided =
        store.deciding(|world| decide(store, world, objects, &taken, &mut frames, &loads, &own));
    let (decision, _unfiled) = decided.expect("the engine decides");
    assert!(decision.pick().is_some(), "{decision:?}");
    faulted();
    assert!(!take_unfiled().any(), "the fault took the word");
    let next = leased(&bed, asking(3, 40), GATEWAY);
    assert_eq!(kept(store), 1, "the next frame filed its own word");
    say_ended(store, &open(store, GATEWAY), &good(&next, 10, 5));
    assert_eq!(kept(store), 0);
    about(spent_of(store, 0), 15.0);
    about(spent_of(store, fingerprint(b"acme")), 40.0);
}

/// Two requests that state one seed, of two models, are decided on two
/// threads ahead of either filing, and are filed in the other order. No
/// word stands under a key between the decisions and the filings: each
/// waits with its own thread. So each filing keeps its own request's word
/// under its own lease, and each good end trues up its own tenant's
/// counter by its own request's counts.
#[test]
fn two_requests_of_one_seed_filed_crossed_each_true_up_their_own_tenant() {
    let limits = json!([{ "tokens_per_minute": 60 }]);
    let bed = bed(&limits);
    let (store, objects) = &bed;
    for name in ["x0", "x1"] {
        ready(store, objects, name, SECOND, Role::Single, WireModes::HTTP);
    }
    // One deciding thread's turn with a frame of the id and the seed 7:
    // its decision, `between`, then its filing.
    let turn = |model: &str, size: u32, tenant: &str, between: &dyn Fn()| {
        let frame = of_tenant(sized(frame_for(model, 7, 7), size, 0), tenant);
        let request = Checked::new(frame).expect("a frame the record holds");
        let now = Instant::now();
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        store.deciding(|world| {
            let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            between();
            let filed = issue(store, world, &taken, 1, &decision, booked);
            let filed = filed.expect("the store files under its own term");
            filed.expect("a pick")
        })
    };
    // The first thread decides forty tokens of `acme` and waits. This
    // thread then decides and files twenty of `zeta`, of the same seed
    // and the second model, and the first files behind it.
    let (decided, deciding) = mpsc::channel::<()>();
    let (file, filing) = mpsc::channel::<()>();
    let wait = Duration::from_secs(30);
    let ahead = Cell::new(0);
    let (ours, theirs) = thread::scope(|scope| {
        let turn = &turn;
        let first = scope.spawn(move || {
            turn(MODEL, 40, "acme", &|| {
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
    // A prompt of five tokens and no answer: fifteen under the charge of
    // `zeta`, and nothing of the charge of `acme`.
    say_ended(store, &hand, &good(&theirs, 5, 0));
    let one = kept(store);
    about(spent("zeta"), 5.0);
    about(spent("acme"), 40.0);
    // A prompt of ten tokens and an answer of five: 25 under the charge of
    // `acme`.
    say_ended(store, &hand, &good(&ours, 10, 5));
    about(spent("acme"), 15.0);
    about(spent("zeta"), 5.0);
    assert_eq!(
        [ahead, both, one, kept(store)],
        [0, 2, 1, 0],
        "no word under the seed, and a word a lease"
    );
}

/// A spec that states no limit of tokens keeps no word: under a limit of
/// requests alone a frame is decided, filed, sent and ended with no word
/// kept at any step, and its end moves no count.
#[test]
fn a_spec_that_states_no_limit_of_tokens_keeps_no_word() {
    let limits = json!([{ "requests_per_minute": 100 }]);
    let bed = bed(&limits);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = leased(&bed, asking(1, 40), GATEWAY);
    let at_filing = (kept(store), charged(store));
    say_sent(store, &hand, &lease);
    let at_dispatch = kept(store);
    say_ended(store, &hand, &good(&lease, 10, 5));
    let at_end = (kept(store), charged(store));
    assert_eq!([at_filing.0, at_dispatch, at_end.0], [0, 0, 0]);
    assert_eq!(at_filing.1, [1, 0], "one request, charged at its ask");
    assert_eq!(at_end.1, [1, 0], "the end moves no count");
}

/// Thirty output tokens a minute.
fn output() -> Value {
    json!([{ "output_tokens_per_minute": 30 }])
}

/// The passed frames, output refusals and output tokens on the controller's page.
#[track_caller]
fn told_once(store: &MemoryStore, passed: u64, refused: u64, output: u64) {
    let page = series_of(store);
    let requests = "smg_policy_admission_rate_limit_requests_total";
    let tokens = "smg_policy_admission_rate_limit_tokens_total";
    let of = r#"admission="batch",rate_limit="0""#;
    for row in [
        format!(r#"{requests}{{{of},result="passed"}} {passed}"#),
        format!(r#"{requests}{{{of},result="refused",amount="output_tokens"}} {refused}"#),
        format!(r#"{tokens}{{{of},kind="output"}} {output}"#),
    ] {
        let times = page.lines().filter(|line| **line == row).count();
        assert_eq!(times, 1, "{row}: {page}");
    }
    let rows = page.lines().filter(|line| line.starts_with(tokens));
    assert_eq!(rows.count(), 1, "{page}");
    assert!(
        page.contains(&format!("# TYPE {tokens} counter\n")),
        "{page}"
    );
}

/// The answers of two filed leases spend the output budget. The next
/// frame is refused and its shed names the output amount.
#[test]
fn a_controller_charges_the_output_budget_at_a_filed_leases_end() {
    let bed = bed(&output());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let first = leased(&bed, asking(1, 60), GATEWAY);
    say_sent(store, &hand, &first);
    let end = proto::Completed {
        tokens_cached: 55,
        ..good(&first, 60, 5)
    };
    say_ended(store, &hand, &end);
    let second = leased(&bed, asking(2, 60), GATEWAY);
    say_sent(store, &hand, &second);
    say_ended(store, &hand, &good(&second, 60, 100));
    let after = filed(&bed, asking(3, 1), GATEWAY).0;
    assert_eq!(lacking(&after), Some(LimitAmount::OutputTokens));
    assert_eq!(kept(store), 0, "each end took the word of its charge");
    told_once(store, 2, 1, 105);
}

/// A controller takes an output budget under each plan.
#[test]
fn a_controllers_catalog_takes_an_output_budget_under_each_plan() {
    for pair in [false, true] {
        let taken = judged(&limiting(pair, 1, 1.0, &output()));
        assert!(taken.is_ok(), "of pairs, {pair}: {:?}", taken.err());
    }
    let taken = judged(&encoding(1, &output()));
    assert!(taken.is_ok(), "of encode requests: {:?}", taken.err());
}
