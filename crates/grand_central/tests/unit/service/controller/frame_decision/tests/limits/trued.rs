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
            decision_slots::tests::taken_under,
            frame_decision::filing::faulted,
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
mod kinds;
mod pair;

type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

const SECOND: &str = "model-b";

fn sixty() -> Value {
    json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }])
}

fn bed_of(spec: &PolicySpec) -> Bed {
    let store = store_serving(spec);
    let objects = holder(&store);
    for name in ["w0", "w1"] {
        ready(&store, &objects, name, MODEL, Role::Single, WireModes::HTTP);
    }
    (store, objects)
}

fn bed(limits: &Value) -> Bed {
    bed_of(&limiting(false, 1, 1.0, limits))
}

fn worker((store, objects): &Bed, name: &str) -> WorkerId {
    ready(store, objects, name, MODEL, Role::Single, WireModes::HTTP)
}

fn asking(id: u8, size: u32) -> proto::DecideRequest {
    sized(frame_for(MODEL, id, u64::from(id)), size, 0)
}

fn filed(bed: &Bed, frame: proto::DecideRequest, gateway: GatewayId) -> (Decision, Option<Lease>) {
    filed_under(bed, frame, gateway, 1)
}

fn filed_under(
    (store, objects): &Bed,
    frame: proto::DecideRequest,
    gateway: GatewayId,
    term: u64,
) -> (Decision, Option<Lease>) {
    let request = Checked::new(frame).expect("a frame the record holds");
    let taken = taken_under(&request, gateway, term, Instant::now());
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        let lease = issue(store, world, objects, &taken, term, &decision, booked);
        (decision, lease.expect("the store files under its own term"))
    })
}

fn leased(bed: &Bed, frame: proto::DecideRequest, gateway: GatewayId) -> Lease {
    leased_under(bed, frame, gateway, 1)
}

fn leased_under(bed: &Bed, frame: proto::DecideRequest, gateway: GatewayId, term: u64) -> Lease {
    let (decision, lease) = filed_under(bed, frame, gateway, term);
    lease.unwrap_or_else(|| panic!("no pick: {decision:?}"))
}

fn spent_of(store: &MemoryStore, tenant: u64) -> f64 {
    store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted();
        let limits = admitted.expect("an admission is on").limits_of(0);
        limits[0].spent(tenant).expect("a counter of the tenant")
    })
}

/// Stops the refill ahead of a limit's first charge, so a test reads exact balances.
fn freeze(store: &MemoryStore) {
    store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted();
        let limits = admitted.expect("an admission is on").limits_of(0);
        limits.iter().for_each(|limit| limit.freeze_refill());
    });
}

fn kept(store: &MemoryStore) -> usize {
    store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted();
        kept_words(admitted.expect("an admission is on"))
    })
}

fn stands(store: &MemoryStore) -> (f64, usize) {
    (spent_of(store, 0), kept(store))
}

#[track_caller]
fn about(spent: f64, tokens: f64) {
    let stands = (tokens - 5.0..=tokens).contains(&spent);
    assert!(stands, "{spent} tokens are spent, not about {tokens}");
}

fn ending(lease: &Lease, class: Class, (tokens_in, tokens_out): (u32, u32)) -> proto::Completed {
    proto::Completed {
        class: class.into(),
        tokens_in,
        tokens_out,
        ..a_completed(lease.id.0, lease.booked)
    }
}

fn good(lease: &Lease, tokens_in: u32, tokens_out: u32) -> proto::Completed {
    ending(lease, Class::Ok, (tokens_in, tokens_out))
}

fn say_sent(store: &MemoryStore, hand: &Hand, lease: &Lease) {
    let frame = a_dispatched(lease.id.0);
    lifecycle::dispatched(store, hand, &frame, Instant::now()).expect("the frame reads");
}

fn say_ended(store: &MemoryStore, hand: &Hand, frame: &proto::Completed) {
    completed(store, hand, frame).expect("the frame reads");
}

fn say_given_up(store: &MemoryStore, hand: &Hand, lease: &Lease) {
    lifecycle::released(store, hand, &a_released(lease.id.0)).expect("the frame reads");
}

#[test]
fn a_good_end_gives_back_what_the_ask_charged_beyond_its_counts() {
    let bed = bed(&sixty());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = leased(&bed, asking(1, 40), GATEWAY);
    let (charged, at_filing) = stands(store);
    say_sent(store, &hand, &lease);
    let at_dispatch = kept(store);
    say_ended(store, &hand, &good(&lease, 10, 5));
    let (trued, at_end) = stands(store);
    about(charged, 40.0);
    about(trued, 15.0);
    let next = filed(&bed, asking(2, 40), GATEWAY).0;
    assert!(next.pick().is_some(), "the end gave room back: {next:?}");
    assert_eq!(
        [at_filing, at_dispatch, at_end],
        [1, 1, 0],
        "the word stands from the filing to the end"
    );
}

#[test]
fn a_long_answer_leaves_a_debt_that_refuses_the_next_frame() {
    let bed = bed(&sixty());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = leased(&bed, asking(1, 40), GATEWAY);
    say_ended(store, &hand, &good(&lease, 40, 100));
    about(stands(store).0, 140.0);
    // The hint covers 80 tokens of debt plus 10 for the next request, at one token per second.
    let refused = filed(&bed, asking(2, 10), GATEWAY).0;
    let hint = limited(&refused).expect("a budget in debt refuses the frame");
    assert!((85..=95).contains(&hint), "{hint} seconds");
}

#[test]
fn an_uncounted_unclean_end_and_a_release_keep_the_charge_and_take_the_word() {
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
            ..ending(lease, Class::ServerError, (0, 0))
        };
        say_ended(store, hand, &end);
    });
    let cancelled = after(&|store, hand, lease| {
        say_sent(store, hand, lease);
        say_ended(store, hand, &ending(lease, Class::Cancelled, (0, 0)));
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

#[test]
fn an_end_that_states_no_count_corrects_nothing_and_its_output_alone_is_taken() {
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

fn retrying(mut frame: proto::DecideRequest, tried: &[WorkerId]) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.attempt = 1;
    facts.tried = tried.iter().map(|id| id.0).collect();
    frame
}

#[test]
fn a_retry_is_given_nothing_back_and_its_end_takes_beyond_its_size() {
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
    let ([charged, under], words) = retried(true, (10, 5));
    about(charged, 0.0);
    about(under, 0.0);
    let ([_, beyond], _) = retried(true, (40, 30));
    about(beyond, 30.0);
    assert_eq!(words, [1, 0], "the word made again, which the end takes");
    let ([_, unread], words) = retried(false, (40, 30));
    about(unread, 0.0);
    assert_eq!(words, [0, 0], "no word for a retry behind a refusal");
}

fn holding(generation: u64) -> PolicySpec {
    let admission = json!({
        "load_limits": { "single": [{ "limit": 1.0, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
        "rate_limits": sixty()
    });
    admitting(false, generation, &admission)
}

fn held_frame(id: u8, size: u32, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = asking(id, size);
    frame.facts.as_mut().expect("the frame's facts").priority = -100;
    frame.ticket = ticket;
    frame.holds_requests = true;
    frame
}

fn turned(
    pushed: bool,
    [charged, lead]: [u64; 2],
    older: Option<u64>,
    (tokens_in, tokens_out): (u32, u32),
) -> ([f64; 3], [usize; 4]) {
    let bed = bed_of(&holding(1));
    let store = &bed.0;
    store.set_term(charged);
    let hand = open(store, GATEWAY);
    let fitted = [1, 2].map(|id| leased_under(&bed, held_frame(id, 0, None), GATEWAY, charged));
    let ahead = kept(store);
    let waits = filed_under(&bed, held_frame(3, 40, older), GATEWAY, charged).0;
    let Decision::Queue(queue) = &waits else {
        panic!("the load limit is full: {waits:?}");
    };
    if let Some(older) = older {
        assert_eq!(queue.ticket, older, "an older leader's number is kept");
    }
    let (spent_queued, waiting) = stands(store);
    if pushed {
        let next = store.apply(served_spec(&holding(2)));
        next.expect("above the first spec");
    }
    for lease in &fitted {
        say_given_up(store, &hand, lease);
    }
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    // A replica serves a later term only after it takes the lead.
    if lead > charged {
        assert!(taken(store, lead, true), "the log follows no term yet");
    } else {
        store.set_term(lead);
    }
    let lease = leased_under(&bed, held_frame(3, 40, Some(queue.ticket)), GATEWAY, lead);
    let (at_turn, at_filing) = stands(store);
    say_ended(store, &hand, &good(&lease, tokens_in, tokens_out));
    let (spent, at_end) = stands(store);
    (
        [spent_queued, at_turn, spent],
        [ahead, waiting, at_filing, at_end],
    )
}

#[test]
fn a_tickets_turn_settles_under_the_spec_that_issued_its_ticket() {
    let ([charged, at_turn, spent], [ahead, waiting, at_filing, at_end]) =
        turned(false, [1, 1], None, (10, 5));
    about(charged, 40.0);
    about(at_turn, 40.0);
    about(spent, 15.0);
    assert_eq!(waiting, ahead, "a ticket's wait keeps no word");
    assert_eq!(
        [at_filing, at_end],
        [1, 0],
        "the turn's word, which the end takes"
    );

    let ([_, at_turn, spent], [.., at_filing, at_end]) = turned(true, [1, 1], None, (10, 5));
    about(at_turn, 40.0);
    about(spent, 15.0);
    let ([.., beyond], _) = turned(true, [1, 1], None, (40, 30));
    about(beyond, 70.0);
    assert_eq!([at_filing, at_end], [1, 0], "the carried-over word");
}

#[test]
fn a_tickets_turn_gives_back_only_under_the_term_that_charged_it() {
    let older = Some((1 << 32) | 7);
    for (terms, stated, counts, spent) in [
        ([1, 1], None, (10, 5), 15.0),
        ([1, 2], None, (10, 5), 40.0),
        ([1, 3], None, (10, 5), 40.0),
        ([1, 2], None, (40, 30), 70.0),
        ([2, 2], older, (10, 5), 15.0),
        ([2, 3], older, (10, 5), 40.0),
    ] {
        for pushed in [false, true] {
            let ([charged, _, at_end], _) = turned(pushed, terms, stated, counts);
            about(charged, 40.0);
            about(at_end, spent);
        }
    }
}

fn decided_now(bed: &Bed, frame: proto::DecideRequest) -> Decision {
    let (store, objects) = bed;
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let mut call = taken_at(&request, GATEWAY, (now, now), None);
    call.term = store.term();
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let decided =
        store.deciding(|world| decide(store, world, objects, &call, &mut frames, &loads, &own));
    let (decision, _) = decided.expect("the engine decides");
    let _unfiled = take_unfiled();
    decision
}

fn row_value(page: &str, row: &str) -> u64 {
    let line = page.lines().find(|line| line.starts_with(row));
    line.and_then(|line| line.rsplit_once(' '))
        .map_or(0, |(_, count)| count.parse().expect("a count"))
}

#[test]
fn a_held_request_asked_again_after_a_take_of_the_lead_is_charged_no_second_time() {
    let bed = bed_of(&holding(1));
    let store = &bed.0;
    let _fitted = [1, 2].map(|id| leased(&bed, held_frame(id, 0, None), GATEWAY));
    let waits = filed(&bed, held_frame(3, 40, None), GATEWAY).0;
    let Decision::Queue(queue) = &waits else {
        panic!("the load limit is full: {waits:?}");
    };
    about(spent_of(store, 0), 40.0);
    let held = r#"smg_policy_admission_held{admission="batch"}"#;
    let counted =
        r#"smg_policy_admission_requests_total{admission="batch",band="-100",result="held"}"#;
    let page = series_of(store);
    assert_eq!([row_value(&page, held), row_value(&page, counted)], [1, 1]);

    assert!(taken(store, 3, true), "the log follows no term yet");
    assert_eq!(
        row_value(&series_of(store), held),
        0,
        "the take dropped its ticket"
    );
    let again = decided_now(&bed, held_frame(3, 40, Some(queue.ticket)));
    assert!(
        matches!(&again, Decision::Queue(held) if held.ticket == queue.ticket),
        "held under its number, not shed by its own charge: {again:?}"
    );
    about(spent_of(store, 0), 40.0);
    let page = series_of(store);
    assert_eq!(
        [row_value(&page, held), row_value(&page, counted)],
        [1, 1],
        "held again, counted held once:\n{page}"
    );
}

#[test]
fn a_held_request_that_fits_after_a_take_of_the_lead_is_counted_held_alone() {
    let bed = bed_of(&holding(1));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let fitted = [1, 2].map(|id| leased(&bed, held_frame(id, 0, None), GATEWAY));
    let waits = filed(&bed, held_frame(3, 40, None), GATEWAY).0;
    let Decision::Queue(queue) = &waits else {
        panic!("the load limit is full: {waits:?}");
    };
    let result = |page: &str, result: &str| {
        let row = format!(
            r#"smg_policy_admission_requests_total{{admission="batch",band="-100",result="{result}"}}"#
        );
        row_value(page, &row)
    };
    let before = series_of(store);
    assert!(taken(store, 3, true), "the log follows no term yet");
    for lease in &fitted {
        say_given_up(store, &hand, lease);
    }
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));

    let again = decided_now(&bed, held_frame(3, 40, Some(queue.ticket)));
    assert!(matches!(again, Decision::Pick(_)), "it fits: {again:?}");
    let after = series_of(store);
    for kind in ["held", "passed"] {
        assert_eq!(
            result(&after, kind),
            result(&before, kind),
            "its first answer was counted, not this one:\n{after}"
        );
    }
}

#[test]
fn a_limit_by_tenant_corrects_its_tenants_counter_alone() {
    let limits = json!([{ "by": "tenant", "tokens_per_minute": 60, "mode": "enforce" }]);
    let bed = bed(&limits);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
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
    say_ended(store, &hand, &good(&acme, 10, 5));
    let one = kept(store);
    about(spent("acme"), 15.0);
    about(spent("zeta"), 40.0);
    let of_no_tenant = leased(&bed, asking(3, 40), GATEWAY);
    let unnamed = kept(store);
    assert_eq!(
        [both, one, unnamed],
        [2, 1, 2],
        "a word a tenant's frame, and one for a frame of no tenant"
    );
    say_ended(store, &hand, &good(&of_no_tenant, 10, 5));
    about(spent_of(store, 0), 15.0);
    about(spent("acme"), 15.0);
    about(spent("zeta"), 40.0);
}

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
    let lease = leased(&bed, asking(2, 10), GATEWAY);
    say_ended(store, &hand, &good(&lease, 10, 20));
    about(stands(store).0, 70.0);
    assert_eq!(
        [at_filing, under_next],
        [1, 0],
        "the next spec's engine keeps no word of the lease"
    );
}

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

#[test]
fn two_gateways_that_state_one_seed_keep_a_word_each_under_their_leases() {
    let limits = json!([{ "by": "admission", "tokens_per_minute": 100, "mode": "enforce" }]);
    let bed = bed(&limits);
    let store = &bed.0;
    let [ours, theirs] = [GATEWAY, OTHER].map(|gateway| leased(&bed, asking(7, 20), gateway));
    let (charged, both) = stands(store);
    about(charged, 40.0);
    say_ended(store, &open(store, GATEWAY), &good(&ours, 10, 0));
    let (spent, one) = stands(store);
    about(spent, 30.0);
    say_ended(store, &open(store, OTHER), &good(&theirs, 5, 0));
    let (spent, none) = stands(store);
    about(spent, 15.0);
    assert_eq!([both, one, none], [2, 1, 0], "a word a lease");
}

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
        let ahead = kept(store);
        (
            ahead,
            issue(store, world, objects, &taken, 9, &decision, booked),
        )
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

fn of_tenant(mut frame: proto::DecideRequest, tenant: &str) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    let plain = proto::identity::Form::Plain(tenant.to_owned());
    facts.tenant = Some(proto::Identity { form: Some(plain) });
    frame
}

#[test]
fn a_frame_that_faults_ahead_of_its_filing_leaves_no_word_for_the_next() {
    let limits = json!([{ "by": "tenant", "tokens_per_minute": 60, "mode": "enforce" }]);
    let bed = bed(&limits);
    let (store, objects) = &bed;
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
    // Use an uncharged retry so a leaked record cannot hide behind a fresh one.
    let _uncharged = leased(&bed, sized(frame_for(MODEL, 3, 3), 0, 1), GATEWAY);
    assert_eq!(kept(store), 0, "the fault took the word");
    about(spent_of(store, fingerprint(b"acme")), 40.0);
}

#[test]
fn two_requests_of_one_seed_filed_crossed_each_true_up_their_own_tenant() {
    let limits = json!([{ "by": "tenant", "tokens_per_minute": 60, "mode": "enforce" }]);
    let bed = bed(&limits);
    let (store, objects) = &bed;
    for name in ["x0", "x1"] {
        ready(store, objects, name, SECOND, Role::Single, WireModes::HTTP);
    }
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
            let filed = issue(store, world, objects, &taken, 1, &decision, booked);
            let filed = filed.expect("the store files under its own term");
            filed.expect("a pick")
        })
    };
    // Both threads must decide before either files. File in reverse order to test seed isolation.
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
    say_ended(store, &hand, &good(&theirs, 5, 0));
    let one = kept(store);
    about(spent("zeta"), 5.0);
    about(spent("acme"), 40.0);
    say_ended(store, &hand, &good(&ours, 10, 5));
    about(spent("acme"), 15.0);
    about(spent("zeta"), 5.0);
    assert_eq!(
        [ahead, both, one, kept(store)],
        [0, 2, 1, 0],
        "no word under the seed, and a word a lease"
    );
}

#[test]
fn a_spec_that_states_no_limit_of_tokens_keeps_no_word() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 100 }]);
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

#[test]
fn a_controllers_completed_send_wakes_a_waiting_ticket_without_a_sweep() {
    let bed = bed_of(&holding(1));
    let store = &bed.0;
    store.set_term(1);
    let hand = open(store, GATEWAY);
    // One unbooked priority-0 send fills one worker; one booked priority--100 send fills the other.
    let unbooked = leased_under(&bed, asking(1, 0), GATEWAY, 1);
    say_sent(store, &hand, &unbooked);
    let booked = leased_under(&bed, held_frame(2, 0, None), GATEWAY, 1);
    say_sent(store, &hand, &booked);
    let waits = filed_under(&bed, held_frame(3, 0, None), GATEWAY, 1).0;
    let Decision::Queue(queue) = waits else {
        panic!("third request must be held while both workers are full: {waits:?}");
    };
    let turns = store.with_snapshot(|world| world.front().turned_of(GATEWAY));
    // Completing the unbooked send must wake the waiting ticket without a sweep.
    say_ended(store, &hand, &good(&unbooked, 0, 0));
    assert_eq!(
        turns.take(),
        [queue.ticket],
        "completing the unbooked send must turn the waiting ticket"
    );
    let turn = leased_under(&bed, held_frame(3, 0, Some(queue.ticket)), GATEWAY, 1);
    say_sent(store, &hand, &turn);
    say_ended(store, &hand, &good(&turn, 0, 0));
    say_ended(store, &hand, &good(&booked, 0, 0));
    // Subsequent sequential sends on the same controller must pass without a sweep.
    for id in 4..=9 {
        let lease = leased_under(&bed, held_frame(id, 0, None), GATEWAY, 1);
        say_sent(store, &hand, &lease);
        say_ended(store, &hand, &good(&lease, 0, 0));
    }
}

#[test]
fn a_controllers_ticket_across_a_push_refunds_carried_limits_and_not_replaced_ones() {
    let bed = bed_of(&holding(1));
    let store = &bed.0;
    freeze(store);
    store.set_term(1);
    let hand = open(store, GATEWAY);
    let fitted = [1, 2].map(|id| leased_under(&bed, held_frame(id, 0, None), GATEWAY, 1));
    let Decision::Queue(queue) = filed_under(&bed, held_frame(3, 40, None), GATEWAY, 1).0 else {
        panic!("the load limit is full");
    };
    let next_admission = json!({
        "load_limits": { "single": [{ "limit": 1.0, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
        "rate_limits": [
            { "by": "admission", "tokens_per_minute": 120, "mode": "enforce" },
            { "by": "admission", "tokens_per_minute": 120, "mode": "enforce" }
        ]
    });
    store
        .apply(served_spec(&admitting(false, 2, &next_admission)))
        .expect("gen 2");
    freeze(store);
    let _other = leased_under(&bed, asking(4, 30), GATEWAY, 1);
    for lease in &fitted {
        say_given_up(store, &hand, lease);
    }
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    let lease = leased_under(&bed, held_frame(3, 40, Some(queue.ticket)), GATEWAY, 1);
    say_ended(store, &hand, &good(&lease, 10, 5));
    let [carried, added] = store.with_snapshot(|world| {
        let limits = world
            .spec()
            .engine()
            .admitted()
            .expect("admitted")
            .limits_of(0);
        [
            limits[0].spent(0).expect("carried"),
            limits[1].spent(0).expect("added"),
        ]
    });
    assert_eq!([carried, added], [45.0, 30.0]);

    let replaced_bed = bed_of(&holding(1));
    let store2 = &replaced_bed.0;
    store2.set_term(1);
    let hand2 = open(store2, GATEWAY);
    let fitted2 = [1, 2].map(|id| leased_under(&replaced_bed, held_frame(id, 0, None), GATEWAY, 1));
    let Decision::Queue(q2) = filed_under(&replaced_bed, held_frame(3, 40, None), GATEWAY, 1).0
    else {
        panic!("the load limit is full");
    };
    let replaced_adm = json!({
        "load_limits": { "single": [{ "limit": 1.0, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
        "rate_limits": [{ "by": "tenant", "tokens_per_minute": 60, "mode": "enforce" }]
    });
    store2
        .apply(served_spec(&admitting(false, 2, &replaced_adm)))
        .expect("gen 2");
    let alpha = Some(proto::Identity {
        form: Some(proto::identity::Form::Hash(fingerprint(b"alpha"))),
    });
    let mut of_a = asking(4, 40);
    of_a.facts.as_mut().expect("facts").tenant = alpha.clone();
    let _other2 = leased_under(&replaced_bed, of_a, GATEWAY, 1);
    for lease in &fitted2 {
        say_given_up(store2, &hand2, lease);
    }
    store2.with_snapshot(|world| world.applied().sweep(Instant::now()));
    let mut turn_a = held_frame(3, 40, Some(q2.ticket));
    turn_a.facts.as_mut().expect("facts").tenant = alpha;
    let lease2 = leased_under(&replaced_bed, turn_a, GATEWAY, 1);
    say_ended(store2, &hand2, &good(&lease2, 10, 5));
    // A tenant's refill cannot be stopped ahead of its first charge; a refund is 25 tokens.
    about(spent_of(store2, fingerprint(b"alpha")), 40.0);
}

#[test]
fn cancelled_and_failed_frames_carrying_counts_true_up_at_the_controller() {
    let run = |class: Class, status: u32, counts: (u32, u32)| {
        let bed = bed(&sixty());
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let lease = leased(&bed, asking(1, 40), GATEWAY);
        say_sent(store, &hand, &lease);
        let frame = proto::Completed {
            status,
            ..ending(&lease, class, counts)
        };
        say_ended(store, &hand, &frame);
        stands(store)
    };
    let (spent, left) = run(Class::Cancelled, 0, (40, 12));
    about(spent, 52.0);
    assert_eq!(left, 0);
    let (spent, left) = run(Class::ServerError, 500, (10, 5));
    about(spent, 45.0);
    assert_eq!(left, 0);
    let (spent, left) = run(Class::ServerError, 500, (55, 8));
    about(spent, 63.0);
    assert_eq!(left, 0);
    let (spent, left) = run(Class::Cancelled, 0, (0, 0));
    about(spent, 40.0);
    assert_eq!(left, 0);
}
