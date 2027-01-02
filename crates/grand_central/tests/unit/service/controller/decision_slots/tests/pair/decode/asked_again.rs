//! What a gateway sends of a single lease is counted, whatever it asked again before.

use std::sync::mpsc as std_mpsc;

use super::{super::super::super::decider_of, *};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::view::{Candidate, RequestFacts},
    service::controller::{
        gateways,
        hello_pages::{self, tests as pages},
        lifecycle,
    },
    stages::StageRegistry,
    store::{memory::seam, LeaseRecord, Listed},
    tracking::lease::{REMEMBERED, REMEMBERED_FOR},
};

fn issued(store: &MemoryStore, gateway: GatewayId, request: u64, at: Instant) -> LeaseId {
    let record = LeaseRecord {
        term: 1,
        ..gateways::tests::lease(gateway, request, at)
    };
    store.issue_decided(record, |_| {}).expect("a lease").id
}

fn repeated(store: &MemoryStore, gateway: GatewayId, request: u64, at: Instant) -> LeaseId {
    let lease = issued(store, gateway, request, at);
    assert!(
        store.asked_again(gateway, request, at),
        "it ended the lease"
    );
    lease
}

#[test]
fn a_dispatch_handed_while_a_repeat_ends_its_lease_is_counted() {
    let (bed, _told, _) = later_bed();
    let (store, at) = (Arc::clone(&bed.store), bed.script.taken);
    let id = issued(&store, GATEWAY, 5, at);
    let beside = Arc::clone(&store);
    seam::on_turn(move || {
        let handing = thread::spawn(move || {
            let sent = Said::Dispatched(Dispatch::default(), at);
            beside.hand(&Hand::new(GATEWAY), id, sent);
        });
        handing.join().expect("the dispatch waits in the ring");
    });
    let working = store.at_work();
    assert!(store.asked_again(GATEWAY, 5, at), "it ended the lease");
    drop(working);
    let lease = store.get(GATEWAY, id).expect("on file again");
    assert_eq!(lease.state, LeaseState::Dispatched { at });
}

#[test]
fn a_gateway_that_repeats_pushes_out_no_lease_another_one_left() {
    let (bed, _told, _) = later_bed();
    let (store, issued_at) = (&bed.store, bed.script.taken);
    let [quiet, busy] = [1, 2].map(GatewayId);
    let by_deadline = issued(store, quiet, 1, issued_at);
    let at = issued_at + DISPATCH_TTL;
    assert_eq!(store.expire(at).len(), 1);
    let by_repeat = repeated(store, quiet, 2, at);
    let of_busy = (0..=REMEMBERED)
        .map(|_| repeated(store, busy, 3, at))
        .collect::<Vec<_>>();

    let counted = |gateway: GatewayId, leases: &[LeaseId]| {
        let sent = |&&id: &&LeaseId| store.dispatched(gateway, id, Dispatch::default(), at);
        leases.iter().filter(sent).count()
    };
    assert_eq!(counted(quiet, &[by_deadline, by_repeat]), 2);
    assert_eq!(counted(busy, &of_busy[..3]), 0, "it gave up its own oldest");
    assert_eq!(counted(busy, &of_busy[3..]), REMEMBERED - 2);
}

#[test]
fn a_repeat_pushes_out_no_lease_a_deadline_ended() {
    let (bed, _told, _) = later_bed();
    let (store, issued_at) = (&bed.store, bed.script.taken);
    let first = issued(store, GATEWAY, 1, issued_at);
    for request in 2..=REMEMBERED as u64 {
        issued(store, GATEWAY, request, issued_at);
    }
    let at = issued_at + DISPATCH_TTL;
    assert_eq!(store.expire(at).len(), REMEMBERED);
    let beside = GatewayId(GATEWAY.0 + 1);
    let lease = repeated(store, beside, 1, at);
    assert!(!store.dispatched(beside, lease, Dispatch::default(), at));
    assert!(store.dispatched(GATEWAY, first, Dispatch::default(), at));
}

#[test]
fn dead_deadline_slots_do_not_block_a_repeat_at_the_bound() {
    let (bed, _told, _) = later_bed();
    let (store, issued_at) = (&bed.store, bed.script.taken);
    let leases = (1..=REMEMBERED as u64)
        .map(|request| issued(store, GATEWAY, request, issued_at))
        .collect::<Vec<_>>();
    let at = issued_at + DISPATCH_TTL;
    assert_eq!(store.expire(at).len(), REMEMBERED);
    for lease in leases {
        assert!(!store.released(GATEWAY, lease, None, ReleaseReason::ClientGone));
    }
    let beside = GatewayId(GATEWAY.0 + 1);
    let lease = repeated(store, beside, 1, at);
    assert!(
        store.dispatched(beside, lease, Dispatch::default(), at),
        "stale deadline slots yield to a new repeat"
    );
}

#[test]
fn an_off_file_page_forgets_a_repeat_and_restores_from_the_page() {
    let (bed, _told, _) = later_bed();
    let (store, t0) = (&bed.store, bed.script.taken);
    let [gw_a, gw_b, gw_dl] = [1, 2, 3].map(GatewayId);
    let first_dl = issued(store, gw_dl, 1, t0);
    for request in 2..=REMEMBERED as u64 - 3 {
        issued(store, gw_dl, request, t0);
    }
    let at = t0 + DISPATCH_TTL;
    assert_eq!(store.expire(at).len(), REMEMBERED - 3);
    let a1 = repeated(store, gw_a, 10_001, at);
    let a2 = repeated(store, gw_a, 10_002, at);
    let b1 = issued(store, gw_b, 20_001, at);
    let b1_sides = store.sides(gw_b, b1).expect("on file");
    assert!(store.asked_again(gw_b, 20_001, at));
    assert_eq!(store.remember(b1_sides, [false; 2], at), Listed::Laid);
    for (gw, id) in [(gw_a, a1), (gw_a, a2), (gw_b, b1), (gw_dl, first_dl)] {
        assert!(store.dispatched(gw, id, Dispatch::default(), at));
    }

    // Restored from the page: aged from the page time, and protected against own repeats.
    let (bed, _told, _) = later_bed();
    let (store, t0) = (&bed.store, bed.script.taken);
    let id = issued(store, GATEWAY, 1, t0);
    let sides = store.sides(GATEWAY, id).expect("on file");
    assert!(store.asked_again(GATEWAY, 1, t0));
    let listed_at = t0 + Duration::from_secs(10);
    assert_eq!(store.remember(sides, [false; 2], listed_at), Listed::Laid);
    let past_repeat = t0 + REMEMBERED_FOR + Duration::from_secs(5);
    assert!(store.dispatched(GATEWAY, id, Dispatch::default(), past_repeat));

    let (bed, _told, _) = later_bed();
    let (store, t0) = (&bed.store, bed.script.taken);
    let id = issued(store, GATEWAY, 1, t0);
    let sides = store.sides(GATEWAY, id).expect("on file");
    assert!(store.asked_again(GATEWAY, 1, t0));
    assert_eq!(store.remember(sides, [false; 2], t0), Listed::Laid);
    for request in 0..REMEMBERED as u64 {
        repeated(store, GATEWAY, 100 + request, t0);
    }
    assert!(store.dispatched(GATEWAY, id, Dispatch::default(), t0));

    // A Hello replay dates its send credit at restoration so fresh credit does not expire at once.
    let store = Arc::new(MemoryStore::new());
    MemoryStore::set_term(&store, 1);
    let objects = holder(&store);
    let worker = ready(&store, &objects, "a", "m", Role::Single, WireModes::HTTP);
    let mut doc = PolicySpec::preset("least_load").expect("preset");
    doc.generation = 1;
    doc.profiles
        .get_mut("least_load")
        .expect("profile")
        .sent_ttl_ms = Some(3_000);
    let digest = doc.digest().expect("digest");
    let spec =
        AppliedSpec::validate_digested(&doc, digest, &StageRegistry::builtin(), &[]).expect("spec");
    store.apply(spec).expect("apply");
    let credit = store.deciding(|world| Arc::clone(&world.spec().engine().sent_credits[0]));
    let t0 = Instant::now();
    let t0_us = store.with_snapshot(|world| world.micros(t0));
    let mut record = gateways::tests::lease(GATEWAY, 1, t0);
    record.term = 1;
    record.target = worker;
    record.lease.generation = 1;
    record.lease.issued_micros = t0_us;
    record.dispatch_deadline = t0 + DISPATCH_TTL;
    let id = store.issue_decided(record, |_| {}).expect("lease").id;
    assert!(store.asked_again(GATEWAY, 1, t0));

    let t4 = t0 + Duration::from_secs(4);
    let t4_us = store.with_snapshot(|world| world.micros(t4));
    let row = proto::LeaseAssertion {
        lease: Some(proto::Lease {
            id: id.0,
            kind: proto::LeaseKind::Credit.into(),
            side: proto::Side::Single.into(),
            term: 1,
            origin: proto::LeaseOrigin::Controller.into(),
            ..proto::Lease::default()
        }),
        request_id: 1_u64.to_le_bytes().to_vec(),
        worker_id: worker.0,
        dispatched: true,
        ..proto::LeaseAssertion::default()
    };
    let mut hello = pages::counted(1, 0);
    hello.page(&pages::page(vec![row], true)).expect("reads");
    let hand = lifecycle::tests::open(&store, GATEWAY);
    for step in hello.steps() {
        hello_pages::restore(&store, &hand, |_, _| true, step, t4);
    }
    store.hand_back(hand);
    let restored = store.get(GATEWAY, id).expect("restored");
    assert_eq!(restored.state, LeaseState::Dispatched { at: t4 });
    assert_eq!(restored.lease.issued_micros, t4_us);
    let candidate = Candidate {
        id: worker,
        ..Candidate::default()
    };
    let facts = RequestFacts {
        now_micros: t4_us,
        ..RequestFacts::default()
    };
    assert_eq!(credit.read(&facts, &candidate).requests, 1);
}

#[test]
fn a_lease_is_remembered_from_its_repeat_on() {
    let (bed, _told, _) = later_bed();
    let (store, issued_at) = (&bed.store, bed.script.taken);
    let at = issued_at + Duration::from_secs(4);
    let [inside, aged] = [1, 2].map(|request| {
        let lease = issued(store, GATEWAY, request, issued_at);
        assert!(store.asked_again(GATEWAY, request, at));
        lease
    });
    let sent = |lease, late| store.dispatched(GATEWAY, lease, Dispatch::default(), at + late);
    assert!(sent(inside, REMEMBERED_FOR - Duration::from_secs(1)));
    assert!(!sent(aged, REMEMBERED_FOR));
}

#[tokio::test]
async fn a_pair_asked_again_is_not_remembered_without_pair_relisting() {
    let (mut bed, _told, _) = later_bed();
    let (_, sides) = pair_of(&bed.ask(pair_frame(1, false)).await);
    let (lease, at) = (LeaseId(sides[0].0), bed.script.taken);
    let listed = bed.store.sides(GATEWAY, lease).expect("on file");
    let _ = bed.ask(again(pair_frame(1, false))).await;
    assert_eq!(bed.store.sides(GATEWAY, lease), None);
    assert!(!bed
        .store
        .dispatched(GATEWAY, lease, sent(Side::Prefill), at));
    assert_eq!(
        bed.store.remember(listed, [true; 2], at),
        Listed::Sent([Some(0), Some(0)])
    );
}

const GATEWAYS: u64 = 4;
const LEASES: u64 = 250;

#[derive(Clone, Copy, Debug)]
struct Run {
    deciders: usize,
    behind_a_word: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct Found {
    lost: usize,
    stays: usize,
    said: [usize; 2],
}

const WORDS: &str = "PH";

impl Found {
    fn and(mut self, other: Self) -> Self {
        self.lost += other.lost;
        self.stays += other.stays;
        for (sum, one) in self.said.iter_mut().zip(other.said) {
            *sum += one;
        }
        self
    }
}

struct Account {
    id: Vec<u8>,
    lease: LeaseId,
    worker: u64,
    sent: bool,
}

struct Seeded(u64);

impl Seeded {
    fn below(&mut self, bound: usize) -> usize {
        for (left, by) in [(true, 13), (false, 7), (true, 17)] {
            self.0 ^= if left { self.0 << by } else { self.0 >> by };
        }
        usize::try_from(self.0 >> 33).expect("31 bits") % bound
    }

    fn pause(&mut self) {
        for _ in 0..self.below(4) {
            thread::yield_now();
        }
    }
}

#[derive(Clone, Copy)]
struct Controller<'a> {
    store: &'a MemoryStore,
    deciders: &'a DecisionSlots,
    models: &'a [String],
    at: Instant,
}

impl Controller<'_> {
    fn ask(
        self,
        gateway: GatewayId,
        id: &[u8],
        mut frame: proto::DecideRequest,
    ) -> proto::DecideAnswer {
        frame.request_id = id.to_vec();
        let (answers, mut heard) = mpsc::channel(1);
        let mut job = Job {
            request: checked(frame),
            gateway,
            received: self.at,
            answers,
        };
        while let Some((refused, back)) = self.deciders.submit(job) {
            assert!(matches!(refused, Refused::Full), "the decider runs");
            job = back;
            thread::yield_now();
        }
        heard.blocking_recv().expect("the decider answers").frame()
    }

    fn issued(self, gateway: GatewayId, id: Vec<u8>, seed: &mut Seeded) -> Account {
        let model = seed.below(self.models.len());
        let frame = frame_for(&self.models[model], 1, 7);
        let answer = self.ask(gateway, &id, frame);
        let Outcome::Pick(pick) = outcome(&answer) else {
            panic!("a pick: {answer:?}");
        };
        Account {
            id,
            lease: LeaseId(sides_of(&answer)[0].0),
            worker: pick.targets[0].id,
            sent: false,
        }
    }

    fn send(self, hand: &Hand, held: &mut Account) {
        let dispatch = Said::Dispatched(sent(Side::Single), self.at);
        self.store.hand(hand, held.lease, dispatch);
        held.sent = true;
    }

    fn listed(self, hand: &Hand, held: &Account) {
        let row = proto::LeaseAssertion {
            lease: Some(proto::Lease {
                id: held.lease.0,
                kind: proto::LeaseKind::Credit.into(),
                side: proto::Side::Single.into(),
                term: 1,
                origin: proto::LeaseOrigin::Controller.into(),
                ..proto::Lease::default()
            }),
            request_id: held.id.clone(),
            worker_id: held.worker,
            dispatched: held.sent,
            ..proto::LeaseAssertion::default()
        };
        let mut hello = pages::counted(1, 0);
        hello.page(&pages::page(vec![row], true)).expect("reads");
        let restored: u32 = hello
            .steps()
            .map(|step| hello_pages::restore(self.store, hand, |_, _| true, step, self.at))
            .sum();
        assert_eq!(restored, 1, "live Hello page must not be refused");
    }

    fn word(self, hand: &Hand, held: &mut Account, word: char) -> bool {
        match word {
            'P' if !held.sent => self.send(hand, held),
            'H' => self.listed(hand, held),
            _ => return false,
        }
        true
    }

    fn all_applied(self) {
        while self.store.working() > 0 {
            thread::yield_now();
        }
        let _ = self.store.expire(self.at);
    }

    fn gateway(self, gateway: GatewayId, run: Run) -> Found {
        let mut seed = Seeded(gateway.0.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ run.deciders as u64);
        let (request, requests) = std_mpsc::channel::<Vec<u8>>();
        let (finished, done) = std_mpsc::channel::<()>();
        thread::scope(|threads| {
            threads.spawn(move || {
                let mut retry_seed = Seeded(
                    gateway
                        .0
                        .wrapping_mul(0x517C_C1B7_2722_0A95)
                        .wrapping_add(1),
                );
                for id in requests {
                    let count = 1 + retry_seed.below(3);
                    for _ in 0..count {
                        let model = retry_seed.below(self.models.len());
                        let frame = again(frame_for(&self.models[model], 1, 7));
                        let answer = self.ask(gateway, &id, frame);
                        let lease = LeaseId(sides_of(&answer)[0].0);
                        let ended = Said::Released(None, ReleaseReason::ClientGone);
                        let hand = Hand::new(gateway);
                        self.store.hand(&hand, lease, ended);
                        self.store.hand_back(hand);
                        retry_seed.pause();
                    }
                    finished.send(()).expect("gateway waits");
                }
            });
            let hand = Hand::new(gateway);
            let mut found = Found::default();
            for n in 0..LEASES {
                let id = format!("g{}-r{n}", gateway.0).into_bytes();
                let mut held = self.issued(gateway, id, &mut seed);
                let mut words: Vec<(usize, char)> = WORDS.chars().enumerate().collect();
                for at in (1..words.len()).rev() {
                    words.swap(at, seed.below(at + 1));
                }
                let (mut asked, mut pending) = (false, false);
                if !run.behind_a_word {
                    request.send(held.id.clone()).expect("the asks run");
                    if n % 8 == 0 {
                        done.recv().expect("they ran");
                    } else {
                        pending = true;
                    }
                    asked = true;
                }
                for (at, word) in words {
                    let said = self.word(&hand, &mut held, word);
                    found.said[at] += usize::from(said && asked);
                    if said && !asked {
                        request.send(held.id.clone()).expect("the asks run");
                        asked = true;
                        if !held.sent && n % 8 == 0 {
                            done.recv().expect("they ran");
                        } else {
                            pending = true;
                        }
                    }
                    seed.pause();
                }
                if pending {
                    done.recv().expect("they ran");
                }
                if !held.sent {
                    self.send(&hand, &mut held);
                }
                self.all_applied();
                let on_file = self.store.get(gateway, held.lease).map(|r| r.state);
                if !matches!(on_file, Some(LeaseState::Dispatched { .. })) {
                    found.lost += 1;
                }
                let ended = Said::Released(None, ReleaseReason::ClientGone);
                self.store.hand(&hand, held.lease, ended);
                self.send(&hand, &mut held);
                self.all_applied();
                found.stays += self.store.live(gateway);
            }
            drop(request);
            self.store.hand_back(hand);
            found
        })
    }
}

fn ran(run: Run) -> (Found, [u64; 2]) {
    let told = Arc::new(Mutex::new(Vec::new()));
    let bed = bed(Some(later_spec(1, &told)), true, (run.deciders, 16), []);
    let models: Vec<String> = (0..run.deciders)
        .map(|decider| {
            let names = (0..).map(|n| format!("asked-{n}"));
            let mut of_it = names.filter(|name| decider_of(name, run.deciders) == decider);
            let model = of_it.next().expect("a name of each decider");
            let worker = format!("{model}-single");
            let (store, objects) = (&bed.store, &bed.reads.objects);
            ready(
                store,
                objects,
                &worker,
                &model,
                Role::Single,
                WireModes::NONE,
            );
            model
        })
        .collect();
    let controller = Controller {
        store: &bed.store,
        deciders: &bed.deciders,
        models: &models,
        at: bed.script.taken,
    };
    let found = thread::scope(|threads| {
        let gateways = (1..=GATEWAYS)
            .map(|gateway| threads.spawn(move || controller.gateway(GatewayId(gateway), run)));
        let gateways = gateways.collect::<Vec<_>>().into_iter();
        let each = gateways.map(|gateway| gateway.join().expect("the gateway ran"));
        each.fold(Found::default(), Found::and)
    });
    (found, asked_again(&bed))
}

#[test]
fn what_a_gateway_sends_is_counted_whatever_it_asked_again_beside_it() {
    let mut runs = Vec::new();
    for deciders in [2, 4] {
        for behind_a_word in [true, false] {
            let run = Run {
                deciders,
                behind_a_word,
            };
            runs.push((run, ran(run)));
        }
    }
    for (run, (found, asked)) in &runs {
        assert_eq!([found.lost, found.stays], [0; 2], "{run:?} of {runs:#?}");
        let met = found.said.iter().all(|&times| times > 0);
        assert!(
            met && !asked.contains(&0),
            "each is met: {found:?} {asked:?}"
        );
    }
}

#[test]
fn a_mirror_hello_page_is_refused_and_preserves_a_remembered_repeat_lease() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let bed = bed(Some(later_spec(1, &told)), true, (1, 16), []);
    let model = "asked-0".to_string();
    ready(
        &bed.store,
        &bed.reads.objects,
        "asked-0-single",
        &model,
        Role::Single,
        WireModes::NONE,
    );
    let controller = Controller {
        store: &bed.store,
        deciders: &bed.deciders,
        models: std::slice::from_ref(&model),
        at: bed.script.taken,
    };
    let gateway = GatewayId(1);
    let hand = Hand::new(gateway);
    let mut seed = Seeded(42);

    // 1) Repeat-ended live single lease + mismatched mirror Hello page (chosen=true, dispatched=true):
    // must be refused (restored == 0) and preserve the remembered live repeat for a late Dispatched.
    let first = controller.issued(gateway, b"repeat-mirror-refused".to_vec(), &mut seed);
    let _replacement = controller.ask(gateway, &first.id, again(frame_for(&model, 1, 7)));
    controller.all_applied();
    assert!(bed.store.get(gateway, first.lease).is_none());

    let mirror_row = proto::LeaseAssertion {
        lease: Some(proto::Lease {
            id: first.lease.0,
            kind: proto::LeaseKind::Credit.into(),
            side: proto::Side::Single.into(),
            term: 1,
            origin: proto::LeaseOrigin::Controller.into(),
            ..proto::Lease::default()
        }),
        request_id: first.id.clone(),
        worker_id: first.worker,
        chosen: true,
        dispatched: true,
        ..proto::LeaseAssertion::default()
    };
    let mut mirror_hello = pages::counted(1, 0);
    mirror_hello
        .page(&pages::page(vec![mirror_row], true))
        .expect("mirror page reads");
    let mirror_restored: u32 = mirror_hello
        .steps()
        .map(|step| hello_pages::restore(&bed.store, &hand, |_, _| true, step, controller.at))
        .sum();
    assert_eq!(
        mirror_restored, 0,
        "mirror Hello page must be refused against a remembered live repeat lease"
    );
    assert!(
        bed.store.get(gateway, first.lease).is_none(),
        "refused mirror Hello page must not file a mirror lease"
    );

    let mut late = first;
    controller.send(&hand, &mut late);
    controller.all_applied();
    let filed = bed
        .store
        .get(gateway, late.lease)
        .expect("late Dispatched must still restore the preserved live repeat lease");
    assert!(matches!(filed.state, LeaseState::Dispatched { .. }));
    assert!(
        !filed.picked.is_mirror(),
        "restored lease must remain a live lease, not a mirror"
    );

    // 2) Matching live Hello page (chosen=false, dispatched=true) on a repeat-ended live lease:
    // must forget the repeat copy and restore cleanly (restored == 1).
    let second = controller.issued(gateway, b"repeat-live-restored".to_vec(), &mut seed);
    let _replacement2 = controller.ask(gateway, &second.id, again(frame_for(&model, 1, 7)));
    controller.all_applied();
    assert!(bed.store.get(gateway, second.lease).is_none());

    let live_row = proto::LeaseAssertion {
        lease: Some(proto::Lease {
            id: second.lease.0,
            kind: proto::LeaseKind::Credit.into(),
            side: proto::Side::Single.into(),
            term: 1,
            origin: proto::LeaseOrigin::Controller.into(),
            ..proto::Lease::default()
        }),
        request_id: second.id.clone(),
        worker_id: second.worker,
        chosen: false,
        dispatched: true,
        ..proto::LeaseAssertion::default()
    };
    let mut live_hello = pages::counted(1, 0);
    live_hello
        .page(&pages::page(vec![live_row], true))
        .expect("live page reads");
    let live_restored: u32 = live_hello
        .steps()
        .map(|step| hello_pages::restore(&bed.store, &hand, |_, _| true, step, controller.at))
        .sum();
    assert_eq!(live_restored, 1, "matching live Hello page must restore");
    let restored_live = bed
        .store
        .get(gateway, second.lease)
        .expect("live Hello page must file the lease");
    assert!(!restored_live.picked.is_mirror());

    bed.store.hand_back(hand);
}
