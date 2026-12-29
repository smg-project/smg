//! Admission uses model and phase regardless of plan. It runs once on the first decision, before a
//! binding mismatch can decline the request.

use serde_json::{json, Value};
use smg_worker::{load::state::one_rank_load_reqs_only, test_support::count_worker_reads};

use super::*;
use crate::{
    document::spec::{Admission, ProfileNames, TenantSpec},
    engine::{
        decision::{ADMISSION_LIMIT, BINDING},
        framework::admission::{
            edges::tests::logged, on_between_pools, AdmissionResult, LoadLimits,
        },
        in_process::{made::Made, request::PlaceRequest, task::tests::publish_reports},
    },
};

fn admitting(requests: u32) -> Host {
    admitting_at(requests, 100, 1.0)
}

fn admitting_at(requests: u32, capacity: u32, share: f64) -> Host {
    admitting_under(stock(), requests, capacity, share)
}

fn admitting_under(document: PolicySpec, requests: u32, capacity: u32, share: f64) -> Host {
    let sends = json!([{ "name": "sent.requests" }]);
    let prefills = json!({ "limit": capacity, "metrics": sends });
    admitting_over(
        document,
        json!({ "prefill": [prefills] }),
        (requests, share),
        2,
    )
}

fn admitting_by_its_encoders(encoders: usize) -> Host {
    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    admitting_over(stock(), load_limits, (100, 1.0), encoders)
}

fn admitting_another_model_by_its_encoders() -> Host {
    let mut document = stock();
    let mut other = document.bindings[0].clone();
    "model-b".clone_into(&mut other.matcher.model);
    let Some(ProfileNames::Sides(sides)) = &mut other.profile else {
        panic!("expected profiles by side");
    };
    for (side, live) in sides {
        let copy = format!("{side}-of-model-b");
        let profile = document.profiles[&*live].clone();
        document.profiles.insert(copy.clone(), profile);
        *live = copy;
    }
    document.bindings.insert(0, other);
    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    admitting_over(document, load_limits, (100, 1.0), 2)
}

fn encoders_asked(host: &Host) -> bool {
    let own = host.engine.loaded();
    let encoders = own.members_of(host.lists[2].lent());
    encoders.load_limits[LoadLimits::ENCODERS].get().is_some()
}

fn admitting_over(
    document: PolicySpec,
    load_limits: Value,
    limit: (u32, f64),
    encoders: usize,
) -> Host {
    Host::under(applied(document, load_limits, limit, 1), 2, 2, encoders)
}

fn applied(
    mut document: PolicySpec,
    load_limits: Value,
    (requests, share): (u32, f64),
    generation: u64,
) -> AppliedSpec {
    let written = json!({
        "load_limits": load_limits,
        "rate_limits": [{ "by": "admission", "requests_per_minute": requests, "mode": "enforce" }],
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let mut admission: Admission =
        serde_json::from_value(written).expect("a well-formed admission");
    admission.share = share;
    document.generation = generation;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates")
}

struct Banded<'a>(Asks<'a>);

impl RequestMaker for Banded<'_> {
    fn model(&self) -> &str {
        self.0.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        let mut request = self.0.make(spec);
        request.facts.priority = -100;
        request
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.0.loads()
    }
}

impl LendsLists for Banded<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.0.workers()
    }
}

fn judged(engine: &InProcess) -> (u64, u64) {
    let mut counts = (0, 0);
    engine.admission_counts(|row| {
        if row.admission == "batch" && row.band == Some(-100) {
            match row.result {
                AdmissionResult::Passed => counts.0 = row.count,
                AdmissionResult::Held => counts.1 = row.count,
                AdmissionResult::WouldHold
                | AdmissionResult::Full
                | AdmissionResult::Closed
                | AdmissionResult::BandFull => {}
            }
        }
    });
    counts
}

fn charged(engine: &InProcess) -> (u64, u64) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let mut counts = [0; 5];
    admitted
        .expect("an admission is on")
        .limit_counts(|_, _, of_the_limit| counts = of_the_limit.results);
    (counts[0], counts[1])
}

fn shed_by_its_limit(decision: &Decision) -> bool {
    matches!(decision, Decision::Shed(shed) if shed.emptied_by == ADMISSION_LIMIT)
}

/// An enforced rate refusal skips the load check and key placement at all three entries.
#[test]
fn an_encode_request_is_asked_once_at_each_entry_of_its_decision() {
    let host = admitting(3);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let (entry, now) = (&host.engine, Instant::now());
    let asks = Banded(host.asks(said));
    let own = |placed: &mut EncodePlaced| {
        let mut request = Request {
            id: b"",
            facts: RequestFacts {
                model: "model-a",
                phase: Phase::Prefill,
                priority: -100,
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        };
        let lists = host.lists(said);
        lists.decide(entry, None, now, &mut request, items, placed)
    };
    let asked = || (judged(entry), charged(entry));

    let decided = own(&mut placed);
    assert!(decided.pick().is_some(), "no pick: {decided:?}");
    assert_eq!(asked(), ((0, 0), (1, 0)), "the lists' own decision");
    let unleased = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
    assert!(unleased.expect("a decision").pick().is_some());
    assert_eq!(asked(), ((0, 0), (2, 0)), "a deciding thread's entry");
    let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert!(leased.lease.is_some(), "no lease: {:?}", leased.decision);
    assert_eq!(asked(), ((1, 0), (3, 0)), "the entry that issues a lease");

    let refused = own(&mut placed);
    assert!(shed_by_its_limit(&refused), "the lists': {refused:?}");
    assert!(placed.encoders().is_empty(), "no key is placed");
    let refused = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
    let refused = refused.expect("a decision");
    assert!(shed_by_its_limit(&refused), "a thread's: {refused:?}");
    let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert!(shed_by_its_limit(&leased.decision) && leased.lease.is_none());
    assert_eq!(asked(), ((1, 0), (3, 3)), "refused, and not judged");
}

#[test]
fn an_encode_request_handed_made_is_asked_in_its_band_as_cut() {
    let mut document = stock();
    let highest = TenantSpec {
        max_priority: Some(-100),
        ..TenantSpec::default()
    };
    document.tenants.insert("*".to_owned(), highest);
    let host = admitting_under(document, 100, 100, 1.0);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let (entry, now) = (&host.engine, Instant::now());
    let mut request = Request {
        id: b"",
        facts: RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            priority: 7,
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
    let lists = host.lists(said);
    let decided = lists.decide(entry, None, now, &mut request, items, &mut placed);
    assert!(decided.pick().is_some(), "no pick: {decided:?}");
    assert_eq!(request.facts.priority, -100, "in the host's own request");
    let mut page = String::new();
    entry.render_series(&mut page);
    let counted = "smg_policy_tenant_priority_cut_total 1\n";
    assert!(page.contains(counted), "the call is counted: {page}");
}

#[test]
fn an_encode_request_under_a_share_books_under_its_lease_alone() {
    let host = admitting_at(100, 2, 0.5);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let (entry, now) = (&host.engine, Instant::now());
    let asks = Banded(host.asks(said));
    let own = |placed: &mut EncodePlaced| {
        let mut request = Request {
            id: b"",
            facts: RequestFacts {
                model: "model-a",
                phase: Phase::Prefill,
                priority: -100,
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        };
        let lists = host.lists(said);
        lists.decide(entry, None, now, &mut request, items, placed)
    };
    let booked = || {
        let mut used = Vec::new();
        entry.admission_load_limits(|load_limit| used.push(load_limit.used));
        used
    };

    for _ in 0..4 {
        let decided = own(&mut placed);
        assert!(decided.pick().is_some(), "no pick: {decided:?}");
    }
    assert_eq!(judged(entry), (0, 0), "the lists' own decision");
    for _ in 0..4 {
        let unleased = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
        assert!(unleased.expect("a decision").pick().is_some());
    }
    assert_eq!(judged(entry), (0, 0), "a deciding thread's entry");
    assert_eq!(booked(), [0.0], "no part stays booked");
    let mut leases = Vec::new();
    for _ in 0..2 {
        let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert!(leased.lease.is_some(), "no lease: {:?}", leased.decision);
        leases.push(leased);
    }
    assert_eq!(judged(entry), (2, 0), "the entry that issues a lease");
    assert_eq!(booked(), [2.0], "both parts stay booked under a lease");
}

#[test]
fn an_encode_request_declined_ahead_of_its_pass_is_asked_nothing() {
    let mut host = admitting(1);
    let encoders: Arc<[Arc<dyn Worker>]> = Arc::new([over_grpc(2, 0), over_grpc(2, 1)]);
    host.lists[2] = PublishedList::new(encoders);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let to_images = EncodeItems {
        decode_images: true,
        ..items
    };
    let mut placed = EncodePlaced::new();
    let (entry, now) = (&host.engine, Instant::now());
    let asked = || (judged(entry), charged(entry));
    let on_wire = |wires| Asks {
        wires,
        ..host.asks(said)
    };
    let later = Asks {
        later: true,
        ..host.asks(said)
    };
    let declined = [
        (on_wire(WireModes::ZMQ), items, WIRES),
        (on_wire(WireModes::HTTP), items, WIRES),
        (later, to_images, DECODE_LATER),
    ];
    for (asks, items, name) in declined {
        let asks = Banded(asks);
        let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert_eq!(declined_under(&leased.decision), Some(name));
        let unleased = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
        assert_eq!(declined_under(&unleased.expect("a decision")), Some(name));
    }
    assert_eq!(asked(), ((0, 0), (0, 0)), "declined ahead of the ask");

    let asks = Banded(host.asks(said));
    let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert!(leased.lease.is_some(), "no lease: {:?}", leased.decision);
    assert_eq!(asked(), ((1, 0), (1, 0)), "asked where it is decided");
}

#[test]
fn an_encode_request_of_a_pairs_binding_is_asked_ahead_of_its_decline() {
    let pair = PolicySpec::pair_presets("power_of_two", "power_of_two");
    let host = admitting_under(pair.expect("the presets"), 3, 100, 1.0);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let (entry, now) = (&host.engine, Instant::now());
    let asks = Banded(host.asks(said));
    let own = |placed: &mut EncodePlaced| {
        let mut request = Request {
            id: b"",
            facts: RequestFacts {
                model: "model-a",
                phase: Phase::Prefill,
                priority: -100,
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        };
        let lists = host.lists(said);
        lists.decide(entry, None, now, &mut request, items, placed)
    };
    let asked = || (judged(entry), charged(entry));

    let decided = own(&mut placed);
    assert_eq!(declined_under(&decided), Some(BINDING), "{decided:?}");
    assert_eq!(asked(), ((0, 0), (1, 0)), "the lists' own decision");
    let unleased = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
    let unleased = unleased.expect("a decision");
    assert_eq!(declined_under(&unleased), Some(BINDING), "{unleased:?}");
    assert_eq!(asked(), ((0, 0), (2, 0)), "a deciding thread's entry");
    let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert_eq!(declined_under(&leased.decision), Some(BINDING));
    assert_eq!(asked(), ((0, 0), (3, 0)), "non-epd binding is not judged");

    let refused = own(&mut placed);
    assert!(shed_by_its_limit(&refused), "the lists': {refused:?}");
    let refused = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
    let refused = refused.expect("a decision");
    assert!(shed_by_its_limit(&refused), "a thread's: {refused:?}");
    let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert!(shed_by_its_limit(&leased.decision) && leased.lease.is_none());
    assert_eq!(asked(), ((0, 0), (3, 3)), "refused, and not judged");

    let pair = PolicySpec::pair_presets("power_of_two", "power_of_two");
    let shared = admitting_under(pair.expect("the presets"), 100, 2, 0.5);
    let (entry, asks) = (&shared.engine, Banded(shared.asks(said)));
    for _ in 0..3 {
        let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert_eq!(declined_under(&leased.decision), Some(BINDING));
    }
    assert_eq!(judged(entry), (0, 0), "non-epd binding is not judged");
    let mut used = Vec::new();
    entry.admission_load_limits(|load_limit| used.push(load_limit.used));
    assert_eq!(used, [0.0], "no part stays booked");
}

#[test]
fn an_encode_request_of_a_singles_binding_counts_at_its_whole_prompt() {
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let load_limits =
        json!({ "single": [{ "limit": 6144, "metrics": [{ "name": "sent.uncached_tokens" }] }] });
    for share in [1.0, 0.5] {
        let single = PolicySpec::preset("round_robin").expect("a built-in preset");
        let host = admitting_over(single, load_limits.clone(), (100, share), 2);
        let mut placed = EncodePlaced::new();
        let (entry, now) = (&host.engine, Instant::now());
        for _ in 0..3 {
            let mut request = Request {
                id: b"",
                facts: RequestFacts {
                    model: "model-a",
                    phase: Phase::Prefill,
                    priority: -100,
                    prompt_tokens: 4_096,
                    ..RequestFacts::default()
                },
                constraints: Constraints::default(),
            };
            let lists = host.lists(said);
            let decided = lists.decide(entry, None, now, &mut request, items, &mut placed);
            assert_eq!(declined_under(&decided), Some(BINDING), "{decided:?}");
            let asks = Banded(host.asks(said));
            let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
            let (leased, _) = leased.expect("a decision");
            assert_eq!(declined_under(&leased.decision), Some(BINDING));
        }
        assert_eq!(judged(entry), (0, 0), "share {share}: non-epd binding");
        let mut used = Vec::new();
        entry.admission_load_limits(|load_limit| used.push(load_limit.used));
        assert_eq!(
            used,
            [0.0],
            "share {share}: nothing stays on the load limit"
        );
    }
}

/// A mask delegates admission to the pair. A second charge would turn `places` into a rate shed.
#[test]
fn a_request_the_lists_leave_to_its_pair_is_asked_by_its_pair_alone() {
    let mut host = admitting(1);
    host.own = [vec![1], Vec::new()];
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let (decision, _, _) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(declined_under(&decision), Some("places"), "{decision:?}");
    assert_eq!(charged(&host.engine), (1, 0), "charged once");
}

#[test]
fn a_request_left_to_its_pair_has_its_encoders_list_asked() {
    let mut host = admitting_by_its_encoders(2);
    host.own = [vec![1], Vec::new()];
    host.loads = Some(reports(0));
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let (decision, _, _) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(declined_under(&decision), Some("places"), "{decision:?}");
    let mut counted = Vec::new();
    host.engine
        .admission_load_limits(|load_limit| counted.push(load_limit.workers));
    assert_eq!(
        counted,
        [2, 2],
        "each load limit counts its list's two workers"
    );
}

#[test]
fn a_model_with_no_encoder_holds_no_request_at_an_entry() {
    let host = admitting_by_its_encoders(0);
    let said = (&[][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let (bare, item) = (
        EncodeItems::default(),
        EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        },
    );
    let mut placed = EncodePlaced::new();
    let (entry, now) = (&host.engine, Instant::now());
    let asks = Banded(host.asks(said));
    let own = |items, placed: &mut EncodePlaced| {
        let mut request = Request {
            id: b"",
            facts: RequestFacts {
                model: "model-a",
                phase: Phase::Prefill,
                priority: -100,
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        };
        let lists = host.lists(said);
        lists.decide(entry, None, now, &mut request, items, placed)
    };

    let decided = own(bare, &mut placed);
    assert!(decided.pick().is_some(), "decided as its pair: {decided:?}");
    assert_eq!(judged(entry), (0, 0), "the lists' own decision");
    let unleased = entry.decide_encode_without_lease(&asks, bare, &mut placed, now);
    assert!(unleased.expect("a decision").pick().is_some());
    assert_eq!(judged(entry), (0, 0), "a deciding thread's entry");
    let leased = entry.decide_encode_at(&asks, bare, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert!(leased.lease.is_some(), "no lease: {:?}", leased.decision);
    assert_eq!(judged(entry), (1, 0), "the entry that issues a lease");

    let shed = own(item, &mut placed);
    assert!(shed.pick().is_none(), "no encoder for its item: {shed:?}");
    assert_eq!(judged(entry), (1, 0), "unleased does not judge");
}

#[test]
fn a_request_with_no_item_has_its_encoders_list_asked() {
    let mut host = admitting_by_its_encoders(2);
    host.loads = Some(reports(0));
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let mut placed = EncodePlaced::new();
    let (decision, _, _) = host.decide(said, &[], None, &mut placed);
    assert!(decision.pick().is_some(), "as its pair: {decision:?}");
    let mut counted = Vec::new();
    host.engine
        .admission_load_limits(|load_limit| counted.push(load_limit.workers));
    assert_eq!(
        counted,
        [2, 2],
        "each load limit counts its list's two workers"
    );
}

#[test]
fn a_request_that_reads_no_load_limit_of_the_encoders_asks_no_list_of_theirs() {
    let mut host = admitting_another_model_by_its_encoders();
    host.loads = Some(reports(0));
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let (first, _, _) = host.decide(said, &keys, None, &mut placed);
    assert!(first.pick().is_some(), "{first:?}");
    assert!(!encoders_asked(&host), "a list's first request");

    host.says(2, |_| FixedFacts::default());
    assert!(!encoders_asked(&host), "a new list of the encoders");
    let (item, _, _) = host.decide(said, &keys, None, &mut placed);
    assert!(item.pick().is_some(), "{item:?}");
    assert!(!encoders_asked(&host), "a request with an item");
    let (bare, _, _) = host.decide(said, &[], None, &mut placed);
    assert!(bare.pick().is_some(), "as its pair: {bare:?}");
    assert!(!encoders_asked(&host), "a request with no item");
    host.own = [vec![1], Vec::new()];
    let (left, _, _) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(declined_under(&left), Some("places"), "{left:?}");
    assert!(!encoders_asked(&host), "a request left to its pair");
}

/// The prefill list caches the need for encoder limits on first use, even as encoder lists change.
#[test]
fn a_request_whose_load_limits_read_the_encoders_has_each_new_list_of_theirs_asked() {
    let mut host = admitting_by_its_encoders(2);
    host.loads = Some(reports(0));
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let (first, _, _) = host.decide(said, &keys, None, &mut placed);
    assert!(first.pick().is_some(), "{first:?}");
    assert!(encoders_asked(&host), "a list's first request asks");

    host.says(2, |_| FixedFacts::default());
    assert!(!encoders_asked(&host), "a new list of the encoders");
    let (item, _, _) = host.decide(said, &keys, None, &mut placed);
    assert!(item.pick().is_some(), "{item:?}");
    assert!(encoders_asked(&host), "a request with an item");

    host.says(2, |_| FixedFacts::default());
    let (bare, _, _) = host.decide(said, &[], None, &mut placed);
    assert!(bare.pick().is_some(), "as its pair: {bare:?}");
    assert!(encoders_asked(&host), "a request with no item");

    host.says(2, |_| FixedFacts::default());
    host.own = [vec![1], Vec::new()];
    let (left, _, _) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(declined_under(&left), Some("places"), "{left:?}");
    assert!(encoders_asked(&host), "a request left to its pair");
}

const NO_ENCODER: &str = "has no list with a worker: it closes nothing";

fn beside_one_encoder(scheduled: bool) -> Host {
    let mut written = json!({ "load_limits": {
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    } });
    if scheduled {
        written["scheduler"] = json!({
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        });
    }
    let mut document = stock();
    let admission = serde_json::from_value(written).expect("a well-formed admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let mut host = Host::under(spec.expect("the document validates"), 2, 2, 1);
    host.loads = Some(reports(0));
    host
}

fn asks_with_an_item(host: &Host) -> Decision {
    let encoders = vec![of(1); host.lists[2].workers().len()];
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    host.decide((&encoders, &[1, 1]), &keys, None, &mut placed)
        .0
}

fn counted_of_model_a(host: &Host) -> Vec<u32> {
    let mut counted = Vec::new();
    host.engine.admission_load_limits(|load_limit| {
        if load_limit.model == "model-a" {
            counted.push(load_limit.workers);
        }
    });
    counted
}

#[test]
fn the_next_request_behind_the_last_encoder_warns_once_and_shows_no_worker() {
    for scheduled in [false, true] {
        let case = format!("scheduled: {scheduled}");
        let mut host = beside_one_encoder(scheduled);
        assert!(asks_with_an_item(&host).pick().is_some(), "{case}");
        assert_eq!(counted_of_model_a(&host), [2, 1], "{case}");

        let encoder = Arc::clone(host.lists[2].workers());
        host.lists[2] = PublishedList::new(Arc::from([]));
        let said = logged(|| host.engine.sweep(Instant::now()));
        assert_eq!(
            said, "",
            "{case}: another encoder can stand in the next list"
        );
        assert_eq!(counted_of_model_a(&host), [2], "{case}: no list is asked");

        let said = logged(|| assert!(asks_with_an_item(&host).pick().is_none(), "{case}"));
        assert_eq!(said.matches(NO_ENCODER).count(), 1, "{case}: {said}");
        assert_eq!(said.lines().count(), 1, "{case}: {said}");
        assert_eq!(counted_of_model_a(&host), [2, 0], "{case}: at that request");

        let said = logged(|| {
            for _ in 0..2 {
                host.engine.sweep(Instant::now());
                assert!(asks_with_an_item(&host).pick().is_none(), "{case}");
            }
        });
        assert_eq!(said, "", "{case}: it is said once");
        assert_eq!(counted_of_model_a(&host), [2, 0], "{case}");

        host.lists[2] = PublishedList::new(encoder);
        let said = logged(|| assert!(asks_with_an_item(&host).pick().is_some(), "{case}"));
        assert_eq!(said.matches("counts a worker again").count(), 1, "{said}");
        assert_eq!(counted_of_model_a(&host), [2, 1], "{case}");
    }
}

/// A request of the pair alone asks no list of the encoders, so theirs is new to its load limits.
#[test]
fn an_empty_list_that_goes_ahead_of_the_upkeep_leaves_the_encoders_no_row() {
    let mut host = beside_one_encoder(false);
    host.lists[2] = PublishedList::new(Arc::from([]));
    let asks = host.asks_as_a_pair((&[], &[1, 1]));
    let own = host.engine.loaded();
    let (pair, _) = own
        .decide_without_lease(&asks, Instant::now())
        .expect("a decision");
    assert!(pair.pick().is_some(), "{pair:?}");
    assert!(asks_with_an_item(&host).pick().is_none(), "no encoder");
    assert_eq!(counted_of_model_a(&host), [2, 0], "the list stands");

    host.lists[2] = PublishedList::new(Arc::from([]));
    let said = logged(|| {
        assert_eq!(counted_of_model_a(&host), [2], "no list is asked");
        host.engine.sweep(Instant::now());
    });
    assert_eq!(said, "");
    assert_eq!(counted_of_model_a(&host), [2]);
}

#[test]
fn the_encoder_that_left_counts_no_more_once_an_empty_list_joins() {
    let mut host = beside_one_encoder(false);
    assert!(asks_with_an_item(&host).pick().is_some());
    host.lists[2] = PublishedList::new(Arc::from([]));
    let said = logged(|| assert!(asks_with_an_item(&host).pick().is_none(), "no encoder"));
    assert_eq!(counted_of_model_a(&host), [2, 0], "ahead of the upkeep");
    assert_eq!(said.matches(NO_ENCODER).count(), 1, "{said}");
    assert_eq!(said.lines().count(), 1, "{said}");
}

#[test]
fn a_report_of_the_encoder_that_left_adds_no_second_warning() {
    let mut host = beside_one_encoder(false);
    let encoder = Arc::clone(host.worker(2, 0));
    assert!(asks_with_an_item(&host).pick().is_some());
    host.lists[2] = PublishedList::new(Arc::from([]));
    let said = logged(|| {
        assert!(asks_with_an_item(&host).pick().is_none(), "no encoder");
        encoder.set_status(WorkerStatus::NotReady);
        publish_reports(&host.engine, &queues(1).into_iter().collect());
        host.engine.sweep(Instant::now());
    });
    assert_eq!(said.matches(NO_ENCODER).count(), 1, "{said}");
    assert_eq!(said.lines().count(), 1, "{said}");
}

/// A new list runs one pass, which reads each worker of the admission, those of another model too.
#[test]
fn an_empty_list_of_the_encoders_joins_once_at_the_cost_of_any_new_list() {
    let mut host = beside_one_encoder(false);
    let reads = Arc::new(AtomicUsize::new(0));
    let others = [0, 1, 2].map(|list| {
        let other = |at| ready_worker(&format!("http://other-{list}-{at}:8000"), "model-b");
        let counting = |at| count_worker_reads(other(at), Arc::clone(&reads));
        PublishedList::new((0..2).map(counting).collect())
    });
    let own = std::mem::replace(&mut host.lists, others);
    let keys = [Identity::plain("item")];
    assert!(decided_for(&host, "model-b", &keys).pick().is_some());
    let _others = std::mem::replace(&mut host.lists, own);
    assert!(asks_with_an_item(&host).pick().is_some());

    let encoder = Arc::clone(host.lists[2].workers());
    let joins = Arc::new(AtomicUsize::new(0));
    let mut costs = |workers| {
        host.lists[2] = PublishedList::new(workers);
        [(); 3].map(|()| {
            let joined = Arc::clone(&joins);
            on_between_pools(move |pool| {
                assert_eq!(pool, LoadLimits::ENCODERS);
                joined.fetch_add(1, Ordering::Relaxed);
            });
            let _ = asks_with_an_item(&host);
            on_between_pools(|_| {});
            [&joins, &reads].map(|count| count.swap(0, Ordering::Relaxed))
        })
    };
    costs(Arc::clone(&encoder));
    let with_an_encoder = costs(encoder);
    assert!(with_an_encoder[0][1] > 0, "{with_an_encoder:?}");
    assert_eq!(with_an_encoder[0][0], 1, "{with_an_encoder:?}");
    assert_eq!(with_an_encoder[1..], [[0, 0]; 2], "a later request");
    assert_eq!(costs(Arc::from([])), with_an_encoder, "joins and reads");
}

fn prefills_asked(host: &Host) -> bool {
    let own = host.engine.loaded();
    let prefills = own.members_of(host.lists[0].lent());
    prefills.load_limits.iter().any(|word| word.get().is_some())
}

fn decided_for(host: &Host, model: &str, keys: &[Identity<'_>]) -> Decision {
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let items = EncodeItems {
        keys,
        ..EncodeItems::default()
    };
    let mut request = Request {
        id: b"",
        facts: RequestFacts {
            model,
            phase: Phase::Prefill,
            priority: -100,
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
    let (lists, mut placed) = (host.lists(said), EncodePlaced::new());
    let (entry, loads, now) = (&host.engine, host.loads.as_ref(), Instant::now());
    lists.decide(entry, loads, now, &mut request, items, &mut placed)
}

/// The prefill list caches the admission lookup for its first model and phase. A different
/// model on the same lists must consult the spec.
#[test]
fn an_encode_request_whose_model_names_no_admission_is_asked_at_no_entry() {
    let mut host = admitting_another_model_by_its_encoders();
    host.loads = Some(reports(0));
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let (entry, now) = (&host.engine, Instant::now());
    let asks = Banded(host.asks(said));
    let asked = || (judged(entry), charged(entry));

    let decided = decided_for(&host, "model-a", &keys);
    assert!(decided.pick().is_some(), "no pick: {decided:?}");
    assert!(!prefills_asked(&host), "the lists' own decision");
    let unleased = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
    assert!(unleased.expect("a decision").pick().is_some());
    assert!(!prefills_asked(&host), "a deciding thread's entry");
    let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert!(leased.lease.is_some(), "no lease: {:?}", leased.decision);
    assert!(!prefills_asked(&host), "the entry that issues a lease");
    assert_eq!(asked(), ((0, 0), (0, 0)), "neither judged nor charged");

    let other = decided_for(&host, "model-b", &keys);
    assert!(other.pick().is_some(), "no pick: {other:?}");
    assert_eq!(asked(), ((0, 0), (1, 0)), "the model that names it");
}

#[test]
fn a_pushed_document_that_names_an_admission_asks_the_next_request() {
    let host = admitting_another_model_by_its_encoders();
    let keys = [Identity::plain("item")];
    let asked = || (judged(&host.engine), charged(&host.engine));
    let first = decided_for(&host, "model-a", &keys);
    assert!(first.pick().is_some(), "no pick: {first:?}");
    assert_eq!(asked(), ((0, 0), (0, 0)), "its binding names none");

    let sends = json!([{ "name": "sent.requests" }]);
    let prefills = json!({ "limit": 100, "metrics": sends });
    let next = applied(stock(), json!({ "prefill": [prefills] }), (100, 1.0), 2);
    let pushed = host.engine.apply(next);
    assert!(pushed.is_ok(), "the push is taken: {pushed:?}");
    let second = decided_for(&host, "model-a", &keys);
    assert!(second.pick().is_some(), "no pick: {second:?}");
    assert_eq!(asked(), ((0, 0), (1, 0)), "asked under the pushed document");
}

fn kept_ahead(host: &Host, side: usize) -> bool {
    let own = host.engine.loaded();
    let members = own.members_of(host.lists[side].lent());
    members.ahead.get().is_some()
}

#[test]
fn an_encode_request_under_a_document_with_no_signal_asks_no_side_for_its_cells() {
    let mut host = admitting_another_model_by_its_encoders();
    host.loads = Some(reports(0));
    let keys = [Identity::plain("item")];
    for model in ["model-a", "model-b"] {
        let decided = decided_for(&host, model, &keys);
        assert!(decided.pick().is_some(), "no pick: {decided:?}");
        assert!(!kept_ahead(&host, 1), "the decodes' list, for {model}");
        assert!(!kept_ahead(&host, 2), "the encoders' list, for {model}");
    }
    assert!(kept_ahead(&host, 0), "the prefills' list, by the admission");
}

fn decided_behind_a_pick(passed: bool) -> (Decision, usize) {
    let mut document = stock();
    let queued = json!([{ "limit": 4, "metrics": [{ "name": "load.queued" }] }]);
    let written = json!({ "load_limits": { "prefill": queued, "decode": queued } });
    let admission = serde_json::from_value(written).expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    let binding = &mut document.bindings[0];
    binding.admission = Some("batch".to_owned());
    let mut overload = binding.overload.take().unwrap_or_default();
    overload.shed_when_all_vetoed = true;
    binding.overload = Some(overload);
    let catalog = StageRegistry::builtin();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document");
    let host = Host::under(spec, 1, 1, 1);
    let full = |list| {
        let sampled_at = Some(Instant::now());
        let load = one_rank_load_reqs_only(90, 0.1, 1_000.0);
        (url(list, 0), WorkerLoadResponse { sampled_at, ..load })
    };
    publish_reports(&host.engine, &[full(0), full(1)].into());
    let said = (&[of(1)][..], &[1][..]);
    let stated = PlaceRequest {
        media: MediaCounts {
            images: 1,
            ..MediaCounts::NONE
        },
        asked_again: true,
        passed,
        ..PlaceRequest::of("model-a", WorkerLists::Encode(host.lists(said)))
    };
    let made = Made::new(&host.engine, &stated, &[]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (mut placed, mut whole) = (EncodePlaced::new(), None);
    let own = host.engine.loaded();
    let late = Some(&made);
    let decided = own.decide_encode_into(&made, items, &mut placed, Instant::now, late, &mut whole);
    decided.expect("an answer");
    let decision = whole.expect("the request's answer").0.decision;
    (decision, placed.encoders().len())
}

#[test]
fn an_encode_request_its_controller_admitted_is_placed_over_full_local_limits() {
    let (decision, encoders) = decided_behind_a_pick(true);
    assert!(decision.pick().is_some(), "placed: {decision:?}");
    assert_eq!(encoders, 1, "its item has an encoder");
}

#[test]
fn an_encode_request_its_controller_did_not_admit_is_shed_over_full_local_limits() {
    let (decision, encoders) = decided_behind_a_pick(false);
    let saturated =
        matches!(&decision, Decision::Shed(shed) if shed.reason == ShedReason::Saturated);
    assert!(saturated, "shed: {decision:?}");
    assert_eq!(encoders, 0, "a shed places no key");
}

#[test]
fn a_ticket_filed_under_an_unheld_encode_pairs_late_mark_has_its_turn_behind_it() {
    use std::{cell::Cell, rc::Rc};

    use crate::{
        document::spec::DecodePick,
        engine::{
            framework::admission::booked::{
                tests::{at_the_crossing, at_the_rejudge, released},
                DECODES, FIRST,
            },
            Unplaced,
        },
    };

    let load_limits = json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let mut document =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("presets");
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": load_limits,
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("admission");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let host: &'static Host = Box::leak(Box::new(Host::under(spec, 1, 1, 1)));
    let encoders: &'static [EncoderFacts] = Box::leak(Box::new([of(1)]));
    let classes: &'static [u32] = &[1];
    let keys: &'static [Identity<'static>] = Box::leak(Box::new([Identity::plain("item")]));
    let epd_req = move |priority: i32| PlaceRequest {
        priority,
        media: MediaCounts {
            images: 1,
            ..MediaCounts::NONE
        },
        encode: Some(EncodeItems {
            keys,
            ..EncodeItems::default()
        }),
        ..PlaceRequest::of(
            "model-a",
            WorkerLists::Encode(host.lists((encoders, classes))),
        )
    };
    let pair_req = move |priority: i32, ticket| PlaceRequest {
        priority,
        decode_again: true,
        ticket,
        ..PlaceRequest::of(
            "model-a",
            WorkerLists::Pair(host.lists((encoders, classes)).pair),
        )
    };
    let engine = &host.engine;
    std::mem::forget(engine.place(&pair_req(-100, None)).expect("room"));
    let release = move || {
        let document = engine.in_force();
        released(document.spec.engine().admitted().expect("an admission"), 1);
    };
    at_the_crossing(move || at_the_crossing(release));
    let ticket = Rc::new(Cell::new(None));
    let filed = Rc::clone(&ticket);
    at_the_rejudge(move || {
        let held = match engine.place(&pair_req(-100, None)) {
            Err(Unplaced::Held(ticket)) => Some(ticket),
            _ => None,
        };
        filed.set(held);
    });
    let pair = engine.place(&epd_req(0)).expect("unheld epd");
    assert_eq!(
        pair.encoders.workers().len(),
        1,
        "went through encode::decision"
    );
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert!(
        engine
            .tickets
            .turned_for(ticket.id, "model-a", FIRST | DECODES),
        "one request of two: the ticket has its turn behind the unheld encode pair"
    );
    let third = engine
        .place(&pair_req(-100, Some(ticket)))
        .expect("its turn came");
    drop((pair, third));
}

#[tokio::test(flavor = "current_thread")]
async fn saturated_encoder_request_limit_does_not_block_text_only_tickets_in_first_fit_or_best_fit()
{
    use std::{
        collections::HashMap,
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use crate::{
        engine::{in_process::request::Prompt, Ticket, Turn, Unplaced},
        tracking::{
            lease::{Outcome, TransportClass},
            Placement,
        },
    };

    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let tokens50 = vec![1_u32; 50];
    let tokens5 = vec![1_u32; 5];
    let tokens1 = vec![1_u32; 1];

    for order in ["first-fit", "best-fit"] {
        let mut document =
            PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("presets");
        let admission: Admission = serde_json::from_value(json!({
            "load_limits": {
                "prefill": [{
                    "limit": 100,
                    "metrics": [
                        { "name": "sent.tokens" },
                        { "name": "request.max_output_tokens" }
                    ]
                }],
                "decode": [{
                    "limit": 100,
                    "metrics": [{ "name": "sent.requests" }]
                }],
                "encode": [{
                    "limit": 10,
                    "metrics": [
                        { "name": "load.queued" },
                        { "name": "request.prompt_tokens" }
                    ]
                }]
            },
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{
                    "priority": -1,
                    "size": 8,
                    "timeout_ms": 5000,
                    "starvation_threshold_ms": 4000,
                    "order": order
                }]
            }
        }))
        .expect("admission");
        document.generation = 1;
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        let catalog = StageRegistry::builtin().holding_requests();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
        let host: &'static Host = Box::leak(Box::new(Host::under(spec, 1, 1, 1)));
        let encoders: &'static [EncoderFacts] = Box::leak(Box::new([of(1)]));
        let classes: &'static [u32] = &[1];
        let keys: &'static [Identity<'static>] = Box::leak(Box::new([Identity::plain("item")]));
        let engine = &host.engine;

        let initial_reports = HashMap::from([
            (url(0, 0), one_rank_load_reqs_only(0, 0.0, 0.0)),
            (url(1, 0), one_rank_load_reqs_only(0, 0.0, 0.0)),
            (url(2, 0), one_rank_load_reqs_only(0, 0.0, 0.0)),
        ]);
        publish_reports(engine, &initial_reports);

        let prime_epd = engine
            .place(&PlaceRequest {
                priority: 0,
                prompt: Prompt {
                    tokens: Some(&tokens1),
                    ..Prompt::NONE
                },
                media: MediaCounts {
                    images: 1,
                    ..MediaCounts::NONE
                },
                encode: Some(EncodeItems {
                    keys,
                    ..EncodeItems::default()
                }),
                ..PlaceRequest::of(
                    "model-a",
                    WorkerLists::Encode(host.lists((encoders, classes))),
                )
            })
            .expect("prime staffs encoder pool");
        drop(prime_epd);
        assert!(
            encoders_asked(host),
            "{order}: encoder list must be staffed"
        );

        let saturated_encoder = HashMap::from([
            (url(0, 0), one_rank_load_reqs_only(0, 0.0, 0.0)),
            (url(1, 0), one_rank_load_reqs_only(0, 0.0, 0.0)),
            (url(2, 0), one_rank_load_reqs_only(10, 0.0, 0.0)),
        ]);
        publish_reports(engine, &saturated_encoder);

        let place_pair = |tokens: &[u32], max_out: u32, ticket: Option<Ticket>| {
            engine
                .place(&PlaceRequest {
                    priority: -100,
                    ticket,
                    prompt: Prompt {
                        tokens: Some(tokens),
                        ..Prompt::NONE
                    },
                    max_output_tokens: max_out,
                    ..PlaceRequest::of(
                        "model-a",
                        WorkerLists::Pair(host.lists((encoders, classes)).pair),
                    )
                })
                .map(Placement::kept)
        };

        let mut a = place_pair(&tokens50, 0, None).expect("first 50 tokens");
        a.sent(Side::Prefill);
        a.sent(Side::Decode);
        let mut b = place_pair(&tokens50, 0, None).expect("second 50 tokens fill prefill");
        b.sent(Side::Prefill);
        b.sent(Side::Decode);

        let Err(Unplaced::Held(t60)) = place_pair(&tokens5, 60, None) else {
            panic!("{order}: 60-token output head must wait while prefill is full");
        };
        let Err(Unplaced::Held(t30)) = place_pair(&tokens5, 30, None) else {
            panic!("{order}: 30-token output ticket must wait while prefill is full");
        };
        let mut placed30 = {
            let mut wait60 = pin!(engine.turn(t60));
            let mut wait30 = pin!(engine.turn(t30));
            assert!(wait60.as_mut().poll(&mut cx).is_pending());
            assert!(wait30.as_mut().poll(&mut cx).is_pending());

            a.ended(Side::Prefill, ok);
            a.ended(Side::Decode, ok);
            assert!(
                wait60.as_mut().poll(&mut cx).is_pending(),
                "{order}: 60-token output exceeds 50 prefill room"
            );
            assert_eq!(
                wait30.as_mut().poll(&mut cx),
                Poll::Ready(Turn::Now),
                "{order}: saturated encoder must not block fitting text-only ticket"
            );
            place_pair(&tokens5, 30, Some(t30)).expect("text-only ticket places")
        };
        placed30.sent(Side::Prefill);
        placed30.sent(Side::Decode);
        drop((a, b, placed30));
    }
}
