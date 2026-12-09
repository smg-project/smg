//! The cases of an encode request under an admission of its binding, at the
//! entries of its decision. Each entry asks the admission once a first
//! decision. A request that its decision declines ahead of its pass is
//! asked nothing, and one the lists leave to its pair is asked by its pair
//! alone, with its encoders' list asked its word at this entry. A request
//! under a pair's binding is asked ahead of its decline. One with no item
//! is judged over its pair's two lists, its encoders' list asked its word.
//! One whose own load limits read no pool of the encoders asks no list of
//! theirs. Under a document that reads no named signal, a request asks no
//! side for its signal cells.

use serde_json::{json, Value};

use super::*;
use crate::{
    document::spec::{Admission, ProfileNames, TenantSpec},
    engine::{
        decision::{ADMISSION_LIMIT, BINDING},
        framework::admission::{AdmissionResult, LoadLimits},
    },
};

/// A host of two prefills, two decodes and two encoders under the stock
/// encode document, whose first binding names the admission `batch`. The
/// admission is on under `count-only`, with one load limit of its prefills
/// that no case fills, and one rate limit of `requests` a minute in
/// `enforce`.
fn admitting(requests: u32) -> Host {
    admitting_at(requests, 100, 1.0)
}

/// [`admitting`] with a load limit of `capacity` sends a prefill, at `share`.
fn admitting_at(requests: u32, capacity: u32, share: f64) -> Host {
    admitting_under(stock(), requests, capacity, share)
}

/// [`admitting_at`] under `document`, whose first binding names the
/// admission.
fn admitting_under(document: PolicySpec, requests: u32, capacity: u32, share: f64) -> Host {
    let sends = json!({ "sent.requests": 1 });
    let prefills = json!({ "pool": "prefill", "used": sends, "capacity_per_worker": capacity });
    admitting_over(document, json!([prefills]), (requests, share), 2)
}

/// A host of `encoders` encoders whose admission has two load limits: one
/// of its prefills that no case fills, and one of four queued at its
/// encoders.
fn admitting_by_its_encoders(encoders: usize) -> Host {
    let mut document = stock();
    document.view.max_report_age_ms = Some(15_000);
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
        { "pool": "encode", "used": { "load.queued": 1 }, "capacity_per_worker": 4 },
    ]);
    admitting_over(document, load_limits, (100, 1.0), encoders)
}

/// [`admitting_by_its_encoders`]'s admission under another model's name. A
/// copy of the stock binding, and of each profile it names, stands ahead
/// of the stock one under the model `model-b` and names the admission.
/// The stock binding names none: no load limit that a request of the cases'
/// model reads counts an encoder.
fn admitting_another_model_by_its_encoders() -> Host {
    let mut document = stock();
    document.view.max_report_age_ms = Some(15_000);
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
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
        { "pool": "encode", "used": { "load.queued": 1 }, "capacity_per_worker": 4 },
    ]);
    admitting_over(document, load_limits, (100, 1.0), 2)
}

/// Whether the encoders' list of `host`, as it stands now, was asked its
/// word of its model's admission.
fn encoders_asked(host: &Host) -> bool {
    let own = host.engine.loaded();
    let encoders = own.members_of(host.lists[2].lent());
    encoders.load_limits[LoadLimits::ENCODERS].get().is_some()
}

/// [`admitting_under`] with `load_limits` as the admission's own, over a
/// host of `encoders` encoders.
fn admitting_over(
    document: PolicySpec,
    load_limits: Value,
    limit: (u32, f64),
    encoders: usize,
) -> Host {
    Host::under(applied(document, load_limits, limit, 1), 2, 2, encoders)
}

/// [`admitting_over`]'s document as an engine takes it, under the number
/// `generation`: its first binding names the admission `batch`, whose load
/// limits are `load_limits`.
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
            "queues": [{ "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000 }],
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
        .stating_priorities();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates")
}

/// [`Asks`] in the band -100, which the cases' admission holds.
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

/// What `engine` counted of the admission `batch` in the band -100: the
/// requests that passed its load limits, then those it would hold.
fn judged(engine: &InProcess) -> (u64, u64) {
    let mut counts = (0, 0);
    engine.admission_counts(|row| {
        if row.admission == "batch" && row.band == Some(-100) {
            match row.result {
                AdmissionResult::Passed => counts.0 = row.count,
                AdmissionResult::WouldHold => counts.1 = row.count,
                // The answers of an admission that holds requests.
                AdmissionResult::Held
                | AdmissionResult::Full
                | AdmissionResult::Closed
                | AdmissionResult::BandFull => {}
            }
        }
    });
    counts
}

/// What the one limit of `engine` counted: the requests it passed, then
/// those it refused.
fn charged(engine: &InProcess) -> (u64, u64) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let mut counts = [0; 5];
    admitted
        .expect("an admission is on")
        .limit_counts(|_, _, of_the_limit| counts = of_the_limit.results);
    (counts[0], counts[1])
}

/// Whether `decision` is the shed of a limit in `enforce`.
fn shed_by_its_limit(decision: &Decision) -> bool {
    matches!(decision, Decision::Shed(shed) if shed.emptied_by == ADMISSION_LIMIT)
}

/// An encode request with an item is asked of its admission at each entry
/// of its decision, as a pair is at its twins: the lists' own decision
/// ([`EncodeLists::decide`]), the one a deciding thread asks
/// ([`Loaded::decide_encode_without_lease`]) and the one that issues a
/// lease ([`InProcess::decide_encode_at`]). No call says at the first two
/// that it decides again, so each call is charged and judged, once. A
/// limit in `enforce` with no room is the answer at each: the limits'
/// shed, with no key placed and nothing judged.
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
    assert_eq!(asked(), ((1, 0), (1, 0)), "the lists' own decision");
    let unleased = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
    assert!(unleased.expect("a decision").pick().is_some());
    assert_eq!(asked(), ((2, 0), (2, 0)), "a deciding thread's entry");
    let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert!(leased.lease.is_some(), "no lease: {:?}", leased.decision);
    assert_eq!(asked(), ((3, 0), (3, 0)), "the entry that issues a lease");

    // The limit has no room now: its shed is the answer at each entry.
    let refused = own(&mut placed);
    assert!(shed_by_its_limit(&refused), "the lists': {refused:?}");
    assert!(placed.encoders().is_empty(), "no key is placed");
    let refused = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
    let refused = refused.expect("a decision");
    assert!(shed_by_its_limit(&refused), "a thread's: {refused:?}");
    let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert!(shed_by_its_limit(&leased.decision) && leased.lease.is_none());
    assert_eq!(asked(), ((3, 0), (3, 3)), "refused, and not judged");
}

/// An encode request that its host hands made, over its own lists, is cut
/// to its tenant's highest band ahead of its admission's ask, in the
/// host's own request (`tenants`). The admission judges it in the band it
/// was cut to, and the engine counts the call.
#[test]
fn an_encode_request_handed_made_is_asked_in_its_band_as_cut() {
    let mut document = stock();
    let highest = TenantSpec {
        max_priority: Some(-100),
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
    assert_eq!(judged(entry), (1, 0), "asked in the band it was cut to");
    let mut page = String::new();
    entry.render_series(&mut page);
    let counted = "smg_policy_tenant_priority_cut_total 1\n";
    assert!(page.contains(counted), "the call is counted: {page}");
}

/// An admission under `count-only` at a `share` under 1 keeps a booking. At
/// an entry that issues no lease the request takes the admission's step
/// and its booking ends at once, as a pair's does there. It is counted
/// against the room that the kept bookings leave, and no part of it stays
/// booked: four requests in a row pass at each such entry, where kept parts
/// would leave the fourth no room. The entry that issues a lease keeps the
/// booking under the pair's lease, as a pair's is kept. So three requests
/// pass there and book, this host's half of the room and one part more,
/// and the fourth counts `would-hold` and is placed at once with no part
/// booked.
#[test]
fn an_encode_request_under_a_share_books_under_its_lease_alone() {
    // Two prefills of two sends each: this host's half of that room is two,
    // and it places one part more.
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
    assert_eq!(judged(entry), (4, 0), "the lists' own decision");
    for _ in 0..4 {
        let unleased = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
        assert!(unleased.expect("a decision").pick().is_some());
    }
    assert_eq!(judged(entry), (8, 0), "a deciding thread's entry");
    assert_eq!(booked(), [0.0], "no part stays booked");
    let mut leases = Vec::new();
    for _ in 0..4 {
        let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert!(leased.lease.is_some(), "no lease: {:?}", leased.decision);
        leases.push(leased);
    }
    assert_eq!(judged(entry), (11, 1), "the entry that issues a lease");
    assert_eq!(
        booked(),
        [3.0],
        "the half and one part more stay booked under their leases"
    );
}

/// A request that its decision declines ahead of its pass is asked nothing
/// of its admission, as a pair declined for its wires is not: it is its
/// host's to place. The decision declines a request held to a wire that
/// its pair's lists are not dialed on, one with an item held to a wire
/// that none of its encoders is dialed on, and one that states the later
/// decode with items that hold its decode to the ones that take images.
/// Each is declined at the entry that issues a lease and at a deciding
/// thread's, and is neither charged nor judged. So the limit's one room a
/// minute still stands for the request that follows them.
#[test]
fn an_encode_request_declined_ahead_of_its_pass_is_asked_nothing() {
    let mut host = admitting(1);
    // The encoders are dialed over gRPC, and the pair's lists over HTTP.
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
        // No worker of the pair's lists is dialed on the wire.
        (on_wire(WireModes::ZMQ), items, WIRES),
        // The pair's lists are, and no encoder is.
        (on_wire(WireModes::HTTP), items, WIRES),
        // The decode is asked later, and the items hold it to images.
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

    // The same request with no wire stated, its decode with its prefill.
    let asks = Banded(host.asks(said));
    let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert!(leased.lease.is_some(), "no lease: {:?}", leased.decision);
    assert_eq!(asked(), ((1, 0), (1, 0)), "asked where it is decided");
}

/// An encode request with an item whose binding is a pair's is asked of
/// that binding's admission ahead of its decline, as a pair under a
/// single's binding is. The ask reads the admission by the request's model
/// and phase, whatever plan its binding states. At each entry the request
/// is charged in the rate limit and judged over the load limit, and its
/// decision then declines it under the binding's name. A limit in `enforce`
/// with no room answers it the limits' shed ahead of that decline. Load
/// limits that keep a booking hold no such request: at a `share` under 1 it
/// is counted, and books nothing.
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
    assert_eq!(asked(), ((1, 0), (1, 0)), "the lists' own decision");
    let unleased = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
    let unleased = unleased.expect("a decision");
    assert_eq!(declined_under(&unleased), Some(BINDING), "{unleased:?}");
    assert_eq!(asked(), ((2, 0), (2, 0)), "a deciding thread's entry");
    let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert_eq!(declined_under(&leased.decision), Some(BINDING));
    assert_eq!(asked(), ((3, 0), (3, 0)), "the entry that issues a lease");

    // The limit has no room now: its shed answers ahead of the decline.
    let refused = own(&mut placed);
    assert!(shed_by_its_limit(&refused), "the lists': {refused:?}");
    let refused = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
    let refused = refused.expect("a decision");
    assert!(shed_by_its_limit(&refused), "a thread's: {refused:?}");
    let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert!(shed_by_its_limit(&leased.decision) && leased.lease.is_none());
    assert_eq!(asked(), ((3, 0), (3, 3)), "refused, and not judged");

    // At a `share` under 1 the load limits keep a booking, and no hold takes a
    // request of a pair's binding. The entry that issues a lease counts it
    // against the room, and its booking ends at once: three pass in a row
    // in a room of two.
    let pair = PolicySpec::pair_presets("power_of_two", "power_of_two");
    let shared = admitting_under(pair.expect("the presets"), 100, 2, 0.5);
    let (entry, asks) = (&shared.engine, Banded(shared.asks(said)));
    for _ in 0..3 {
        let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert_eq!(declined_under(&leased.decision), Some(BINDING));
    }
    assert_eq!(judged(entry), (3, 0), "counted where a lease is issued");
    let mut used = Vec::new();
    entry.admission_load_limits(|load_limit| used.push(load_limit.used));
    assert_eq!(used, [0.0], "no part stays booked");
}

/// An encode request with an item whose binding is a single's is asked of
/// that binding's admission too. Under a load limit that reads the tokens left
/// to prefill it has no estimate, and counts at its whole prompt. The
/// step that judges it under `count-only` at the whole `share` writes no
/// sum, and the one that books it at a `share` under 1 ends its booking
/// at once, with what it moved in. So the load limit reads nothing behind it at
/// either share, at the lists' own decision and at the entry that issues a
/// lease: six requests in a row pass a load limit of three whole prompts.
#[test]
fn an_encode_request_of_a_singles_binding_counts_at_its_whole_prompt() {
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let load_limits =
        json!([{ "used": { "sent.uncached_tokens": 1 }, "capacity_per_worker": 6144 }]);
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
        assert_eq!(judged(entry), (6, 0), "share {share}: each one passes");
        let mut used = Vec::new();
        entry.admission_load_limits(|load_limit| used.push(load_limit.used));
        assert_eq!(
            used,
            [0.0],
            "share {share}: nothing stays on the load limit"
        );
    }
}

/// A request with an item that states a mask of its own is left to its
/// pair by the encode lists, and its pair's own decision asks its
/// admission: once, and not once more at the encode lists' entry. The
/// request is charged in the limit's one room a minute, and is then
/// declined under the places' name, as a pair that states a mask is. Asked
/// twice it would be answered the limit's shed.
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

/// A request with an item that the encode lists leave to its pair has its
/// encoders' list asked its word at the encode lists' entry: its pair's
/// own decision asks the pair's two lists alone. So a load limit of the
/// encoders counts that list's workers from such a request on, each by
/// its report of the snapshot the request reads.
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

/// Under a model with no encoder the encoders' load limit counts no worker, and
/// such a load limit closes nothing. So a request with no item passes at each
/// entry of an encode request, by its pair's load limits alone, as it does by
/// the placing call, and is decided as its pair. A request with an item
/// passes its admission too, and its decision finds it no encoder.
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
    assert_eq!(judged(entry), (1, 0), "the lists' own decision");
    let unleased = entry.decide_encode_without_lease(&asks, bare, &mut placed, now);
    assert!(unleased.expect("a decision").pick().is_some());
    assert_eq!(judged(entry), (2, 0), "a deciding thread's entry");
    let leased = entry.decide_encode_at(&asks, bare, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert!(leased.lease.is_some(), "no lease: {:?}", leased.decision);
    assert_eq!(judged(entry), (3, 0), "the entry that issues a lease");

    let shed = own(item, &mut placed);
    assert!(shed.pick().is_none(), "no encoder for its item: {shed:?}");
    assert_eq!(
        judged(entry),
        (4, 0),
        "it passes to the decision that sheds it"
    );
}

/// A request with no item has its encoders' list asked its word at an
/// entry of its own all the same: a load limit of the encoders gates every
/// request of its admission. So that load limit counts the list's workers from
/// such a request on, each by its report of the snapshot the request reads.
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

/// A request whose own load limits read no pool of the encoders asks no list of
/// theirs, whatever another admission of its document writes. Its model's
/// bindings name no admission, so its entry asks it nothing, from its
/// lists' first request on. A new list of the encoders is asked nothing
/// either: by a request with an item, by one with none, and by one that
/// the lists leave to its pair.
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

/// A request whose own load limits read the encoders' pool has each new list of
/// the encoders asked. Its prefills' list keeps that word at its first
/// request, and each later request reads it there: one with an item, one
/// with none, and one that the lists leave to its pair.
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

/// Whether a list of the prefills of `host`, as it stands now, was asked a
/// load limit of a model: the judge asks it, of each request it judges.
fn prefills_asked(host: &Host) -> bool {
    let own = host.engine.loaded();
    let prefills = own.members_of(host.lists[0].lent());
    prefills.load_limits.iter().any(|word| word.get().is_some())
}

/// The lists' own decision of `host` for one request of `model` in the band
/// -100, with the item `keys` state, by the reports the host holds.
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

/// An encode request of a model whose bindings name no admission is asked
/// nothing at any entry of its decision, under a document that turns an
/// admission on for another model. No limit charges it and no load limit
/// judges it, and its prefills' list is asked no load limit of its model:
/// each entry reads one word of that list for it. The word is of the
/// list's first model. A request of the model that names the admission
/// asks the document over the same lists, and is charged and judged.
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
    assert_eq!(asked(), ((1, 0), (1, 0)), "the model that names it");
}

/// A pushed document that names an admission for a model asks that model's
/// next request, over the lists that stood under the document before it. A
/// list's words are kept under the document they were found under, and a
/// new document finds its own.
#[test]
fn a_pushed_document_that_names_an_admission_asks_the_next_request() {
    let host = admitting_another_model_by_its_encoders();
    let keys = [Identity::plain("item")];
    let asked = || (judged(&host.engine), charged(&host.engine));
    let first = decided_for(&host, "model-a", &keys);
    assert!(first.pick().is_some(), "no pick: {first:?}");
    assert_eq!(asked(), ((0, 0), (0, 0)), "its binding names none");

    // The stock document, whose first binding is the cases' model's own.
    let sends = json!({ "sent.requests": 1 });
    let prefills = json!({ "pool": "prefill", "used": sends, "capacity_per_worker": 100 });
    let next = applied(stock(), json!([prefills]), (100, 1.0), 2);
    let pushed = host.engine.apply(next);
    assert!(pushed.is_ok(), "the push is taken: {pushed:?}");
    let second = decided_for(&host, "model-a", &keys);
    assert!(second.pick().is_some(), "no pick: {second:?}");
    assert_eq!(asked(), ((1, 0), (1, 0)), "asked under the pushed document");
}

/// Whether the list at `side` of `host`, its prefills' at 0, its decodes' at
/// 1 and its encoders' at 2, has kept its words of a model ahead of a
/// decision, as it stands now. A side that is asked for its signal cells
/// keeps them at its first asking, as the prefills' list does at the
/// admission's.
fn kept_ahead(host: &Host, side: usize) -> bool {
    let own = host.engine.loaded();
    let members = own.members_of(host.lists[side].lent());
    members.ahead.get().is_some()
}

/// An encode request under a document that names an admission and reads no
/// named signal asks no side for its signal cells. Its decodes' list and
/// its encoders' keep no word ahead, for a request of a model that names no
/// admission and for one of the model that names it. The admission's ask
/// reads the prefills' list alone.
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
