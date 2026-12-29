use std::sync::atomic::AtomicU64;

use smg_worker::identity::basic::StallReason;

use super::*;
use crate::engine::in_process::with_shadow::tests::{Rule, Takes};

const SIDE_PICKERS: [(&str, &str); 2] = [
    ("takes-prefill", "takes-prefill-next"),
    ("takes-decode", "takes-decode-next"),
];

/// Shadow picker calls in prefill, decode order.
pub(super) type Asked = [Arc<AtomicU64>; 2];

pub(super) fn asks_of(asked: &Asked) -> [u64; 2] {
    asked.each_ref().map(|asked| asked.load(Ordering::Relaxed))
}

pub(super) fn takes(
    name: &'static str,
    rule: Rule,
    asked: Arc<AtomicU64>,
) -> impl Fn() -> Box<dyn Picker> {
    move || -> Box<dyn Picker> {
        Box::new(Takes {
            name,
            rule,
            asked: Arc::clone(&asked),
            named: Arc::default(),
            heard: Arc::default(),
        })
    }
}

/// `live` and `next` put prefill first. `edit` runs before validation.
pub(super) fn shadowing(
    (prefills, decodes, encoders): (usize, usize, usize),
    live: [Rule; 2],
    next: [Option<Rule>; 2],
    edit: impl FnOnce(&mut PolicySpec, &mut StageRegistry),
) -> (Host, Asked) {
    let asked = Asked::default();
    let mut catalog = StageRegistry::builtin();
    let mut document = stock();
    let mut sides = BTreeMap::new();
    for (at, side) in ["prefill", "decode"].into_iter().enumerate() {
        let (own, shadow) = SIDE_PICKERS[at];
        let added = catalog.picker(own, takes(own, live[at], Arc::default()));
        added.expect("a free name");
        let profile = document.profiles.get_mut(side);
        let profile = profile.expect("the side's profile");
        profile.filter.clear();
        profile.pick = own.into();
        let Some(rule) = next[at] else { continue };
        let counts = Arc::clone(&asked[at]);
        let added = catalog.picker(shadow, takes(shadow, rule, counts));
        added.expect("a free name");
        let mut twin = profile.clone();
        twin.pick = shadow.into();
        let name = format!("{side}-next");
        document.profiles.insert(name.clone(), twin);
        sides.insert(side.to_owned(), name);
    }
    if !sides.is_empty() {
        document.bindings[0].compare = Some(ShadowSpec::Sides(sides));
    }
    edit(&mut document, &mut catalog);
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    let spec = spec.expect("a valid document");
    (Host::under(spec, prefills, decodes, encoders), asked)
}

/// Prefill then decode. Each row counts agreements, other targets, other outcomes and skips.
fn side_kinds(host: &Host) -> [[u64; 4]; 2] {
    let mut kinds = [[0; 4]; 2];
    let _ = host.engine.shadow_counts(|count| {
        let side = match count.side {
            ShadowSide::Prefill => 0,
            ShadowSide::Decode => 1,
            other => return assert_eq!(count.count, 0, "{other:?} counts none"),
        };
        kinds[side][count.kind.index()] = count.count;
    });
    kinds
}

fn asked(
    host: &Host,
    said: (&[EncoderFacts], &[u32]),
    items: EncodeItems<'_>,
) -> (DecideOutcome, Vec<u32>) {
    asked_by(host, &host.asks(said), items)
}

pub(super) fn asked_by(
    host: &Host,
    asks: &impl LendsLists,
    items: EncodeItems<'_>,
) -> (DecideOutcome, Vec<u32>) {
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    let decided = (host.engine).decide_encode_at(asks, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    let encoders = placed.encoders().iter();
    (decided, encoders.map(|target| target.position).collect())
}

#[test]
fn an_encode_requests_first_decision_counts_each_named_side() {
    let next = [Some(Rule::Place(0)), Some(Rule::Place(1))];
    let (host, asked_of) = shadowing((2, 2, 1), [Rule::Place(0); 2], next, |_, _| {});
    let said = (&[of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (decided, encoders) = asked(&host, said, items);
    assert!(decided.lease.is_some(), "the pair is issued");
    assert_eq!(pair_of(&decided.decision), Some((0, 0)));
    assert_eq!(encoders, [0], "the key is placed");
    assert_eq!(asks_of(&asked_of), [1, 1]);
    assert_eq!(side_kinds(&host), [[1, 0, 0, 0], [0, 1, 0, 0]]);
}

#[test]
fn a_sides_shadow_reads_the_rows_the_pass_admitted() {
    let next = [Some(Rule::Place(0)); 2];
    let (mut host, asked_of) = shadowing((2, 2, 1), [Rule::Place(0); 2], next, |_, _| {});
    host.says_the_decode_takes_images(1);
    let said = (&[of(1)][..], &[2, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        decode_images: true,
        ..EncodeItems::default()
    };
    let (decided, encoders) = asked(&host, said, items);
    assert_eq!(pair_of(&decided.decision), Some((1, 1)), "the admitted");
    assert_eq!(encoders, [0]);
    assert_eq!(asks_of(&asked_of), [1, 1]);
    assert_eq!(side_kinds(&host), [[1, 0, 0, 0]; 2], "each agrees");
}

#[test]
fn a_request_that_lays_no_pass_counts_its_sides_as_a_pairs() {
    let next = [Some(Rule::Place(0)), Some(Rule::Place(1))];
    let (host, asked_of) = shadowing((2, 2, 1), [Rule::Place(0); 2], next, |_, _| {});
    let said = (&[of(1)][..], &[1, 1][..]);
    let (decided, encoders) = asked(&host, said, EncodeItems::default());
    assert_eq!(pair_of(&decided.decision), Some((0, 0)));
    assert!(encoders.is_empty(), "no item, no encoder");
    assert_eq!(asks_of(&asked_of), [1, 1]);
    assert_eq!(side_kinds(&host), [[1, 0, 0, 0], [0, 1, 0, 0]]);
}

#[test]
fn a_pass_that_ends_ahead_of_its_pair_asks_no_sides_shadow() {
    let next = [Some(Rule::Place(0)); 2];
    let (host, asked_of) = shadowing((2, 2, 1), [Rule::Place(0); 2], next, |_, _| {});
    let said = (&[of(1)][..], &[2, 2][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (decided, encoders) = asked(&host, said, items);
    assert!(decided.decision.pick().is_none() && decided.lease.is_none());
    assert!(encoders.is_empty());
    assert_eq!(asks_of(&asked_of), [0, 0]);
    assert_eq!(side_kinds(&host), [[0; 4]; 2]);
}

#[test]
fn a_keys_refusal_behind_the_pairs_pick_counts_each_side_as_skipped() {
    let nobody = |document: &mut PolicySpec, catalog: &mut StageRegistry| {
        let picker = takes("takes-nobody", Rule::Nobody, Arc::default());
        let added = catalog.picker("takes-nobody", picker);
        added.expect("a free name");
        let encode = document.profiles.get_mut("encode");
        encode.expect("the encode profile").pick = "takes-nobody".into();
    };
    let next = [Some(Rule::Place(0)), Some(Rule::Place(1))];
    let (host, asked_of) = shadowing((2, 2, 1), [Rule::Place(0); 2], next, nobody);
    let (plain, _) = shadowing((2, 2, 1), [Rule::Place(0); 2], [None; 2], nobody);
    let said = (&[of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (refused, encoders) = asked(&host, said, items);
    let (alone, _) = asked(&plain, said, items);
    let word = |decision: &Decision| match decision {
        Decision::Shed(shed) => Some((shed.reason, shed.emptied_by, shed.side)),
        _ => None,
    };
    let shed = word(&refused.decision);
    assert!(shed.is_some(), "the key's refusal is the request's");
    assert_eq!(shed, word(&alone.decision), "the same shed");
    assert!(refused.lease.is_none() && encoders.is_empty());
    assert_eq!(asks_of(&asked_of), [0, 0]);
    assert_eq!(side_kinds(&host), [[0, 0, 0, 1]; 2], "each is skipped");
    assert_eq!(side_kinds(&plain), [[0; 4]; 2]);
}

#[test]
fn a_sides_shadow_reads_its_own_requests_places_behind_another_request() {
    let keys = [Identity::plain("item")];
    let held = EncodeItems {
        keys: &keys,
        decode_images: true,
        ..EncodeItems::default()
    };
    let alone = EncodeItems::default();
    let said = (&[of(1)][..], &[2, 1][..]);
    for order in [[true, false], [false, true]] {
        let next = [Some(Rule::Place(0)); 2];
        let (mut host, asked_of) = shadowing((2, 2, 1), [Rule::Place(0); 2], next, |_, _| {});
        host.says_the_decode_takes_images(1);
        for (turn, is_held) in order.into_iter().enumerate() {
            let (items, pair) = if is_held {
                (held, (1, 1))
            } else {
                (alone, (0, 0))
            };
            let (decided, _) = asked(&host, said, items);
            assert_eq!(pair_of(&decided.decision), Some(pair), "{order:?}");
            let agreed = turn as u64 + 1;
            assert_eq!(asks_of(&asked_of), [agreed; 2], "{order:?}");
            assert_eq!(side_kinds(&host), [[agreed, 0, 0, 0]; 2], "{order:?}");
        }
        let no_class = (&[of(1)][..], &[2, 2][..]);
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let (refused, _) = asked(&host, no_class, items);
        assert!(refused.decision.pick().is_none(), "{order:?}");
        assert_eq!(asks_of(&asked_of), [2; 2], "{order:?}");
        assert_eq!(side_kinds(&host), [[2, 0, 0, 0]; 2], "{order:?}");
    }
}

/// `catalog` must contain the extra filters in `more` when shadows are enabled.
fn twins(shadowed: bool, more: &[&str], catalog: &StageRegistry) -> AppliedSpec {
    let mut document = stock();
    if shadowed {
        let mut sides = BTreeMap::new();
        for side in ["prefill", "decode"] {
            let profile = document.profiles.get(side);
            let mut twin = profile.expect("the side's profile").clone();
            for &stage in more {
                twin.filter.push(stage.into());
            }
            let name = format!("{side}-next");
            document.profiles.insert(name.clone(), twin);
            sides.insert(side.to_owned(), name);
        }
        document.bindings[0].compare = Some(ShadowSpec::Sides(sides));
    }
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, catalog, &[]);
    spec.expect("a valid document")
}

#[test]
fn a_shadowed_encode_request_is_placed_as_with_no_shadow() {
    let catalog = StageRegistry::builtin();
    let host = Host::under(twins(true, &[], &catalog), 3, 3, 2);
    let plain = Host::under(twins(false, &[], &catalog), 3, 3, 2);
    let said = (&[of(1), of(1)][..], &[1, 1, 1][..]);
    let keys = [Identity::plain("item-a"), Identity::plain("item-b")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    for turn in 0..8 {
        let (shadowed, encoders) = asked(&host, said, items);
        let (alone, others) = asked(&plain, said, items);
        let pair = pair_of(&shadowed.decision);
        assert!(pair.is_some(), "turn {turn}");
        assert_eq!(pair, pair_of(&alone.decision), "turn {turn}");
        assert_eq!((encoders.len(), &encoders), (2, &others), "turn {turn}");
    }
    let kinds = side_kinds(&host);
    for side in kinds {
        assert_eq!(side.iter().sum::<u64>(), 8, "{kinds:?}");
    }
    assert_eq!(side_kinds(&plain), [[0; 4]; 2]);
}

#[test]
fn a_sides_shadow_that_panics_costs_an_encode_request_nothing() {
    let next = [Some(Rule::Panics), Some(Rule::Place(1))];
    let (host, asked_of) = shadowing((2, 2, 1), [Rule::Place(0); 2], next, |_, _| {});
    let said = (&[of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (decided, encoders) = asked(&host, said, items);
    assert!(decided.lease.is_some(), "the pair is issued");
    assert_eq!(pair_of(&decided.decision), Some((0, 0)));
    assert_eq!(encoders, [0], "the key is still placed");
    assert_eq!(host.engine.faults(), 1);
    assert_eq!(asks_of(&asked_of), [1, 1], "asked behind a fault");
    assert_eq!(side_kinds(&host), [[0; 4], [0, 1, 0, 0]]);
}

#[test]
fn the_entry_with_no_lease_asks_its_sides_shadows_where_it_is_lent_room() {
    let next = [Some(Rule::Place(0)), Some(Rule::Place(1))];
    let (host, asked_of) = shadowing((2, 2, 1), [Rule::Place(0); 2], next, |_, _| {});
    let said = (&[of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let (asks, now) = (host.asks(said), Instant::now());
    let mut sides = [None; 2];
    let room = Some(&mut sides);
    let engine = &host.engine;
    let lent = engine.decide_encode_without_lease_beside(&asks, items, &mut placed, now, room);
    assert!(lent.expect("a decision").pick().is_some());
    assert_eq!(asks_of(&asked_of), [1, 1]);
    assert!(sides.iter().all(Option::is_some), "a word a side");
    assert_eq!(side_kinds(&host), [[0; 4]; 2], "none counted yet");

    engine.count_sides(sides, false);
    assert_eq!(side_kinds(&host), [[1, 0, 0, 0], [0, 1, 0, 0]]);
}

#[test]
fn the_lists_own_decision_and_the_entry_with_no_lease_ask_no_sides_shadow() {
    let next = [Some(Rule::Place(0)); 2];
    let (host, asked_of) = shadowing((2, 2, 1), [Rule::Place(0); 2], next, |_, _| {});
    let said = (&[of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert!(decision.pick().is_some());
    assert_eq!((prefill, encoders), (Some(0), vec![0]));
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (asks, now) = (host.asks(said), Instant::now());
    let decided = (host.engine).decide_encode_without_lease(&asks, items, &mut placed, now);
    assert!(decided.expect("a decision").pick().is_some());
    assert_eq!(asks_of(&asked_of), [0, 0]);
    assert_eq!(side_kinds(&host), [[0; 4]; 2]);
}

fn showing() -> (StageRegistry, Arc<Mutex<u32>>) {
    let opened = Arc::new(Mutex::new(0));
    let counted = Arc::clone(&opened);
    let mut catalog = StageRegistry::builtin();
    let shown = move || -> Box<dyn Filter> { Box::new(ShownRows(Arc::clone(&counted))) };
    let added = catalog.filter("shown-rows", shown);
    added.expect("a free filter name");
    (catalog, opened)
}

#[test]
fn a_sides_shadow_that_shows_its_rows_is_asked_at_an_encode_requests_first_decision() {
    let (catalog, opened) = showing();
    let host = Host::under(twins(true, &["shown-rows"], &catalog), 2, 3, 1);
    let plain = Host::under(twins(false, &[], &catalog), 2, 3, 1);
    let said = (&[of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    for turn in 0..4 {
        let (shadowed, encoders) = asked(&host, said, items);
        let (alone, others) = asked(&plain, said, items);
        let pair = pair_of(&shadowed.decision);
        assert!(pair.is_some(), "turn {turn}");
        assert_eq!(pair, pair_of(&alone.decision), "turn {turn}");
        assert_eq!(encoders, others, "turn {turn}");
    }
    assert_eq!(*opened.lock(), 8, "one open a side a request");
    let kinds = side_kinds(&host);
    for side in kinds {
        assert_eq!((side.iter().sum::<u64>(), side[3]), (4, 0), "{kinds:?}");
    }
}

/// Pins a known limit: lifting it flips this case.
#[test]
fn beside_a_veto_a_sides_shadow_that_shows_its_rows_is_skipped() {
    let (catalog, opened) = showing();
    let mut host = Host::under(twins(true, &["shown-rows"], &catalog), 2, 3, 1);
    host.vetoes = [[vec![0], Vec::new()], Default::default()];
    let said = (&[of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (decided, encoders) = asked(&host, said, items);
    assert_eq!(pair_of(&decided.decision).map(|pair| pair.0), Some(1));
    assert_eq!(encoders, [0]);
    assert_eq!(*opened.lock(), 1, "the decodes' scope alone");
    let kinds = side_kinds(&host);
    assert_eq!(kinds[0], [0, 0, 0, 1], "the prefill's is skipped");
    assert_eq!((kinds[1].iter().sum::<u64>(), kinds[1][3]), (1, 0));
    let mut plain = Host::under(twins(true, &[], &catalog), 2, 3, 1);
    plain.vetoes = [[vec![0], Vec::new()], Default::default()];
    let (decided, encoders) = asked(&plain, said, items);
    assert_eq!(pair_of(&decided.decision).map(|pair| pair.0), Some(1));
    assert_eq!(encoders, [0]);
    for side in side_kinds(&plain) {
        assert_eq!((side.iter().sum::<u64>(), side[3]), (1, 0), "{side:?}");
    }
}

struct Hinted<'a>(Asks<'a>);

impl RequestMaker for Hinted<'_> {
    fn model(&self) -> &str {
        self.0.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        let mut request = self.0.make(spec);
        request.constraints.subset_hint = Some(1);
        request
    }
}

impl LendsLists for Hinted<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.0.workers()
    }
}

fn paired(host: &Host, asks: &impl LendsLists) -> DecideOutcome {
    let now = Instant::now();
    let decided = host.engine.decide_under(GatewayId::LOCAL, asks, now);
    let decided = decided.expect("a decision").whole();
    decided.expect("a whole decision").0
}

/// Pins a known limit: lifting it flips this case.
#[test]
fn over_a_list_with_no_worker_a_demanding_or_hinted_encode_request_counts_no_side() {
    let next = [Some(Rule::Place(0)); 2];
    let (host, asked_of) = shadowing((2, 0, 1), [Rule::Place(0); 2], next, |_, _| {});
    let said = (&[of(1)][..], &[1, 1][..]);
    let word = |decided: &DecideOutcome| match &decided.decision {
        Decision::Shed(shed) => Some((shed.reason, shed.emptied_by, shed.side)),
        _ => None,
    };
    let none = EncodeItems::default();
    let (plain, _) = asked_by(&host, &host.asks(said), none);
    assert!(word(&plain).is_some(), "a shed over no candidate");
    assert_eq!(side_kinds(&host), [[0, 0, 0, 1]; 2], "as a pair's");
    let vision = Demands {
        vision: true,
        ..Demands::default()
    };
    let demanding = Asks {
        demands: vision,
        ..host.asks(said)
    };
    let (demanded, _) = asked_by(&host, &demanding, none);
    let (hinted, _) = asked_by(&host, &Hinted(host.asks(said)), none);
    assert_eq!(side_kinds(&host), [[0, 0, 0, 1]; 2], "no side is counted");
    let pairs = Asks {
        demands: vision,
        ..host.asks_as_a_pair(said)
    };
    let own = paired(&host, &pairs);
    assert!(word(&own).is_some(), "a shed over no candidate");
    assert_eq!(word(&demanded), word(&own));
    assert_eq!(side_kinds(&host), [[0, 0, 0, 2]; 2], "each side skipped");
    let own = paired(&host, &Hinted(host.asks_as_a_pair(said)));
    assert_eq!(word(&hinted), word(&own));
    assert_eq!(side_kinds(&host), [[0, 0, 0, 3]; 2]);
    assert_eq!(asks_of(&asked_of), [0, 0], "a shed pair asks no shadow");
}

/// Two classes, each with an encoder, a prefill and a decode of its own, the second encoder over its
/// thresholds. `side` is shadowed by a twin that refuses overload or steers past it.
fn overloaded_beside_open(side: &str, refuses: bool) -> Host {
    let mut document = stock();
    let mut twin = document.profiles[side].clone();
    let filters = serde_json::json!([
        "healthy",
        { "has-capacity": { "refuse_when_all_overloaded": refuses } }
    ]);
    twin.filter = serde_json::from_value(filters).expect("the filters");
    document.profiles.insert("next".into(), twin);
    let sides = BTreeMap::from([(side.to_owned(), "next".to_owned())]);
    document.bindings[0].compare = Some(ShadowSpec::Sides(sides));
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let mut host = Host::under(spec, 2, 2, 2);
    host.partners = PartnerClasses::number(2, [&[0][..], &[1][..]]);
    host.worker(2, 1).set_overloaded(true);
    host
}

type Counted = (Option<(usize, usize)>, Vec<u32>, [[u64; 4]; 2]);

fn asked_of_two_classes(host: &Host) -> Counted {
    let said = (&[of(1), of(2)][..], &[1, 2][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (decided, encoders) = asked(host, said, items);
    (pair_of(&decided.decision), encoders, side_kinds(host))
}

const AGREED: [u64; 4] = [1, 0, 0, 0];
const OTHER_TARGET: [u64; 4] = [0, 1, 0, 0];
const OTHER_OUTCOME: [u64; 4] = [0, 0, 1, 0];
const SKIPPED: [u64; 4] = [0, 0, 0, 1];

/// The live pass widens past the open encoder and falls back to a stalled pair. A prefill shadow
/// that refuses overload would never widen, so it refuses the request that one that steers takes.
#[test]
fn a_prefill_shadow_goes_past_a_healthy_prefill_only_where_its_own_rule_steers() {
    for (refuses, kind) in [(false, AGREED), (true, OTHER_OUTCOME)] {
        let host = overloaded_beside_open("prefill", refuses);
        for (side, at) in [(1, 0), (0, 1)] {
            host.worker(side, at).set_stall(Some(StallReason::Wedged));
        }
        host.worker(0, 1).increment_load();
        let taken = (Some((0, 0)), vec![0], [kind, [0; 4]]);
        assert_eq!(asked_of_two_classes(&host), taken, "{refuses}");
    }
}

/// A shadow that refuses overload reads the prefills its rule would admit, not those the live pass
/// admitted behind the overloaded encoder.
#[test]
fn a_prefill_shadow_that_refuses_overload_reads_no_prefill_the_widening_admitted() {
    // The healthy prefill the widening admits has no decode here, and both fall back to the first.
    for refuses in [false, true] {
        let mut host = overloaded_beside_open("prefill", refuses);
        host.places[1] = Some(vec![0]);
        host.worker(0, 0).set_stall(Some(StallReason::Wedged));
        let taken = (Some((0, 0)), vec![0], [AGREED, [0; 4]]);
        assert_eq!(asked_of_two_classes(&host), taken, "{refuses}");
    }
    // The live pass takes the prefill it admitted, which the rule would not have offered.
    for (refuses, kind) in [(false, AGREED), (true, OTHER_TARGET)] {
        let host = overloaded_beside_open("prefill", refuses);
        host.worker(0, 0).set_stall(Some(StallReason::Wedged));
        let taken = (Some((1, 1)), vec![1], [kind, [0; 4]]);
        assert_eq!(asked_of_two_classes(&host), taken, "{refuses}");
    }
}

/// A decode's shadow is asked for a partner of the live prefill. One that refuses overload would not
/// have come to that pair, so it has no word behind a widened pass.
#[test]
fn a_decode_shadow_that_refuses_overload_is_skipped_behind_a_widened_pass() {
    for (refuses, kind) in [(false, AGREED), (true, SKIPPED)] {
        let mut host = overloaded_beside_open("decode", refuses);
        host.worker(0, 0).set_stall(Some(StallReason::Wedged));
        let taken = (Some((1, 1)), vec![1], [[0; 4], kind]);
        assert_eq!(asked_of_two_classes(&host), taken, "{refuses}");
        host.places[1] = Some(vec![0]);
        let twice = kind.map(|count| 2 * count);
        let taken = (Some((0, 0)), vec![0], [[0; 4], twice]);
        assert_eq!(
            asked_of_two_classes(&host),
            taken,
            "{refuses}: of the open class"
        );
    }
    // With a usable pair behind the open encoder the pass does not widen, nor where that would add
    // no prefill the request reaches.
    let mut host = overloaded_beside_open("decode", true);
    let taken = (Some((0, 0)), vec![0], [[0; 4], AGREED]);
    assert_eq!(asked_of_two_classes(&host), taken);
    host.places[0] = Some(vec![0]);
    host.worker(0, 0).set_stall(Some(StallReason::Wedged));
    let taken = (
        Some((0, 0)),
        vec![0],
        [[0; 4], AGREED.map(|count| 2 * count)],
    );
    assert_eq!(asked_of_two_classes(&host), taken);
}
