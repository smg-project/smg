//! Side shadows at an encode request's first decision. The classic router runs just one policy
//! per side, so only the engine supplies shadow counts. Live placements must match the same
//! spec without shadows, including each key's encoder.
//!
//! Shadows run after the pass. Each pass clears its pair state on entry and records the places
//! when it decides the pair. Neither the live pass nor the next request may use shadow writes.

use std::sync::atomic::AtomicU64;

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

/// `live` and `next` put prefill first. Each named shadow copies the unfiltered live profile
/// with its own picker. `edit` runs before validation.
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
        document.bindings[0].shadow = Some(ShadowSpec::Sides(sides));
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

/// Uses the entry that issues the pair's lease and returns encoder places in key order.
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

/// Only prefill 1 matches an open encoder and only decode 1 takes images. Without the pass's
/// extra constraints, the first row on each side would be worker 0.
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

/// No prefill matches the encoder class, so neither pair profile decides.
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

/// The pair profiles decided, but the pass returned the key's shed. As for a shed pair,
/// each named side counts a skip without running its shadow stages.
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

/// Reusing the other request's places would change the first row seen by each shadow.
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
        document.bindings[0].shadow = Some(ShadowSpec::Sides(sides));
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

/// A panic counts as an engine fault, leaves that side uncounted and lets the other side run.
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

/// The caller supplies space for both results and counts them after filing the pick's leases.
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

/// Without space for side results, the entry that issues no lease asks neither shadow.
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

/// A shadow that shows rows to a plugin needs its own scope per request or it counts as skipped.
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

/// A known limit, pinned so lifting it flips this case. Standing vetoes live outside the rows. A
/// veto keeps a row-showing shadow on that side from opening a scope; shadows that show no rows
/// still run.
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

/// A known limit, pinned so lifting it flips this case. Over an empty pair list, a subset hint or
/// a hard demand emptying a side sheds before the encode pass, counting no side; the pair entry
/// counts skips for the same sheds.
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
    // Without either constraint, the encode pass itself sheds and counts both skips.
    let (plain, _) = asked_by(&host, &host.asks(said), none);
    assert!(word(&plain).is_some(), "a shed over no candidate");
    assert_eq!(side_kinds(&host), [[0, 0, 0, 1]; 2], "as a pair's");
    // No prefill takes images, so a demand of vision leaves that side nobody.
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
