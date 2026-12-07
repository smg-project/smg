//! The cases of a pair's shadows by side at an encode request's first
//! decision, each request decided through the engine's own entry over the
//! host's three lists of worker objects.
//!
//! The classic router asks each side's one policy for an encode request's
//! pair, as for any pair (`classic_pair`,
//! `model_gateway/src/routers/common/placement.rs:2449` on main
//! `bdc287420`), and runs no second one beside it. So a side's count is
//! the engine's own answer in every case here, and the pair and the
//! encoders a request is given are held to the ones the same document
//! gives with no shadow named.

use std::sync::atomic::AtomicU64;

use super::*;
use crate::engine::in_process::with_shadow::tests::{Rule, Takes};

/// The names of a case's pickers on the pair's two sides: the live one's,
/// then its shadow's.
const SIDE_PICKERS: [(&str, &str); 2] = [
    ("takes-prefill", "takes-prefill-next"),
    ("takes-decode", "takes-decode-next"),
];

/// The decisions that asked each side's shadow picker, the prefill's then
/// the decode's.
pub(super) type Asked = [Arc<AtomicU64>; 2];

/// How many decisions asked each side's shadow.
pub(super) fn asks_of(asked: &Asked) -> [u64; 2] {
    asked.each_ref().map(|asked| asked.load(Ordering::Relaxed))
}

/// A picker of a case's own under `rule`, as a catalog takes one: `asked`
/// counts the decisions that ask it.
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

/// A host of `sizes` workers, the prefills, the decodes and the encoders,
/// under the stock encode document with a case's picker on each side of
/// the pair and no filter there: `live[0]` picks the prefill and `live[1]`
/// the decode. Each side `next` names is shadowed by a profile of the same
/// stages under that side's own picker. `edit` has the document and the
/// catalog before the document is applied.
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

/// The engine's counts of the shadows of each side of the binding's pairs
/// at a first decision, the prefill's then the decode's, as a host is told
/// them ([`InProcess::shadow_counts`]): agreed, another target, another
/// outcome, skipped. No case here decides a decode again, and the singles'
/// table counts in none.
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

/// One request of `items` asked of the host's engine through the entry
/// that issues its pair's lease, with what the host says of its encoders
/// and of its prefills: the answer, and the place of each key's encoder.
fn asked(
    host: &Host,
    said: (&[EncoderFacts], &[u32]),
    items: EncodeItems<'_>,
) -> (DecideOutcome, Vec<u32>) {
    asked_by(host, &host.asks(said), items)
}

/// [`asked`], for the request `asks` makes.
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

/// An encode request's first decision asks each side's shadow its pair's
/// binding names, right behind the engine's pass, and counts what each
/// said under its side. The pair, its lease and the key's encoder are the
/// live profiles'.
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

/// The pass decides its pair under constraints it narrows itself: the
/// prefills of a class with an open encoder, and for a request held to
/// images the decodes that take them. A side's shadow reads the rows its
/// live side read. Here the one encoder's class is the second prefill's
/// alone, and the second decode alone takes images. Each shadow takes the
/// first row it is shown, as its live side does: the admitted one. Under
/// the request's own constraints each would be shown the first worker of
/// its list, and take it.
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

/// A request that lays no pass of the encode side is its pair's alone, and
/// its sides' shadows are asked and counted as a pair's are.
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

/// A pass that ends ahead of its pair asks no side's shadow and counts
/// none: no profile of the pair decided. Here no prefill names the one
/// encoder's class.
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

/// A key that finds no encoder behind its pair's pick refuses the request.
/// Its pair's profiles decided, so each named side is due. The entry holds
/// the pass's answer, which is the key's shed: each such side is counted
/// as skipped, as beside a pair that was shed, and no shadow's stage is
/// asked. The request's answer is the shed the
/// same document gives with no shadow named, under the same stage, and
/// nothing is issued. Here the encode profile's picker takes nobody.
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

/// The pass's word of its pair is one request's: it is cleared at the
/// pass's start and written where the pass decides its pair. So requests
/// decided on one scratch each have their sides' shadows read what their
/// own live sides read. One is held to the prefill of the encoder's class
/// and to the decode that takes images, and one is its pair's alone, over
/// the lists whole. In either order each shadow takes the first row it is
/// shown, as its live side does, and agrees: under the other request's
/// places it would take another worker. A third request, which the pass
/// refuses ahead of its pair, asks no side's shadow and counts none behind
/// them.
#[test]
fn a_sides_shadow_reads_its_own_requests_places_behind_another_request() {
    let keys = [Identity::plain("item")];
    let held = EncodeItems {
        keys: &keys,
        decode_images: true,
        ..EncodeItems::default()
    };
    let alone = EncodeItems::default();
    // The one encoder's class is the second prefill's alone.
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
        // No prefill names the encoder's class: the pass ends in a gap.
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

/// The stock encode document, with each side of its pair shadowed by a
/// twin of that side's own profile where `shadowed`: the twin holds the
/// stages of `more` behind its filters. `catalog` knows those stages.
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

/// The live answer does not move. Under the stock encode document with
/// each side shadowed by its own profile's twin, a request is given, call
/// by call, the pair and each key's encoder the same document gives with
/// no shadow named: the shadows run behind the pass, so no run of the pass
/// reads what a shadow writes, and the next request's pass writes its own
/// scratch anew.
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

/// A side's shadow that panics behind an encode request's pass costs the
/// request nothing: its pair, its lease and its key's encoder are the live
/// profiles', the fault is counted with the engine's, and that side counts
/// nothing. The other side is asked all the same.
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

/// The entry that issues no lease asks an encode request's two sides where
/// it is lent room for their words, and counts none itself: its caller
/// counts the two behind its own filing of the pick's leases.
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

/// The entries that ask no side's shadow: the three lists' own decision,
/// and the entry that issues no lease where it is lent no room. Under a
/// document that names both sides' shadows neither asks one, and neither
/// counts one.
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

/// A catalog that holds the cases' scope filter under its name
/// ([`ShownRows`]), and the count of the scopes that filter opened.
fn showing() -> (StageRegistry, Arc<Mutex<u32>>) {
    let opened = Arc::new(Mutex::new(0));
    let counted = Arc::clone(&opened);
    let mut catalog = StageRegistry::builtin();
    let shown = move || -> Box<dyn Filter> { Box::new(ShownRows(Arc::clone(&counted))) };
    let added = catalog.filter("shown-rows", shown);
    added.expect("a free filter name");
    (catalog, opened)
}

/// A side's shadow profile that shows its rows to a plugin is asked at an
/// encode request's first decision as beside a pair's: by its own word,
/// under a scope of its own, one open a side a request. The run of a side
/// that holds no scope says none for such a profile, and would count it
/// as skipped. The pair and the key's encoder are the ones the document
/// gives with no shadow, and each side is counted, none as skipped.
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

/// A limit of that road, held here. An encode request's rows carry their
/// host's standing vetoes beside them, and none is written into a row. So
/// beside a veto on a side's list, that side's shadow that shows its rows
/// opens no scope and is counted as skipped. The other side's is asked,
/// and the request is placed on the workers the veto leaves. A shadow
/// that shows its rows to none is asked beside the same veto.
#[test]
fn beside_a_veto_a_sides_shadow_that_shows_its_rows_is_skipped() {
    let (catalog, opened) = showing();
    let mut host = Host::under(twins(true, &["shown-rows"], &catalog), 2, 3, 1);
    // The first prefill is masked: the one veto stands beside the prefills.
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
    // The other kind, beside the same veto: each side's shadow is asked.
    let mut plain = Host::under(twins(true, &[], &catalog), 2, 3, 1);
    plain.vetoes = [[vec![0], Vec::new()], Default::default()];
    let (decided, encoders) = asked(&plain, said, items);
    assert_eq!(pair_of(&decided.decision).map(|pair| pair.0), Some(1));
    assert_eq!(encoders, [0]);
    for side in side_kinds(&plain) {
        assert_eq!((side.iter().sum::<u64>(), side[3]), (1, 0), "{side:?}");
    }
}

/// [`Asks`], for a request that states a subset hint.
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

/// The answer the pair's own entry gives the request `asks` makes over a
/// pair's two lists: the entry that issues a pair's lease.
fn paired(host: &Host, asks: &impl LendsLists) -> DecideOutcome {
    let now = Instant::now();
    let decided = host.engine.decide_under(GatewayId::LOCAL, asks, now);
    let decided = decided.expect("a decision").whole();
    decided.expect("a whole decision").0
}

/// A limit, held here so that a change that lifts it turns a case. Over a
/// list of the pair that holds no worker, an encode request is answered as
/// its pair alone. Its pass makes that answer where the request states
/// nothing more, and each named side is counted as skipped, as beside a
/// pair's own request. Where the request states a hard demand that leaves
/// a side nobody, or a subset hint, the answer is made ahead of the pass:
/// it is the one the pair's own request reads over that list, and no side
/// is counted. The pair's own request counts each side as skipped there.
#[test]
fn over_a_list_with_no_worker_a_demanding_or_hinted_encode_request_counts_no_side() {
    let next = [Some(Rule::Place(0)); 2];
    // Two prefills and one encoder: the decodes' list holds no worker.
    let (host, asked_of) = shadowing((2, 0, 1), [Rule::Place(0); 2], next, |_, _| {});
    let said = (&[of(1)][..], &[1, 1][..]);
    let word = |decided: &DecideOutcome| match &decided.decision {
        Decision::Shed(shed) => Some((shed.reason, shed.emptied_by, shed.side)),
        _ => None,
    };
    let none = EncodeItems::default();
    // A request that states nothing more: the pass's own answer.
    let (plain, _) = asked_by(&host, &host.asks(said), none);
    assert!(word(&plain).is_some(), "a shed over no candidate");
    assert_eq!(side_kinds(&host), [[0, 0, 0, 1]; 2], "as a pair's");
    // No prefill takes images, so a demand of vision leaves that side
    // nobody.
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
    // The pair's own request, over the pair's two lists.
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
