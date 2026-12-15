//! Pair shadow counts belong to the `epd` binding selected for each call, including a later
//! decode. The classic router runs no second policy alongside a pair's.

use super::{
    side_shadows::{asked_by, asks_of, shadowing, takes, Asked},
    *,
};
use crate::{document::spec::Bounds, engine::in_process::with_shadow::tests::Rule};

/// The fewest token ids of a prompt the document's first binding takes.
const LONG: u32 = 4_096;

struct Sized<'a>(Asks<'a>, u32);

impl RequestMaker for Sized<'_> {
    fn model(&self) -> &str {
        self.0.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        let mut request = self.0.make(spec);
        request.facts.prompt_tokens = self.1;
        request
    }
}

impl LendsLists for Sized<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.0.workers()
    }
}

/// `named` enables shadows in binding order. With no `rest` bounds the second binding takes
/// all remaining prompts. Live pickers take the first row and shadows the second, so their
/// targets differ. `edit` runs after the bindings are set up.
fn shadowed_by_size(
    named: [bool; 2],
    rest: Option<Bounds<u32>>,
    edit: impl FnOnce(&mut PolicySpec, &mut StageRegistry),
) -> (Host, Asked) {
    let next = [Some(Rule::Place(1)); 2];
    shadowing((2, 2, 1), [Rule::Place(0); 2], next, |document, catalog| {
        let mut long = document.bindings[0].clone();
        long.matcher.prompt_tokens = Some(Bounds {
            min: Some(LONG),
            max: None,
        });
        document.bindings[0].matcher.prompt_tokens = rest;
        document.bindings.insert(0, long);
        for (binding, named) in document.bindings.iter_mut().zip(named) {
            if !named {
                binding.shadow = None;
            }
        }
        edit(document, catalog);
    })
}

/// The encoder used here shares a class with both prefills.
fn sized<'a>(host: &'a Host, encoders: &'a [EncoderFacts], tokens: u32, later: bool) -> Sized<'a> {
    let asks = Asks {
        later,
        ..host.asks((encoders, &[1, 1]))
    };
    Sized(asks, tokens)
}

fn decided(host: &Host, tokens: u32, later: bool) -> DecideOutcome {
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    asked_by(host, &sized(host, &[of(1)], tokens, later), items).0
}

/// After a successful pass, each side shadow named by the matched binding runs once.
/// The live profiles still pick the pair.
#[test]
fn an_encode_request_under_a_match_asks_the_shadows_of_the_binding_its_request_takes() {
    for (named, at, [own, other]) in [
        ([true, false], 0, [LONG, LONG - 1]),
        ([false, true], 1, [LONG - 1, LONG]),
    ] {
        let (host, asked) = shadowed_by_size(named, None, |_, _| {});
        let plain = decided(&host, other, false);
        assert_eq!(pair_of(&plain.decision), Some((0, 0)), "{named:?}");
        assert_eq!(asks_of(&asked), [0, 0], "{named:?}: the other binding's");
        let none = BTreeMap::from([(at, [[0; 4]; 3])]);
        assert_eq!(host.engine.pair_shadow_kinds(), none, "{named:?}");

        let shadowed = decided(&host, own, false);
        assert_eq!(pair_of(&shadowed.decision), Some((0, 0)), "{named:?}");
        assert_eq!(asks_of(&asked), [1, 1], "{named:?}");
        let counted = BTreeMap::from([(at, [[0, 1, 0, 0], [0, 1, 0, 0], [0; 4]])]);
        assert_eq!(host.engine.pair_shadow_kinds(), counted, "{named:?}");
    }
}

#[test]
fn an_encode_request_under_a_match_counts_its_shadows_under_its_own_binding() {
    let (host, asked) = shadowed_by_size([true, true], None, |_, _| {});
    let pairs = |n: u64| [[0, n, 0, 0], [0, n, 0, 0], [0; 4]];
    let _ = decided(&host, LONG, false);
    let counted = BTreeMap::from([(0, pairs(1)), (1, pairs(0))]);
    assert_eq!(host.engine.pair_shadow_kinds(), counted);
    for _ in 0..2 {
        let _ = decided(&host, 9, false);
    }
    let counted = BTreeMap::from([(0, pairs(1)), (1, pairs(2))]);
    assert_eq!(host.engine.pair_shadow_kinds(), counted);
    assert_eq!(asks_of(&asked), [3, 3]);
}

/// If a key finds no encoder after the pair pick, each due shadow counts as skipped without
/// running its stages.
#[test]
fn a_keys_refusal_under_a_match_counts_each_side_as_skipped_under_its_requests_binding() {
    let nobody = |document: &mut PolicySpec, catalog: &mut StageRegistry| {
        let picker = takes("takes-nobody", Rule::Nobody, Arc::default());
        let added = catalog.picker("takes-nobody", picker);
        added.expect("a free name");
        let encode = document.profiles.get_mut("encode");
        encode.expect("the encode profile").pick = "takes-nobody".into();
    };
    let (host, asked) = shadowed_by_size([true, true], None, nobody);
    let skipped = |n: u64| [[0, 0, 0, n], [0, 0, 0, n], [0; 4]];
    for (tokens, [long, short]) in [(LONG, [1, 0]), (9, [1, 1])] {
        let refused = decided(&host, tokens, false);
        let shed = matches!(refused.decision, Decision::Shed(_));
        assert!(shed && refused.lease.is_none(), "{tokens} token ids");
        let counted = BTreeMap::from([(0, skipped(long)), (1, skipped(short))]);
        assert_eq!(
            host.engine.pair_shadow_kinds(),
            counted,
            "{tokens} token ids"
        );
    }
    assert_eq!(asks_of(&asked), [0, 0]);
}

/// The later call keeps the prefill and asks only for the decode shadow of its own match.
/// If neither binding matches, it uses the first binding's decode profile and shadow settings.
#[test]
fn a_decode_call_of_an_encode_request_under_a_match_asks_the_shadow_of_its_own_requests_binding() {
    // A 1,000-token prompt falls between the two bindings.
    let short = Bounds {
        min: None,
        max: Some(99),
    };
    let encoders = [of(1)];
    for (named, first, call, asked) in [
        ([true, false], LONG, LONG, 1),
        ([true, false], LONG, 9, 0),
        ([true, false], 9, LONG, 1),
        ([true, false], LONG, 1_000, 1),
        ([false, true], 9, 9, 1),
        ([false, true], 9, LONG, 0),
        ([false, true], 9, 1_000, 0),
    ] {
        let row = format!("{named:?}: {first} then {call} token ids");
        let (host, seen) = shadowed_by_size(named, Some(short.clone()), |_, _| {});
        let now = Instant::now();
        let held = decided(&host, first, true);
        let (before, prefill) = (asks_of(&seen), pair_of(&held.decision).map(|pair| pair.0));
        let called = decode_again(&host, &sized(&host, &encoders, call, true), held, now);
        assert!(called.lease.is_some(), "{row}: the call issues the decode");
        assert_eq!(
            pair_of(&called.decision).map(|pair| pair.0),
            prefill,
            "{row}"
        );
        assert_eq!(asks_of(&seen), [before[0], before[1] + asked], "{row}");
        let at = u32::from(named[1]);
        let [_, _, again] = host.engine.pair_shadow_kinds()[&at];
        assert_eq!(again, [0, asked, 0, 0], "{row}");
    }
}
