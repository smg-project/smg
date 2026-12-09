//! The cases of an encode request under a document whose `epd` bindings
//! ask a fact of the request. The sides of its pair ask the shadows of
//! the binding its request takes, at its first decision and at its decode
//! decided again, and each word is counted under that binding's place.
//!
//! The classic router runs no second policy beside a pair's, so each
//! count is the engine's own answer, as in the cases of a side's shadows
//! under one binding ([`super::side_shadows`]).

use super::{
    side_shadows::{asked_by, asks_of, shadowing, takes, Asked},
    *,
};
use crate::{document::spec::Bounds, engine::in_process::with_shadow::tests::Rule};

/// The fewest token ids of a prompt the document's first binding takes.
const LONG: u32 = 4_096;

/// [`Asks`], for a request that states a prompt of so many token ids.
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

/// A host of two prefills, two decodes and one encoder under the encode
/// document stated by two bindings ([`shadowing`]). A prompt of [`LONG`]
/// token ids or more is decided under the first, and a prompt within
/// `rest` under the second: with no bounds, every other request. `named`
/// says which of the two names its sides' shadows, the first then the
/// second. Each side's live picker takes its list's first row and each
/// shadow's the second, so a shadow that is asked takes another target.
/// `edit` has the document and the catalog behind that.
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

/// The host's request of one item and a prompt of `tokens` token ids, its
/// decode sent `later` or with its prefill. The host says that its one
/// encoder is of the class both prefills name.
fn sized<'a>(host: &'a Host, encoders: &'a [EncoderFacts], tokens: u32, later: bool) -> Sized<'a> {
    let asks = Asks {
        later,
        ..host.asks((encoders, &[1, 1]))
    };
    Sized(asks, tokens)
}

/// The answer of the entry that issues a pair's lease to [`sized`].
fn decided(host: &Host, tokens: u32, later: bool) -> DecideOutcome {
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    asked_by(host, &sized(host, &[of(1)], tokens, later), items).0
}

/// An encode request's pair asks the shadows of the binding its request
/// takes. A request of the binding that names them asks each side's once,
/// right behind the pass, and counts each under that binding's place. A
/// request of the other binding asks none and counts none. So it is
/// whichever of the two bindings names them, and the pair is the live
/// profiles' own under both.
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

/// Where both bindings name the shadows, a request counts under the place
/// of the binding it takes: a host tells the two bindings' counts apart.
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

/// A key that finds no encoder behind its pair's pick refuses the request.
/// Each side that is due is counted as skipped under the place of the
/// binding its request takes, and no shadow's stage is asked. Here the
/// encode profile's picker takes nobody.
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

/// A decode decided again behind an encode request's first decision asks
/// the decode's shadow of the binding its own call's request takes, as the
/// call finds its decode profile there, whichever binding the first
/// decision ran under. Where no binding takes the call's request, the call
/// runs under the first of them, and asks that one's shadow. The call
/// keeps the request's prefill in every row, and no call asks a prefill's
/// shadow.
#[test]
fn a_decode_call_of_an_encode_request_under_a_match_asks_the_shadow_of_its_own_requests_binding() {
    // The second binding takes the short prompts alone: a prompt of a
    // size between the two is no binding's.
    let short = Bounds {
        min: None,
        max: Some(99),
    };
    let encoders = [of(1)];
    for (named, first, call, asked) in [
        ([true, false], LONG, LONG, 1),
        ([true, false], LONG, 9, 0),
        ([true, false], 9, LONG, 1),
        // No binding's: the first one names the shadows.
        ([true, false], LONG, 1_000, 1),
        ([false, true], 9, 9, 1),
        ([false, true], 9, LONG, 0),
        // No binding's: the first one names none.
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
