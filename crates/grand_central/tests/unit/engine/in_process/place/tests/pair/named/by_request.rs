//! The cases of a pair that names its worker under a document whose pair
//! bindings ask a fact of the request. The call reads the number by the
//! spec's one target source, whichever binding the pair's request takes.
//! A side reads it where that binding's own profile for the side is the
//! hash ring keyed by no prefix, and the count goes by that binding's
//! rule for workers over their thresholds.

use super::*;
use crate::{
    document::spec::{Bounds, ProfileNames},
    engine::{
        framework::{Scorer, TieBand},
        view::{Candidate, RequestFacts},
    },
    stages::lifecycle::Lifecycle,
};

/// A prompt the document's first binding takes, and one it leaves to the
/// second.
const LONG: &[u32] = &[7; 8];
const SHORT: &[u32] = &[7; 7];

/// The answer to a decode asked again on a pair that booked it with its
/// prefill.
const BOOKED: Unplaced = Unplaced::Refused(DecisionRefused::Decode(DecodeRefused::NotChosen));

/// A pair document of two bindings under the hash ring's decode. A prompt
/// of eight token ids or more pairs under the first, whose prefill profile
/// is the preset `long`, and every other request under the second, whose
/// prefill profile is the preset `short`. Both read the ring's target
/// source from the view.
fn sized(long: &str, short: &str) -> PolicySpec {
    let ring = "consistent_hashing";
    let mut document = PolicySpec::pair_presets(long, ring).expect("presets");
    document.generation = 1;
    let other = PolicySpec::pair_presets(short, ring).expect("presets");
    let prefill = other.profiles["prefill"].clone();
    document.profiles.insert("short".to_owned(), prefill);
    let mut rest = document.bindings[0].clone();
    let Some(ProfileNames::Sides(sides)) = &mut rest.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("prefill".to_owned(), "short".to_owned());
    document.bindings[0].matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    document.bindings.push(rest);
    document
}

/// `document` in the engine of a host that keys a request by the request's
/// own binding.
fn keyed(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin().keying_by_binding();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

/// Where a pair of the prompt `tokens` that carries `carried` is placed
/// over `lists`, whose workers all pair, and how often its call read the
/// target header.
fn sent(
    engine: &'static InProcess,
    lists: &Lists,
    tokens: &'static [u32],
    carried: &[(&str, &str)],
) -> (Result<(usize, usize), Unplaced>, u32) {
    let classes = lists.every();
    let headers = Counted::of(carried);
    let mut request = PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    request.prompt.tokens = Some(tokens);
    (placed(engine, lists, &request), headers.reads.get())
}

/// A prompt of either size goes to the worker at its number on both
/// sides, with one read of the header. A number past the workers counted
/// sheds it on the prefill side. Without a number the pair goes to the
/// routing value's owners.
#[test]
fn a_pairs_number_is_read_under_either_binding_its_request_takes() {
    let engine = keyed(&sized("consistent_hashing", "consistent_hashing"));
    assert!(engine.spec().names_target());
    let lists = Lists::of(3, 3);
    let mut owners = BTreeSet::new();
    for key in ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"] {
        let keyed = (MANUAL_SESSION_HEADER, key);
        for place in 0..3 {
            let number = place.to_string();
            let carried = [keyed, (TARGET, number.as_str())];
            for tokens in [LONG, SHORT] {
                let named = sent(engine, &lists, tokens, &carried);
                assert_eq!(named, (Ok((place, place)), 1), "{key}, names {place}");
            }
        }
        let owned = sent(engine, &lists, SHORT, &[keyed]);
        owners.insert(owned.0.ok());
    }
    assert!(
        owners.len() > 1,
        "the keys have more than one pair of owners"
    );
    let past = sent(engine, &lists, LONG, &[(TARGET, "7")]);
    assert_eq!(past, (Err(missed_on(PairSide::Prefill)), 1));
}

/// The sides that read the number are those of the binding the request
/// takes. A short prompt pairs under a prefill profile that takes turns
/// and the ring's decode. Its decode alone is named. A long prompt pairs
/// under two rings, so its number names a worker on both sides.
#[test]
fn the_sides_that_read_the_number_are_those_of_the_requests_binding() {
    let engine = keyed(&sized("consistent_hashing", "round_robin"));
    let lists = Lists::of(3, 3);
    let key = (MANUAL_SESSION_HEADER, "talk-1");
    // The prefills and the decodes six pairs alike are placed on.
    let six = |tokens: &'static [u32], carried: &[(&str, &str)]| {
        let mut sides = [BTreeSet::new(), BTreeSet::new()];
        for _ in 0..6 {
            let (pair, _) = sent(engine, &lists, tokens, carried);
            let (prefill, decode) = pair.expect("a placement");
            sides[0].insert(prefill);
            sides[1].insert(decode);
        }
        sides
    };
    for place in 0..3 {
        let number = place.to_string();
        let [prefills, decodes] = six(SHORT, &[key, (TARGET, number.as_str())]);
        assert_eq!(
            prefills.len(),
            3,
            "names {place}: the prefill takes its turns"
        );
        assert_eq!(
            decodes,
            BTreeSet::from([place]),
            "the decode is the one named"
        );
    }
    let owners = six(LONG, &[key]);
    assert_eq!(owners.each_ref().map(BTreeSet::len), [1, 1]);
    for place in 0..3 {
        let number = place.to_string();
        let numbered = six(LONG, &[key, (TARGET, number.as_str())]);
        assert_eq!(numbered, [BTreeSet::from([place]), BTreeSet::from([place])]);
    }
}

/// A pair that names its decode books it with its prefill, and the worker
/// it names is not left where the decode's own request finds another
/// binding. The document picks a pair's decode after its prefill. A long
/// prompt's pair names the two workers at its number, and its decode does
/// not stand chosen. Its decode is asked again by a request the other
/// binding takes, with the number and without it. The placement refuses
/// both calls because its decode never stood chosen. It stays on the
/// decode the pair named.
#[test]
fn a_named_decode_stands_where_its_decode_call_finds_another_binding() {
    let mut document = sized("consistent_hashing", "consistent_hashing");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = keyed(&document);
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let key = (MANUAL_SESSION_HEADER, "talk-1");
    let (named, unnamed) = ([key, (TARGET, "2")], [key]);
    let asking = |tokens: &'static [u32], headers| {
        let mut request = PlaceRequest {
            headers,
            decode_again: true,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        request.prompt.tokens = Some(tokens);
        request
    };
    let mut placement = engine.place(&asking(LONG, &named)).expect("a placement");
    assert_eq!(lists.places(&placement), (2, 2));
    placement.sent(Side::Prefill);
    assert!(!placement.decode_chosen(), "booked with its prefill");
    let carried: [&dyn HeaderRead; 2] = [&named, &unnamed];
    for headers in carried {
        let again = placement.decode_again(&asking(SHORT, headers));
        assert_eq!(again, Err(BOOKED), "the second binding's request");
        assert_eq!(lists.places(&placement), (2, 2), "the decode it named");
    }
}

/// The count of a pair that names its worker goes by the overload rule of
/// the binding its request takes. Every decode is over its thresholds.
/// Under bindings that steer such a pool, a decode over its thresholds
/// counts as a prefill's partner: a long prompt's number is read on the
/// prefill's side, and the decode profile places among the decodes. Under bindings that shed it no prefill is counted: the pair
/// is shed as saturated, as one that names no worker is, and never under
/// the name of a named worker. The validator holds the pair bindings one
/// request can be taken by to one overload block, so the two bindings
/// state the rule alike.
#[test]
fn the_count_goes_by_the_overload_rule_of_the_requests_binding() {
    let ruled = |shed: bool| {
        let mut document = sized("consistent_hashing", "consistent_hashing");
        for binding in &mut document.bindings {
            binding.overload = shed.then(|| OverloadSpec {
                shed_when_all_vetoed: true,
                ..OverloadSpec::default()
            });
        }
        keyed(&document)
    };
    let lists = Lists::of(2, 2);
    for decode in lists.decodes.iter() {
        decode.set_overloaded(true);
    }
    lists.decodes[0].increment_load();
    let at = |engine, number| sent(engine, &lists, LONG, &[(TARGET, number)]).0;

    let steers = ruled(false);
    let prefill = |number| at(steers, number).map(|(prefill, _)| prefill);
    assert_eq!((prefill("0"), prefill("1")), (Ok(0), Ok(1)));
    let past = Err(missed_on(PairSide::Prefill));
    assert_eq!(at(steers, "2"), past, "the prefills are counted");

    let sheds = ruled(true);
    for number in ["0", "1", "2", "one"] {
        let reason = match at(sheds, number) {
            Err(Unplaced::Shed { reason, .. }) => Some(reason),
            _ => None,
        };
        assert_eq!(reason, Some(ShedReason::Saturated), "names {number}");
        assert_ne!(at(sheds, number), Err(MISSED), "names {number}");
    }
}

/// A scorer of a host's own that scores every worker alike, and says that
/// it weighs load against affinity by a gate of its own.
#[derive(Debug)]
struct Weighs;

impl Lifecycle for Weighs {}

impl Scorer for Weighs {
    fn name(&self) -> &'static str {
        "weighs"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn balances_load_against_affinity(&self) -> bool {
        true
    }
}

/// A prefill over its thresholds opens the pair of a decode named alone
/// where the prefill profile of the request's binding weighs load itself.
/// Here a long prompt's prefill profile holds a host's scorer that says so,
/// beside the ring's decode. A short prompt's prefill profile holds none.
/// Every prefill is over its thresholds. A long prompt's number is read,
/// and counts the partners of the prefill its profile picks.
#[test]
fn a_prefill_over_its_thresholds_opens_the_pair_by_the_requests_binding() {
    let mut document = sized("round_robin", "round_robin");
    let long = document.profiles.get_mut("prefill");
    let long = long.expect("the long prompts' prefill profile");
    let weighing = serde_json::from_str(r#""weighs""#);
    long.score.push(weighing.expect("a scorer's bare name"));
    long.pick = "best".into();
    let mut stages = StageRegistry::builtin();
    let added = stages.scorer("weighs", || Box::new(Weighs));
    added.expect("a free name");
    let applied = AppliedSpec::validate_in(&document, &stages.keying_by_binding(), &[]);
    let engine = hosted(InProcess::new(applied.expect("the document validates")));
    let lists = Lists::of(2, 3);
    for prefill in lists.prefills.iter() {
        prefill.set_overloaded(true);
    }
    for (number, decode) in [("0", 0), ("2", 2), ("1", 1)] {
        for _ in 0..2 {
            let (pair, reads) = sent(engine, &lists, LONG, &[(TARGET, number)]);
            let named = pair.map(|(_, decode)| decode);
            assert_eq!((named, reads), (Ok(decode), 1), "names {number}");
        }
    }
}
