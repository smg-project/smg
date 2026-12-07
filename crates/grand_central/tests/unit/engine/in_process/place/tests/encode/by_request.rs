//! The cases of an encode request placed under a document whose `epd`
//! bindings ask a fact of the request. The call makes the request, and the
//! binding the request takes decides its pair. Each item's encoder is
//! placed by that binding's encode profile, and a decode decided
//! again on the placement runs the decode profile of the binding its call's
//! request takes. A tenant and a priority band are facts of
//! the request too, under a host that states them. The call reads the
//! request's key off the binding that takes the request, by its routing
//! key or its sessions rule, and the pass decides the pair under that
//! binding's sessions rule, at its first decision and at a decode decided
//! again.

use super::*;
use crate::{
    document::spec::Bounds,
    engine::{framework::Engine, view::fingerprint},
};

/// A prompt the document's first binding takes, and one it leaves to the
/// others.
const LONG: &[u32] = &[7; 8];
const SHORT: &[u32] = &[7; 7];

/// The encode document of [`fewest`], its decode picked after its prefill,
/// stated by three bindings. A prompt of eight token ids or more pairs
/// under the prefill profile `long`, a request that carries the header
/// `x-tier: gold` under `gold`, and every other request under `prefill`:
/// three copies of one profile. The three bindings name the one encode
/// profile and the one decode profile.
fn by_request() -> &'static InProcess {
    let mut document = fewest(DecodePick::AfterPrefill);
    document.generation = 1;
    document.view.headers = vec!["x-tier".to_owned()];
    let prefill = document.profiles["prefill"].clone();
    let rest = document.bindings[0].clone();
    let mut long = rest.clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    let mut gold = serde_json::to_value(&rest).expect("the binding serializes");
    gold["match"]["header"] = serde_json::json!({"name": "x-tier", "values": ["gold"]});
    let gold = serde_json::from_value(gold).expect("a binding");
    document.bindings = vec![long, gold, rest];
    for (at, name) in ["long", "gold"].into_iter().enumerate() {
        document.profiles.insert(name.to_owned(), prefill.clone());
        let sides = &mut document.bindings[at].profiles;
        sides.insert("prefill".to_owned(), name.to_owned());
    }
    hosted(engine_of(&document))
}

/// An encode request is placed by the binding its prompt's size or a
/// header of it names among its model's `epd` bindings. The placement
/// names that binding's prefill profile by its label, beside the one
/// decode profile the bindings name, and each item's encoder is placed. A
/// request with no item takes its binding the same way, and no encoder.
#[test]
fn an_encode_request_is_placed_by_the_binding_its_size_or_its_header_names() {
    let engine = by_request();
    let three = Three::of([2, 2, 2], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
    let keys = [Identity::plain("item-a")];
    let (gold, bronze) = ([("x-tier", "gold")], [("x-tier", "bronze")]);
    let placed_by = |tokens: Option<&'static [u32]>, headers: &dyn HeaderRead, carries: bool| {
        let items = EncodeItems {
            keys: if carries { &keys } else { &[] },
            ..EncodeItems::default()
        };
        let request = PlaceRequest {
            prompt: Prompt {
                tokens,
                ..Prompt::NONE
            },
            headers,
            ..asking(three.lists(said), items)
        };
        let placement = engine.place(&request).expect("a placement");
        let encoders = three.places(&placement).2;
        assert_eq!(encoders.len(), usize::from(carries));
        (placement.profile, placement.decode_profile)
    };
    let decode = Some("decode");
    for carries in [true, false] {
        assert_eq!(placed_by(Some(LONG), &(), carries), ("long", decode));
        assert_eq!(placed_by(Some(LONG), &gold, carries), ("long", decode));
        assert_eq!(placed_by(Some(SHORT), &gold, carries), ("gold", decode));
        assert_eq!(
            placed_by(Some(SHORT), &bronze, carries),
            ("prefill", decode)
        );
        assert_eq!(placed_by(None, &(), carries), ("prefill", decode));
    }
}

/// The encode document of [`fewest`], its decode picked after its prefill,
/// stated by three bindings, in the engine of a host that states a
/// request's tenant and its priority band. The first takes the requests of
/// the tenant `acme` under the prefill profile `tenants`, the second the
/// requests of band 100 and above under `banded`, and the third every other
/// request under `prefill`. The three name the one encode profile and the
/// one decode profile.
fn by_caller() -> &'static InProcess {
    let mut document = fewest(DecodePick::AfterPrefill);
    document.generation = 1;
    let prefill = document.profiles["prefill"].clone();
    let rest = document.bindings[0].clone();
    let mut by_tenant = rest.clone();
    by_tenant.matcher.tenant = Some("acme".to_owned());
    let mut by_band = rest.clone();
    by_band.matcher.priority = Some(Bounds {
        min: Some(100),
        max: None,
    });
    for (binding, name) in [(&mut by_tenant, "tenants"), (&mut by_band, "banded")] {
        document.profiles.insert(name.to_owned(), prefill.clone());
        let sides = &mut binding.profiles;
        sides.insert("prefill".to_owned(), name.to_owned());
    }
    document.bindings = vec![by_tenant, by_band, rest];
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

/// An encode request is placed by the binding its caller names among its
/// model's `epd` bindings, under a host that states the caller. A tenant is
/// matched by its text and by its fingerprint alike, and a band by its
/// number. The first binding that takes the request decides its pair, so
/// the tenant's request in a high band stays the tenant's. A request that
/// states no caller is of no tenant and in band zero, and the last binding
/// takes it. A request with no item takes its binding the same way, and no
/// encoder.
#[test]
fn an_encode_request_is_placed_by_the_binding_its_caller_names() {
    let engine = by_caller();
    let three = Three::of([2, 2, 2], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
    let keys = [Identity::plain("item-a")];
    let acme = fingerprint(b"acme");
    let placed_by = |tenant: Option<&'static str>, hash: u64, band: i32, carries: bool| {
        let items = EncodeItems {
            keys: if carries { &keys } else { &[] },
            ..EncodeItems::default()
        };
        let request = PlaceRequest {
            tenant,
            tenant_hash: hash,
            priority: band,
            ..asking(three.lists(said), items)
        };
        let placement = engine.place(&request).expect("a placement");
        let encoders = three.places(&placement).2;
        assert_eq!(encoders.len(), usize::from(carries));
        placement.profile
    };
    for carries in [true, false] {
        assert_eq!(placed_by(Some("acme"), 0, 0, carries), "tenants");
        assert_eq!(placed_by(None, acme, 0, carries), "tenants");
        assert_eq!(placed_by(None, acme, 200, carries), "tenants");
        assert_eq!(placed_by(Some("other"), 0, 100, carries), "banded");
        assert_eq!(placed_by(Some("other"), 0, 99, carries), "prefill");
        assert_eq!(placed_by(None, 0, 0, carries), "prefill");
    }
}

/// An encode request's decode decided again on its placement runs under
/// the binding its call's request takes, as a pair's does. The model's
/// `epd` bindings name one decode profile, so a call that states a size of
/// another binding runs it: the decode that holds the fewest requests at
/// the call is taken, whatever the first decision named. The placement
/// names its profiles as it did, and its item keeps its encoder.
#[test]
fn an_encode_requests_later_decode_runs_the_one_decode_profile_whatever_its_call_states() {
    let engine = by_request();
    let three = Three::of([1, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN], &[1]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let sized = |tokens: &'static [u32]| PlaceRequest {
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        decode_again: true,
        ..asking(three.lists(said), items)
    };
    let (named, other) = (&three.workers[1][0], &three.workers[1][1]);
    for (first, again, prefill) in [(LONG, SHORT, "long"), (SHORT, LONG, "prefill")] {
        let (asked, called) = (sized(first), sized(again));
        // At the first call the second decode holds a request. Behind the
        // prefill's send the two change places.
        other.increment_load();
        let mut placement = engine.place(&asked).expect("a placement");
        assert_eq!(three.places(&placement), (0, 0, vec![0]), "{prefill}");
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, (prefill, Some("decode")));
        placement.sent(Side::Prefill);
        other.decrement_load();
        named.increment_load();
        assert_eq!(placement.decode_again(&called), Ok(()), "{prefill}");
        assert_eq!(three.places(&placement), (0, 1, vec![0]), "{prefill}");
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, (prefill, Some("decode")));
        named.decrement_load();
    }
}

/// The encode document of [`fewest`], its decode picked after its prefill,
/// stated by two bindings. A prompt of eight token ids or more pairs under
/// the decode profile `turned`, a copy of `decode` that takes its list's
/// turns. Every other request picks its decode by `decode`, the fewest
/// requests. The two bindings name the one encode profile and the one
/// prefill profile.
fn decodes_by_size() -> PolicySpec {
    let mut document = fewest(DecodePick::AfterPrefill);
    document.generation = 1;
    let mut turned = document.profiles["decode"].clone();
    turned.pick = "round-robin".into();
    document.profiles.insert("turned".to_owned(), turned);
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    long.profiles
        .insert("decode".to_owned(), "turned".to_owned());
    document.bindings.insert(0, long);
    document
}

/// A fact of the request chooses the decode profile of an encode request's
/// pair. The placement names the decode profile of the binding its request
/// takes, by its label: no one binding answers for the model, so the call
/// finds the label by the request. A decode decided again runs the decode
/// profile of the binding its call's request takes. Here two long prompts'
/// requests are asked again with a short prompt while the first decode
/// holds a request: each call takes the other decode, by the fewest
/// requests, where the long prompts' rotation would take each decode once.
/// The placement keeps the label of its first decision, and its item keeps
/// its encoder.
#[test]
fn a_fact_of_the_request_chooses_the_decode_profile_of_an_encode_requests_pair() {
    let engine = hosted(engine_of(&decodes_by_size()));
    let three = Three::of([1, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN], &[1]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let sized = |tokens: &'static [u32]| PlaceRequest {
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        decode_again: true,
        ..asking(three.lists(said), items)
    };
    for (tokens, decode) in [(LONG, "turned"), (SHORT, "decode")] {
        let placement = engine.place(&sized(tokens)).expect("a placement");
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, ("prefill", Some(decode)));
    }
    let loaded = &three.workers[1][0];
    for turn in 0..2 {
        let mut placement = engine.place(&sized(LONG)).expect("a placement");
        placement.sent(Side::Prefill);
        loaded.increment_load();
        assert_eq!(placement.decode_again(&sized(SHORT)), Ok(()), "{turn}");
        assert_eq!(three.places(&placement), (0, 1, vec![0]), "{turn}");
        assert_eq!(placement.decode_profile, Some("turned"), "{turn}");
        loaded.decrement_load();
    }
}

/// An `epd` binding beside a match on the request lets a request name its
/// profile. Here the long prompts' binding says `override: allowed` and
/// the other is locked. A long prompt that names `decode` is decided by
/// that profile on its pair's two sides, under its own binding, and its
/// decode decided again goes by the name too. A short prompt's name is
/// ignored, and a long prompt that names none is decided by its binding's
/// own profiles. Each request's item is placed by the one encode profile.
#[test]
fn an_epd_binding_beside_a_match_takes_a_name() {
    let mut document = decodes_by_size();
    document.bindings[0].profile_override = serde_json::from_str(r#""allowed""#).expect("the word");
    let catalog = StageRegistry::builtin().naming_profiles();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let three = Three::of([1, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN], &[1]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let sized = |tokens: &'static [u32]| PlaceRequest {
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        decode_again: true,
        ..asking(three.lists(said), items)
    };
    // The labels name the binding that took each request: the long
    // prompts' own decode profile is `turned`, and the other's `decode`.
    for (tokens, name, labels) in [
        (LONG, Some(&b"decode"[..]), ("decode", "decode")),
        (LONG, None, ("prefill", "turned")),
        (SHORT, Some(&b"turned"[..]), ("prefill", "decode")),
    ] {
        let request = sized(tokens);
        let placement = match name {
            Some(name) => engine.place_overriding(&request, name),
            None => engine.place(&request),
        };
        let placement = placement.expect("a placement");
        let named = (placement.profile, placement.decode_profile);
        assert_eq!(named, (labels.0, Some(labels.1)), "{name:?}");
        assert_eq!(three.places(&placement).2, [0], "{name:?}");
    }
    // The named request's decode decided again goes by its name: the call
    // finds its request's binding by the request, as the first call did.
    // Asked while the first decode holds a request, it takes the other by
    // the fewest requests, twice, where the binding's own rotation would
    // take each decode once.
    let loaded = &three.workers[1][0];
    for turn in 0..2 {
        let request = sized(LONG);
        let placement = engine.place_overriding(&request, b"decode");
        let mut placement = placement.expect("a placement");
        placement.sent(Side::Prefill);
        loaded.increment_load();
        assert_eq!(placement.decode_again(&request), Ok(()), "{turn}");
        assert_eq!(three.places(&placement), (0, 1, vec![0]), "{turn}");
        loaded.decrement_load();
    }
}

/// The encode document of [`fewest`], stated by two bindings. A prompt of
/// eight token ids or more has its items placed by the encode profile
/// `turned`, a copy of `encode` that takes its list's turns. Every other
/// request's items are placed by `encode`, the fewest requests. The two
/// bindings name the one prefill profile and the one decode profile.
fn encodes_by_size() -> PolicySpec {
    let mut document = fewest(DecodePick::default());
    document.generation = 1;
    let mut turned = document.profiles["encode"].clone();
    turned.pick = "round-robin".into();
    document.profiles.insert("turned".to_owned(), turned);
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    long.profiles
        .insert("encode".to_owned(), "turned".to_owned());
    document.bindings.insert(0, long);
    document
}

/// A fact of the request chooses an encode request's encode profile: each
/// item is placed by the encode profile of the binding its request takes.
/// Here the first encoder holds a request. A short prompt's item goes to
/// the second each time, by the fewest requests. A long prompt's items
/// take the encoders in turn, whatever each holds.
#[test]
fn a_fact_of_the_request_chooses_an_encode_requests_encode_profile() {
    let engine = hosted(engine_of(&encodes_by_size()));
    let three = Three::of([1, 1, 2], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 2], &[1]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let placed = |tokens: &'static [u32]| {
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..asking(three.lists(said), items)
        };
        let placement = engine.place(&request).expect("a placement");
        three.places(&placement).2
    };
    three.workers[2][0].increment_load();
    for turn in 0..4 {
        assert_eq!(placed(SHORT), [1], "turn {turn}");
    }
    let long: Vec<usize> = (0..4).map(|_| placed(LONG)[0]).collect();
    assert!(long.contains(&0) && long.contains(&1), "{long:?}");
}

/// The encode document of [`fewest`], its decode picked after its prefill,
/// stated by two bindings. A prompt of eight token ids or more is placed
/// under the first, which holds its workers to those that carry
/// `tier=gold`. Every other request is placed under the second, which
/// lists no label. The host's catalog says that it holds a binding's
/// labels.
fn gold_for_long_prompts() -> &'static InProcess {
    let mut document = fewest(DecodePick::AfterPrefill);
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    long.matcher.labels = vec!["tier=gold".to_owned()];
    document.bindings.insert(0, long);
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

/// A fact of the request chooses the labels an encode request's three
/// lists are held to: those of the binding its request takes. Here the
/// second prefill carries the label, the first decode and the second
/// encoder, and each of the three holds a request: the fewest requests
/// name the other worker of each list. A long prompt's request is placed
/// on the three that carry the label all the same, and one with no item on
/// the pair of them. The short prompts' binding lists no label: their
/// request takes the worker of each list that holds no request.
#[test]
fn a_fact_of_the_request_chooses_the_labels_an_encode_requests_lists_are_held_to() {
    let engine = gold_for_long_prompts();
    // Prefill 1 carries the label, decode 0 and encoder 1.
    let carrying: [(usize, usize); 3] = [(0, 1), (1, 0), (2, 1)];
    let three = named::gold_lists([&[false, true], &[true, false], &[false, true]]);
    let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
    let keys = [Identity::plain("item-a")];
    for (list, place) in carrying {
        three.workers[list][place].increment_load();
    }
    let placed = |tokens: &'static [u32], carries: bool| {
        let items = EncodeItems {
            keys: if carries { &keys } else { &[] },
            ..EncodeItems::default()
        };
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..asking(three.lists(said), items)
        };
        let placement = engine.place(&request).expect("a placement");
        three.places(&placement)
    };
    assert_eq!(placed(LONG, true), (1, 0, vec![1]));
    assert_eq!(placed(LONG, false), (1, 0, vec![]));
    assert_eq!(placed(SHORT, true), (0, 1, vec![0]));
    assert_eq!(placed(SHORT, false), (0, 1, vec![]));
    for (list, place) in carrying {
        three.workers[list][place].decrement_load();
    }
}

/// An encode request's decode decided again is held to the labels of the
/// binding its own call's request takes, as a pair's is. Here the prefill
/// and the encoder carry the label, and the first decode, which holds a
/// request at each decode call: the fewest requests name the second. A
/// long prompt's request asked again with a short prompt takes the second
/// decode: the short prompts' binding lists no label. A short prompt's
/// request asked again with a long prompt takes the first: the long
/// prompts' binding holds its decodes to the label.
#[test]
fn an_encode_requests_later_decode_is_held_to_the_labels_of_its_calls_binding() {
    let engine = gold_for_long_prompts();
    let three = named::gold_lists([&[true], &[true, false], &[true]]);
    let said: Said<'_> = (&[PLAIN], &[1]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let sized = |tokens: &'static [u32]| PlaceRequest {
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        decode_again: true,
        ..asking(three.lists(said), items)
    };
    let loaded = &three.workers[1][0];
    for (first, again, decode) in [(LONG, SHORT, 1), (SHORT, LONG, 0)] {
        let sizes = (first.len(), again.len());
        let mut placement = engine.place(&sized(first)).expect("a placement");
        placement.sent(Side::Prefill);
        loaded.increment_load();
        assert_eq!(placement.decode_again(&sized(again)), Ok(()), "{sizes:?}");
        assert_eq!(three.places(&placement), (0, decode, vec![0]), "{sizes:?}");
        loaded.decrement_load();
    }
}

/// An encode request under a document one of whose `epd` bindings lists a
/// label finds its binding ahead of the labels' road, and its decisions
/// look nothing up. The pass looks it up there, for a long prompt's
/// request, held to the workers that carry the label, and for a short
/// one's, held to none. The engine's pass over the items and the pair's
/// decision inside it take that binding by the word the pass lent, and
/// neither runs the table's lookup. The word spares those lookups and no
/// other. The pass's test of whether its rows rest finds the binding
/// itself where a document's bindings differ in that word: this document
/// holds no such bindings, and the count here reads the decisions'
/// lookups alone.
#[test]
fn an_encode_request_beside_a_labelled_binding_finds_its_binding_once() {
    let engine = gold_for_long_prompts();
    let three = named::gold_lists([&[true, true], &[true, true], &[true, true]]);
    let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    for tokens in [LONG, SHORT] {
        let size = tokens.len();
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..asking(three.lists(said), items)
        };
        Engine::resolved_how();
        for _ in 0..4 {
            engine.place(&request).expect("a placement");
        }
        let (lent, found) = Engine::resolved_how();
        assert!(
            lent >= 8 && found == 0,
            "{size} token ids: {lent} by the word, {found} by the table"
        );
    }
}

/// A sessions rule that reads a session's key in `x-talk`, and one that
/// reads it in `x-chat`. Neither states a cap: a session's requests are
/// sent here and never ended.
const BY_TALK: &str = r#"{"sticky_header":"x-talk","inflight_cap":65535}"#;
const BY_CHAT: &str = r#"{"sticky_header":"x-chat","inflight_cap":65535}"#;

/// The stock document of three sides, a rotation on each side of its pair,
/// stated by two bindings. A prompt of eight token ids or more pairs under
/// the first, whose prefill profile is `long`, a copy of the preset's, and
/// every other request under the second, whose prefill profile is
/// `prefill`. `long` and `rest` are the sessions rule of each, as JSON, or
/// none. The view shows the headers `x-talk` and `x-chat`. The host asks
/// by the placing calls alone, so its catalog says that it keys a request
/// by the request's own binding.
fn ruled_by_size(long: Option<&str>, rest: Option<&str>) -> &'static InProcess {
    let presets = PolicySpec::epd_presets("power_of_two", "round_robin", "round_robin");
    let mut document = presets.expect("presets");
    document.generation = 1;
    document.view.headers = vec!["x-talk".to_owned(), "x-chat".to_owned()];
    let prefill = document.profiles["prefill"].clone();
    document.profiles.insert("long".to_owned(), prefill);
    let mut first = document.bindings[0].clone();
    first.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    first
        .profiles
        .insert("prefill".to_owned(), "long".to_owned());
    document.bindings.insert(0, first);
    for (binding, rule) in document.bindings.iter_mut().zip([long, rest]) {
        binding.sessions = rule.map(|rule| serde_json::from_str(rule).expect("a rule"));
    }
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

/// What a case reads of one encode request: the places of its pair's two
/// workers, the routing value its placement names, and the label of the
/// profile that decided its prefill, which names the binding that took the
/// request.
type Paired = ((usize, usize), Option<String>, &'static str);

/// The three lists of an engine's encode requests, each request of some
/// prompt with its headers, placed and sent on both sides of its pair.
struct BySize {
    engine: &'static InProcess,
    three: Three,
}

impl BySize {
    /// The requests of `engine` over three prefills, three decodes and two
    /// encoders.
    fn of(engine: &'static InProcess) -> Self {
        Self {
            engine,
            three: Three::of([3, 3, 2], |_, _| false),
        }
    }

    /// One request of the prompt `tokens` that carries `headers`, with one
    /// item where `carries`. An item takes one encoder, and a request with
    /// none takes none.
    fn sent(&self, tokens: &'static [u32], headers: &dyn HeaderRead, carries: bool) -> Paired {
        const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];
        let items = EncodeItems {
            keys: if carries { &KEYS } else { &[] },
            ..EncodeItems::default()
        };
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            headers,
            ..asking(self.three.lists((&[PLAIN; 2], &[1; 3])), items)
        };
        let mut placement = self.engine.place(&request).expect("a placement");
        placement.sent(Side::Prefill);
        placement.sent(Side::Decode);
        let key = placement.routing_key.map(str::to_owned);
        let (prefill, decode, encoders) = self.three.places(&placement);
        assert_eq!(encoders.len(), usize::from(carries));
        ((prefill, decode), key, placement.profile)
    }

    /// Four requests alike, one after another.
    fn four(&self, tokens: &'static [u32], headers: &dyn HeaderRead, carries: bool) -> [Paired; 4] {
        [(); 4].map(|()| self.sent(tokens, headers, carries))
    }
}

/// Whether a side of the pairs of `sent` moved on from worker to worker,
/// as the requests no pin holds do under a profile that takes turns:
/// `side` is 0 for the prefills and 1 for the decodes.
fn moved(sent: &[Paired], side: usize) -> bool {
    let at = |paired: &Paired| [paired.0 .0, paired.0 .1][side];
    sent.iter().any(|paired| at(paired) != at(&sent[0]))
}

/// Under `epd` bindings that ask a fact of the request, an encode request's
/// key is read off the binding that takes the request, and its pass decides
/// its pair under that binding's sessions rule. Here a long prompt's rule
/// reads `x-talk` and every other request's reads `x-chat`. A keyed
/// request goes back to its pair, turn after turn, with an item and with
/// none. Its placement names the key, and the prefill profile of its own
/// binding. The other binding's header is no key of a request: such a
/// request carries none, and each side of its pair takes its list's turns.
#[test]
fn a_keyed_encode_request_is_pinned_under_the_rule_of_the_binding_that_takes_it() {
    let host = BySize::of(ruled_by_size(Some(BY_TALK), Some(BY_CHAT)));
    let (talk, chat) = ([("x-talk", "t-1")], [("x-chat", "c-1")]);
    for (tokens, own, other, key, binding) in [
        (
            LONG,
            &talk as &dyn HeaderRead,
            &chat as &dyn HeaderRead,
            "t-1",
            "long",
        ),
        (SHORT, &chat, &talk, "c-1", "prefill"),
    ] {
        let pinned = host.sent(tokens, own, true);
        assert_eq!(pinned.1.as_deref(), Some(key), "under {binding}");
        assert_eq!(pinned.2, binding);
        for carries in [true, false] {
            for again in host.four(tokens, own, carries) {
                assert_eq!(again, pinned, "under {binding}, an item: {carries}");
            }
            let unkeyed = host.four(tokens, other, carries);
            assert!(moved(&unkeyed, 0) && moved(&unkeyed, 1), "{unkeyed:?}");
            for (_, key, by) in unkeyed {
                assert_eq!((key, by), (None, binding));
            }
        }
        // The requests between them moved no pin.
        assert_eq!(host.sent(tokens, own, true), pinned, "under {binding}");
    }
}

/// An encode request whose binding states no rule carries no key and moves
/// no pin, whichever of the model's `epd` bindings states one. Each side of
/// its pair takes its list's turns, and the pinned session keeps its pair
/// behind them.
#[test]
fn an_encode_request_whose_binding_states_no_rule_carries_no_key() {
    let session = [("x-talk", "s-1")];
    for (long, rest, ruled, plain) in [
        (Some(BY_TALK), None, LONG, SHORT),
        (None, Some(BY_TALK), SHORT, LONG),
    ] {
        let host = BySize::of(ruled_by_size(long, rest));
        let size = ruled.len();
        let pinned = host.sent(ruled, &session, true);
        assert_eq!(pinned.1.as_deref(), Some("s-1"), "a rule on {size} ids");
        let unkeyed = host.four(plain, &session, true);
        assert!(moved(&unkeyed, 0) && moved(&unkeyed, 1), "{unkeyed:?}");
        assert!(
            unkeyed.iter().all(|(_, key, _)| key.is_none()),
            "{unkeyed:?}"
        );
        assert_eq!(
            host.sent(ruled, &session, true),
            pinned,
            "a rule on {size} ids"
        );
    }
}

/// The side a rule covers is its own binding's word too. Here a long
/// prompt's rule covers the decode side alone and every other request's
/// the prefill side alone, and both read `x-talk`. A session's long
/// requests keep their decode while their prefill takes its list's turns,
/// and another session's short requests keep their prefill while their
/// decode takes its list's turns.
#[test]
fn the_side_a_rule_covers_is_read_off_an_encode_requests_own_binding() {
    let sided = |side: &str| {
        format!(r#"{{"sticky_header":"x-talk","inflight_cap":65535,"sides":["{side}"]}}"#)
    };
    let (decode, prefill) = (sided("decode"), sided("prefill"));
    let host = BySize::of(ruled_by_size(Some(&decode), Some(&prefill)));
    for (tokens, session, kept) in [(LONG, "s-long", 1), (SHORT, "s-short", 0)] {
        let headers = [("x-talk", session)];
        let sent = host.four(tokens, &headers, true);
        assert!(!moved(&sent, kept), "{session}: {sent:?} follows its pin");
        assert!(moved(&sent, 1 - kept), "{session}: {sent:?} takes turns");
    }
}

/// An encode request's decode decided again on its placement runs under
/// the sessions rule of the binding its call's request takes, as a pair's
/// does. Here the binding of every request but the long ones states the
/// rule, and each side picks the worker that holds the fewest requests. A
/// session's first short request is sent on both sides, and pins its key
/// there. Its second one asks its decode again behind the prefill's send,
/// when the other decode holds the fewest requests: the key's pin answers
/// the call, and the decode stays. A long request of the same header runs
/// under no rule at both calls, and its decode call takes the decode that
/// holds the fewest requests.
#[test]
fn an_encode_requests_later_decode_runs_under_the_sessions_rule_of_its_requests_binding() {
    let mut document = fewest(DecodePick::AfterPrefill);
    document.generation = 1;
    document.view.headers = vec!["x-talk".to_owned()];
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    document.bindings.insert(0, long);
    document.bindings[1].sessions = Some(serde_json::from_str(BY_TALK).expect("a rule"));
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let three = Three::of([1, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN], &[1]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let session = [("x-talk", "s-1")];
    let sized = |tokens: &'static [u32], again: bool| PlaceRequest {
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        headers: &session,
        decode_again: again,
        ..asking(three.lists(said), items)
    };
    let (named, other) = (&three.workers[1][0], &three.workers[1][1]);
    // The session's first request: the second decode holds a request, so
    // the first is picked, and each side's send pins the key.
    other.increment_load();
    let mut first = engine.place(&sized(SHORT, false)).expect("a placement");
    assert_eq!(three.places(&first), (0, 0, vec![0]));
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    other.decrement_load();
    for (tokens, later) in [(SHORT, 0), (LONG, 1)] {
        let request = sized(tokens, true);
        let size = tokens.len();
        // At the first call the second decode holds a request. Behind the
        // prefill's send the two change places.
        other.increment_load();
        let mut placement = engine.place(&request).expect("a placement");
        assert_eq!(three.places(&placement), (0, 0, vec![0]), "{size} ids");
        placement.sent(Side::Prefill);
        other.decrement_load();
        named.increment_load();
        assert_eq!(placement.decode_again(&request), Ok(()), "{size} ids");
        assert_eq!(three.places(&placement), (0, later, vec![0]), "{size} ids");
        named.decrement_load();
    }
}

/// A sessions rule stands on an `epd` binding that matches by a caller as
/// on one that matches by a size: an encode request's key is read off the
/// binding its tenant names. Here the binding of the tenant `acme` reads a
/// session's key in `x-talk`, and the binding of every other request
/// states no rule. The tenant's request goes back to its pair, turn after
/// turn. Another caller's request with the same header carries no key, and
/// each side of its pair takes its list's turns.
#[test]
fn a_keyed_encode_request_is_pinned_under_the_rule_of_the_binding_its_tenant_names() {
    let presets = PolicySpec::epd_presets("power_of_two", "round_robin", "round_robin");
    let mut document = presets.expect("presets");
    document.generation = 1;
    document.view.headers = vec!["x-talk".to_owned()];
    let prefill = document.profiles["prefill"].clone();
    document.profiles.insert("tenants".to_owned(), prefill);
    let mut first = document.bindings[0].clone();
    first.matcher.tenant = Some("acme".to_owned());
    first
        .profiles
        .insert("prefill".to_owned(), "tenants".to_owned());
    first.sessions = Some(serde_json::from_str(BY_TALK).expect("a rule"));
    document.bindings.insert(0, first);
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let three = Three::of([3, 3, 2], |_, _| false);
    let session = [("x-talk", "t-1")];
    let sent = |tenant: Option<&'static str>| -> Paired {
        let request = PlaceRequest {
            tenant,
            headers: &session,
            ..asking(three.lists((&[PLAIN; 2], &[1; 3])), EncodeItems::default())
        };
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Prefill);
        placement.sent(Side::Decode);
        let key = placement.routing_key.map(str::to_owned);
        let (prefill, decode, _) = three.places(&placement);
        ((prefill, decode), key, placement.profile)
    };
    let pinned = sent(Some("acme"));
    assert_eq!((pinned.1.as_deref(), pinned.2), (Some("t-1"), "tenants"));
    for again in [(); 4].map(|()| sent(Some("acme"))) {
        assert_eq!(again, pinned);
    }
    let unkeyed = [(); 4].map(|()| sent(None));
    assert!(moved(&unkeyed, 0) && moved(&unkeyed, 1), "{unkeyed:?}");
    for (_, key, by) in unkeyed {
        assert_eq!((key, by), (None, "prefill"));
    }
    // The requests between them moved no pin.
    assert_eq!(sent(Some("acme")), pinned);
}

/// The encode document of [`fewest`], its decode picked after its prefill,
/// stated by two bindings with a routing key each, in a host that keys a
/// request by its own binding. A prompt of eight token ids or more pairs
/// under the prefill profile `long`, a copy of the other's, and its key is
/// the value of `x-talk`. Every other request's key is the value of
/// `x-chat`, else the request's own id. With a `rule`, the short prompts'
/// binding states it beside its key: a sessions rule that names no header
/// pins the binding's key.
fn keyed_by_size(rule: Option<&str>) -> &'static InProcess {
    let mut document = fewest(DecodePick::AfterPrefill);
    document.generation = 1;
    document.view.headers = vec!["x-talk".to_owned(), "x-chat".to_owned()];
    let prefill = document.profiles["prefill"].clone();
    document.profiles.insert("long".to_owned(), prefill);
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    long.profiles
        .insert("prefill".to_owned(), "long".to_owned());
    document.bindings.insert(0, long);
    let blocks = [
        r#"{"sources":[{"header":"x-talk"}]}"#,
        r#"{"sources":[{"header":"x-chat"},{"rid":true}]}"#,
    ];
    for (binding, block) in document.bindings.iter_mut().zip(blocks) {
        let block = serde_json::from_str(block).expect("a routing key");
        binding.routing_key = Some(block);
    }
    if let Some(rule) = rule {
        let rule = serde_json::from_str(rule).expect("a sessions rule");
        document.bindings[1].sessions = Some(rule);
    }
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

/// A value under each binding's header, and one under each header alone.
const BOTH: [(&str, &str); 2] = [("x-talk", "t-1"), ("x-chat", "c-1")];
const TALK_ALONE: [(&str, &str); 1] = [("x-talk", "t-1")];
const CHAT_ALONE: [(&str, &str); 1] = [("x-chat", "c-1")];

/// An encode request's routing key is read off the sources of the binding
/// that takes its request, at each of its two calls, as a pair's is. The
/// first decision names the key its own binding's sources read, in their
/// order, with an item and with none, and the placement names that
/// binding's prefill profile. The other binding's header is no key of the
/// request, and a short prompt with no `x-chat` is keyed by its own id. A
/// decode decided again reads by the binding its own call's request takes.
/// A call that states the request as the first call did reads the same
/// key, and names none. A call that states a prompt of the other binding
/// names that binding's key, where the first call read another or none.
#[test]
fn an_encode_requests_two_calls_read_the_routing_key_of_the_binding_each_request_takes() {
    // The request's id and its headers, the prompt each call states, the
    // key the first call names and the prefill profile of its binding,
    // and the key the decode call names.
    type Case = (
        &'static str,
        &'static dyn HeaderRead,
        [&'static [u32]; 2],
        Option<&'static str>,
        &'static str,
        Option<&'static str>,
    );
    let engine = keyed_by_size(None);
    let three = Three::of([1, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN], &[1]);
    let keys = [Identity::plain("item-a")];
    let stated = |tokens: &'static [u32],
                  headers: &'static dyn HeaderRead,
                  id: &'static str,
                  carries: bool| {
        let items = EncodeItems {
            keys: if carries { &keys } else { &[] },
            ..EncodeItems::default()
        };
        PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            headers,
            request_id: Some(id),
            decode_again: true,
            ..asking(three.lists(said), items)
        }
    };
    let cases: [Case; 7] = [
        ("long", &BOTH, [LONG, LONG], Some("t-1"), "long", None),
        ("short", &BOTH, [SHORT, SHORT], Some("c-1"), "prefill", None),
        ("plain", &CHAT_ALONE, [LONG, LONG], None, "long", None),
        (
            "own-id",
            &TALK_ALONE,
            [SHORT, SHORT],
            Some("own-id"),
            "prefill",
            None,
        ),
        (
            "cut",
            &BOTH,
            [LONG, SHORT],
            Some("t-1"),
            "long",
            Some("c-1"),
        ),
        (
            "grown",
            &BOTH,
            [SHORT, LONG],
            Some("c-1"),
            "prefill",
            Some("t-1"),
        ),
        (
            "keyed-late",
            &CHAT_ALONE,
            [LONG, SHORT],
            None,
            "long",
            Some("c-1"),
        ),
    ];
    for carries in [true, false] {
        for (id, headers, [first, again], key, binding, later) in cases {
            let asked = stated(first, headers, id, carries);
            let mut placement = engine.place(&asked).expect("a placement");
            let named = (placement.routing_key, placement.profile);
            assert_eq!(named, (key, binding), "{id}, an item: {carries}");
            placement.sent(Side::Prefill);
            let called = stated(again, headers, id, carries);
            let keyed = placement.decode_again_keyed(&called);
            assert_eq!(keyed, Ok(later), "{id}, an item: {carries}");
        }
    }
}

/// A sessions rule pins the key an `epd` binding reads by its routing key,
/// at each of an encode request's two calls, as it pins a pair's. Here the
/// short prompts' binding states a rule that names no header beside its
/// key, and the long prompts' binding states none. A session's first short
/// request is sent on both sides, and pins its key there. Its second one
/// asks its decode again behind the prefill's send, when the other decode
/// holds the fewest requests: the key's pin answers the call, and the
/// decode stays. A short request that carries the session's value under
/// the long prompts' header alone is no request of the session, and
/// neither is a long request of the session's headers. The decode call of
/// each takes the decode that holds the fewest requests.
#[test]
fn a_rule_pins_an_encode_requests_routing_key_at_both_of_its_calls() {
    const MISNAMED: [(&str, &str); 1] = [("x-talk", "c-1")];
    // What the request is, its prompt and its headers, and the decode it
    // stands on behind its decode call.
    type Case = (&'static str, &'static [u32], &'static dyn HeaderRead, usize);
    // The rule states no cap: the session's first request is not ended.
    let engine = keyed_by_size(Some(r#"{"inflight_cap":65535}"#));
    let three = Three::of([1, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN], &[1]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let sized =
        |tokens: &'static [u32], headers: &'static dyn HeaderRead, again: bool| PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            headers,
            decode_again: again,
            ..asking(three.lists(said), items)
        };
    let (named, other) = (&three.workers[1][0], &three.workers[1][1]);
    // The session's first request: the second decode holds a request, so
    // the first is picked, and each side's send pins the key.
    other.increment_load();
    let first = engine.place(&sized(SHORT, &BOTH, false));
    let mut first = first.expect("a placement");
    assert_eq!(three.places(&first), (0, 0, vec![0]));
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    other.decrement_load();
    let cases: [Case; 3] = [
        ("the session's", SHORT, &BOTH, 0),
        ("under the other header", SHORT, &MISNAMED, 1),
        ("a long prompt's", LONG, &BOTH, 1),
    ];
    for (what, tokens, headers, later) in cases {
        let request = sized(tokens, headers, true);
        // At the first call the second decode holds a request. Behind the
        // prefill's send the two change places.
        other.increment_load();
        let mut placement = engine.place(&request).expect("a placement");
        assert_eq!(three.places(&placement), (0, 0, vec![0]), "{what}");
        placement.sent(Side::Prefill);
        other.decrement_load();
        named.increment_load();
        assert_eq!(placement.decode_again(&request), Ok(()), "{what}");
        assert_eq!(three.places(&placement), (0, later, vec![0]), "{what}");
        named.decrement_load();
    }
}
