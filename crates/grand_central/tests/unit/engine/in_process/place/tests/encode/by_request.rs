//! The first matching `epd` binding decides the pair even without items. Its encode profile
//! places each item. Each call uses its own request's binding for worker labels and the
//! sessions rule, and reads the key from that rule or the view. As for a pair, a later
//! decode uses its call's decode profile, subject to any allowed override. The placement
//! keeps the original profile names and encoders.

use super::*;
use crate::{
    document::spec::{Bounds, ProfileNames, TenantSpec},
    engine::view::fingerprint,
};

const LONG: &[u32] = &[7; 8];
const SHORT: &[u32] = &[7; 7];

/// Distinct prefill names reveal which binding won. All three share encode and decode profiles.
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
        let Some(ProfileNames::Sides(sides)) = &mut document.bindings[at].profile else {
            panic!("expected profiles by side");
        };
        sides.insert("prefill".to_owned(), name.to_owned());
    }
    hosted(engine_of(&document))
}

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

/// The host supplies the tenant. The engine caps priority before matching, so the wildcard
/// cap of 200 lets every test priority through, including `acme`'s.
fn by_caller() -> &'static InProcess {
    let mut document = fewest(DecodePick::AfterPrefill);
    document.generation = 1;
    document.tenants.insert(
        "*".to_owned(),
        TenantSpec {
            max_priority: Some(200),
            ..TenantSpec::default()
        },
    );
    let prefill = document.profiles["prefill"].clone();
    let rest = document.bindings[0].clone();
    let mut by_tenant = rest.clone();
    document
        .tenants
        .insert("acme".to_owned(), TenantSpec::default());
    by_tenant.matcher.tenant = Some("acme".to_owned());
    let mut by_band = rest.clone();
    by_band.matcher.priority = Some(Bounds {
        min: Some(100),
        max: None,
    });
    for (binding, name) in [(&mut by_tenant, "tenants"), (&mut by_band, "banded")] {
        document.profiles.insert(name.to_owned(), prefill.clone());
        let Some(ProfileNames::Sides(sides)) = &mut binding.profile else {
            panic!("expected profiles by side");
        };
        sides.insert("prefill".to_owned(), name.to_owned());
    }
    document.bindings = vec![by_tenant, by_band, rest];
    let catalog = StageRegistry::builtin().stating_tenants();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

/// Here a caller omitted from the request means no tenant and priority zero.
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

/// Only the decode profile varies. With one of two decodes busy, two later calls can
/// distinguish rotation from choosing the worker with fewer requests.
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
    let Some(ProfileNames::Sides(sides)) = &mut long.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("decode".to_owned(), "turned".to_owned());
    document.bindings.insert(0, long);
    document
}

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

/// The long binding allows a named profile on both sides of the pair. The fallback is locked.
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
    // The override must still beat the long binding's rotation after prefill.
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

/// Only encode varies. Round robin includes the busy encoder that `fewest` skips here.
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
    let Some(ProfileNames::Sides(sides)) = &mut long.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("encode".to_owned(), "turned".to_owned());
    document.bindings.insert(0, long);
    document
}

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

fn gold_for_long_prompts() -> &'static InProcess {
    let mut document = fewest(DecodePick::AfterPrefill);
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    long.labels = vec!["tier=gold".to_owned()];
    document.bindings.insert(0, long);
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

/// Loading just the gold workers makes each label restriction observable against `fewest`.
#[test]
fn a_fact_of_the_request_chooses_the_labels_an_encode_requests_lists_are_held_to() {
    let engine = gold_for_long_prompts();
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

/// 65535 disables the inflight cap. These tests send session requests without ending them.
const BY_TALK: &str = r#"{"sticky_header":"x-talk","inflight_cap":65535}"#;
const BY_CHAT: &str = r#"{"sticky_header":"x-chat","inflight_cap":65535}"#;

/// `long` and `rest` are optional JSON sessions rules. The host uses placement calls only,
/// so it can read the key from the matching binding. Both sides rotate unless pinned.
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
    let Some(ProfileNames::Sides(sides)) = &mut first.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("prefill".to_owned(), "long".to_owned());
    document.bindings.insert(0, first);
    for (at, rule) in [long, rest].into_iter().enumerate() {
        document.set_rule(
            at,
            rule.map(|rule| serde_json::from_str(rule).expect("a rule")),
        );
    }
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

/// Prefill and decode positions, routing key and the prefill label identifying the binding.
type Paired = ((usize, usize), Option<String>, &'static str);

struct BySize {
    engine: &'static InProcess,
    three: Three,
}

impl BySize {
    fn of(engine: &'static InProcess) -> Self {
        Self {
            engine,
            three: Three::of([3, 3, 2], |_, _| false),
        }
    }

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

    fn four(&self, tokens: &'static [u32], headers: &dyn HeaderRead, carries: bool) -> [Paired; 4] {
        [(); 4].map(|()| self.sent(tokens, headers, carries))
    }
}

/// `side` is 0 for prefill and 1 for decode.
fn moved(sent: &[Paired], side: usize) -> bool {
    let at = |paired: &Paired| [paired.0 .0, paired.0 .1][side];
    sent.iter().any(|paired| at(paired) != at(&sent[0]))
}

/// The other binding's header alone gives no key and leaves the existing pin intact.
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
        assert_eq!(host.sent(tokens, own, true), pinned, "under {binding}");
    }
}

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

/// Only short requests use the pin when the other decode becomes less busy after prefill.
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
    document.set_rule(1, Some(serde_json::from_str(BY_TALK).expect("a rule")));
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
    // Each send pins its side for the session.
    other.increment_load();
    let mut first = engine.place(&sized(SHORT, false)).expect("a placement");
    assert_eq!(three.places(&first), (0, 0, vec![0]));
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    other.decrement_load();
    for (tokens, later) in [(SHORT, 0), (LONG, 1)] {
        let request = sized(tokens, true);
        let size = tokens.len();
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

#[test]
fn a_keyed_encode_request_is_pinned_under_the_rule_of_the_binding_its_tenant_names() {
    let presets = PolicySpec::epd_presets("power_of_two", "round_robin", "round_robin");
    let mut document = presets.expect("presets");
    document.generation = 1;
    document.view.headers = vec!["x-talk".to_owned()];
    let prefill = document.profiles["prefill"].clone();
    document.profiles.insert("tenants".to_owned(), prefill);
    let mut first = document.bindings[0].clone();
    document
        .tenants
        .insert("acme".to_owned(), TenantSpec::default());
    first.matcher.tenant = Some("acme".to_owned());
    let Some(ProfileNames::Sides(sides)) = &mut first.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("prefill".to_owned(), "tenants".to_owned());
    document.bindings.insert(0, first);
    document.set_rule(0, Some(serde_json::from_str(BY_TALK).expect("a rule")));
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
    assert_eq!(sent(Some("acme")), pinned);
}

/// With a short-prompt rule, the view tries `x-chat` then the request ID for the key.
/// Without one, the long and fallback rules read `x-talk` and `x-chat` respectively.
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
    let Some(ProfileNames::Sides(sides)) = &mut long.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("prefill".to_owned(), "long".to_owned());
    document.bindings.insert(0, long);
    if let Some(rule) = rule {
        let key = r#"{"sources":[{"header":"x-chat"},{"rid":true}]}"#;
        document.view.routing_key = Some(serde_json::from_str(key).expect("a routing key"));
        let rule = serde_json::from_str(rule).expect("a sessions rule");
        document.set_rule(1, Some(rule));
    } else {
        for (at, header) in ["x-talk", "x-chat"].into_iter().enumerate() {
            let rule = format!(r#"{{"sticky_header":"{header}"}}"#);
            let rule = serde_json::from_str(&rule).expect("a sessions rule");
            document.set_rule(at, Some(rule));
        }
    }
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

const BOTH: [(&str, &str); 2] = [("x-talk", "t-1"), ("x-chat", "c-1")];
const TALK_ALONE: [(&str, &str); 1] = [("x-talk", "t-1")];
const CHAT_ALONE: [(&str, &str); 1] = [("x-chat", "c-1")];

/// Here `decode_again_keyed` returns a new or changed cleartext key, else `None`.
#[test]
fn an_encode_requests_two_calls_read_the_routing_key_of_the_binding_each_request_takes() {
    // Request ID, headers, prompts, first key, prefill label and key returned on decode.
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
            "other-header",
            &TALK_ALONE,
            [SHORT, SHORT],
            None,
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

/// A short prompt with only `x-talk` and no ID lacks a key. A long prompt lacks a pinning rule.
#[test]
fn a_rule_pins_an_encode_requests_routing_key_at_both_of_its_calls() {
    const MISNAMED: [(&str, &str); 1] = [("x-talk", "c-1")];
    type Case = (&'static str, &'static [u32], &'static dyn HeaderRead, usize);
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
