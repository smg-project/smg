//! The cases of an encode request placed under a document whose `epd`
//! bindings ask a fact of the request. The call makes the request, and the
//! binding the request takes decides its pair. Each item's encoder is
//! placed by the one encode profile the bindings name, and a decode decided
//! again on the placement runs the one decode profile they name, whatever
//! request its call is handed.

use super::*;
use crate::document::spec::Bounds;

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
