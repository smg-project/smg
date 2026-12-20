//! Encode requests placed by one call over their three lists: prefills, decodes and encoders.

#[path = "encode/admission/admitted.rs"]
mod admitted;
mod budget;
mod by_estimate;
mod by_request;
mod canary;
mod canary_by_request;
#[path = "encode/admission/encoders_load_limit.rs"]
mod encoders_load_limit;
#[path = "encode/rule/figures.rs"]
mod figures;
#[path = "encode/admission/held.rs"]
mod held;
mod holding;
#[path = "encode/admission/limit.rs"]
mod limit;
mod named;
mod overriding;
mod ring_by_request;
mod rows;
#[path = "encode/rule/ruled.rs"]
mod ruled;
#[path = "encode/rule/ruled_ring.rs"]
mod ruled_ring;
mod sessions;
mod trace_rows;
#[path = "encode/admission/trued.rs"]
mod trued;
#[path = "encode/rule/turns.rs"]
mod turns;

use std::panic::{catch_unwind, AssertUnwindSafe};

use super::{
    super::encode::{ask, PLACED},
    *,
};
use crate::{
    engine::{decision_engine::DecodeRefused, EncoderFacts},
    store::EncodeHandoff,
    tracking::lease::TransportClass,
};

#[derive(Debug)]
struct Capacity(fn(usize) -> bool);

impl PairAdmission for Capacity {
    fn has_capacity(&self, prefill: usize) -> bool {
        (self.0)(prefill)
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

/// Keys that parse as positions index the filtered encoder list. Otherwise `last` selects
/// the last remaining worker and other keys select the first.
#[derive(Debug)]
struct ByItem;

impl Lifecycle for ByItem {}

impl Picker for ByItem {
    fn name(&self) -> &'static str {
        "by-item"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        let value = facts.session_key.plain;
        let at = match value.and_then(|value| value.parse::<usize>().ok()) {
            Some(place) => kept.get(place),
            None if value == Some("last") => kept.last(),
            None => kept.first(),
        };
        push_drawn(candidates, at.map_or(&[], std::slice::from_ref), out);
    }
}

/// Match the classic router fixtures. Without reports, the preset scorer ties equal counts
/// just as no scorer does. Its row ordering would apply the route rule before the first
/// decision. Clearing it lets these cases check the rule after that decision.
fn fewest(decode: DecodePick) -> PolicySpec {
    let preset = "power_of_two";
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    document.plans.pd_pair.decode = decode;
    for profile in document.profiles.values_mut() {
        profile.pick = "count-first".into();
        profile.score.clear();
    }
    document
}

/// Keep workers with open breakers eligible so a decision can pick an unsendable target.
fn keeping() -> PolicySpec {
    let mut document = fewest(DecodePick::default());
    for profile in document.profiles.values_mut() {
        profile
            .filter
            .retain(|filter| *filter != FilterSpec::Name("healthy".to_owned()));
    }
    document
}

/// Even unbound profiles receive the lease events their stages request. The `InOrder`
/// listener hears each once without picking for any request.
fn hearing(mut document: PolicySpec) -> (&'static InProcess, Heard) {
    let heard = Heard::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("in-order", move || {
        Box::new(InOrder {
            heard: Arc::clone(&kept),
            budgets: Budgets::default(),
            panics: false,
        })
    });
    added.expect("a free name");
    let added = stages.picker("by-item", || Box::new(ByItem));
    added.expect("a free name");
    let mut random = PolicySpec::preset("random").expect("a built-in preset");
    let listener = random.profiles.remove("random");
    let mut listener = listener.expect("the preset's profile");
    listener.pick = "in-order".into();
    document.profiles.insert("listener".into(), listener);
    document.generation = 1;
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the pickers"));
    (hosted(engine), heard)
}

/// One entry per encoder, then one encode class per prefill.
type Said<'a> = (&'a [EncoderFacts], &'a [u32]);

const PLAIN: EncoderFacts = EncoderFacts {
    class: 1,
    handoff: EncodeHandoff::Rendezvous,
    references: false,
};

/// List indices are 0 for prefills, 1 for decodes and 2 for encoders. All pairs are partners.
struct Three {
    workers: [Arc<[Arc<dyn Worker>]>; 3],
    published: [PublishedList; 3],
    partners: PartnerClasses,
}

impl Three {
    /// `sees` takes the list index and worker position and reports vision support.
    fn of(counts: [usize; 3], sees: fn(usize, usize) -> bool) -> Self {
        let named = ["prefill", "decode", "encoder"];
        let workers = [0, 1, 2].map(|list| -> Arc<[Arc<dyn Worker>]> {
            let ready = |at| ready_worker(&format!("http://{}-{at}:8000", named[list]), MODEL);
            (0..counts[list]).map(ready).collect()
        });
        let published = [0, 1, 2].map(|list| {
            // Asked once a worker, in the list's order.
            let mut places = 0..;
            let facts_of = |_: &Arc<dyn Worker>| FixedFacts {
                vision: places.next().is_some_and(|place| sees(list, place)),
                ..FixedFacts::default()
            };
            PublishedList::with_facts(Arc::clone(&workers[list]), facts_of)
        });
        let all: Vec<u32> = (0..counts[1] as u32).collect();
        let partners = PartnerClasses::number(counts[1], (0..counts[0]).map(|_| &all[..]));
        Self {
            workers,
            published,
            partners,
        }
    }

    /// Pair admission allows every worker by default here.
    fn lists<'a>(&'a self, said: Said<'a>) -> EncodeLists<'a> {
        let [prefill, decode, encoders] = &self.published;
        let pair = PairLists {
            decode: decode.lent(),
            ..pair_of(prefill, &self.partners)
        };
        EncodeLists {
            pair,
            encoders: encoders.lent(),
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: said.0,
            prefill_classes: said.1,
            prepared_input: said
                .0
                .iter()
                .any(|of| of.handoff == EncodeHandoff::PreparedInput),
        }
    }

    fn id(&self, list: usize, place: usize) -> WorkerId {
        worker_id(self.workers[list][place].as_ref())
    }

    fn places(&self, placement: &Placement<'_>) -> (usize, usize, Vec<usize>) {
        let at = |list: usize, worker: &Arc<dyn Worker>| {
            let mut listed = self.workers[list].iter();
            let place = listed.position(|listed| Arc::ptr_eq(listed, worker));
            place.expect("a worker of the list")
        };
        let decode = placement.decode.as_ref().expect("a pair's decode");
        let encoders = placement.encoders.workers().iter();
        (
            at(0, &placement.worker),
            at(1, decode),
            encoders.map(|encoder| at(2, encoder)).collect(),
        )
    }
}

fn asking<'a>(lists: EncodeLists<'a>, items: EncodeItems<'a>) -> PlaceRequest<'a> {
    PlaceRequest {
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
    }
}

fn issued(worker: WorkerId) -> (String, WorkerId) {
    ("issued at 0".to_owned(), worker)
}

fn gap(answer: Result<Placement<'_>, Unplaced>) -> Option<&'static str> {
    match answer.err() {
        Some(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by,
            ..
        }) => Some(emptied_by),
        _ => None,
    }
}

/// For references with images, classic prefers a vision decode when available. Repeating
/// the decode would miss the image, so `AfterPrefill` books both sides for that case.
#[test]
fn references_beside_an_image_keep_one_decision_on_a_decode_that_takes_images() {
    let (engine, heard) = hearing(fewest(DecodePick::AfterPrefill));
    let three = Three::of([1, 2, 1], |list, place| {
        list == 2 || (list, place) == (1, 1)
    });
    for _ in 0..4 {
        three.workers[1][1].increment_load();
    }
    // The image and no-media cases follow the classic `encode_pair` fixture. With references
    // alone, a second decode decision uses the pair's lists and keeps the encoder.
    let pushes = [EncoderFacts {
        handoff: EncodeHandoff::Push,
        references: true,
        ..PLAIN
    }];
    let keys = [Identity::plain("01")];
    let items = EncodeItems {
        keys: &keys,
        references: true,
        ..EncodeItems::default()
    };
    let with_an_image = PlaceRequest {
        media: MediaCounts {
            images: 1,
            ..MediaCounts::NONE
        },
        decode_again: true,
        ..asking(three.lists((&pushes, &[1])), items)
    };
    let mut placement = engine.place(&with_an_image).expect("a placement");
    assert_eq!(three.places(&placement), (0, 1, vec![0]));
    assert!(!placement.encoders.one());
    let (prefill, takes_images) = (three.id(0, 0), three.id(1, 1));
    assert_eq!(*heard.lock(), [issued(prefill), issued(takes_images)]);
    placement.sent(Side::Prefill);
    assert!(!placement.decode_chosen(), "a decode held to images");
    let never_chosen = Unplaced::Refused(DecisionRefused::Decode(DecodeRefused::NotChosen));
    assert_eq!(placement.decode_again(&with_an_image), Err(never_chosen));
    drop(placement);
    heard.lock().clear();

    let with_none = PlaceRequest {
        media: MediaCounts::NONE,
        made: Default::default(),
        ..with_an_image
    };
    let mut placement = engine.place(&with_none).expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![0]));
    assert_eq!(*heard.lock(), [issued(prefill)]);
    placement.sent(Side::Prefill);
    assert!(placement.decode_chosen(), "no image holds the decode");
    assert_eq!(placement.decode_again(&with_none), Ok(()));
    assert_eq!(three.places(&placement), (0, 0, vec![0]));
    drop(placement);
    heard.lock().clear();

    // An explicit decode image requirement also binds the pair, even without references.
    let demanding = PlaceRequest {
        encode: Some(EncodeItems {
            references: false,
            decode_images: true,
            ..items
        }),
        ..with_none
    };
    let placement = engine.place(&demanding).expect("a placement");
    assert_eq!(three.places(&placement), (0, 1, vec![0]));
    assert_eq!(*heard.lock(), [issued(prefill), issued(takes_images)]);
    drop(placement);
    heard.lock().clear();

    // Classic asks for vision with video alone too. These references still bind the decode.
    let with_a_video = PlaceRequest {
        media: MediaCounts {
            video: 1,
            ..MediaCounts::NONE
        },
        made: Default::default(),
        ..with_an_image
    };
    let mut placement = engine.place(&with_a_video).expect("a placement");
    assert_eq!(three.places(&placement), (0, 1, vec![0]));
    assert_eq!(*heard.lock(), [issued(prefill), issued(takes_images)]);
    placement.sent(Side::Prefill);
    let never_chosen = Unplaced::Refused(DecisionRefused::Decode(DecodeRefused::NotChosen));
    assert_eq!(placement.decode_again(&with_a_video), Err(never_chosen));
}

/// A second decode decision sees no items and would impose the encoder's vision demand on
/// the decode. Booking both sides together matches classic pair admission.
#[test]
fn a_request_whose_media_is_its_encoders_to_meet_keeps_one_decision() {
    let (engine, heard) = hearing(fewest(DecodePick::AfterPrefill));
    let three = Three::of([1, 1, 1], |list, _| list == 2);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let demanding = PlaceRequest {
        demands: Demands {
            vision: true,
            ..Demands::default()
        },
        decode_again: true,
        ..asking(three.lists((&[PLAIN], &[1])), items)
    };
    let mut placement = engine.place(&demanding).expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![0]));
    let (prefill, decode) = (three.id(0, 0), three.id(1, 0));
    assert_eq!(*heard.lock(), [issued(prefill), issued(decode)]);
    placement.sent(Side::Prefill);
    assert!(!placement.decode_chosen(), "a demand left to its encoders");
    let never_chosen = Unplaced::Refused(DecisionRefused::Decode(DecodeRefused::NotChosen));
    assert_eq!(placement.decode_again(&demanding), Err(never_chosen));
    drop(placement);
    heard.lock().clear();

    let undemanding = PlaceRequest {
        demands: Demands::default(),
        ..demanding
    };
    let mut placement = engine.place(&undemanding).expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![0]));
    assert_eq!(*heard.lock(), [issued(prefill)]);
    placement.sent(Side::Prefill);
    assert!(placement.decode_chosen(), "no demand is split");
    assert_eq!(placement.decode_again(&undemanding), Ok(()));
}

/// Classic first picks the pair, then picks each item's encoder from those that can
/// hand off to the chosen prefill.
#[test]
fn an_encode_request_is_placed_on_its_pair_and_on_each_items_encoder() {
    let mut document = fewest(DecodePick::default());
    let encode = document.profiles.get_mut("encode");
    encode.expect("the encode profile").pick = "by-item".into();
    let rid = KeySourceSpec {
        rid: true,
        ..KeySourceSpec::default()
    };
    document.view.routing_key = Some(RoutingKeySpec {
        sources: vec![rid],
        strip_lineage: false,
    });
    let (engine, heard) = hearing(document);
    let three = Three::of([1, 1, 3], |_, _| false);
    let (prefill, decode) = (three.id(0, 0), three.id(1, 0));
    let holders = || -> Vec<usize> { three.workers[2].iter().map(Arc::strong_count).collect() };
    let unnamed = holders();
    let orders = [
        (["first", "last"], vec![0, 2]),
        (["last", "first"], vec![2, 0]),
    ];
    for (values, encoders) in orders {
        let keys = values.map(Identity::plain);
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let request = PlaceRequest {
            request_id: Some("request-1"),
            ..asking(three.lists((&[PLAIN; 3], &[1])), items)
        };
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(three.places(&placement), (0, 0, encoders.clone()));
        assert!(!placement.encoders.one() && placement.owes_events());
        assert_eq!(placement.routing_key, Some("request-1"));
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, ("prefill", Some("decode")));
        // On retry the classic router marks only the pair's two workers as tried.
        let tried = (placement.id(), placement.decode_id());
        assert_eq!(tried, (prefill, Some(decode)));
        // The placement holds its encoders, in item order, until it ends.
        assert_ne!(holders(), unnamed);
        assert_eq!(three.places(&placement.kept()).2, encoders);
        assert_eq!(holders(), unnamed);
    }
    let heard = heard.lock();
    assert_eq!(heard[..2], [issued(prefill), issued(decode)]);
    assert!(heard
        .iter()
        .all(|(_, worker)| [prefill, decode].contains(worker)));
}

/// Classic uses one digest for push without fan-out. A combined key still yields separate
/// placements unless the encoders in the prefill's class push.
#[test]
fn items_handed_as_one_are_placed_on_one_encoder_and_the_placement_says_so() {
    let (engine, _) = hearing(fewest(DecodePick::default()));
    let three = Three::of([1, 1, 2], |_, _| false);
    three.workers[2][0].increment_load();
    let keys = [Identity::plain("a"), Identity::plain("b")];
    let items = EncodeItems {
        keys: &keys,
        one: Some(Identity::plain("a-and-b")),
        ..EncodeItems::default()
    };
    let pushing = [EncoderFacts {
        handoff: EncodeHandoff::Push,
        ..PLAIN
    }; 2];
    let request = asking(three.lists((&pushing, &[1])), items);
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![1]));
    assert!(placement.encoders.one());

    let request = asking(three.lists((&[PLAIN; 2], &[1])), items);
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![1, 1]));
    assert!(!placement.encoders.one());
}

/// Classic offers only available encoders. Here each item has one target per decision.
/// If its breaker is open, release both sides before deciding again without that encoder.
#[test]
fn an_item_whose_encoder_cannot_be_sent_to_is_placed_by_the_calls_next_decision() {
    let (engine, heard) = hearing(keeping());
    let three = Three::of([1, 1, 2], |_, _| false);
    three.workers[2][1].increment_load();
    trip(&three.workers[2][0]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = asking(three.lists((&[PLAIN; 2], &[1])), items);
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![1]));
    let (prefill, decode) = (three.id(0, 0), three.id(1, 0));
    let released = |worker| ("released CommitFailed".to_owned(), worker);
    let given_up = [
        issued(prefill),
        issued(decode),
        released(prefill),
        released(decode),
    ];
    assert_eq!(heard.lock()[..4], given_up);
    assert_eq!(heard.lock()[4..], [issued(prefill), issued(decode)]);
    drop(placement);
    heard.lock().clear();

    trip(&three.workers[2][1]);
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    let thrice: Vec<_> = (0..3).flat_map(|_| given_up.clone()).collect();
    assert_eq!(*heard.lock(), thrice);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));

    // Two items can miss the same encoder in one decision. Count it once.
    let two = [Identity::plain("a"), Identity::plain("b")];
    let both = EncodeItems {
        keys: &two,
        ..EncodeItems::default()
    };
    let lists = three.lists((&[PLAIN; 2], &[1]));
    let mut call = Call::default();
    let asked = ask::<true, false>(
        engine.loaded(),
        &asking(lists, both),
        &lists,
        both,
        &WorkerLists::Encode(lists),
        &mut call,
    );
    assert!(matches!(asked, Ok(None)), "no placement");
    assert_eq!(call.missed, [three.id(2, 0)]);

    trip(&three.workers[0][0]);
    let mut call = Call::default();
    let asked = ask::<true, false>(
        engine.loaded(),
        &asking(lists, both),
        &lists,
        both,
        &WorkerLists::Encode(lists),
        &mut call,
    );
    assert!(matches!(asked, Ok(None)), "no placement");
    assert_eq!(call.missed, [three.id(0, 0), three.id(2, 0)]);
}

/// The route rule still runs under the pair's lease when the encoder cannot be used.
/// Release both sides once as the panic propagates.
#[test]
fn a_rule_that_panics_behind_an_encoder_that_cannot_be_sent_to_loses_no_lease() {
    let failing = |_: &dyn Worker| -> bool { panic!("the route's rule failed") };
    let (engine, heard) = hearing(keeping());
    let three = Three::of([1, 1, 1], |_, _| false);
    trip(&three.workers[2][0]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        admits: Some(&failing),
        ..asking(three.lists((&[PLAIN], &[1])), items)
    };
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    assert!(placed.is_err(), "the panic passes");
    let (prefill, decode) = (three.id(0, 0), three.id(1, 0));
    let released = |worker| ("released CommitFailed".to_owned(), worker);
    let given_up = [
        issued(prefill),
        issued(decode),
        released(prefill),
        released(decode),
    ];
    assert_eq!(*heard.lock(), given_up);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// When the pair reads sent prefixes, the decision checks the rule to determine where the
/// prompt goes. A rule panic must release the lease before propagating, without a retry.
#[test]
fn a_rule_that_panics_inside_an_encode_requests_decision_passes_its_panic() {
    let preset = "cache_aware";
    let document = PolicySpec::epd_presets("power_of_two", preset, preset).expect("presets");
    let (engine, heard) = hearing(document);
    let three = Three::of([2, 4, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN], &[1, 1]);
    let tokens: Vec<u32> = (1_000..5_096).collect();
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    // Row ordering checks two prefills and four decodes first. Only call seven panics,
    // inside the decision. Swallowing it would allow a retry on the other prefill.
    let asked = Cell::new(0);
    let once = |_: &dyn Worker| -> bool {
        asked.set(asked.get() + 1);
        if asked.get() != 7 {
            return true;
        }
        panic!("the route's rule failed")
    };
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        admits: Some(&once),
        ..asking(three.lists(said), items)
    };
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    assert!(placed.is_err(), "the panic passes");
    let heard = heard.lock();
    assert_eq!(heard.len(), 4, "{heard:?}");
    let (prefill, decode) = (heard[0].1, heard[1].1);
    let released = |worker| ("released CommitFailed".to_owned(), worker);
    let given_up = [
        issued(prefill),
        issued(decode),
        released(prefill),
        released(decode),
    ];
    assert_eq!(*heard, given_up);
    drop(heard);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// If a chosen encoder cannot be used, the decision has no usable target. Neither side
/// belongs in the sent-prefix record, so the next request for that prompt draws again.
#[test]
fn a_prompt_behind_an_encoder_that_cannot_be_sent_to_is_written_for_no_pair() {
    // Omitting `healthy` keeps the encoder eligible despite its open breaker.
    let preset = "cache_aware";
    let mut document = PolicySpec::epd_presets("power_of_two", preset, preset).expect("presets");
    for profile in document.profiles.values_mut() {
        profile
            .filter
            .retain(|filter| *filter != FilterSpec::Name("healthy".to_owned()));
    }
    let (engine, heard) = hearing(document);
    let three = Three::of([4, 4, 1], |_, _| false);
    let lists = three.lists((&[PLAIN], &[1, 1, 1, 1]));
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let encoder = &three.workers[2][0];
    let (mut prefills, mut decodes) = (0, 0);
    for at in 0..24_u32 {
        let first = 1_000 + 10_000 * at;
        let tokens: Vec<u32> = (first..first + 4_096).collect();
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            ..asking(lists, items)
        };
        trip(encoder);
        heard.lock().clear();
        let asked = ask::<true, false>(
            engine.loaded(),
            &request,
            &lists,
            items,
            &request.lists,
            &mut Call::default(),
        );
        assert!(matches!(asked, Ok(None)), "no placement");
        // The first two lease events identify the discarded prefill and decode, in that order.
        let given_up = {
            let heard = heard.lock();
            assert_eq!(heard.len(), 4, "{heard:?}");
            (heard[0].1, heard[1].1)
        };
        encoder.reset_circuit_breaker();
        let placement = engine.place(&request).expect("a placement");
        let (prefill, decode, _) = three.places(&placement);
        prefills += usize::from(three.id(0, prefill) == given_up.0);
        decodes += usize::from(three.id(1, decode) == given_up.1);
        drop(placement);
    }
    // Recording a side for every prompt would force all 24 repeats back to their
    // respective picks. Without such a record each side draws from four workers.
    assert!(prefills < 24, "{prefills} of 24 to the prefill given up");
    assert!(decodes < 24, "{decodes} of 24 to the decode given up");
}

/// Reuse each encoder answer the decision obtained. Here the rule opens the fifth breaker
/// after those checks. Reading it again would discard a decision that recorded its pair.
#[test]
fn a_call_takes_its_decisions_answer_on_each_of_five_encoders() {
    let preset = "cache_aware";
    let mut document = PolicySpec::epd_presets("power_of_two", preset, preset).expect("presets");
    let encode = document.profiles.get_mut("encode");
    encode.expect("the encode profile").pick = "by-item".into();
    let (engine, _) = hearing(document);
    let three = Three::of([2, 2, 5], |_, _| false);
    let lists = three.lists((&[PLAIN; 5], &[1, 1]));
    let keys = ["0", "1", "2", "3", "4"].map(Identity::plain);
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let tokens: Vec<u32> = (1_000..5_096).collect();
    let fifth = &three.workers[2][4];
    let opens = |_: &dyn Worker| -> bool {
        trip(fifth);
        true
    };
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        admits: Some(&opens),
        ..asking(lists, items)
    };
    let mut call = Call::default();
    let lent = &request.lists;
    let asked = ask::<true, false>(engine.loaded(), &request, &lists, items, lent, &mut call);
    let placement = asked.expect("a decision").expect("a placement");
    assert_eq!(three.places(&placement).2, vec![0, 1, 2, 3, 4]);
    assert!(call.missed.is_empty(), "{:?}", call.missed);
}

/// Every target in this decision shares the prefill, so changing decodes keeps the encoders.
/// As in classic, both sides must be usable. Losing the shared prefill rules out all targets.
#[test]
fn an_encode_requests_targets_are_walked_with_its_encoders_kept() {
    let (engine, heard) = hearing(keeping());
    let three = Three::of([1, 2, 1], |_, _| false);
    three.workers[1][1].increment_load();
    trip(&three.workers[1][0]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = asking(three.lists((&[PLAIN], &[1])), items);
    let mut placement = engine.place(&request).expect("a placement");
    assert_eq!(three.places(&placement), (0, 1, vec![0]));
    assert_eq!(placement.decode_id(), Some(three.id(1, 1)));
    placement.sent(Side::Decode);
    assert_eq!(
        *heard.lock(),
        [
            issued(three.id(0, 0)),
            issued(three.id(1, 0)),
            ("dispatched at 1".to_owned(), three.id(1, 1))
        ]
    );
    drop(placement);

    trip(&three.workers[0][0]);
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
}

/// Classic sends no encoder events to policy. The sender already counts in-flight encode
/// calls on the worker, so leasing an encoder would double-count them.
#[test]
fn an_encode_sides_send_and_end_say_nothing_and_leave_the_pair_owed() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let three = Three::of([1, 1, 1], |_, _| false);
    let (prefill, decode) = (three.id(0, 0), three.id(1, 0));
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = asking(three.lists((&[PLAIN], &[1])), items);
    let mut placement = engine.place(&request).expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![0]));
    let said = || heard.lock().clone();
    let counts = || [0, 1, 2].map(|list| three.workers[list][0].load());
    let (at_issue, booked) = (said(), counts());
    assert_eq!(at_issue, [issued(prefill), issued(decode)]);
    assert_eq!(booked[2], 0, "nothing is booked on an encoder");
    let served = Outcome {
        side: Side::Single,
        served: WorkerId(0),
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    };
    placement.sent(Side::Encode);
    placement.ended(Side::Encode, served);
    assert_eq!((said(), counts()), (at_issue, booked));
    assert!(placement.owes_events(), "both sides of the pair are owed");
    placement.sent(Side::Prefill);
    placement.sent(Side::Decode);
    placement.ended(Side::Prefill, served);
    placement.ended(Side::Decode, served);
    assert!(!placement.owes_events());
    let word = |heard: &str, worker| (heard.to_owned(), worker);
    assert_eq!(
        said()[2..],
        [
            word("dispatched at 0", prefill),
            word("dispatched at 0", decode),
            word("completed Ok", prefill),
            word("completed Ok", decode),
        ]
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Classic reports a lack of available encoders before pair failures. With a suitable
/// encoder, a missing decode gives the same refusal as for the pair.
#[test]
fn an_encode_requests_shed_is_answered_by_its_name() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let three = Three::of([1, 1, 1], |_, _| false);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = asking(three.lists((&[PLAIN], &[1])), items);
    let demanding = PlaceRequest {
        demands: Demands {
            vision: true,
            ..Demands::default()
        },
        made: Default::default(),
        ..request
    };
    assert_eq!(gap(engine.place(&demanding)), Some("encode-vision"));
    three.workers[2][0].set_status(WorkerStatus::NotReady);
    assert_eq!(gap(engine.place(&request)), Some("encoders"));
    three.workers[2][0].set_status(WorkerStatus::Ready);
    three.workers[1][0].set_status(WorkerStatus::NotReady);
    let as_a_pair = PlaceRequest {
        encode: None,
        made: Default::default(),
        ..request
    };
    assert_eq!(gap(engine.place(&as_a_pair)), Some("healthy"));
    assert_eq!(gap(engine.place(&request)), Some("healthy"));
    assert!(heard.lock().is_empty(), "a shed issues no lease");
}

/// With no items, classic skips encoder selection. Even a deferred decode uses the pair's lists.
#[test]
fn three_lists_with_no_item_are_placed_as_their_pair() {
    let (engine, heard) = hearing(fewest(DecodePick::AfterPrefill));
    let three = Three::of([1, 1, 0], |_, _| false);
    let request = PlaceRequest::of(MODEL, WorkerLists::Encode(three.lists((&[], &[]))));
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![]));
    assert!(!placement.encoders.one());
    let (prefill, decode) = (three.id(0, 0), three.id(1, 0));
    assert_eq!(*heard.lock(), [issued(prefill), issued(decode)]);
    drop(placement);
    heard.lock().clear();

    let again = PlaceRequest {
        decode_again: true,
        ..request
    };
    assert_eq!(Made::new(engine, &again, &[]).plain(), None);
    let placement = engine.place(&again).expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![]));
    assert_eq!(*heard.lock(), [issued(prefill)]);
}

/// As in classic, if only capacity blocks all prefills and each has a usable partner, signal
/// a wait. Nested placement needs its own encoder list while the thread's list is borrowed.
#[test]
fn an_encode_request_waits_for_a_prefills_room_and_a_panic_costs_it_alone() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let three = Three::of([1, 1, 1], |_, _| false);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let open = three.lists((&[PLAIN], &[1]));
    let under = |admission: &dyn PairAdmission| {
        let pair = PairLists {
            admission,
            ..open.pair
        };
        let lists = EncodeLists { pair, ..open };
        engine.place(&asking(lists, items)).err()
    };
    assert_eq!(under(&Capacity(|_| false)), Some(Unplaced::PrefillsFull));
    assert!(heard.lock().is_empty(), "a shed issues no lease");
    let failing = Capacity(|_| panic!("the caller's admission failed"));
    let refused = Unplaced::Refused(DecisionRefused::Faulted);
    assert_eq!(under(&failing), Some(refused));
    assert_eq!(engine.faults(), 1);

    let request = asking(open, items);
    let placement = PLACED.with(|placed| {
        let _lent = placed.borrow_mut();
        engine.place(&request)
    });
    let placement = placement.expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![0]));
}

/// `session_key_from_rid` applies to the request. A prefix ring skips a request ID in
/// favor of the prompt, but must still route each item by its own key.
#[test]
fn an_id_keyed_requests_item_goes_where_its_key_goes_under_a_prefix_ring() {
    let side = "round_robin";
    let mut document = PolicySpec::epd_presets("prefix_hash", side, side).expect("the presets");
    let rid = KeySourceSpec {
        rid: true,
        ..KeySourceSpec::default()
    };
    document.view.routing_key = Some(RoutingKeySpec {
        sources: vec![rid],
        strip_lineage: false,
    });
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let engine = hosted(InProcess::new(spec));
    let three = Three::of([1, 1, 8], |_, _| false);
    let ids: Vec<u32> = (500..800).collect();
    let encoder_of = |key: Identity<'_>, id: Option<&str>| {
        let keys = [key];
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            request_id: id,
            ..asking(three.lists((&[PLAIN; 8], &[1])), items)
        };
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(placement.routing_key, id);
        three.places(&placement).2[0]
    };
    let keys = ["a", "b", "c", "d", "e", "f"].map(Identity::plain);
    let homes = keys.map(|key| encoder_of(key, None));
    assert!(homes.iter().any(|home| *home != homes[0]), "{homes:?}");
    for id in ["conv-1", "conv-2"] {
        assert_eq!(keys.map(|key| encoder_of(key, Some(id))), homes, "{id}");
    }
}

/// Classic routes item hashes as hex on the model ring whenever the encode policy uses it,
/// independently of the pair's policy. Only the request can supply the borrowed ring.
#[test]
fn the_one_call_lends_an_encode_requests_items_the_ring_its_request_states() {
    let side = "round_robin";
    let document = PolicySpec::epd_presets("consistent_hashing", side, side);
    let spec = AppliedSpec::validate(&document.expect("the presets")).expect("a valid document");
    let engine = hosted(InProcess::new(spec));
    let three = Three::of([1, 1, 8], |_, _| false);
    let order = [6usize, 1, 4, 0, 7, 2, 5, 3];
    let reversed = [3usize, 5, 2, 7, 0, 4, 1, 6];
    let of = |order: &[usize]| {
        let url = |&at: &usize| three.workers[2][at].url().to_owned();
        Lent(order.iter().map(url).collect())
    };
    let (ring, turned) = (of(&order), of(&reversed));
    // The low bits of these six fingerprints give distinct positions modulo eight.
    let texts = ["a0", "a1", "a2", "a3", "a4", "a5"];
    let keys = texts.map(Identity::plain);
    let encoders = |call: Option<&dyn LentRing>, own: Option<&dyn LentRing>| {
        let items = EncodeItems {
            keys: &keys,
            ring: own,
            ..EncodeItems::default()
        };
        let request = PlaceRequest {
            ring: call,
            ..asking(three.lists((&[PLAIN; 8], &[1])), items)
        };
        let placement = engine.place(&request).expect("a placement");
        three.places(&placement).2
    };
    let walked = |order: &[usize]| -> Vec<usize> {
        let first = |text: &&str| order[(ring.position(text) % 8) as usize];
        texts.iter().map(first).collect()
    };
    let stated = encoders(Some(&ring), None);
    assert_eq!(stated, walked(&order));
    assert_ne!(
        walked(&reversed),
        stated,
        "the two rings agree on every item"
    );
    assert_eq!(encoders(Some(&ring), Some(&turned)), stated);
    // Without a request ring, the stage uses its own even if the items carry a ring.
    let own = encoders(None, None);
    assert_ne!(own, stated, "the stage's own ring agrees with the lent one");
    assert_eq!(encoders(None, Some(&turned)), own);
}

/// The sent-prefix record must follow the actual pair past the first refused decode.
#[test]
fn a_prompt_sent_past_a_refused_decode_goes_to_its_encode_requests_pair_again() {
    let preset = "cache_aware";
    let mut document = PolicySpec::epd_presets("power_of_two", preset, preset).expect("presets");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let engine = hosted(InProcess::new(spec));
    let three = Three::of([2, 4, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN], &[1, 1]);
    let tokens: Vec<u32> = (1_000..5_096).collect();
    let prompt = Prompt {
        tokens: Some(&tokens),
        ..Prompt::NONE
    };
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    // Only the first decode check refuses. A repeat would accept that worker.
    let refused = RefCell::new(None::<String>);
    let rule = |worker: &dyn Worker| {
        if !worker.url().starts_with("http://decode-") {
            return true;
        }
        let mut refused = refused.borrow_mut();
        if refused.is_some() {
            return true;
        }
        *refused = Some(worker.url().to_owned());
        false
    };
    let refusing = PlaceRequest {
        prompt,
        admits: Some(&rule),
        ..asking(three.lists(said), items)
    };
    let sent = engine.place(&refusing).expect("a placement");
    let (prefill, decode, _) = three.places(&sent);
    drop(sent);
    let passed = refused.borrow().clone().expect("the rule refused a decode");
    assert_ne!(
        three.workers[1][decode].url(),
        passed,
        "past the refused decode"
    );
    let stated = PlaceRequest {
        prompt,
        ..asking(three.lists(said), items)
    };
    let mut went = Vec::new();
    for _ in 0..16 {
        let again = engine.place(&stated).expect("a placement");
        let (prefill, decode, _) = three.places(&again);
        went.push((prefill, decode));
        drop(again);
    }
    assert_eq!(
        went,
        [(prefill, decode); 16],
        "the pair the prompt was sent to"
    );
}

/// Even when only prefix rings read hashes and the borrowed ring places both heads, the
/// one- and two-list shortcut for skipping block hashes does not cover the encode side.
#[test]
fn an_encode_request_a_lent_ring_places_is_hashed_at_its_making() {
    let document = PolicySpec::epd_presets("round_robin", "prefix_hash", "prefix_hash");
    let engine = hosted(engine_of(&document.expect("the epd presets")));
    assert!(engine.standing_spec().hashes_keyed_on_rings_alone());
    let three = Three::of([2, 2, 1], |_, _| false);
    let sides = three.workers[0].iter().chain(three.workers[1].iter());
    let ring = Lent(sides.map(|worker| worker.url().to_owned()).collect());
    let ids: Vec<u32> = (500..800).collect();
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        },
        ring: Some(&ring),
        ..asking(three.lists((&[PLAIN], &[1, 1])), items)
    };
    let (hashed, _, places) = lent_ring::stated_of(engine, &request);
    assert!(places > 0, "the ring places the pair's heads");
    assert!(hashed > 0, "an encode request is hashed at its making");
}
