//! Cases of an encode request's decode: one asked again where it is sent
//! later, its shadow counted, a decode held to the ones that take images
//! by its host's word, a demand or references, and the request that is
//! declined where such a decode is sent later.

use super::*;

/// An encode request whose decode is sent later: the entry says so with
/// its answer and the prefill's issue alone is told. Its decode asked again
/// over the three lists keeps the prefill and is issued under the pair's
/// lease.
#[test]
fn an_encode_requests_decode_is_asked_again_over_its_three_lists() {
    let (host, heard) = hearing(2, 2, 1);
    let said = (&[of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    let asks = Asks {
        later: true,
        ..host.asks(said)
    };
    let first = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
    let (first, later) = first.expect("a decision");
    assert!(later && first.lease.is_some(), "the prefill is issued");
    assert_eq!(*heard.lock(), [Side::Prefill]);
    let (pair, id) = (
        pair_of(&first.decision).expect("a pair"),
        first.lease.map(|l| l.lease.id),
    );
    assert_eq!(id, Some(LeaseId(LeaseId::OWN + 1)), "the engine's first");
    let decode = decode_again(&host, &asks, first, now);
    assert_eq!(decode.lease.map(|l| l.lease.id), id, "the pair's lease");
    assert_eq!(pair_of(&decode.decision).map(|pair| pair.0), Some(pair.0));
    assert_eq!(*heard.lock(), [Side::Prefill, Side::Decode]);
    assert_eq!(
        host.engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN + 1
    );
}

/// An encode request under a binding that names a decode shadow. Its first
/// decision asks that shadow beside its pair's decision, as a pair's first
/// decision does, and counts it under `decode`. Its decode decided again
/// goes through a pair's own entry, which asks the decode's shadow once
/// more and counts it apart. So a host reads one count under `decode` and
/// one under `decode-again` for such a request.
///
/// Classic picks a pair's decode once, with its prefill
/// (`model_gateway/src/routers/common/placement.rs:3054`, on main
/// `2454cbd2d`). It decides no decode again and runs no second policy
/// beside one, so the count is the engine's own answer.
#[test]
fn an_encode_requests_decode_decided_again_counts_its_decode_shadow() {
    let mut document = stock();
    let decode = document.profiles.get("decode").expect("the decode profile");
    let twin = decode.clone();
    document.profiles.insert("decode-next".to_owned(), twin);
    let sides = BTreeMap::from([("decode".to_owned(), "decode-next".to_owned())]);
    document.bindings[0].shadow = Some(ShadowSpec::Sides(sides));
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let host = Host::under(spec, 2, 2, 1);
    // The counts a host is told, summed by side: a single request's, the
    // prefill's, the decode's, and the decode decided again's.
    let by_side = |host: &Host| {
        let mut sides = [0_u64; 4];
        let _ = host.engine.shadow_counts(|count| {
            let at = match count.side {
                ShadowSide::Single => 0,
                ShadowSide::Prefill => 1,
                ShadowSide::Decode => 2,
                ShadowSide::DecodeAgain => 3,
            };
            sides[at] += count.count;
        });
        sides
    };
    let said = (&[of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    let asks = Asks {
        later: true,
        ..host.asks(said)
    };
    let first = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
    let (first, later) = first.expect("a decision");
    assert!(later && first.lease.is_some(), "the prefill is issued");
    assert_eq!(by_side(&host), [0, 0, 1, 0], "beside the pair's decision");
    let decode = decode_again(&host, &asks, first, now);
    assert!(decode.lease.is_some(), "the decode is issued");
    assert_eq!(by_side(&host), [0, 0, 1, 1], "counted apart");
}

/// What a decode takes is its host's word alone: a request that asks images
/// of its decode is shed under the decodes' stage where its host says so of
/// no decode, and takes the one decode its host says so of.
///
/// The classic router holds a decode to its image label under one runtime
/// alone, and every other decode passes
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2192-2196`
/// on main 4cefb0de5). For a request that asks images of its decode it
/// refuses where a pair exists and no pair's decode passes (`:2202-2207`),
/// and picks among the decodes that pass (`:2211-2216`). A host that says
/// of each decode what that rule answers reads the same.
#[test]
fn a_decode_takes_images_where_its_host_says_so() {
    let mut host = Host::of(1, 2, 1);
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        decode_images: true,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    // The host says of no decode that it takes images.
    let asks = host.asks(said);
    let decided = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert_eq!(gap(&decided.decision), Some("decode-vision"));
    assert!(decided.lease.is_none() && placed.encoders().is_empty());
    // It says so of the second decode alone, and every request takes it.
    host.says_the_decode_takes_images(1);
    for _ in 0..4 {
        let asks = host.asks(said);
        let decided = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
        let (decided, _) = decided.expect("a decision");
        assert_eq!(decode_of(&decided.decision), Some(1));
        assert_eq!(placed.encoders().len(), 1);
    }
}

/// A request that states the later decode is declined under `decode-later`,
/// through both entries, where its decode is held to the ones that take
/// images: by its demand, or by image references beside an image. A decode
/// asked again takes no items, so that decision would hold it to no decode
/// that takes images. Nothing is issued, no id is taken, no word is told,
/// and the key an earlier decision placed is gone. The decline reads the
/// request's own facts: it stands where no decode of the lists takes
/// images. With its decode sent with its prefill the request is decided,
/// and so is one that states the later decode under no such hold.
///
/// The classic router picks a decode a second time in a retry alone, and
/// states there again the request's image demand of its decode and its
/// media references
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:827-838`
/// on main 3d0315f3d). It prefers a decode that takes images for
/// references beside an image only where a pair has one (`:2211-2212`).
#[test]
fn a_request_whose_decode_is_held_to_images_and_sent_later_is_declined() {
    let (mut host, heard) = hearing(1, 2, 1);
    host.says_the_decode_takes_images(1);
    // The one encoder takes references.
    let takes = [EncoderFacts {
        references: true,
        ..of(1)
    }];
    let said = (&takes[..], &[1][..]);
    let keys = [Identity::plain("item")];
    let plain = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let demands = EncodeItems {
        decode_images: true,
        ..plain
    };
    let refers = EncodeItems {
        references: true,
        ..plain
    };
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    let entry = &host.engine;
    let with_image = |later| Asks {
        later,
        images: true,
        ..host.asks(said)
    };
    for (held, asks) in [(demands, host.asks(said)), (refers, with_image(false))] {
        // Sent with its prefill: decided on the decode that takes images,
        // its key placed, its pair leased.
        let decided = entry.decide_encode_at(&asks, held, &mut placed, || now);
        let (decided, _) = decided.expect("a decision");
        assert_eq!(decode_of(&decided.decision), Some(1));
        assert!(decided.lease.is_some() && placed.encoders().len() == 1);
        // Sent later: declined whole by the entry that issues nothing, and
        // that key is gone.
        let later = Asks {
            later: true,
            ..asks
        };
        let unleased = entry.decide_encode_without_lease(&later, held, &mut placed, now);
        let unleased = unleased.expect("a decision");
        assert_eq!(declined_under(&unleased), Some("decode-later"));
        assert!(placed.encoders().is_empty(), "no key stays placed");
        // And by the entry that issues a pair's lease, behind a key placed.
        let decided = entry.decide_encode_at(&asks, held, &mut placed, || now);
        assert!(decided.is_ok() && placed.encoders().len() == 1);
        let leased = entry.decide_encode_at(&later, held, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert_eq!(declined_under(&leased.decision), Some("decode-later"));
        assert!(leased.lease.is_none() && placed.encoders().is_empty());
    }
    // Two decisions a hold were issued, and no decline said a word.
    assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN + 4);
    let issued = [Side::Prefill, Side::Decode].repeat(4);
    assert_eq!(*heard.lock(), issued);
    // Under no hold the later decode is stated: a request that asks no
    // images of its decode, and references that state no image.
    for (free, asks) in [(plain, with_image(true)), (refers, host.asks(said))] {
        let later = Asks {
            later: true,
            ..asks
        };
        let decided = entry.decide_encode_at(&later, free, &mut placed, || now);
        let (decided, stated) = decided.expect("a decision");
        assert!(decided.lease.is_some() && stated);
    }
    // The decline reads no list: where no decode takes images, references
    // beside an image are decided with their prefill and declined later.
    let none = Host::of(1, 2, 1);
    let entry = &none.engine;
    let asks = Asks {
        images: true,
        ..none.asks(said)
    };
    let decided = entry.decide_encode_at(&asks, refers, &mut placed, || now);
    assert!(decided.expect("a decision").0.lease.is_some());
    let later = Asks {
        later: true,
        ..asks
    };
    let declined = entry.decide_encode_at(&later, refers, &mut placed, || now);
    let (declined, _) = declined.expect("a decision");
    assert_eq!(declined_under(&declined.decision), Some("decode-later"));
}

/// A request with items leaves the media's part of its hard demand to its
/// encoders, and its first decision holds its pair's sides to the rest. A
/// decode asked again takes no items, so that decision would hold the
/// decode to the whole demand. Such a request that states the later decode
/// is declined under `decode-later`, through both entries: nothing is
/// issued, no word is told, and the key an earlier decision placed is gone.
/// Sent with its prefill it is decided, on a pair no worker of which meets
/// the media's demand. A demand for vision and one for the references are
/// answered alike.
///
/// A demand that names no media leaves nothing to the encoders. A request
/// that states one states the later decode, and its decode asked again is
/// issued, held to the demand as its first decision held it. With no item
/// the request takes no encoder: its pair is held to the whole demand at
/// both decisions, so it is not declined either.
///
/// The classic router admits a pair whole, both sides by one call that
/// states what the request asks of each
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:821-841`
/// on main 3d0315f3d): no decode of its is asked again behind a prefill.
#[test]
fn a_request_whose_media_is_its_encoders_to_meet_is_declined_where_its_decode_is_sent_later() {
    let (mut host, heard) = hearing(1, 1, 1);
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    // What the one encoder states, and no worker of the pair: it takes
    // images, and it processes references.
    host.says(2, |_| FixedFacts {
        vision: true,
        demands: DemandFacts {
            references: true,
            ..DemandFacts::default()
        },
        ..FixedFacts::default()
    });
    let vision = Demands {
        vision: true,
        ..Demands::default()
    };
    let references = Demands {
        references: References::Any,
        ..Demands::default()
    };
    for demands in [vision, references] {
        host.demands = demands;
        let entry = &host.engine;
        // Sent with its prefill: decided, its key placed, its pair leased.
        let asks = host.asks(said);
        let decided = entry.decide_encode_at(&asks, items, &mut placed, || now);
        let (decided, _) = decided.expect("a decision");
        assert!(
            decided.lease.is_some(),
            "{demands:?}: {:?}",
            decided.decision
        );
        assert_eq!(placed.encoders().len(), 1);
        // Sent later: declined whole by the entry that issues nothing, and
        // that key is gone.
        let later = Asks {
            later: true,
            ..asks
        };
        let unleased = entry.decide_encode_without_lease(&later, items, &mut placed, now);
        let unleased = unleased.expect("a decision");
        assert_eq!(declined_under(&unleased), Some("decode-later"));
        assert!(placed.encoders().is_empty(), "no key stays placed");
        // And by the entry that issues a pair's lease, behind a key placed.
        let decided = entry.decide_encode_at(&asks, items, &mut placed, || now);
        assert!(decided.is_ok() && placed.encoders().len() == 1);
        let leased = entry.decide_encode_at(&later, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert_eq!(declined_under(&leased.decision), Some("decode-later"));
        assert!(leased.lease.is_none() && placed.encoders().is_empty());
    }
    // Two decisions a demand were issued, and no decline said a word.
    assert_eq!(
        host.engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN + 4
    );
    let issued = [Side::Prefill, Side::Decode].repeat(4);
    assert_eq!(*heard.lock(), issued);
    // With no item the request takes no encoder, and its pair is held to
    // the whole demand at its first decision: no worker of it processes
    // references.
    let later = Asks {
        later: true,
        ..host.asks(said)
    };
    let alone = EncodeItems::default();
    let unmet = (host.engine).decide_encode_at(&later, alone, &mut placed, || now);
    let (unmet, _) = unmet.expect("a decision");
    assert_eq!(gap(&unmet.decision), Some("references"));
    // A demand that names no media: every worker is on the request's
    // runtime. The later decode is stated, and the decode asked again is
    // issued under the same demand.
    host.demands = Demands {
        runtime: 7,
        ..Demands::default()
    };
    for list in 0..3 {
        host.says(list, |_| on(7));
    }
    let later = Asks {
        later: true,
        ..host.asks(said)
    };
    let first = (host.engine).decide_encode_at(&later, items, &mut placed, || now);
    let (first, stated) = first.expect("a decision");
    assert!(stated && first.lease.is_some() && placed.encoders().len() == 1);
    let decode = decode_again(&host, &later, first, now);
    assert!(decode.lease.is_some(), "the decode is issued");
}

/// References beside a video hold the decode to the ones that take images
/// as references beside an image do: sent with its prefill the request is
/// decided on the decode its host says takes images, where the other
/// reports the shorter queue and takes the same references with no pixel
/// beside them. One that states
/// the later decode is declined under `decode-later`. The classic router
/// asks vision for an image or a video alike
/// (`model_gateway/src/routers/grpc/multimodal/capability.rs:325-344` on
/// main d6517a4fe).
#[test]
fn references_beside_a_video_hold_the_decode_as_beside_an_image() {
    let mut host = Host::of(1, 2, 1);
    host.says_the_decode_takes_images(1);
    let takes = [EncoderFacts {
        references: true,
        ..of(1)
    }];
    let said = (&takes[..], &[1][..]);
    let keys = [Identity::plain("item")];
    let refers = EncodeItems {
        keys: &keys,
        references: true,
        ..EncodeItems::default()
    };
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    // The first decode reports the shorter queue: under no hold it is the
    // pair's.
    host.loads = Some(reports(0));
    let entry = &host.engine;
    let free = entry.decide_encode_at(&host.asks(said), refers, &mut placed, || now);
    let (free, _) = free.expect("a decision");
    assert_eq!(decode_of(&free.decision), Some(0), "no pixel: no hold");
    let with_video = |later| Asks {
        later,
        video: true,
        ..host.asks(said)
    };
    let decided = entry.decide_encode_at(&with_video(false), refers, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert_eq!(decode_of(&decided.decision), Some(1));
    assert!(decided.lease.is_some() && placed.encoders().len() == 1);
    let later = entry.decide_encode_at(&with_video(true), refers, &mut placed, || now);
    let (later, _) = later.expect("a decision");
    assert_eq!(declined_under(&later.decision), Some("decode-later"));
    assert!(later.lease.is_none() && placed.encoders().is_empty());
}
