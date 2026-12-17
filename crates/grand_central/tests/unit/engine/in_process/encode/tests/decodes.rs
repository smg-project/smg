//! A later decode receives no items. Both engine entries decline under `decode-later` if
//! that would lose an image constraint or transfer a hard media demand from encoders to
//! the decode. These declines clear prior keys, issue no lease, take no ID and notify no stage.
//! The classic router selects both sides together with their respective demands and runs no
//! shadow policy. It picks a decode again only on retry, restating the image demand and
//! media references.

use super::*;

/// Only the prefill is issued initially. The later decode retains that prefill and its lease.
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

/// The pair decision counts the decode shadow under `decode` even when issuance is deferred.
/// The later call counts its own shadow under `decode-again`.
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

/// Classic checks the image label only on vLLM decodes. With matching host flags, both paths
/// refuse when images are required and pairs exist but none has an eligible decode.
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
    let asks = host.asks(said);
    let decided = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert_eq!(gap(&decided.decision), Some("decode-vision"));
    assert!(decided.lease.is_none() && placed.encoders().is_empty());
    host.says_the_decode_takes_images(1);
    for _ in 0..4 {
        let asks = host.asks(said);
        let decided = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
        let (decided, _) = decided.expect("a decision");
        assert_eq!(decode_of(&decided.decision), Some(1));
        assert_eq!(placed.encoders().len(), 1);
    }
}

/// For deferred decode the image check reads request facts alone. A decode image requirement
/// or references with an image suffice even if no decode takes images.
#[test]
fn a_request_whose_decode_is_held_to_images_and_sent_later_is_declined() {
    let (mut host, heard) = hearing(1, 2, 1);
    host.says_the_decode_takes_images(1);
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
        let decided = entry.decide_encode_at(&asks, held, &mut placed, || now);
        let (decided, _) = decided.expect("a decision");
        assert_eq!(decode_of(&decided.decision), Some(1));
        assert!(decided.lease.is_some() && placed.encoders().len() == 1);
        let later = Asks {
            later: true,
            ..asks
        };
        let unleased = entry.decide_encode_without_lease(&later, held, &mut placed, now);
        let unleased = unleased.expect("a decision");
        assert_eq!(declined_under(&unleased), Some("decode-later"));
        assert!(placed.encoders().is_empty(), "no key stays placed");
        let decided = entry.decide_encode_at(&asks, held, &mut placed, || now);
        assert!(decided.is_ok() && placed.encoders().len() == 1);
        let leased = entry.decide_encode_at(&later, held, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert_eq!(declined_under(&leased.decision), Some("decode-later"));
        assert!(leased.lease.is_none() && placed.encoders().is_empty());
    }
    assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN + 4);
    let issued = [Side::Prefill, Side::Decode].repeat(4);
    assert_eq!(*heard.lock(), issued);
    // Neither an image alone nor references without pixels impose that constraint here.
    for (free, asks) in [(plain, with_image(true)), (refers, host.asks(said))] {
        let later = Asks {
            later: true,
            ..asks
        };
        let decided = entry.decide_encode_at(&later, free, &mut placed, || now);
        let (decided, stated) = decided.expect("a decision");
        assert!(decided.lease.is_some() && stated);
    }
    // Classic prefers vision for references with an image only if a matching pair offers it.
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

/// With items, encoders must meet the hard vision or reference demand and the pair must meet
/// the rest. Without items the whole demand applies to the pair at both decisions.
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
    // Only the encoder handles both images and references here.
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
        let asks = host.asks(said);
        let decided = entry.decide_encode_at(&asks, items, &mut placed, || now);
        let (decided, _) = decided.expect("a decision");
        assert!(
            decided.lease.is_some(),
            "{demands:?}: {:?}",
            decided.decision
        );
        assert_eq!(placed.encoders().len(), 1);
        let later = Asks {
            later: true,
            ..asks
        };
        let unleased = entry.decide_encode_without_lease(&later, items, &mut placed, now);
        let unleased = unleased.expect("a decision");
        assert_eq!(declined_under(&unleased), Some("decode-later"));
        assert!(placed.encoders().is_empty(), "no key stays placed");
        let decided = entry.decide_encode_at(&asks, items, &mut placed, || now);
        assert!(decided.is_ok() && placed.encoders().len() == 1);
        let leased = entry.decide_encode_at(&later, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert_eq!(declined_under(&leased.decision), Some("decode-later"));
        assert!(leased.lease.is_none() && placed.encoders().is_empty());
    }
    assert_eq!(
        host.engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN + 4
    );
    let issued = [Side::Prefill, Side::Decode].repeat(4);
    assert_eq!(*heard.lock(), issued);
    // No worker in the pair processes references.
    let later = Asks {
        later: true,
        ..host.asks(said)
    };
    let alone = EncodeItems::default();
    let unmet = (host.engine).decide_encode_at(&later, alone, &mut placed, || now);
    let (unmet, _) = unmet.expect("a decision");
    assert_eq!(gap(&unmet.decision), Some("references"));
    // A runtime-only demand stays with the pair and still applies at the later decode.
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

/// The classic router also checks for vision with either images or video.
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
