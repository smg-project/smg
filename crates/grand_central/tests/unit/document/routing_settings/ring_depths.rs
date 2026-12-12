//! Cases of a prefix ring beside a block size another binding's policy
//! names: the sizes the ring counts its key in, and the sizes that leave a
//! family out as they did.

use super::*;

/// A prefix ring of `depth` tokens over `boundaries`.
pub(super) fn ring(depth: usize, boundaries: &[usize]) -> PolicySettings {
    let mut ring = at_flag_defaults("prefix_hash");
    if let PolicySettings::PrefixHash {
        prefix_token_count,
        cache_boundaries,
        ..
    } = &mut ring
    {
        (*prefix_token_count, *cache_boundaries) = (depth, boundaries.to_vec());
    }
    ring
}

/// The cache-aware policy over blocks of `blocks` and over `boundaries`.
pub(super) fn sized(blocks: usize, boundaries: &[usize]) -> PolicySettings {
    let mut policy = cache_aware_over(blocks);
    if let PolicySettings::CacheAware {
        cache_boundaries, ..
    } = &mut policy
    {
        *cache_boundaries = boundaries.to_vec();
    }
    policy
}

/// The ten stock settings a block size off its default left a family out
/// of. A prefix ring is the main policy beside sides of `cache_aware`,
/// which names the size, or it is the two sides' beside that main policy:
/// in a pair of one router over HTTP, whose token count is the single
/// request, and in the encode mode of many routers over each wire.
pub(super) fn rings_beside(blocks: usize) -> Vec<RoutingSettings> {
    let ring = || ring(256, &[]);
    let sized = || sized(blocks, &[]);
    let encode_mode = |sides: PolicySettings| ModeSettings::EncodePrefillDecode {
        encode_policy: None,
        prefill_policy: Some(sides.clone()),
        decode_policy: Some(sides),
    };
    let mut settings = vec![
        RoutingSettings {
            mode: pair_mode(Some(sized()), Some(sized())),
            ..config(ring())
        },
        RoutingSettings {
            mode: pair_mode(Some(sized()), None),
            ..config(ring())
        },
        RoutingSettings {
            mode: pair_mode(None, Some(sized())),
            ..config(ring())
        },
        RoutingSettings {
            mode: pair_mode(Some(ring()), Some(ring())),
            ..config(sized())
        },
    ];
    for connection_mode in [
        ConnectionModeSetting::Http,
        ConnectionModeSetting::Grpc,
        ConnectionModeSetting::Zmq,
    ] {
        for (main, sides) in [(ring(), sized()), (sized(), ring())] {
            settings.push(many_routers(RoutingSettings {
                mode: encode_mode(sides),
                connection_mode,
                ..config(main)
            }));
        }
    }
    settings
}

/// The builder's refusal of the document of both families, in its own
/// words.
fn two_families_refused(settings: &RoutingSettings) -> String {
    let planned = both_families(settings).expect("a plan of the settings");
    let both = planned.expect("a plan of two families");
    let refusal = written(settings, both, LENDS_NO_RING).expect_err("no document of both");
    refusal.to_string()
}

/// The refusal of a ring beside blocks of `blocks`, whole: the ring's own
/// size and the named one, then the two ways a named size fails.
fn refused_beside(blocks: usize) -> String {
    format!(
        "block_size = 16 and {blocks}: a prefix ring counts its key in the document's one \
         block size, and its depth or a cache boundary ends on no whole block of the size \
         another binding's policy names, or holds more of those blocks than a request carries"
    )
}

/// A prefix ring counts its key in the size another binding's policy
/// names where its depth ends on a whole block of that size: a depth of
/// 256 tokens beside blocks of 8, 32 or 64. Each of the ten settings then
/// says the document of both families under that size, a gateway's check
/// takes it, and a single request has its side. The key of a prompt that
/// reaches the depth ends at the depth, as it does in blocks of 16.
#[test]
fn a_ring_counts_in_a_named_size_its_depth_ends_on() {
    for blocks in [8, 32, 64] {
        let settings = rings_beside(blocks);
        assert_eq!(settings.len(), 10);
        for settings in settings {
            let named = format!(
                "{} over {:?}, blocks of {blocks}",
                settings.policy.name(),
                settings.mode
            );
            let both = settings.policy_document();
            let both = both.unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
            let size = u32::try_from(blocks).ok();
            assert_eq!(
                (both.bindings.len(), both.view.block_size),
                (2, size),
                "{named}"
            );
            let applied = validated(&both).unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
            let place = applied.engine().place_for("", Phase::Single);
            assert_ne!(place, Place::Unbound, "{named}");
        }
    }
}

/// A size that would end the ring's key short of its depth leaves the
/// family out, as it did, and the refusal says why: blocks of 48, 96 or
/// 100 under a depth of 256 tokens, and blocks of 512, which the depth
/// holds none of. The mode's own document stands. A gateway's check takes it
/// where the depth holds a block of the size: a pair with the ring on one
/// side counts it in the other side's size, as it did.
#[test]
fn a_size_a_rings_depth_does_not_end_on_leaves_a_family_out_as_it_did() {
    for blocks in [48, 96, 100, 512] {
        for settings in rings_beside(blocks) {
            let named = format!(
                "{} over {:?}, blocks of {blocks}",
                settings.policy.name(),
                settings.mode
            );
            let own = pair_alone(&settings).expect("the mode's own document");
            if blocks <= 256 {
                assert_eq!(validated(&own).err(), None, "{named}");
            }
            assert_eq!(settings.policy_document().as_ref(), Ok(&own), "{named}");
            let refused = two_families_refused(&settings);
            assert_eq!(refused, refused_beside(blocks), "{named}");
        }
    }
}

/// The ring's depths are the ones a gateway's check reads: its own and
/// each of the view's boundaries, each one whole block at least and no
/// more blocks than a request carries. Under a size that holds them all
/// the ring's key ends at its whole depth: a depth of 100 tokens beside
/// blocks of 20 is keyed through 100 tokens, where blocks of 16 keyed it
/// through 96. A size that fails one of them is refused in the one
/// sentence: no block of 32 ends on a depth or a boundary of 100, and a
/// depth of 4096 holds more blocks of 8 than a request carries. A ring of
/// 8 tokens beside blocks of 8 holds a block, and none of 16: its pair's
/// own document names blocks of 8 for it, and the document of both
/// families counts it in the same size.
#[test]
fn a_named_size_holds_every_depth_a_gateways_check_reads() {
    let beside = |depth: usize, boundaries: &[usize], blocks: usize| RoutingSettings {
        mode: pair_mode(
            Some(sized(blocks, boundaries)),
            Some(sized(blocks, boundaries)),
        ),
        ..config(ring(depth, boundaries))
    };
    let rows: [(usize, &[usize], usize, bool); 7] = [
        (100, &[], 20, true),
        (100, &[], 32, false),
        // A boundary is held as the depth is.
        (256, &[64, 128], 32, true),
        (256, &[64, 100], 32, false),
        // A request carries 256 blocks at most.
        (2048, &[], 8, true),
        (4096, &[], 8, false),
        (8, &[], 8, true),
    ];
    for (depth, boundaries, blocks, bound) in rows {
        let named = format!("a ring of {depth} over {boundaries:?}, blocks of {blocks}");
        let settings = beside(depth, boundaries, blocks);
        let said = settings.policy_document();
        let said = said.unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
        let own = pair_alone(&settings).expect("the pair's own document");
        assert_eq!(validated(&own).err(), None, "{named}");
        if bound {
            assert_eq!(said.bindings.len(), 2, "{named}");
            assert_eq!(said.view.block_size, u32::try_from(blocks).ok(), "{named}");
            assert_eq!(validated(&said).err(), None, "{named}");
        } else {
            assert_eq!(said, own, "{named}");
            let refused = two_families_refused(&settings);
            assert_eq!(refused, refused_beside(blocks), "{named}");
        }
    }

    // The ring is the pair's, beside a main policy that names blocks of
    // 8: its pair's own document names that size for it, and each of the
    // two documents starts.
    let short = RoutingSettings {
        mode: pair_mode(Some(ring(8, &[])), Some(ring(8, &[]))),
        ..config(sized(8, &[]))
    };
    let own = pair_alone(&short).expect("the pair's own document");
    assert_eq!(
        (own.view.block_size, validated(&own).err()),
        (Some(8), None)
    );
    let both = short.policy_document().expect("the document of both");
    assert_eq!((both.bindings.len(), both.view.block_size), (2, Some(8)));
    assert_eq!(validated(&both).err(), None);
}

/// A label's ring is held as a ring of the settings is: beside a size its
/// depth ends on it counts in that size, and its model's binding stands
/// ahead of the settings' own. Beside any other size the label is refused
/// by its name, as it was.
#[test]
fn a_labels_ring_counts_in_a_named_size_its_depth_ends_on() {
    for blocks in [8, 32, 64] {
        let settings = config(sized(blocks, &[]));
        let document = with_labels(&settings, &[("m", "prefix_hash")]);
        let document = document.unwrap_or_else(|refusal| panic!("{blocks}: {refusal}"));
        let size = u32::try_from(blocks).ok();
        assert_eq!(
            (document.bindings.len(), document.view.block_size),
            (2, size)
        );
        assert_eq!(document.bindings[0].matcher.model, "m", "{blocks}");
        assert_eq!(validated(&document).err(), None, "{blocks}");
        assert_eq!(
            single_profile(&document, "m"),
            RoutingSettings::label_profile("prefix_hash", "m"),
            "{blocks}"
        );
    }
    for blocks in [48, 100, 512] {
        let settings = config(sized(blocks, &[]));
        assert!(
            matches!(
                with_labels(&settings, &[("m", "prefix_hash")]),
                Err(RoutingSettingsError::Label { model, policy, reason })
                    if model == "m"
                        && policy == "prefix_hash"
                        && reason.starts_with(&format!("block_size = 16 and {blocks}: "))
            ),
            "{blocks}"
        );
    }
}
