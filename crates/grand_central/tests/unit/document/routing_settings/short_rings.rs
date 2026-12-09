//! Cases of a prefix ring whose depth holds no block of the default size:
//! the size the settings name for the view where no policy names one, and
//! the settings that stand as they stood.

use super::{
    ring_depths::{ring, sized},
    *,
};
use crate::engine::view::HashKind;

/// The encode mode with one policy on its prefill and its decode side, or
/// the main policy on both.
fn encode_mode(sides: Option<PolicySettings>) -> ModeSettings {
    ModeSettings::EncodePrefillDecode {
        encode_policy: None,
        prefill_policy: sides.clone(),
        decode_policy: sides,
    }
}

/// Stock settings whose prefix rings hold `depth` tokens each, as the one
/// flag gives every ring its depth, with the bindings a gateway of each
/// serves: the ring as the main policy and on the sides, of one router and
/// of many, in each mode. No policy of them names a block size.
fn rings_of(depth: usize) -> Vec<(&'static str, RoutingSettings, usize)> {
    let ring = || ring(depth, &[]);
    let pair = |sides: PolicySettings, main| RoutingSettings {
        mode: pair_mode(Some(sides.clone()), Some(sides)),
        ..config(main)
    };
    let encode = |sides, main| RoutingSettings {
        mode: encode_mode(sides),
        ..config(main)
    };
    let round_robin = PolicySettings::RoundRobin;
    vec![
        ("the main policy", config(ring()), 1),
        ("a pair's main policy", pair(round_robin.clone(), ring()), 2),
        ("a pair's two sides", pair(ring(), round_robin.clone()), 2),
        ("each policy of a pair", pair(ring(), ring()), 2),
        (
            "the encode mode's sides",
            encode(Some(ring()), round_robin.clone()),
            1,
        ),
        (
            "the main policy of many routers",
            many_routers(config(ring())),
            2,
        ),
        (
            "a pair's two sides under many routers",
            many_routers(pair(ring(), round_robin.clone())),
            2,
        ),
        (
            "each policy of the encode mode of many routers",
            many_routers(encode(None, ring())),
            2,
        ),
        (
            "the main policy behind the encode mode's sides",
            many_routers(encode(Some(round_robin), ring())),
            2,
        ),
    ]
}

/// A prefix ring of fewer tokens than one block of the default size has no
/// key in that size, and a gateway's check refused its stage. The gateway's
/// own policy keys a prompt by that many tokens. Where no policy names a
/// size the settings name one, the ring's depth: at 8, 12 and 4 tokens the
/// view says it, the ring keeps its depth, a gateway's check takes the
/// document, and every family the gateway serves has its binding. A request
/// then carries one block.
#[test]
fn the_settings_name_the_size_a_ring_under_one_block_counts_in() {
    for depth in [8, 12, 4] {
        for (ringed, settings, bindings) in rings_of(depth) {
            let named = format!("{ringed}, a ring of {depth} tokens");
            let document = settings.policy_document();
            let document = document.unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
            let size = u32::try_from(depth).ok();
            assert_eq!(
                (document.bindings.len(), document.view.block_size),
                (bindings, size),
                "{named}"
            );
            let text = serde_json::to_string(&document).expect("the document's text");
            assert!(
                text.contains(&format!("\"prefix_tokens\":{depth}")),
                "{named}"
            );
            let applied =
                validated(&document).unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
            assert_eq!(applied.block_hashes_read(HashKind::Token, 0), 1, "{named}");
        }
    }
}

/// A ring that holds a block of the default size names none, and neither
/// does its document: at 16 tokens, at the default depth and between them
/// the view says no size, as it said none.
#[test]
fn a_ring_of_a_whole_block_names_no_size() {
    for depth in [16, 17, 100, 256, 4096] {
        for (ringed, settings, bindings) in rings_of(depth) {
            let named = format!("{ringed}, a ring of {depth} tokens");
            let document = settings.policy_document();
            let document = document.unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
            assert_eq!(
                (document.bindings.len(), document.view.block_size),
                (bindings, None),
                "{named}"
            );
            assert_eq!(validated(&document).err(), None, "{named}");
        }
    }
}

/// Rings of unlike depths count in one size, the largest that each depth
/// ends on a whole block of: 8 and 12 tokens count in blocks of 4, and each
/// ring's key ends at its own whole depth. A cache boundary is a depth the
/// ring's key ends at too, and counts the same way. A ring of the default
/// depth beside one of 8 tokens counts in blocks of 8.
#[test]
fn rings_of_unlike_depths_count_in_the_largest_size_they_share() {
    let unlike = RoutingSettings {
        mode: pair_mode(Some(ring(8, &[])), Some(ring(12, &[]))),
        ..config(PolicySettings::RoundRobin)
    };
    let over_boundaries = config(ring(8, &[12, 20]));
    let beside_the_default = RoutingSettings {
        mode: pair_mode(Some(ring(8, &[])), Some(ring(8, &[]))),
        ..config(ring(256, &[]))
    };
    for (named, settings, bindings, size, carried) in [
        ("8 and 12", unlike, 2, 4, 3),
        ("8 over 12 and 20", over_boundaries, 1, 4, 5),
        ("8 beside 256", beside_the_default, 2, 8, 32),
    ] {
        let document = settings.policy_document();
        let document = document.unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
        assert_eq!(
            (document.bindings.len(), document.view.block_size),
            (bindings, Some(size)),
            "{named}"
        );
        let applied = validated(&document).unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
        assert_eq!(
            applied.block_hashes_read(HashKind::Token, 0),
            carried,
            "{named}"
        );
    }
}

/// The settings name a size only where a gateway's check takes each depth
/// in it: one whole block at least, and no more blocks than a request
/// carries, 256 of any size. So a small depth never makes a request carry
/// more blocks than it carries at most in the default size. A ring of 8
/// tokens over a boundary of 2,048 counts 256 blocks of 8. Over a boundary
/// of 4,096 it would count 512: the settings name no size there, and the
/// check refuses the ring's stage as it did.
#[test]
fn a_size_past_the_blocks_a_request_carries_is_not_named() {
    /// A ring's depth and its boundaries, then the size the settings name
    /// with the blocks a request carries, or none where they name no size.
    type Row = (usize, &'static [usize], Option<(u32, usize)>);
    let rows: [Row; 7] = [
        (8, &[2048], Some((8, 256))),
        (8, &[4096], None),
        (1, &[], Some((1, 1))),
        (1, &[256], Some((1, 256))),
        (1, &[512], None),
        (2, &[512], Some((2, 256))),
        (12, &[16], Some((4, 4))),
    ];
    for (depth, boundaries, taken) in rows {
        let named = format!("a ring of {depth} over {boundaries:?}");
        let document = config(ring(depth, boundaries)).policy_document();
        let document = document.unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
        let said = validated(&document);
        match taken {
            Some((size, carried)) => {
                assert_eq!(document.view.block_size, Some(size), "{named}");
                let applied = said.unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
                assert_eq!(
                    applied.block_hashes_read(HashKind::Token, 0),
                    carried,
                    "{named}"
                );
            }
            None => {
                assert_eq!(document.view.block_size, None, "{named}");
                let refusal = said.expect_err("a ring the check refuses").to_string();
                assert!(
                    refusal.ends_with(&format!(
                        "prefix_tokens = {depth} is not at least one block of view.block_size"
                    )),
                    "{named}: {refusal}"
                );
            }
        }
    }
}

/// A size a policy names is never turned. Beside `cache_aware` a ring of 8
/// tokens stands as it stood. Under that policy's default size the
/// document of both families is said and a gateway's check refuses the
/// ring's stage. Under a size a flag gives it, 32, the ring's family is
/// left out by the sentence it had. Under blocks of 8 the ring counts in
/// them, as it did.
#[test]
fn a_ring_under_one_block_beside_a_named_size_stands_as_it_did() {
    let beside = |blocks: usize| RoutingSettings {
        mode: pair_mode(Some(sized(blocks, &[])), Some(sized(blocks, &[]))),
        ..config(ring(8, &[]))
    };
    let both = beside(16).policy_document().expect("a document of both");
    assert_eq!((both.bindings.len(), both.view.block_size), (2, None));
    let refusal = validated(&both).expect_err("a ring the check refuses");
    assert!(refusal
        .to_string()
        .ends_with("prefix_tokens = 8 is not at least one block of view.block_size"));

    let own = pair_alone(&beside(32)).expect("the pair's own document");
    assert_eq!(beside(32).policy_document().as_ref(), Ok(&own));
    assert_eq!((own.bindings.len(), own.view.block_size), (1, Some(32)));

    let counted = beside(8).policy_document().expect("a document of both");
    assert_eq!(
        (counted.bindings.len(), counted.view.block_size),
        (2, Some(8))
    );
    assert_eq!(validated(&counted).err(), None);

    // The ring is the pair's, and the mode's own family names no size
    // where the main policy does: a gateway of one router that places no
    // single request plans the pair alone, and its rings count in 8.
    let unread = RoutingSettings {
        mode: pair_mode(Some(ring(8, &[])), Some(ring(8, &[]))),
        connection_mode: ConnectionModeSetting::Grpc,
        ..config(sized(16, &[]))
    };
    let pairs = unread.policy_document().expect("the pair's own document");
    assert_eq!((pairs.bindings.len(), pairs.view.block_size), (1, Some(8)));
    assert_eq!(validated(&pairs).err(), None);
}

/// The settings name their size ahead of every label, and a label turns
/// none of it. A label's ring holds the depth its policy has by its name
/// alone, 256 tokens: it counts in blocks of 8 beside a pair's rings of 8
/// tokens, and its model's binding stands behind the pair's. Beside a size
/// its depth does not end on, 12, the label is refused by its name, and so
/// is a label of `cache_aware`, which names another size.
#[test]
fn a_label_turns_no_size_the_settings_named() {
    let ringed = |depth: usize| RoutingSettings {
        mode: pair_mode(Some(ring(depth, &[])), Some(ring(depth, &[]))),
        ..config(PolicySettings::RoundRobin)
    };
    let document = with_labels(&ringed(8), &[("m", "prefix_hash")]).expect("a labelled one");
    assert_eq!(
        (document.bindings.len(), document.view.block_size),
        (3, Some(8))
    );
    assert_eq!(document.bindings[1].matcher.model, "m");
    assert_eq!(validated(&document).err(), None);

    let refused = |settings: &RoutingSettings, policy: &str, reason: &str| {
        matches!(
            with_labels(settings, &[("m", policy)]),
            Err(RoutingSettingsError::Label { model, policy: named, reason: said })
                if model == "m" && named == policy && said.starts_with(reason)
        )
    };
    assert!(refused(
        &ringed(12),
        "prefix_hash",
        "block_size = 16 and 12: "
    ));
    assert!(refused(
        &ringed(8),
        "cache_aware",
        "block_size = 8 and 16: two sides name two values"
    ));
}
