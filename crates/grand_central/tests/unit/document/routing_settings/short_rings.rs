use super::{
    ring_depths::{ring, sized},
    *,
};
use crate::engine::view::HashKind;

fn encode_mode(sides: Option<PolicySettings>) -> ModeSettings {
    ModeSettings::EncodePrefillDecode {
        encode_policy: None,
        prefill_policy: sides.clone(),
        decode_policy: sides,
    }
}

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

/// The settings name a size only if each depth holds at least one block and at most 4,096 blocks,
/// the most a request carries.
#[test]
fn a_size_past_the_blocks_a_request_carries_is_not_named() {
    type Row = (usize, &'static [usize], Option<(u32, usize)>);
    let rows: [Row; 7] = [
        (8, &[32_768], Some((8, 4_096))),
        (8, &[65_536], None),
        (1, &[], Some((1, 1))),
        (1, &[4_096], Some((1, 4_096))),
        (1, &[8_192], None),
        (2, &[8_192], Some((2, 4_096))),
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

    let unread = RoutingSettings {
        mode: pair_mode(Some(ring(8, &[])), Some(ring(8, &[]))),
        connection_mode: ConnectionModeSetting::Grpc,
        ..config(sized(16, &[]))
    };
    let pairs = unread.policy_document().expect("the pair's own document");
    assert_eq!((pairs.bindings.len(), pairs.view.block_size), (1, Some(8)));
    assert_eq!(validated(&pairs).err(), None);
}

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
