//! Cases of a host that lends its ring to every request a ring places
//! ([`StageRegistry::lending_rings`]). Over that host's catalog the settings' planner holds a
//! prefix ring to no block size: both families are bound beside any size another policy names,
//! and a label's ring too. Over the stock catalog the planner is not affected.

use super::{
    ring_depths::{ring, rings_beside, sized},
    *,
};

/// The catalog of a host that lends its ring.
fn lending() -> StageRegistry {
    StageRegistry::builtin().lending_rings()
}

/// The check a gateway that lends its ring passes a document through.
fn validated_lent(document: &PolicySpec) -> Result<AppliedSpec, SpecError> {
    AppliedSpec::validate_in(document, &lending(), &["x-smg-tenant-id"])
}

/// Whether a ring of the document keeps a depth of `tokens` tokens.
fn keeps_depth(document: &PolicySpec, tokens: usize) -> bool {
    let text = serde_json::to_string(document).expect("the document's text");
    text.contains(&format!("\"prefix_tokens\":{tokens}"))
}

/// A depth-256 prefix ring beside `cache_aware` under blocks of 48, 96, 100 and 512: the stock
/// catalog leaves the single family out; a lending host binds both, keeping 256 tokens.
#[test]
fn a_host_that_lends_its_ring_binds_a_ring_beside_any_block_size() {
    let lending = lending();
    for blocks in [48, 96, 100, 512] {
        for settings in rings_beside(blocks) {
            let named = format!(
                "{} over {:?}, blocks of {blocks}",
                settings.policy.name(),
                settings.mode
            );
            // The stock catalog: the mode's own document, single family left out.
            let own = pair_alone(&settings).expect("the mode's own document");
            assert_eq!(settings.policy_document().as_ref(), Ok(&own), "{named}");
            let unsaid = StageRegistry::builtin();
            assert_eq!(settings.policy_document_in(&unsaid).as_ref(), Ok(&own));
            let left = settings.left_out(&own).expect("the planner's answer");
            assert_eq!(left.len(), 1, "{named}");
            assert_eq!(left[0].plans, [PlanName::Single], "{named}");

            // A host that lends its ring: both families, under the size.
            let both = settings.policy_document_in(&lending);
            let both = both.unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
            let size = u32::try_from(blocks).ok();
            assert_eq!(
                (both.bindings.len(), both.view.block_size),
                (2, size),
                "{named}"
            );
            assert!(keeps_depth(&both, 256), "{named}");
            let applied = validated_lent(&both);
            let applied = applied.unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
            let place = applied.engine().place_for("", Phase::Single);
            assert_ne!(place, Place::Unbound, "{named}");
            assert_eq!(
                settings.left_out_in(&both, &lending),
                Ok(Vec::new()),
                "{named}"
            );
            // With no document supplied, this one is in force.
            assert_eq!(
                settings.policy_document_in_force_in(&defaults(), &lending),
                Ok(both.clone()),
                "{named}"
            );
            if blocks == 512 {
                let refusal = validated(&both).expect_err("no block of 512 in 256 tokens");
                let refusal = refusal.to_string();
                assert!(
                    refusal.ends_with(
                        "prefix_tokens = 256 is not at least one block of view.block_size"
                    ),
                    "{named}: {refusal}"
                );
            }
        }
    }
}

/// Many routers outside the encode mode plan three sides first. Beside blocks of 512 the stock
/// check refuses it and the two-family plan fails the gateway's check; a lending host keeps it.
#[test]
fn many_routers_that_lend_their_ring_plan_three_sides_beside_blocks_of_512() {
    let lending = lending();
    let rows = [
        (ring(256, &[]), sized(512, &[])),
        (sized(512, &[]), ring(256, &[])),
    ];
    for (main, sides) in rows {
        let named = format!("{} under sides of {}", main.name(), sides.name());
        let settings = many_routers(RoutingSettings {
            mode: pair_mode(Some(sides.clone()), Some(sides)),
            ..config(main)
        });
        let stock = settings.policy_document().expect("the stock answer");
        assert_eq!(stock.bindings[0].plan, Some(PlanName::PdPair), "{named}");
        assert!(validated(&stock).is_err(), "{named}");
        let left = settings.left_out(&stock).expect("the planner's answer");
        assert_eq!(left.len(), 1, "{named}");
        assert_eq!(left[0].plans, [PlanName::Epd], "{named}");

        let whole = settings.policy_document_in(&lending);
        let whole = whole.unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
        assert_eq!(whole.bindings.len(), 2, "{named}");
        assert_eq!(whole.bindings[0].plan, Some(PlanName::Epd), "{named}");
        assert_eq!(whole.view.block_size, Some(512), "{named}");
        assert!(keeps_depth(&whole, 256), "{named}");
        assert_eq!(validated_lent(&whole).err(), None, "{named}");
        assert_eq!(
            settings.left_out_in(&whole, &lending),
            Ok(Vec::new()),
            "{named}"
        );
    }
}

/// A ring under one block beside `cache_aware` (view held to size 16) is refused by the stock
/// check; a lending host binds both families, keeps the 8 tokens, and its check takes it.
#[test]
fn a_ring_under_one_block_beside_cache_aware_is_bound_where_the_ring_is_lent() {
    let lending = lending();
    let encode_mode = |sides: PolicySettings| ModeSettings::EncodePrefillDecode {
        encode_policy: None,
        prefill_policy: Some(sides.clone()),
        decode_policy: Some(sides),
    };
    let pair = |sides: PolicySettings| pair_mode(Some(sides.clone()), Some(sides));
    let (short, held) = (|| ring(8, &[]), || sized(16, &[]));
    let rows = [
        (
            "a main ring beside a pair of one router",
            RoutingSettings {
                mode: pair(held()),
                ..config(short())
            },
        ),
        (
            "a pair of rings of one router",
            RoutingSettings {
                mode: pair(short()),
                ..config(held())
            },
        ),
        (
            "a pair of rings of many routers",
            many_routers(RoutingSettings {
                mode: pair(short()),
                ..config(held())
            }),
        ),
        (
            "the encode mode's rings of many routers",
            many_routers(RoutingSettings {
                mode: encode_mode(short()),
                ..config(held())
            }),
        ),
    ];
    for (named, settings) in rows {
        let both = settings.policy_document_in(&lending);
        let both = both.unwrap_or_else(|refusal| panic!("{named}: {refusal}"));
        assert_eq!(
            (both.bindings.len(), both.view.block_size),
            (2, None),
            "{named}"
        );
        assert!(keeps_depth(&both, 8), "{named}");
        assert_eq!(validated_lent(&both).err(), None, "{named}");
        assert!(validated(&both).is_err(), "{named}: the stock check");
        assert_eq!(
            settings.left_out_in(&both, &lending),
            Ok(Vec::new()),
            "{named}"
        );
    }
}

/// A label's prefix ring beside a size its depth does not end on is refused by the label's name
/// over the stock catalog; a lending host takes it beside 48, 100 and 512, ahead of the settings'.
#[test]
fn a_labels_ring_stands_beside_any_block_size_where_the_ring_is_lent() {
    let lending = lending();
    let label = labels(&[("m", "prefix_hash")]);
    for blocks in [48, 100, 512] {
        let settings = config(sized(blocks, &[]));
        assert!(
            matches!(
                settings.policy_document_with_labels(&label),
                Err(RoutingSettingsError::Label { .. })
            ),
            "{blocks}: the stock catalog"
        );
        let document = settings.policy_document_with_labels_in(&label, &lending);
        let document = document.unwrap_or_else(|refusal| panic!("{blocks}: {refusal}"));
        let size = u32::try_from(blocks).ok();
        assert_eq!(
            (document.bindings.len(), document.view.block_size),
            (2, size),
            "{blocks}"
        );
        assert_eq!(document.bindings[0].matcher.model, "m", "{blocks}");
        assert!(keeps_depth(&document, 256), "{blocks}");
        let applied = validated_lent(&document);
        let applied = applied.unwrap_or_else(|refusal| panic!("{blocks}: {refusal}"));
        let engine = applied.engine();
        let binding = engine.binding("m", Phase::Single);
        let binding = binding.expect("a binding for the model's single request");
        assert_eq!(
            engine.profiles()[usize::from(binding.profile)].name,
            RoutingSettings::label_profile("prefix_hash", "m"),
            "{blocks}"
        );
    }
}
