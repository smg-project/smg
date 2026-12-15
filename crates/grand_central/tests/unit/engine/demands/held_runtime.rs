use crate::engine::{view::Role, DemandFacts, Demands, References, UnmetDemand};

fn on_runtime(runtime: u32) -> DemandFacts {
    DemandFacts {
        runtime,
        references: true,
        ..DemandFacts::default()
    }
}

/// An encode request held to one runtime is taken on that runtime alone: by
/// an encoder standing alone or beside a pair, and by each side of the pair.
#[test]
fn an_encode_request_held_to_a_runtime_is_taken_on_that_runtime_alone() {
    let held = Demands {
        runtime: 7,
        references: References::Any,
        input_window: 10,
        output_window: 10,
        ..Demands::default()
    };
    let sides = held.beside_encoders();
    let asked = [
        (held.held_by(Role::Encode), true),
        (held.beside_pair(), true),
        (sides.held_by(Role::Prefill), false),
        (sides.held_by(Role::Decode), false),
    ];
    for (demands, vision) in asked {
        assert_eq!(demands.unmet_by(vision, on_runtime(7)), None);
        for other in [0, 8] {
            assert_eq!(
                demands.unmet_by(vision, on_runtime(other)),
                Some(UnmetDemand::Runtime),
                "{demands:?} on {other}"
            );
        }
    }
}

/// Vision on the prefill alone holds the prefill to images and spares every
/// other role.
#[test]
fn vision_on_the_prefill_alone_binds_the_prefill_and_no_other_role() {
    let demands = Demands {
        prefill_vision: true,
        ..Demands::default()
    };
    let facts = DemandFacts::default();
    let prefill = demands.held_by(Role::Prefill);
    assert_eq!(prefill.unmet_by(false, facts), Some(UnmetDemand::Vision));
    assert_eq!(prefill.unmet_by(true, facts), None);
    for role in [Role::Single, Role::Decode, Role::Encode] {
        assert_eq!(
            demands.held_by(role).unmet_by(false, facts),
            None,
            "{role:?}"
        );
    }
}
