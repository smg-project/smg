//! A controller's count of the sheds it answers: what its engine's page
//! shows behind a decision that leaves as a shed, and behind a pick.

use super::{explain::decide_for_explain, *};

/// The rows of the sheds' family on the controller's page.
fn sheds(control: &Service) -> Vec<String> {
    bed::sheds(&control.shared.store)
}

/// A controller counts each shed that leaves it, by the reason and the name
/// its answer states, on its engine's page. A pick counts nothing, and the
/// page shows no row of the family ahead of the first shed.
#[tokio::test]
async fn a_shed_that_leaves_a_controller_is_counted_on_its_page() {
    let (_elector, _standing, control) = electing(true);
    let _ = bed::fleet(&control.shared.store, &control.shared.objects);
    let document =
        "apiVersion: smg.policy/v1\nprofiles:\n  only: {filter: [healthy], pick: random}\n\
                    bindings:\n  - profile: only";
    control
        .shared
        .generations
        .apply(document.as_bytes().to_vec(), Format::Yaml)
        .expect("a valid document");

    let placed = decide_for_explain(&control, bed::frame(1, 1)).await;
    assert!(!placed.leases.is_empty(), "a pick: {placed:?}");
    assert!(sheds(&control).is_empty(), "a pick counts nothing");

    // A model that no worker serves is shed.
    for count in 1..=2_u8 {
        let frame = bed::frame_for("empty", 1 + count, u64::from(count));
        let decided = decide_for_explain(&control, frame).await;
        let Some(proto::decision::Outcome::Shed(shed)) = decided.outcome else {
            panic!("a shed: {decided:?}");
        };
        assert_eq!(shed.reason, i32::from(proto::ShedReason::NoEndpoints));
        let name = &shed.emptied_by;
        let row =
            format!("smg_policy_sheds_total{{reason=\"no-endpoints\",name=\"{name}\"}} {count}");
        assert_eq!(sheds(&control), [row]);
    }
}
