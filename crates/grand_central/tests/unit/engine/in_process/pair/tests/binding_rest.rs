//! The cases of a pair decided at rest by its binding's own word
//! ([`Engine::rows_stand_under`](crate::engine::framework::Engine)): under
//! a document another binding of which scores, the pair of a binding whose
//! profiles read no count is written with no read of a worker object. So
//! is a pair under the hash ring with no load bound.

use super::*;
use crate::document::spec::{BoundedLoadParams, ConsistentHashParams, ScoreStage};

/// A document of two pair bindings: the pair of [`MODEL`] under the preset
/// `mine` on both sides, and the pair of another model under `other`. The
/// second binding's profiles stand behind the first's, so a decision's
/// trace names the same profiles as under the first binding alone.
pub(super) fn beside(mine: &str, other: &str) -> PolicySpec {
    let pair = |preset| PolicySpec::pair_presets(preset, preset).expect("the pair presets");
    let (mut document, second) = (pair(mine), pair(other));
    let mut binding = second.bindings[0].clone();
    for (side, profile) in second.profiles {
        let name = format!("z-{side}");
        document.profiles.insert(name.clone(), profile);
        binding.profiles.insert(side, name);
    }
    binding.matcher.model = "model-b".into();
    document.bindings[0].matcher.model = MODEL.into();
    document.bindings.push(binding);
    document
}

/// The requests in flight that the calling thread's last pair decision
/// wrote into its rows, a side: none where no worker object was read.
fn counts_read() -> [u32; 2] {
    BUFFERS.with_borrow(|buffers| {
        let read = |rows: &[Candidate]| rows.iter().map(|row| row.in_flight).sum();
        [read(&buffers.rows[0]), read(&buffers.rows[1])]
    })
}

/// A pair whose two profiles read no count rests its rows beside a
/// binding that scores: no worker object is read, and each seed's pick
/// names, target for target, the workers a document that holds the
/// binding alone names. The scoring binding's own pair reads every
/// worker object, as it did.
#[test]
fn a_pair_beside_a_binding_that_scores_is_decided_at_rest_as_alone() {
    let alone = PolicySpec::pair_presets("round_robin", "round_robin");
    let documents = [
        alone.expect("the pair presets"),
        beside("round_robin", "least_load"),
        beside("least_load", "round_robin"),
    ];
    let hosts = documents.map(|document| host_of(document, 4, 4));
    // What a worker object alone knows: a request in flight a side.
    for host in &hosts {
        host.prefills[1].increment_load();
        host.decodes[2].increment_load();
    }
    let [alone, rests, scores] = &hosts;
    for seed in 0..64 {
        let said = [alone, rests].map(|host| {
            let decision = host.decide(&OPEN, seed, None);
            let pick = decision.pick().expect("a pair is picked");
            (format!("{:?}", pick.targets), counts_read())
        });
        assert_eq!(said[0], said[1], "seed {seed}");
        assert_eq!(said[1].1, [0, 0], "seed {seed}: no object is read");
        let decision = scores.decide(&OPEN, seed, None);
        assert!(decision.pick().is_some(), "seed {seed}");
        assert_eq!(counts_read(), [1, 1], "seed {seed}: its stages score");
    }
}

/// A pair runs no stage of its plan's encode profile. Under a document of
/// three sides whose encode side scores, the pair's own entry rests its
/// rows: no worker object is read, and each seed's pick names, target
/// for target, the workers the same two sides name under an encode side
/// that reads no count.
#[test]
fn a_pair_under_an_encode_side_that_scores_is_decided_at_rest() {
    let side = "round_robin";
    let documents = [side, "power_of_two"]
        .map(|encode| PolicySpec::epd_presets(encode, side, side).expect("the presets"));
    let hosts = documents.map(|document| host_of(document, 4, 4));
    // What a worker object alone knows: a request in flight a side.
    for host in &hosts {
        host.prefills[1].increment_load();
        host.decodes[2].increment_load();
    }
    let [whole, scored] = &hosts;
    for seed in 0..64 {
        let said = [whole, scored].map(|host| {
            let decision = host.decide(&OPEN, seed, None);
            let pick = decision.pick().expect("a pair is picked");
            (format!("{:?}", pick.targets), counts_read())
        });
        assert_eq!(said[0], said[1], "seed {seed}");
        assert_eq!(said[1].1, [0, 0], "seed {seed}: no object is read");
    }
}

/// The pair of the hash ring on both sides, each side's ring bounded by
/// `bound`: by no rule, as the preset states it, or by the rule handed.
fn ring_pair(bound: Option<BoundedLoadParams>) -> PolicySpec {
    let pair = PolicySpec::pair_presets("consistent_hashing", "consistent_hashing");
    let mut document = pair.expect("the pair presets");
    for profile in document.profiles.values_mut() {
        let ring = ConsistentHashParams {
            bounded_load: bound.clone(),
            ..ConsistentHashParams::default()
        };
        profile.score = vec![ScoreStage::ConsistentHash(ring).into()];
    }
    document
}

/// The ring a case's caller lends: the four prefills and the four decodes
/// of its host, in one order.
fn lent_ring() -> InOrder {
    let address = |at: &str| format!("grpc://{at}:9000");
    let model = "decode-1 prefill-2 decode-0 prefill-3 prefill-0 decode-3 prefill-1 decode-2";
    InOrder(model.split(' ').map(address).collect())
}

/// One decision of `host` for a request that states `stated`, every pair
/// open and no place masked.
fn decision_of(host: &Host, stated: RequestFacts<'_>) -> Decision {
    let unmasked = [[&[][..]; 2]; 2];
    let open = Constraints::default();
    host.decide_stated(&OPEN, (stated, None), open, [None, None], unmasked)
}

/// A pair under the hash ring with no load bound rests its rows: no
/// worker object is read, for a request at each place of the ring its
/// caller lends and for one with no key, which its picker draws. Each
/// names, target for target, the workers the same pair names under a
/// bound that no count of the case reaches, whose rule reads every
/// worker object.
#[test]
fn a_pair_under_the_ring_with_no_load_bound_is_decided_at_rest() {
    let slack = BoundedLoadParams {
        factor: Some(64.0),
        abs_margin: Some(64),
    };
    let hosts = [None, Some(slack)].map(|bound| host_of(ring_pair(bound), 4, 4));
    // What a worker object alone knows: a request in flight a side.
    for host in &hosts {
        host.prefills[1].increment_load();
        host.decodes[2].increment_load();
    }
    let said = |stated: RequestFacts<'_>| {
        hosts.each_ref().map(|host| {
            let decision = decision_of(host, stated);
            let pick = decision.pick().expect("a pair is picked");
            (format!("{:?}", pick.targets), counts_read())
        })
    };
    let ring = lent_ring();
    for position in 0..8 {
        let positions = [position];
        let [rests, bounded] = said(RequestFacts {
            ring: Some(&ring),
            ring_positions: &positions,
            ..keyed()
        });
        assert_eq!(rests.0, bounded.0, "place {position}");
        assert_eq!(rests.1, [0, 0], "place {position}: no object is read");
        assert_eq!(bounded.1, [1, 1], "place {position}: its rule reads");
    }
    for seed in 0..64 {
        let [rests, bounded] = said(RequestFacts { seed, ..facts() });
        assert_eq!(rests.0, bounded.0, "seed {seed}");
        assert_eq!(rests.1, [0, 0], "seed {seed}: no object is read");
        assert_eq!(bounded.1, [1, 1], "seed {seed}: its rule reads");
    }
}

/// A ring pair's rows are written with no read of a worker object while
/// every worker publishes available, so a veto has to reach the next
/// decision by the process's word of published states. The pick leaves
/// a vetoed owner at once for the ring's next worker of its side, and
/// comes back where the veto is lifted.
#[test]
fn a_ring_pair_leaves_a_vetoed_owner_at_its_next_decision() {
    let host = host_of(ring_pair(None), 4, 4);
    let ring = lent_ring();
    let pick = || {
        let stated = RequestFacts {
            ring: Some(&ring),
            ring_positions: &[0],
            ..keyed()
        };
        host.picked(&decision_of(&host, stated))
    };
    assert_eq!([pick(), pick()], [(2, 1); 2], "the owner of each side");
    assert!(host.prefills[2].set_overloaded(true));
    assert_eq!(pick(), (3, 1), "the veto reaches the next decision");
    assert!(host.decodes[1].set_overloaded(true));
    assert_eq!(pick(), (3, 0));
    assert!(host.prefills[2].set_overloaded(false));
    assert!(host.decodes[1].set_overloaded(false));
    assert_eq!([pick(), pick()], [(2, 1); 2], "both picks come back");
}
