//! A standing veto names a place in one host list, even when only part of that list is eligible.
//! The pair's default lifts a liveness veto covering a whole side but never lifts a hold.
//! The encode side lifts neither. Masking every encoder of a class has the same effect on
//! prefill eligibility as making them all unready.

use super::*;

/// `reports` gives the same place the shortest queue on each list so a misplaced veto is visible.
#[test]
fn an_encode_requests_pair_reads_each_sides_vetoes() {
    let mut host = Host::of(2, 2, 2);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    for held in [false, true] {
        for masked in [0_usize, 1] {
            let other = 1 - masked;
            let on = |place: usize| {
                let mask = vec![place as u32];
                [mask.clone(), if held { mask } else { Vec::new() }]
            };
            host.loads = Some(reports(masked));
            host.vetoes = Default::default();
            let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
            let pair = (prefill, decode_of(&decision));
            assert_eq!(
                (pair, encoders),
                ((Some(masked), Some(masked)), vec![masked])
            );
            host.vetoes = [on(masked), Default::default()];
            let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
            let pair = (prefill, decode_of(&decision));
            assert_eq!(pair, (Some(other), Some(masked)), "held {held}");
            assert_eq!(encoders, vec![masked], "held {held}");
            host.vetoes = [Default::default(), on(masked)];
            let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
            let pair = (prefill, decode_of(&decision));
            assert_eq!(pair, (Some(masked), Some(other)), "held {held}");
            assert_eq!(encoders, vec![masked], "held {held}");
        }
    }
    let whole = |held: bool| [vec![0, 1], if held { vec![0, 1] } else { Vec::new() }];
    for side in 0..2 {
        host.vetoes = Default::default();
        host.vetoes[side] = whole(false);
        let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(decision.trace().lifted, LiftedVeto::Liveness, "side {side}");
        assert!(prefill.is_some() && encoders.len() == 1, "side {side}");
        host.vetoes[side] = whole(true);
        let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert!(
            decision.pick().is_none() && encoders.is_empty(),
            "side {side}"
        );
    }
    host.vetoes = [whole(true), Default::default()];
    let (decision, _, _) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(gap(&decision), Some("healthy"));

    // Only prefills 0 and 2 have a matching encoder.
    let mut host = Host::of(3, 1, 1);
    let said = (&[of(1)][..], &[1, 2, 1][..]);
    for (masked, left) in [(2, 0), (0, 2)] {
        host.vetoes = [[vec![masked], Vec::new()], Default::default()];
        for _ in 0..8 {
            let (_, prefill, _) = host.decide(said, &keys, None, &mut placed);
            assert_eq!(prefill, Some(left), "masked {masked}");
        }
    }
    host.vetoes = [[vec![1], Vec::new()], Default::default()];
    let (_, prefill, _) = host.decide(said, &keys, None, &mut placed);
    assert!(matches!(prefill, Some(0 | 2)), "{prefill:?}");
}

#[test]
fn an_encode_requests_encoders_read_their_own_lists_vetoes() {
    let mut host = Host::of(2, 2, 2);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    for held in [false, true] {
        for masked in [0_usize, 1] {
            let other = 1 - masked;
            let at = Some(masked);
            host.loads = Some(reports(masked));
            for free in [[vec![], vec![]], [vec![7], vec![7]]] {
                host.encoder_vetoes = free;
                let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
                assert_eq!(
                    ((prefill, decode_of(&decision)), encoders),
                    ((at, at), vec![masked])
                );
            }
            let mask = vec![masked as u32];
            host.encoder_vetoes = [mask.clone(), if held { mask } else { Vec::new() }];
            let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
            assert_eq!((prefill, decode_of(&decision)), (at, at), "held {held}");
            assert_eq!(encoders, vec![other], "held {held}");
        }
    }
    for holds in [vec![], vec![1], vec![0, 1]] {
        host.encoder_vetoes = [vec![0, 1], holds];
        let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(
            gap(&decision),
            Some("encoders"),
            "{:?}",
            host.encoder_vetoes
        );
        assert!(encoders.is_empty(), "{:?}", host.encoder_vetoes);
    }
}

#[test]
fn an_encoders_mask_names_places_of_the_list_under_a_class_that_holds_a_part_of_it() {
    let mut host = Host::of(1, 1, 3);
    let said = (&[of(1), of(2), of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    for (masked, left) in [(2, 0), (0, 2)] {
        host.encoder_vetoes = [vec![masked], Vec::new()];
        for _ in 0..8 {
            let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
            assert_eq!(encoders, vec![left], "masked {masked}");
        }
    }
    // Encoder 2 is second in the offered list but still wins on queue length with place 1 masked.
    let queued = |place, queued| (url(2, place), one_rank_load(queued, 0.1, 1_000.0));
    host.loads = Some(LoadSnapshot::from_loads_for_test(vec![
        queued(0, 5),
        queued(2, 0),
    ]));
    for masked in [Vec::new(), vec![1]] {
        host.encoder_vetoes = [masked, Vec::new()];
        let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(encoders, vec![2], "{:?}", host.encoder_vetoes);
    }
    host.loads = None;
    host.encoder_vetoes = [vec![0, 2], Vec::new()];
    let (vetoed, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert!(vetoed.pick().is_none() && encoders.is_empty());
    host.encoder_vetoes = Default::default();
    for place in [0, 2] {
        host.worker(2, place).set_status(WorkerStatus::NotReady);
    }
    let (unready, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert!(unready.pick().is_none() && encoders.is_empty());
    assert!(gap(&vetoed).is_some());
    assert_eq!(gap(&vetoed), gap(&unready));
}

#[test]
fn a_prefill_whose_encoders_are_all_vetoed_steps_aside() {
    let mut host = Host::of(2, 2, 3);
    let said = (&[of(1), of(1), of(2)][..], &[1, 2][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    for held in [false, true] {
        for (masked, prefill_left) in [(vec![0, 1], 1), (vec![2], 0)] {
            let holds = if held { masked.clone() } else { Vec::new() };
            host.encoder_vetoes = [masked.clone(), holds];
            for _ in 0..8 {
                let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
                assert_eq!(prefill, Some(prefill_left), "{masked:?} held {held}");
                let class = said.1[prefill_left];
                assert_eq!(encoders.len(), 1);
                assert!(
                    encoders.iter().all(|&at| said.0[at].class == class),
                    "{masked:?} held {held}: {encoders:?}"
                );
                assert!(
                    encoders.iter().all(|&at| !masked.contains(&(at as u32))),
                    "{masked:?} held {held}: {encoders:?}"
                );
            }
        }
    }
}

/// The open check sees list positions, even out-of-range ones that mask nothing. For a key,
/// the mask and held subset follow the offered rows. Veto bits stay outside the rows.
#[test]
fn a_stage_of_the_encode_profile_reads_the_encoders_mask_and_hold() {
    let (handed, written) = (Handed::default(), Arc::new(Mutex::new(false)));
    let kept = (Arc::clone(&handed), Arc::clone(&written));
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("reads-vetoes", move || {
            Box::new(ReadsVetoes(Arc::clone(&kept.0), Arc::clone(&kept.1)))
        })
        .expect("a free filter name");
    let said = (&[of(2), of(1), of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let read = || std::mem::take(&mut *handed.lock());
    let none = || (Vec::new(), Vec::new());
    let mut host = filtering("reads-vetoes", true, &catalog, 3);
    host.encoder_vetoes = [vec![2], vec![2]];
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders.len(), 1);
    assert_eq!(read(), [(vec![2], vec![2]), (vec![1], vec![1])]);
    host.encoder_vetoes = [vec![1, 9], Vec::new()];
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders.len(), 1);
    assert_eq!(read(), [(vec![1, 9], Vec::new()), (vec![0], Vec::new())]);
    host.encoder_vetoes = [vec![1, 2], vec![2]];
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders.len(), 1);
    assert_eq!(read(), [(vec![1, 2], vec![2]), (vec![0, 1], vec![1])]);
    host.encoder_vetoes = Default::default();
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders.len(), 1);
    assert_eq!(read(), [none()]);
    // Stock filters close held encoder 2. The key sees only encoder 1 of class 1 and an empty mask.
    let mut host = filtering("reads-vetoes", false, &catalog, 3);
    host.encoder_vetoes = [vec![2], vec![2]];
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders, vec![1]);
    assert_eq!(read(), [(vec![2], vec![2]), none()]);
    assert!(!*written.lock());
}

/// For requests with items, `encode-scope` declines encode profiles that expose rows, with
/// or without an encoder veto. No scope opens, so the mask can stay outside the records.
#[test]
fn an_encode_profile_that_shows_its_rows_is_declined_under_a_veto_as_under_none() {
    let opened = Arc::new(Mutex::new(0));
    let counted = Arc::clone(&opened);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("shown-rows", move || {
            Box::new(ShownRows(Arc::clone(&counted)))
        })
        .expect("a free filter name");
    let mut host = filtering("shown-rows", false, &catalog, 2);
    let said = (&[of(1), of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    for vetoes in [[vec![], vec![]], [vec![0], vec![]], [vec![0], vec![0]]] {
        host.encoder_vetoes = vetoes;
        let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(
            declined_under(&decision),
            Some("encode-scope"),
            "{:?}",
            host.encoder_vetoes
        );
        assert!(encoders.is_empty(), "{:?}", host.encoder_vetoes);
        assert_eq!(*opened.lock(), 0, "{:?}", host.encoder_vetoes);
    }
}

/// A mask belongs to one list. Both the first decision and a later pair decode decline a
/// request-wide mask, subject to earlier checks such as a zero subset hint.
#[test]
fn an_encode_request_that_states_a_mask_of_its_own_is_declined_under_the_places_name() {
    let mut host = Host::of(2, 2, 2);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    // A key is placed first, so a decline that left it would show.
    let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert!(prefill.is_some() && encoders.len() == 1);
    for own in [[vec![1], vec![]], [vec![1], vec![1]], [vec![], vec![1]]] {
        host.own = own;
        let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(declined_under(&decision), Some("places"), "{:?}", host.own);
        assert!(encoders.is_empty(), "{:?}", host.own);
        let (decision, _, _) = host.decide(said, &keys, Some(0), &mut placed);
        assert_eq!(gap(&decision), Some("subset-hint"), "{:?}", host.own);
    }
    host.own = Default::default();
    host.vetoes = [[vec![1], Vec::new()], Default::default()];
    for _ in 0..8 {
        let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!((prefill, encoders.len()), (Some(0), 1));
    }
}

/// On retries the classic pair policy prefers untried workers where alternatives remain.
/// It lists no tried encoders. Here the host can also exclude an encoder if another is available.
#[test]
fn a_worker_the_requests_host_excludes_steps_aside_in_each_of_the_three_lists() {
    let mut host = Host::of(2, 2, 2);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    host.loads = Some(reports(0));
    let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, encoders), (Some(0), vec![0]));
    let first = |list| worker_id(host.worker(list, 0).as_ref());
    host.excluded = [0, 1, 2].map(first).to_vec();
    let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, encoders), (Some(1), vec![1]));
    assert_eq!(decode_of(&decision), Some(1));
}
