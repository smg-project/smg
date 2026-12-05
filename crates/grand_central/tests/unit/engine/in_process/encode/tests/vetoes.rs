//! Cases of the vetoes and masks an encode request reads: each side's and
//! the encoders' standing vetoes, a mask of the encoders' places, a stage
//! that reads the mask and the hold, a profile that shows its rows, a
//! request's own mask and its host's exclusions.

use super::*;

/// An encode request's pair reads each side's standing vetoes beside that
/// side's list. The worker at one place of each list reports the shorter
/// queue, so with no veto the pair and the encoder are of that place. A
/// veto on the prefill there, with a hold or without, moves the prefill
/// alone: the decode and the encoder at that place still take the request.
/// A veto on the decode there moves the decode alone. Where the engine
/// admits a part of the prefills for the items, the mask is read as its
/// host numbered it: masking the third prefill leaves the first, the
/// other one an encoder can hand to. A side masked
/// whole is paired by the pair's default, which lifts the liveness veto
/// and never takes a place a hold stands on: under a hold on every place
/// of a side no pair is made, and what was placed is emptied.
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
            // The prefill at the place is vetoed, and no decode.
            host.vetoes = [on(masked), Default::default()];
            let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
            let pair = (prefill, decode_of(&decision));
            assert_eq!(pair, (Some(other), Some(masked)), "held {held}");
            assert_eq!(encoders, vec![masked], "held {held}");
            // The decode at the place is vetoed, and no prefill.
            host.vetoes = [Default::default(), on(masked)];
            let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
            let pair = (prefill, decode_of(&decision));
            assert_eq!(pair, (Some(masked), Some(other)), "held {held}");
            assert_eq!(encoders, vec![masked], "held {held}");
        }
    }
    // A side masked whole: the pair's default pairs past the mask, and the
    // key is placed. Under a hold on every place of the side no pair is
    // made, and what was placed is emptied.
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

    // The second prefill's class holds no encoder: the engine admits the
    // first and the third, and reads the mask by the host's own numbers.
    let mut host = Host::of(3, 1, 1);
    let said = (&[of(1)][..], &[1, 2, 1][..]);
    for (masked, left) in [(2, 0), (0, 2)] {
        host.vetoes = [[vec![masked], Vec::new()], Default::default()];
        for _ in 0..8 {
            let (_, prefill, _) = host.decide(said, &keys, None, &mut placed);
            assert_eq!(prefill, Some(left), "masked {masked}");
        }
    }
    // A mask on the prefill left out masks neither of the two admitted.
    host.vetoes = [[vec![1], Vec::new()], Default::default()];
    let (_, prefill, _) = host.decide(said, &keys, None, &mut placed);
    assert!(matches!(prefill, Some(0 | 2)), "{prefill:?}");
}

/// The encoders read their own list's standing vetoes, stated beside it.
/// The worker at one place of each list reports the shorter queue, so with
/// no veto the pair and the encoder are of that place. A veto on the
/// encoder there, with a hold or without, moves the key alone: the pair
/// stays. A place past the list's end masks nothing. The encode side lifts
/// no such veto: with every encoder masked the request is shed under the
/// encode side's stage, as with no encoder ready, and what was placed is
/// emptied.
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
            // The encoder at the place is vetoed, and no worker of the pair.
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

/// A mask names places of the encoder list, whatever part of the list a
/// key is offered. The second encoder is of another class than the prefill
/// names, so a key is offered the first and the third: masking the third
/// leaves the first, and masking the first leaves the third. A mask on the
/// encoder left out moves no key: the third encoder reports the shorter
/// queue and keeps the key, though it is the second of the two offered.
/// With both of the class masked the prefill is admitted no more than with
/// neither of them ready, and the two sheds name one stage.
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
    // The encoder of the other class masked, with none and beside it: the
    // key stays on the third encoder, which reports the shorter queue.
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
    // The prefill's class masked whole, beside an encoder of another
    // class that no veto holds back.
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

/// The pair is picked where an encoder is open, under the encoders' vetoes
/// as under their readiness: a prefill whose class is masked whole steps
/// aside for the prefill of a class that holds an open encoder, with a
/// hold or without.
#[test]
fn a_prefill_whose_encoders_are_all_vetoed_steps_aside() {
    let mut host = Host::of(2, 2, 3);
    // Encoders 0 and 1 hand to prefill 0, encoder 2 to prefill 1.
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

/// A stage of the encode profile reads the encoders' mask and their hold
/// in its constraints. The first encoder is of another class than the
/// prefill names. Where the engine asks which encoders are open, the two
/// are numbered by the list. A key is offered the open encoders of the
/// class, and its stages read the two numbered with those: under a profile
/// whose filters keep a masked encoder open, the third encoder is the
/// second of the two offered. Under the stock filters the masked encoder is
/// not open, so a key is offered the second alone, under no mask. A hold
/// on a part of the mask is handed on as that part. A place past the
/// list's end is handed on as stated and names no encoder. The mask stays
/// beside the rows: no row a stage is handed carries a veto's bit.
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
    // The filter alone: no stage holds a masked encoder back.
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
    // Behind the stock filters: the third encoder, masked under a hold,
    // is not open, and the second takes the key.
    let mut host = filtering("reads-vetoes", false, &catalog, 3);
    host.encoder_vetoes = [vec![2], vec![2]];
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders, vec![1]);
    assert_eq!(read(), [(vec![2], vec![2]), none()]);
    assert!(!*written.lock());
}

/// An encode profile that shows its rows to a stage is declined for a
/// request with items under the stage `encode-scope`, with an encoder's
/// veto as with none: no scope is opened over the encoders and no key is
/// placed either way. So no mask need be written into an encoder's record.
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

/// An encode request that states a mask of its own is declined under the
/// stage `places`, as its pair's own decision declines it, and no key is
/// placed: the mask names places of one list, and each side's vetoes are
/// stated beside its list. So the request is answered alike at its first
/// decision and at its decode asked again, which is the pair's. What a
/// pair is not narrowed by is answered first: a hint of 0 sheds the same
/// request under its own stage. The same place stated beside the prefill
/// list is passed over, and the request is decided.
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

/// The request's constraints reach each of the three sides: a worker its
/// host excludes steps aside in its own list while another is left, though
/// it reports the shorter queue. The classic router does the same on a
/// pair's two sides for the engines a failed attempt used
/// (`model_gateway/src/routers/common/placement.rs:1492-1493` and
/// `:1568-1569` on main ddd8a44cb). It names no encoder tried
/// (`model_gateway/src/routers/grpc/context.rs:1577-1581`) and places each
/// item with no word of that list
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2324-2338`),
/// so a host that excludes a pair's workers alone reads its answer.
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
