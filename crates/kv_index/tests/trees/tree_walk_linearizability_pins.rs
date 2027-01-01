use super::*;

#[test]
fn oracle_rejects_unreachable_states_post_clear_middles_and_disjoint_holders() {
    let ps = prompts();
    let idx = |name: &str| {
        let i = ps.iter().position(|p| p.text == name).unwrap_or(0);
        assert_eq!(ps[i].text, name);
        i
    };
    let (phi, lam, alpha, eta) = (idx("abcφz"), idx("abcλz"), idx("abcαz"), idx("abcηz"));
    let (abcq, abcdefgh, xy, m) = (idx("abcq"), idx("abcdefgh"), idx("abcdefxy"), idx("m"));
    let empty_id = TenantId::from("empty");
    let v0 = |r: &Run, p, f: &[usize], l: &[usize], n, t: &TenantId, hs: &[&TenantId]| {
        r.validate(
            p,
            f,
            l,
            Floors::ZERO,
            &(n, t.clone(), hs.iter().map(|h| (*h).clone()).collect()),
        )
    };

    let w0 = Writer::from_script(0, vec![Step::MatchAndInsert(phi, 0)], 1, &ps, true);
    let w1 = Writer::from_script(1, vec![Step::Insert(lam, 0)], 1, &ps, true);
    w1.seen_before[1].store(1, SeqCst);
    let hb_run = Run::new(
        TreeKind::Text(StringTree::new()),
        prompts(),
        vec![w0, w1],
        true,
    );
    let (w0_t0, w1_t0) = (&hb_run.writers[0].tenants[0], &hb_run.writers[1].tenants[0]);
    assert!(
        v0(&hb_run, phi, &[0, 0], &[1, 1], 3, w1_t0, &[w1_t0]).is_err(),
        "length 3 must be rejected once writer 0 finished length 5 before writer 1 started"
    );
    hb_run.writers[1].seen_before[1].store(0, SeqCst);
    assert!(
        v0(&hb_run, phi, &[0, 0], &[1, 1], 3, w1_t0, &[w1_t0]).is_ok(),
        "length 3 is reachable when writer 1 could precede writer 0"
    );
    assert!(v0(&hb_run, phi, &[0, 0], &[1, 0], 5, w0_t0, &[w0_t0]).is_ok());
    assert!(
        hb_run
            .validate(
                phi,
                &[0, 0],
                &[1, 0],
                Floors {
                    len: 5,
                    ..Floors::ZERO
                },
                &(0, empty_id.clone(), vec![])
            )
            .is_err(),
        "insert-only backward 5 -> 0 read sequence must be rejected"
    );
    hb_run.record_monotonic(phi, &(5, w0_t0.clone(), vec![w0_t0.clone()]));
    let floors = hb_run.floors(abcdefgh);
    assert_eq!(
        (floors.len, floors.by_tenant[0], floors.by_writer),
        (3, 3, [1, 0])
    );
    assert!(
        hb_run
            .validate(
                abcdefgh,
                &[0, 0],
                &[1, 0],
                floors,
                &(0, empty_id.clone(), vec![])
            )
            .is_err(),
        "shared-prefix floor 3 from abcφz must reject length 0 on abcdefgh"
    );
    assert!(hb_run
        .validate(
            abcdefgh,
            &[0, 0],
            &[1, 0],
            floors,
            &(3, w0_t0.clone(), vec![w0_t0.clone()])
        )
        .is_ok());

    hb_run.writers[1].seen_before[1].store(1, SeqCst);
    assert!(
        v0(&hb_run, lam, &[1, 0], &[1, 1], 3, w0_t0, &[w0_t0, w1_t0]).is_ok(),
        "mid-insert attach of w1:t0 on shared prefix abc is valid while w1 step 1 is in-flight"
    );
    for make_tree in [
        || TreeKind::Text(StringTree::new()),
        || TreeKind::Token(TokenTree::new()),
    ] {
        let w0_two = Writer::from_script(
            0,
            vec![Step::Insert(abcq, 0), Step::Insert(lam, 1)],
            1,
            &ps,
            true,
        );
        let w1_late = Writer::from_script(1, vec![Step::Insert(lam, 0)], 1, &ps, true);
        w1_late.seen_before[1].store(2, SeqCst);
        let late_run = Run::new(make_tree(), prompts(), vec![w0_two, w1_late], true);
        let (lw0_t0, lw1_t0) = (
            &late_run.writers[0].tenants[0],
            &late_run.writers[1].tenants[0],
        );
        assert!(
            v0(&late_run, lam, &[1, 0], &[2, 1], 3, lw0_t0, &[lw0_t0, lw1_t0]).is_err(),
            "decoupled length 3 + w1:t0 must be rejected when w1 began only after w0 reached length 5"
        );
    }

    let f0 = Writer::from_script(0, vec![Step::MatchAndInsert(alpha, 0)], 1, &ps, true);
    let f1 = Writer::from_script(1, vec![Step::MatchAndInsert(abcdefgh, 1)], 1, &ps, true);
    let fused_run = Run::new(
        TreeKind::Text(StringTree::new()),
        prompts(),
        vec![f0, f1],
        true,
    );
    let (f0_t0, f1_t1) = (
        &fused_run.writers[0].tenants[0],
        &fused_run.writers[1].tenants[1],
    );
    let last0 = fused_run.steps(|w| &w.begun);
    fused_run.writers[0].begun.store(1, SeqCst);
    let last1 = fused_run.steps(|w| &w.begun);
    fused_run.writers[1].begun.store(1, SeqCst);
    assert!(
        v0(&fused_run, alpha, &[0, 0], &last0, 3, f1_t1, &[f1_t1]).is_err(),
        "first fused writer to enter select sees peer begun=0 and cannot observe peer insert"
    );
    assert!(
        v0(&fused_run, abcdefgh, &[0, 0], &last1, 3, f0_t0, &[f0_t0]).is_ok(),
        "second fused writer may observe first writer after first published begun=1"
    );

    for make_tree in [
        || TreeKind::Text(StringTree::new()),
        || TreeKind::Token(TokenTree::new()),
    ] {
        let seq_writer = Writer::from_script(
            0,
            vec![Step::MatchAndInsert(phi, 1), Step::Insert(phi, 0)],
            1,
            &ps,
            false,
        );
        let seq_run = Run::new(make_tree(), prompts(), vec![seq_writer], true);
        let (st0, st1) = (
            &seq_run.writers[0].tenants[0],
            &seq_run.writers[0].tenants[1],
        );
        assert!(
            v0(&seq_run, phi, &[0], &[2], 5, st0, &[st0]).is_err(),
            "insert-only hit naming later holder t0 without already-committed t1 must be rejected"
        );
        assert!(v0(&seq_run, phi, &[0], &[2], 5, st0, &[st1, st0]).is_ok());
    }

    let clear_writer = Writer::from_script(
        0,
        vec![
            Step::Insert(xy, 0),
            Step::Remove(0),
            Step::Clear,
            Step::MatchAndInsert(xy, 1),
        ],
        1,
        &ps,
        false,
    );
    let clear_run = Run::new(
        TreeKind::Text(StringTree::new()),
        prompts(),
        vec![clear_writer],
        false,
    );
    let t1 = &clear_run.writers[0].tenants[1];
    assert!(
        v0(&clear_run, xy, &[3], &[4], 4, t1, &[t1]).is_err(),
        "post-Clear single-leaf insert must reject intermediate length 4"
    );
    assert!(v0(&clear_run, xy, &[3], &[4], 8, t1, &[t1]).is_ok());

    for make_tree in [
        || TreeKind::Text(StringTree::new()),
        || TreeKind::Token(TokenTree::new()),
    ] {
        let dw = Writer::from_script(
            0,
            vec![Step::Insert(abcq, 0), Step::Clear, Step::Insert(lam, 1)],
            1,
            &ps,
            false,
        );
        let dr = Run::new(make_tree(), prompts(), vec![dw], false);
        let dec_t1 = &dr.writers[0].tenants[1];
        assert!(
            v0(&dr, lam, &[1], &[3], 3, dec_t1, &[dec_t1]).is_err(),
            "pre-Clear length 3 must never pair with post-Clear length-5 holder"
        );
        let jw = Writer::from_script(
            0,
            vec![Step::Insert(eta, 0), Step::Clear, Step::Insert(eta, 1)],
            1,
            &ps,
            false,
        );
        let jr = Run::new(make_tree(), prompts(), vec![jw], false);
        let (dt0, dt1) = (&jr.writers[0].tenants[0], &jr.writers[0].tenants[1]);
        assert!(
            v0(&jr, eta, &[1], &[3], 5, dt0, &[dt0, dt1]).is_err(),
            "holders from opposite sides of Clear must never validate together"
        );
        assert!(
            v0(&jr, eta, &[1], &[1], 5, dt1, &[dt0]).is_err(),
            "named tenant missing from matched_tenants must be rejected"
        );
        assert!(
            v0(&jr, eta, &[1], &[1], 5, dt0, &[dt0, dt0]).is_err(),
            "duplicate holders in matched_tenants must be rejected"
        );
    }

    let empty_run = Run::new(
        TreeKind::Text(StringTree::new()),
        prompts(),
        vec![Writer::from_script(
            0,
            vec![Step::Insert(eta, 0)],
            1,
            &ps,
            false,
        )],
        false,
    );
    let (dt0, dt1) = (
        &empty_run.writers[0].tenants[0],
        &empty_run.writers[0].tenants[1],
    );
    assert!(
        v0(&empty_run, eta, &[0], &[0], 0, dt0, &[]).is_err(),
        "StringTree miss on empty root must reject uninserted tenant"
    );
    assert!(v0(&empty_run, eta, &[0], &[0], 0, &empty_id, &[]).is_ok());

    let root_run = Run::new(
        TreeKind::Text(StringTree::new()),
        prompts(),
        vec![Writer::from_script(
            0,
            vec![Step::Insert(m, 0)],
            1,
            &ps,
            false,
        )],
        false,
    );
    assert!(
        v0(&root_run, eta, &[1], &[1], 0, dt0, &[]).is_ok(),
        "StringTree miss may name a tenant present on root from an unrelated prompt"
    );
    assert!(
        v0(&root_run, eta, &[1], &[1], 0, dt1, &[]).is_err(),
        "StringTree miss must reject a tenant absent from root"
    );
    assert!(
        v0(&root_run, eta, &[1], &[1], 0, &empty_id, &[]).is_err(),
        "StringTree miss must reject \"empty\" when root cannot be empty"
    );
    assert!(v0(&root_run, eta, &[0], &[1], 0, &empty_id, &[]).is_ok());

    let token_writer = Writer::from_script(0, vec![Step::Insert(eta, 0)], 1, &ps, false);
    let token_run = Run::new(
        TreeKind::Token(TokenTree::new()),
        ps,
        vec![token_writer],
        true,
    );
    assert!(
        v0(&token_run, eta, &[0], &[0], 0, dt0, &[]).is_err(),
        "TokenTree miss with non-empty tenant must be rejected"
    );
    assert!(v0(&token_run, eta, &[0], &[0], 0, &empty_id, &[]).is_ok());
}

#[test]
fn oracle_pins_token_split_monotonic_holders_and_clear_completeness() {
    let ps = prompts();
    let idx = |name: &str| {
        let i = ps.iter().position(|p| p.text == name).unwrap_or(0);
        assert_eq!(ps[i].text, name);
        i
    };
    let (abcq, abcdefgh, abcdefghijkl) = (idx("abcq"), idx("abcdefgh"), idx("abcdefghijkl"));
    let (abcdq, abcdefxy, abz) = (idx("abcdq"), idx("abcdefxy"), idx("abz"));
    let (alpha, phi, sigma, lam, m) = (
        idx("abcαz"),
        idx("abcφz"),
        idx("abcσz"),
        idx("abcλz"),
        idx("m"),
    );
    let empty = TenantId::from("empty");
    let both_trees: [fn() -> TreeKind; 2] = [
        || TreeKind::Text(StringTree::new()),
        || TreeKind::Token(TokenTree::new()),
    ];
    let val =
        |run: &Run, p, first: &[usize], last: &[usize], len, t: &TenantId, hs: &[&TenantId]| {
            run.validate(
                p,
                first,
                last,
                Floors::ZERO,
                &(len, t.clone(), hs.iter().map(|h| (*h).clone()).collect()),
            )
        };
    let one_w = |make: fn() -> TreeKind, script, mono| {
        let w = Writer::from_script(0, script, 1, &ps, false);
        Run::new(make(), prompts(), vec![w], mono)
    };
    let two_w = |make: fn() -> TreeKind, s0, s1, seen0: &[usize], seen1: &[usize], mono| {
        let w0 = Writer::from_script(0, s0, 1, &ps, true);
        let w1 = Writer::from_script(1, s1, 1, &ps, true);
        for (i, &v) in seen0.iter().enumerate() {
            w0.seen_before[i + 1].store(v, SeqCst);
        }
        for (i, &v) in seen1.iter().enumerate() {
            w1.seen_before[i + 1].store(v, SeqCst);
        }
        Run::new(make(), prompts(), vec![w0, w1], mono)
    };

    // TokenTree concurrent split partial-match: `[0, 1]..=[2, 1]` accepts
    // `(3, w1:t0, [w1:t0, w0:t1])`, while `[1, 1]..=[1, 1]` rejects omitting `w0:t0`.
    let split = two_w(
        both_trees[1],
        vec![Step::Insert(abcdefgh, 0), Step::Insert(abcdefghijkl, 1)],
        vec![Step::Insert(abcdefghijkl, 0)],
        &[1, 1],
        &[],
        true,
    );
    let (sw0_t1, sw1_t0) = (&split.writers[0].tenants[1], &split.writers[1].tenants[0]);
    assert!(
        val(&split, abcq, &[0, 1], &[2, 1], 3, sw1_t0, &[sw1_t0, sw0_t1]).is_ok(),
        "TokenTree concurrent split partial-match must allow [w1:t0, w0:t1] over [0, 1]..=[2, 1]"
    );
    assert!(
        val(&split, abcq, &[1, 1], &[1, 1], 3, sw1_t0, &[sw1_t0]).is_err(),
        "TokenTree must reject omitting committed holder w0:t0 at [1, 1]..=[1, 1]"
    );

    // Per-tenant monotonic lower bounds: `(3, [t1, t0]) -> (3, [t1])` fails on both trees.
    for make in both_trees {
        let mono = two_w(
            make,
            vec![Step::Insert(abcq, 1), Step::Insert(abcdefgh, 0)],
            vec![Step::Insert(m, 0)],
            &[],
            &[],
            true,
        );
        let (mt0, mt1) = (&mono.writers[0].tenants[0], &mono.writers[0].tenants[1]);
        let first_hit = (3, mt1.clone(), vec![mt1.clone(), mt0.clone()]);
        assert!(mono
            .validate(sigma, &[1, 0], &[2, 0], Floors::ZERO, &first_hit)
            .is_ok());
        mono.record_monotonic(sigma, &first_hit);
        let m_floors = mono.floors(sigma);
        assert_eq!((m_floors.len, m_floors.by_tenant), (3, [3, 3, 0, 0]));
        assert!(
            mono.validate(
                sigma,
                &[1, 0],
                &[2, 0],
                m_floors,
                &(3, mt1.clone(), vec![mt1.clone()])
            )
            .is_err(),
            "monotonic insert-only read dropping previously observed holder t0 must fail"
        );
        assert!(mono
            .validate(sigma, &[1, 0], &[2, 0], m_floors, &first_hit)
            .is_ok());

        // Immediate publication after lookup: reader 2 starting after reader 1 returns must see
        // reader 1's bound and reject an empty miss over the same write window.
        let r_run = one_w(make, vec![Step::Insert(phi, 0)], true);
        let rt0 = &r_run.writers[0].tenants[0];
        let r1_floors = r_run.floors(phi);
        let r1_hit = (5, rt0.clone(), vec![rt0.clone()]);
        r_run.record_monotonic(phi, &r1_hit);
        let r2_floors = r_run.floors(phi);
        assert!(
            r_run
                .validate(phi, &[0], &[1], r2_floors, &(0, empty.clone(), vec![]))
                .is_err(),
            "reader starting after a completed positive read must reject an empty miss over [0]..=[1]"
        );
        assert!(r_run.validate(phi, &[0], &[1], r1_floors, &r1_hit).is_ok());

        // Writer step-progress propagation: observing writer 1's unique leaf while both done
        // counters are 0 prevents a later read on another prompt from selecting w1=0, w0=1.
        let prog = two_w(
            make,
            vec![Step::Insert(abcq, 0)],
            vec![Step::Insert(abcdefgh, 0)],
            &[],
            &[],
            true,
        );
        let (pw0_t0, pw1_t0) = (&prog.writers[0].tenants[0], &prog.writers[1].tenants[0]);
        let leaf_hit = (8, pw1_t0.clone(), vec![pw1_t0.clone()]);
        assert!(prog
            .validate(abcdefgh, &[0, 0], &[1, 1], Floors::ZERO, &leaf_hit)
            .is_ok());
        prog.record_monotonic(abcdefgh, &leaf_hit);
        let p_floors = prog.floors(abcdefxy);
        assert_eq!(p_floors.by_writer, [0, 1]);
        assert!(
            prog.validate(
                abcdefxy,
                &[0, 0],
                &[1, 1],
                p_floors,
                &(3, pw0_t0.clone(), vec![pw0_t0.clone()])
            )
            .is_err(),
            "later read must not pick w1=0, w0=1 after a completed read observed w1's leaf"
        );
        assert!(prog
            .validate(
                abcdefxy,
                &[0, 0],
                &[1, 1],
                p_floors,
                &(6, pw1_t0.clone(), vec![pw1_t0.clone()])
            )
            .is_ok());

        // Zero-LCP cross-prompt step floor: reading `m` leaves `len == 0` and `by_tenant == [0; 4]`
        // on `abcq`, so rejecting `(2, w0:t0, [w0:t0])` relies strictly on `by_writer == [0, 2]`.
        let zero_lcp = two_w(
            make,
            vec![Step::Insert(abz, 0)],
            vec![Step::Insert(abcq, 0), Step::Insert(m, 0)],
            &[],
            &[],
            true,
        );
        let (zl_w0, zl_w1) = (
            &zero_lcp.writers[0].tenants[0],
            &zero_lcp.writers[1].tenants[0],
        );
        let m_hit = (1, zl_w1.clone(), vec![zl_w1.clone()]);
        assert!(zero_lcp
            .validate(m, &[0, 0], &[1, 2], Floors::ZERO, &m_hit)
            .is_ok());
        zero_lcp.record_monotonic(m, &m_hit);
        let zl_floors = zero_lcp.floors(abcq);
        assert_eq!(
            (zl_floors.len, zl_floors.by_tenant, zl_floors.by_writer),
            (0, [0; 4], [0, 2])
        );
        assert!(
            zero_lcp
                .validate(
                    abcq,
                    &[0, 0],
                    &[1, 2],
                    zl_floors,
                    &(2, zl_w0.clone(), vec![zl_w0.clone()])
                )
                .is_err(),
            "zero-LCP step floor must exclude w1=0 and reject w0's length-2 prefix on abcq"
        );
        assert!(zero_lcp
            .validate(
                abcq,
                &[0, 0],
                &[1, 2],
                zl_floors,
                &(4, zl_w1.clone(), vec![zl_w1.clone()])
            )
            .is_ok());

        // Peer progress recorded into `seen_before` includes `min_step` even while `done == 0`.
        let peer_prog = two_w(
            make,
            vec![Step::Insert(abcdefgh, 0)],
            vec![Step::Insert(abcq, 0)],
            &[],
            &[],
            true,
        );
        let (pp_w0, pp_w1) = (
            &peer_prog.writers[0].tenants[0],
            &peer_prog.writers[1].tenants[0],
        );
        peer_prog.record_monotonic(abcdefgh, &(8, pp_w0.clone(), vec![pp_w0.clone()]));
        assert_eq!(peer_prog.writers[0].done.load(SeqCst), 0);
        assert_eq!(peer_prog.peer_progress(0), 1);
        peer_prog.writers[1].seen_before[1].store(peer_prog.peer_progress(0), SeqCst);
        assert!(
            val(&peer_prog, abcdefxy, &[0, 0], &[1, 1], 3, pp_w1, &[pp_w1]).is_err(),
            "seen_before informed by min_step must exclude w0=0 and reject w1's shorter prefix"
        );
        assert!(val(&peer_prog, abcdefxy, &[0, 0], &[1, 1], 6, pp_w0, &[pp_w0]).is_ok());

        // Overlapping monotonic reads at the same matched prefix cannot observe mutually exclusive
        // holder masks; StringTree also rejects incomparable overlapping masks at the same prefix.
        let cmp_run = two_w(
            make,
            vec![Step::Insert(abcq, 0), Step::Insert(abcdefgh, 1)],
            vec![Step::Insert(abcdefghijkl, 0)],
            &[],
            &[],
            true,
        );
        let (c_w0_t0, c_w0_t1, c_w1_t0) = (
            &cmp_run.writers[0].tenants[0],
            &cmp_run.writers[0].tenants[1],
            &cmp_run.writers[1].tenants[0],
        );
        let r1 = (3, c_w0_t0.clone(), vec![c_w0_t0.clone()]);
        cmp_run.record_monotonic(phi, &r1);
        assert!(cmp_run
            .validate(phi, &[0, 0], &[1, 1], Floors::ZERO, &r1)
            .is_ok());
        assert!(
            cmp_run
                .validate(
                    lam,
                    &[0, 0],
                    &[1, 1],
                    Floors::ZERO,
                    &(3, c_w1_t0.clone(), vec![c_w1_t0.clone()])
                )
                .is_err(),
            "overlapping monotonic reads at the same matched prefix must reject disjoint holder masks"
        );
        let overlap_run = two_w(
            make,
            vec![Step::Insert(abcdefgh, 0), Step::Insert(abcdefghijkl, 1)],
            vec![Step::Insert(abcdefghijkl, 0)],
            &[1, 1],
            &[],
            true,
        );
        let (o_w0_t0, o_w0_t1, o_w1_t0) = (
            &overlap_run.writers[0].tenants[0],
            &overlap_run.writers[0].tenants[1],
            &overlap_run.writers[1].tenants[0],
        );
        let oa = (3, o_w1_t0.clone(), vec![o_w1_t0.clone(), o_w0_t0.clone()]);
        overlap_run.record_monotonic(abcq, &oa);
        let ob = (3, o_w1_t0.clone(), vec![o_w1_t0.clone(), o_w0_t1.clone()]);
        let ob_res = overlap_run.validate(abcq, &[0, 1], &[2, 1], Floors::ZERO, &ob);
        if matches!(overlap_run.tree, TreeKind::Text(_)) {
            assert!(
                ob_res.is_err(),
                "StringTree must reject incomparable overlapping holder masks at the same prefix"
            );
            // Unmasked StringTree comparability pin: both masks are individually valid single
            // states ([2, 0] and [1, 1]) and overlap on w0:t0, yet are incomparable together.
            let st_cmp = two_w(
                make,
                vec![Step::Insert(abcdefgh, 0), Step::Insert(abcq, 1)],
                vec![Step::Insert(lam, 0)],
                &[],
                &[],
                true,
            );
            let (sc_w0_t0, sc_w0_t1, sc_w1_t0) = (
                &st_cmp.writers[0].tenants[0],
                &st_cmp.writers[0].tenants[1],
                &st_cmp.writers[1].tenants[0],
            );
            let sc_a = (
                3,
                sc_w0_t0.clone(),
                vec![sc_w0_t0.clone(), sc_w0_t1.clone()],
            );
            let sc_b = (
                3,
                sc_w0_t0.clone(),
                vec![sc_w0_t0.clone(), sc_w1_t0.clone()],
            );
            assert!(st_cmp
                .validate(phi, &[1, 0], &[2, 1], Floors::ZERO, &sc_b)
                .is_ok());
            st_cmp.record_monotonic(phi, &sc_a);
            assert!(st_cmp
                .validate(phi, &[1, 0], &[2, 1], Floors::ZERO, &sc_a)
                .is_ok());
            assert!(
                st_cmp
                    .validate(phi, &[1, 0], &[2, 1], Floors::ZERO, &sc_b)
                    .is_err(),
                "StringTree must reject individually valid incomparable overlapping masks at the same prefix"
            );
        } else {
            assert!(
                ob_res.is_ok(),
                "TokenTree concurrent partial-match split may observe overlapping incomparable masks: {ob_res:?}"
            );
            // TokenTree overall holder intersection: three reads with pairwise overlap
            // (0b0101, 0b1001, 0b1100) have empty triple intersection and must fail.
            let triple_run = two_w(
                make,
                vec![Step::Insert(abcdefghijkl, 0)],
                vec![Step::Insert(abcdefgh, 0), Step::Insert(abcdefghijkl, 1)],
                &[],
                &[],
                true,
            );
            let (tr_w0_t0, tr_w1_t0, tr_w1_t1) = (
                &triple_run.writers[0].tenants[0],
                &triple_run.writers[1].tenants[0],
                &triple_run.writers[1].tenants[1],
            );
            let tr_a = (
                3,
                tr_w0_t0.clone(),
                vec![tr_w0_t0.clone(), tr_w1_t0.clone()],
            );
            let tr_b = (
                3,
                tr_w0_t0.clone(),
                vec![tr_w0_t0.clone(), tr_w1_t1.clone()],
            );
            let tr_c = (
                3,
                tr_w1_t0.clone(),
                vec![tr_w1_t0.clone(), tr_w1_t1.clone()],
            );
            assert!(triple_run
                .validate(abcq, &[0, 0], &[1, 2], Floors::ZERO, &tr_c)
                .is_ok());
            triple_run.record_monotonic(abcq, &tr_a);
            assert!(triple_run
                .validate(abcq, &[0, 0], &[1, 2], Floors::ZERO, &tr_a)
                .is_ok());
            triple_run.record_monotonic(abcq, &tr_b);
            assert!(triple_run
                .validate(abcq, &[0, 0], &[1, 2], Floors::ZERO, &tr_b)
                .is_ok());
            assert!(
                triple_run
                    .validate(abcq, &[0, 0], &[1, 2], Floors::ZERO, &tr_c)
                    .is_err(),
                "TokenTree must reject three monotonic reads with empty overall holder intersection"
            );
        }
        let _ = (c_w0_t1, o_w0_t0);
    }

    // Per-tenant removal relaxation, attainable eviction boundaries, Clear-only completeness,
    // and TokenTree FullMatch vs PartialMatch edge-endpoint pins (both trees).
    for make in both_trees {
        let cc = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Clear,
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
            ],
            false,
        );
        let (t0, t1) = (&cc.writers[0].tenants[0], &cc.writers[0].tenants[1]);
        assert!(
            val(&cc, lam, &[1], &[4], 3, t1, &[t0, t1]).is_err(),
            "pre-Clear length 3 must not pair with post-Clear holder set [t0, t1]"
        );

        let res = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Remove(0),
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
            ],
            false,
        );
        let (rt0, rt1) = (&res.writers[0].tenants[0], &res.writers[0].tenants[1]);
        assert!(
            val(&res, lam, &[2], &[4], 5, rt1, &[rt1]).is_err(),
            "insert-over-residue window without removal must reject omitting committed holder t0"
        );
        assert!(val(&res, lam, &[2], &[4], 5, rt1, &[rt0, rt1]).is_ok());
        if matches!(res.tree, TreeKind::Text(_)) {
            assert!(
                val(&res, lam, &[2], &[4], 3, rt0, &[rt0, rt1]).is_err(),
                "StringTree insert-over-residue must not accept length 3 via a best=5 state"
            );
        }

        // Per-tenant removal mask: evicting w0:t0 must not excuse omitting untouched w1:t0.
        let part_rem = two_w(
            make,
            vec![Step::Insert(lam, 0), Step::Remove(0)],
            vec![Step::Insert(lam, 0)],
            &[],
            &[],
            false,
        );
        let (pr_w0, pr_w1) = (
            &part_rem.writers[0].tenants[0],
            &part_rem.writers[1].tenants[0],
        );
        assert!(
            val(&part_rem, lam, &[1, 1], &[2, 1], 5, pr_w0, &[pr_w0]).is_err(),
            "removal of w0:t0 must not allow omitting untouched holder w1:t0"
        );
        assert!(val(&part_rem, lam, &[1, 1], &[2, 1], 5, pr_w1, &[pr_w1]).is_ok());
        assert!(val(&part_rem, lam, &[1, 1], &[2, 1], 5, pr_w0, &[pr_w0, pr_w1]).is_ok());

        // Unmasked per-tenant removal pin (`always_mask == 0`): w0 removes w0:t0 while w1 commits
        // w1:t0 before w1:t1, so omitting untouched w1:t0 must fail even when always_mask is 0.
        let unmasked_rem = two_w(
            make,
            vec![Step::Insert(lam, 0), Step::Remove(0)],
            vec![Step::Insert(lam, 0), Step::Insert(lam, 1)],
            &[],
            &[],
            false,
        );
        let (ur_w0, ur_w1_t0, ur_w1_t1) = (
            &unmasked_rem.writers[0].tenants[0],
            &unmasked_rem.writers[1].tenants[0],
            &unmasked_rem.writers[1].tenants[1],
        );
        assert!(
            val(
                &unmasked_rem,
                lam,
                &[1, 0],
                &[2, 2],
                5,
                ur_w1_t1,
                &[ur_w1_t1]
            )
            .is_err(),
            "omitting untouched committed w1:t0 must fail even when always_mask is 0"
        );
        assert!(
            val(&unmasked_rem, lam, &[1, 0], &[2, 2], 5, ur_w0, &[ur_w0, ur_w1_t1]).is_err(),
            "ordered-pair validation must reject omitting untouched committed w1:t0 during w0:t0 removal"
        );
        assert!(val(
            &unmasked_rem,
            lam,
            &[1, 0],
            &[2, 2],
            5,
            ur_w1_t1,
            &[ur_w1_t0, ur_w1_t1]
        )
        .is_ok());

        // Post-reinsertion completeness: an earlier eviction of t0 at step 2 must not exempt
        // reinserted t0 at step 3 when a post-reinsertion state justifies t1 at step 4.
        let reinsert = one_w(
            make,
            vec![
                Step::Insert(lam, 0),
                Step::Evict(0),
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
            ],
            false,
        );
        let (ri_t0, ri_t1) = (
            &reinsert.writers[0].tenants[0],
            &reinsert.writers[0].tenants[1],
        );
        assert!(
            val(&reinsert, lam, &[1], &[4], 5, ri_t1, &[ri_t1]).is_err(),
            "earlier eviction of t0 must not excuse omitting t0 after step 3 reinserted it"
        );
        assert!(val(&reinsert, lam, &[1], &[4], 5, ri_t1, &[ri_t0, ri_t1]).is_ok());

        // Sibling eviction must not relax maximum length when an untouched holder keeps a longer
        // match; both pins include a best <= 3 state so the shortest..=longest range check passes
        // (`seen0 = [0, 1]` excludes `(2, 0)` so w1 does not insert over w0's removal residue).
        let sibling_ev = two_w(
            make,
            vec![Step::Insert(abcq, 0), Step::Remove(0)],
            vec![Step::Insert(lam, 0), Step::Insert(lam, 1)],
            &[0, 1],
            &[],
            false,
        );
        let (se_w1_t0, se_w1_t1) = (
            &sibling_ev.writers[1].tenants[0],
            &sibling_ev.writers[1].tenants[1],
        );
        assert!(
            val(
                &sibling_ev,
                lam,
                &[1, 0],
                &[2, 2],
                3,
                se_w1_t1,
                &[se_w1_t0, se_w1_t1]
            )
            .is_err(),
            "evicting sibling w0:t0 must not justify shortening untouched w1's length-5 match to 3"
        );
        assert!(val(
            &sibling_ev,
            lam,
            &[1, 0],
            &[2, 2],
            5,
            se_w1_t1,
            &[se_w1_t0, se_w1_t1]
        )
        .is_ok());

        let one_w_sib = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(lam, 1),
                Step::Evict(0),
                Step::Clear,
            ],
            false,
        );
        let ows_t1 = &one_w_sib.writers[0].tenants[1];
        assert!(
            val(&one_w_sib, lam, &[2], &[4], 3, ows_t1, &[ows_t1]).is_err(),
            "single-writer eviction of sibling t0 must not shorten intact length-5 branch of t1 to 3"
        );
        assert!(val(&one_w_sib, lam, &[2], &[4], 5, ows_t1, &[ows_t1]).is_ok());

        // In-flight removal scoping: removals across Clear, later sequential steps, or
        // seen_before-ordered peer steps must not exempt earlier completeness or max-length checks.
        let xclear_comp = one_w(
            make,
            vec![
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
                Step::Clear,
                Step::Insert(m, 0),
                Step::Remove(0),
            ],
            false,
        );
        let xcc_t1 = &xclear_comp.writers[0].tenants[1];
        assert!(
            val(&xclear_comp, lam, &[2], &[5], 5, xcc_t1, &[xcc_t1]).is_err(),
            "post-Clear removal of t0 must not excuse omitting t0 from pre-Clear state"
        );

        let seq_comp = one_w(
            make,
            vec![
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
                Step::Remove(1),
                Step::Remove(0),
            ],
            false,
        );
        let sc_t1 = &seq_comp.writers[0].tenants[1];
        assert!(
            val(&seq_comp, lam, &[2], &[4], 5, sc_t1, &[sc_t1]).is_err(),
            "later Remove(0) after Remove(1) completes must not excuse omitting t0 while t1 is live"
        );

        let hb_rem = two_w(
            make,
            vec![Step::Insert(lam, 0), Step::Remove(0)],
            vec![Step::Insert(lam, 0), Step::Remove(0)],
            &[],
            &[0, 2],
            false,
        );
        let hb_w0 = &hb_rem.writers[0].tenants[0];
        assert!(
            val(&hb_rem, lam, &[1, 1], &[2, 2], 5, hb_w0, &[hb_w0]).is_err(),
            "peer removal ordered after w0's removal by seen_before must not excuse omitting w1:t0"
        );

        let hb_drop = two_w(
            make,
            vec![Step::Insert(abcq, 0), Step::Remove(0)],
            vec![Step::Insert(lam, 0), Step::Remove(0)],
            &[],
            &[0, 2],
            false,
        );
        let (hd_w0, hd_w1) = (
            &hb_drop.writers[0].tenants[0],
            &hb_drop.writers[1].tenants[0],
        );
        assert!(
            val(&hb_drop, lam, &[1, 1], &[2, 2], 3, hd_w0, &[hd_w0, hd_w1]).is_err(),
            "seen_before-ordered peer removal must not relax max length while w0:t0 is still live"
        );

        let xclear_drop = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(lam, 1),
                Step::Clear,
                Step::Insert(m, 1),
                Step::Remove(1),
            ],
            false,
        );
        let (xd_t0, xd_t1) = (
            &xclear_drop.writers[0].tenants[0],
            &xclear_drop.writers[0].tenants[1],
        );
        assert!(
            val(&xclear_drop, lam, &[2], &[5], 3, xd_t0, &[xd_t0, xd_t1]).is_err(),
            "post-Clear removal of t1 must not relax pre-Clear max length"
        );

        let seq_drop = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(lam, 1),
                Step::Remove(0),
                Step::Remove(1),
            ],
            false,
        );
        let (sd_t0, sd_t1) = (
            &seq_drop.writers[0].tenants[0],
            &seq_drop.writers[0].tenants[1],
        );
        assert!(
            val(&seq_drop, lam, &[2], &[4], 3, sd_t0, &[sd_t0, sd_t1]).is_err(),
            "sequential Remove(1) after Remove(0) must not relax max length while t0 is still live"
        );

        let pre_clear_drop = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
                Step::Remove(0),
                Step::Clear,
            ],
            false,
        );
        let (pc_t0, pc_t1) = (
            &pre_clear_drop.writers[0].tenants[0],
            &pre_clear_drop.writers[0].tenants[1],
        );
        assert!(
            val(&pre_clear_drop, lam, &[2], &[5], 3, pc_t0, &[pc_t0, pc_t1]).is_err(),
            "later Remove(0) must not relax max length at step 2 when step 3 inserts t1 on lam"
        );

        // TokenTree removal-raced partial-match split soundness pin: w0's tenant at the split
        // edge is removed while w1:t1 attaches to the truncated child, returning [w1:t1].
        if matches!(make(), TreeKind::Token(_)) {
            let raced_split = two_w(
                make,
                vec![Step::Insert(abcdefgh, 0), Step::Remove(0)],
                vec![Step::Insert(lam, 0), Step::Insert(abcdefgh, 1)],
                &[],
                &[],
                false,
            );
            let rs_w1_t1 = &raced_split.writers[1].tenants[1];
            assert!(
                val(&raced_split, lam, &[1, 0], &[2, 2], 3, rs_w1_t1, &[rs_w1_t1]).is_ok(),
                "TokenTree removal-raced partial-match split returning [w1:t1] at length 3 must be accepted"
            );

            let raced_reinsert = two_w(
                make,
                vec![Step::Insert(abcdefgh, 0), Step::Remove(0)],
                vec![
                    Step::Insert(lam, 0),
                    Step::Remove(0),
                    Step::Insert(lam, 0),
                    Step::Insert(abcdefgh, 1),
                ],
                &[],
                &[],
                false,
            );
            let rr_w1_t1 = &raced_reinsert.writers[1].tenants[1];
            assert!(
                val(
                    &raced_reinsert,
                    lam,
                    &[1, 0],
                    &[2, 4],
                    3,
                    rr_w1_t1,
                    &[rr_w1_t1]
                )
                .is_ok(),
                "TokenTree removal-raced partial-match split across reinsertion must be accepted"
            );

            // Positive node-survival handoffs: single-writer non-empty overlap and two-writer
            // concurrent insert (`seen_before[2] == 1 < 2`) both keep the truncated node alive.
            let one_w_handoff = one_w(
                make,
                vec![
                    Step::Insert(abcdefgh, 0),
                    Step::Insert(lam, 1),
                    Step::Insert(abcdefgh, 1),
                    Step::Remove(0),
                ],
                false,
            );
            let owh_t1 = &one_w_handoff.writers[0].tenants[1];
            assert!(
                val(&one_w_handoff, lam, &[1], &[4], 3, owh_t1, &[owh_t1]).is_ok(),
                "single-writer non-empty handoff to t1 before Remove(0) must be accepted"
            );

            let conc_handoff = two_w(
                make,
                vec![Step::Insert(abcdefgh, 0), Step::Remove(0)],
                vec![Step::Insert(lam, 0), Step::Insert(abcdefgh, 1)],
                &[],
                &[0, 1],
                false,
            );
            let ch_w1_t1 = &conc_handoff.writers[1].tenants[1];
            assert!(
                val(
                    &conc_handoff,
                    lam,
                    &[1, 0],
                    &[2, 2],
                    3,
                    ch_w1_t1,
                    &[ch_w1_t1]
                )
                .is_ok(),
                "concurrent peer handoff with seen_before[2] < 2 must keep the split node alive"
            );

            // Negative node-survival pins: detached cuts via seen_before, sequential Remove(0),
            // EvictAll, and EvictIdle(u64::MAX) prevent a later insert from reusing the old node.
            let detached_hb = two_w(
                make,
                vec![Step::Insert(abcdefgh, 0), Step::Remove(0)],
                vec![Step::Insert(lam, 0), Step::Insert(abcdefgh, 1)],
                &[],
                &[0, 2],
                false,
            );
            let dhb_w1_t1 = &detached_hb.writers[1].tenants[1];
            assert!(
                val(&detached_hb, lam, &[1, 0], &[2, 2], 3, dhb_w1_t1, &[dhb_w1_t1]).is_err(),
                "peer insert starting strictly after Remove(0) cannot reuse the detached split node"
            );

            let detached_seq1 = one_w(
                make,
                vec![
                    Step::Insert(abcdefgh, 0),
                    Step::Remove(0),
                    Step::Insert(abcq, 0),
                    Step::Insert(lam, 1),
                    Step::Insert(abcdefgh, 1),
                ],
                false,
            );
            let ds1_t1 = &detached_seq1.writers[0].tenants[1];
            assert!(
                val(&detached_seq1, lam, &[1], &[5], 3, ds1_t1, &[ds1_t1]).is_err(),
                "single-writer Remove(0) empty barrier must block pairing step 1 with step 4"
            );

            let detached_seq2 = two_w(
                make,
                vec![
                    Step::Insert(abcdefgh, 0),
                    Step::Remove(0),
                    Step::Insert(abcq, 0),
                ],
                vec![Step::Insert(lam, 1), Step::Insert(abcdefgh, 1)],
                &[],
                &[3, 3],
                false,
            );
            let ds2_w1_t1 = &detached_seq2.writers[1].tenants[1];
            assert!(
                val(&detached_seq2, lam, &[1, 0], &[3, 2], 3, ds2_w1_t1, &[ds2_w1_t1]).is_err(),
                "two-writer Remove(0) empty barrier before peer starts must block pairing [1, 0] with [3, 1]"
            );

            let wipe_all = one_w(
                make,
                vec![
                    Step::Insert(abcq, 0),
                    Step::Insert(alpha, 0),
                    Step::EvictAll,
                    Step::Insert(lam, 1),
                ],
                false,
            );
            let wa_t1 = &wipe_all.writers[0].tenants[1];
            assert!(
                val(&wipe_all, lam, &[2], &[4], 3, wa_t1, &[wa_t1]).is_err(),
                "EvictAll empties and detaches the depth-3 node before step 4 inserts lam"
            );

            let wipe_idle = one_w(
                make,
                vec![
                    Step::Insert(abcq, 0),
                    Step::Insert(alpha, 0),
                    Step::EvictIdle(u64::MAX),
                    Step::Insert(lam, 1),
                    Step::Insert(abcdefgh, 1),
                ],
                false,
            );
            let wi_t1 = &wipe_idle.writers[0].tenants[1];
            assert!(
                val(&wipe_idle, lam, &[2], &[5], 3, wi_t1, &[wi_t1]).is_err(),
                "EvictIdle(u64::MAX) empties and detaches the depth-3 node before step 4 inserts lam"
            );
        }

        // Attainable eviction boundaries: unsplit length-5 leaf allows only 0 or 5, never 3 or 4;
        // split branch {abcq, lam} allows 0, 3, or 5, never 4.
        let unsplit = one_w(make, vec![Step::Insert(lam, 0), Step::Evict(0)], false);
        let ut0 = &unsplit.writers[0].tenants[0];
        assert!(
            val(&unsplit, lam, &[1], &[2], 4, ut0, &[ut0]).is_err(),
            "unsplit length-5 leaf under eviction must reject unattainable length 4"
        );
        assert!(
            val(&unsplit, lam, &[1], &[2], 3, ut0, &[ut0]).is_err(),
            "unsplit length-5 leaf under eviction must reject unattainable length 3"
        );
        assert!(val(&unsplit, lam, &[1], &[2], 5, ut0, &[ut0]).is_ok());
        let miss_tenant = if matches!(unsplit.tree, TreeKind::Text(_)) {
            ut0
        } else {
            &empty
        };
        assert!(val(&unsplit, lam, &[1], &[2], 0, miss_tenant, &[]).is_ok());

        let split_ev = one_w(
            make,
            vec![Step::Insert(abcq, 0), Step::Insert(lam, 0), Step::Evict(0)],
            false,
        );
        let set0 = &split_ev.writers[0].tenants[0];
        assert!(
            val(&split_ev, lam, &[2], &[3], 4, set0, &[set0]).is_err(),
            "split branch at depth 3 and 5 must reject non-boundary length 4 under eviction"
        );
        assert!(val(&split_ev, lam, &[2], &[3], 3, set0, &[set0]).is_ok());
        assert!(val(&split_ev, lam, &[2], &[3], 5, set0, &[set0]).is_ok());

        // Pre-Clear prompt `abcdq` must not supply a length-4 boundary for a post-Clear leaf.
        let clear_bound = one_w(
            make,
            vec![
                Step::Insert(abcdq, 0),
                Step::Clear,
                Step::Insert(abcdefgh, 1),
                Step::Evict(1),
            ],
            false,
        );
        let cb_t1 = &clear_bound.writers[0].tenants[1];
        assert!(
            val(&clear_bound, abcdefgh, &[1], &[4], 4, cb_t1, &[cb_t1]).is_err(),
            "pre-Clear prompt abcdq must not make length 4 attainable for post-Clear holder t1"
        );

        // Peer insert starting after w0 removed `abcdefgh` must not supply a length-4 boundary.
        let hb_bound = two_w(
            make,
            vec![Step::Insert(abcdefgh, 0), Step::Remove(0)],
            vec![Step::Insert(abcdq, 0)],
            &[],
            &[2],
            false,
        );
        let hb_w0 = &hb_bound.writers[0].tenants[0];
        assert!(
            val(&hb_bound, abcdefgh, &[1, 0], &[2, 1], 4, hb_w0, &[hb_w0]).is_err(),
            "w1 insert starting after w0 removed abcdefgh must not make length 4 attainable for w0:t0"
        );

        // Single-writer split without a pre-existing depth-3 node cannot yield depth-3 [t0, t1].
        let no_exact = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
            ],
            true,
        );
        let (t0, t1) = (
            &no_exact.writers[0].tenants[0],
            &no_exact.writers[0].tenants[1],
        );
        assert!(
            val(&no_exact, lam, &[1], &[3], 3, t0, &[t0, t1]).is_err(),
            "single-writer split without a pre-existing depth-3 node must reject length-3 [t0, t1]"
        );

        // Two-writer late insert after peer linked `lam` cannot produce depth-3 [w0:t0, w1:t0].
        let late_same = two_w(
            make,
            vec![Step::Insert(abcq, 0), Step::Insert(lam, 0)],
            vec![Step::Insert(lam, 0)],
            &[],
            &[2],
            true,
        );
        let (w0_t0, w1_t0) = (
            &late_same.writers[0].tenants[0],
            &late_same.writers[1].tenants[0],
        );
        assert!(
            val(&late_same, lam, &[1, 0], &[2, 1], 3, w0_t0, &[w0_t0, w1_t0]).is_err(),
            "w1 starting after w0 linked lam cannot produce depth-3 [w0:t0, w1:t0]"
        );

        // In-flight `lam` at step 2 must not qualify as a depth-3 partial-match prompt.
        let inflight_leak = two_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(lam, 0),
                Step::Insert(alpha, 1),
            ],
            vec![Step::Insert(lam, 0)],
            &[],
            &[3],
            true,
        );
        let (w0_t0, w1_t0) = (
            &inflight_leak.writers[0].tenants[0],
            &inflight_leak.writers[1].tenants[0],
        );
        assert!(
            val(
                &inflight_leak,
                lam,
                &[1, 0],
                &[3, 1],
                3,
                w0_t0,
                &[w0_t0, w1_t0]
            )
            .is_err(),
            "in-flight full-length insert must not qualify as a depth-3 partial-match prompt"
        );

        // Existing depth-3 full-match node (`abcdefgh` + `abcq`) cannot omit w0:t1 via partial match.
        let existing_exact = two_w(
            make,
            vec![
                Step::Insert(abcdefgh, 0),
                Step::Insert(abcq, 0),
                Step::Insert(lam, 1),
            ],
            vec![Step::Insert(abcdefgh, 0)],
            &[],
            &[3],
            true,
        );
        let (w0_t0, w1_t0) = (
            &existing_exact.writers[0].tenants[0],
            &existing_exact.writers[1].tenants[0],
        );
        assert!(
            val(
                &existing_exact,
                lam,
                &[2, 0],
                &[3, 1],
                3,
                w0_t0,
                &[w0_t0, w1_t0]
            )
            .is_err(),
            "existing depth-3 full-match node cannot omit committed holder w0:t1"
        );

        // Unreturned slots' in-flight prompts must not synthesize a depth-3 full-match node.
        let unret_a = two_w(
            make,
            vec![Step::Insert(abcq, 0), Step::Insert(alpha, 1)],
            vec![Step::Insert(lam, 0), Step::Insert(lam, 1)],
            &[],
            &[1, 1],
            true,
        );
        let (u_w0, u_w1a, u_w1b) = (
            &unret_a.writers[0].tenants[0],
            &unret_a.writers[1].tenants[0],
            &unret_a.writers[1].tenants[1],
        );
        assert!(
            val(&unret_a, lam, &[1, 0], &[2, 2], 3, u_w0, &[u_w0, u_w1a, u_w1b]).is_err(),
            "unreturned tenant's in-flight split must not justify a depth-3 full-match delayed read"
        );
        let unret_b = two_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
            ],
            vec![Step::Insert(alpha, 1)],
            &[],
            &[],
            true,
        );
        let (ub_t0, ub_t1) = (
            &unret_b.writers[0].tenants[0],
            &unret_b.writers[0].tenants[1],
        );
        assert!(
            val(&unret_b, lam, &[1, 0], &[3, 1], 3, ub_t0, &[ub_t0, ub_t1]).is_err(),
            "unreturned peer's in-flight split must not justify a depth-3 full-match delayed read"
        );

        // Unsplit leaf cannot omit committed w0:t1 when w0:t1 reaches the same leaf endpoint.
        let unsplit_leaf = two_w(
            make,
            vec![Step::Insert(abcdefgh, 0), Step::Insert(abcdefgh, 1)],
            vec![Step::Insert(abcdefgh, 0)],
            &[],
            &[2],
            true,
        );
        let (ul_w0, ul_w1) = (
            &unsplit_leaf.writers[0].tenants[0],
            &unsplit_leaf.writers[1].tenants[0],
        );
        assert!(
            val(
                &unsplit_leaf,
                abcq,
                &[1, 0],
                &[2, 1],
                3,
                ul_w0,
                &[ul_w0, ul_w1]
            )
            .is_err(),
            "unsplit leaf cannot omit committed holder w0:t1 before w1 starts"
        );

        // Mid-edge splitter `abcdq` (depth 4 < leaf depth 8) never attaches t1 to the leaf node.
        let mid_split = one_w(
            make,
            vec![
                Step::Insert(abcdefgh, 0),
                Step::Insert(lam, 0),
                Step::Insert(abcdq, 1),
            ],
            true,
        );
        let (ms_t0, ms_t1) = (
            &mid_split.writers[0].tenants[0],
            &mid_split.writers[0].tenants[1],
        );
        assert!(
            val(&mid_split, lam, &[1], &[3], 3, ms_t0, &[ms_t0, ms_t1]).is_err(),
            "mid-edge split at depth 4 cannot attach t1 to an unsplit depth-8 leaf"
        );

        // In-flight non-committed returned holder `w0:t0` (`abcq`) cannot attach to `abcλz`.
        let inflight_ret = two_w(
            make,
            vec![Step::Insert(lam, 1), Step::Insert(abcq, 0)],
            vec![Step::Insert(abcdefgh, 1), Step::Insert(lam, 0)],
            &[],
            &[0, 2],
            true,
        );
        let (ir_t0, ir_t1, ir_w1) = (
            &inflight_ret.writers[0].tenants[0],
            &inflight_ret.writers[0].tenants[1],
            &inflight_ret.writers[1].tenants[0],
        );
        assert!(
            val(
                &inflight_ret,
                abcdefxy,
                &[0, 0],
                &[2, 2],
                3,
                ir_t1,
                &[ir_t0, ir_t1, ir_w1]
            )
            .is_err(),
            "in-flight holder diverging at depth 3 cannot attach to a depth-5 partial-match leaf"
        );

        // Internal-node partial-match split: depth-6 internal node accepts `[w1:t0, w0:t1]` on TokenTree.
        let pm = two_w(
            make,
            vec![Step::Insert(abcdq, 0), Step::Insert(abcdefxy, 1)],
            vec![Step::Insert(abcdefgh, 0), Step::Insert(abcdefxy, 0)],
            &[2, 2],
            &[],
            true,
        );
        let (pm_w0_t1, pm_w1_t0) = (&pm.writers[0].tenants[1], &pm.writers[1].tenants[0]);
        let pm_res = val(
            &pm,
            abcq,
            &[0, 2],
            &[2, 2],
            3,
            pm_w1_t0,
            &[pm_w1_t0, pm_w0_t1],
        );
        if matches!(pm.tree, TreeKind::Token(_)) {
            assert!(
                pm_res.is_ok(),
                "TokenTree internal-node partial-match split must pass: {pm_res:?}"
            );
        } else {
            assert!(
                pm_res.is_err(),
                "StringTree must reject decoupled internal-node partial-match split"
            );
        }

        // Genuine 4-step full-match delayed read: depth-3 node exists at step 2 (`abcq` + `alpha`).
        let fm = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(alpha, 0),
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
            ],
            true,
        );
        let (t0, t1) = (&fm.writers[0].tenants[0], &fm.writers[0].tenants[1]);
        let fm_res = val(&fm, lam, &[2], &[4], 3, t0, &[t0, t1]);
        if matches!(fm.tree, TreeKind::Token(_)) {
            assert!(
                fm_res.is_ok(),
                "TokenTree genuine 4-step full-match delayed read must pass: {fm_res:?}"
            );
        } else {
            assert!(
                fm_res.is_err(),
                "StringTree must reject decoupled depth-3 full-match delayed read"
            );
        }

        // Clear-only window (`[3]..=[4]`, no removal bits): enforces holder completeness.
        let crun = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(abcq, 1),
                Step::Insert(m, 0),
                Step::Clear,
            ],
            false,
        );
        let (ct0, ct1) = (&crun.writers[0].tenants[0], &crun.writers[0].tenants[1]);
        assert!(
            val(&crun, lam, &[3], &[4], 3, ct0, &[ct0]).is_err(),
            "Clear-only window must reject omitting committed holder t1 on positive hit"
        );
        assert!(val(&crun, lam, &[3], &[4], 3, ct0, &[ct0, ct1]).is_ok());
        assert!(val(&crun, lam, &[3], &[4], 0, &empty, &[]).is_ok());
    }
}
