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
