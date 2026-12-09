//! The cases of the amounts that a limit states for a named tenant: an
//! entry's amount in the place of the limit's, the limit's for an amount
//! the entry leaves out, the admission's share, the bucket, and an entry
//! that a later document brings or takes away.

use super::*;

/// A limit of two requests and ten tokens a minute. The first tenant has
/// five requests of its own, the second four tokens.
fn named() -> [Limit; 1] {
    let own = [
        (tenant(1), [Some(5), None, None]),
        (tenant(2), [None, Some(4), None]),
    ];
    [Limit::new([Some(2), Some(10), None], 1.0).with_tenants(own, 1.0)]
}

/// How many of forty requests of `who`, each of `tokens` tokens, `limits`
/// charge within one instant, and the amount that kept the first one out.
fn passes(limits: &[Limit], who: u64, tokens: u32) -> (usize, Option<LimitAmount>) {
    let mut passed = 0;
    let mut lacked = None;
    for _ in 0..40 {
        match judge(limits, who, tokens, MINUTE) {
            None => passed += 1,
            Some(no_room) => lacked = lacked.or(no_room.amount),
        }
    }
    (passed, lacked)
}

/// An amount that a tenant's entry states holds in the place of the
/// limit's, and an amount that the entry leaves out is the limit's. A
/// tenant that the limit does not name has the limit's amounts for itself,
/// and so have the requests that state no tenant, together.
#[test]
fn an_entrys_amount_holds_and_one_it_leaves_out_is_the_limits() {
    let requests = Some(LimitAmount::Requests);
    let tokens = Some(LimitAmount::Tokens);
    // The first tenant: its own five requests, under the limit's ten tokens.
    assert_eq!(passes(&named(), tenant(1), 1), (5, requests));
    assert_eq!(passes(&named(), tenant(1), 4), (2, tokens));
    // The second: its own four tokens, under the limit's two requests.
    assert_eq!(passes(&named(), tenant(2), 3), (1, tokens));
    assert_eq!(passes(&named(), tenant(2), 1), (2, requests));
    // Everybody else has the limit's two requests and ten tokens.
    for who in [tenant(3), NOBODY] {
        assert_eq!(passes(&named(), who, 1), (2, requests), "{who}");
        assert_eq!(passes(&named(), who, 6), (1, tokens), "{who}");
    }
    // Under one limit each of them spends a budget of its own.
    let limits = named();
    let all = [tenant(1), tenant(2), tenant(3), NOBODY];
    let passed = all.map(|who| passes(&limits, who, 1).0);
    assert_eq!(passed, [5, 2, 2, 2]);
    assert_eq!(limits[0].tally(), ([11, 149, 0], 3));
}

/// An amount that an entry alone states bounds its tenant and nobody
/// else: here the output of the first tenant's answers. The limit tells
/// the output of every request it charged.
#[test]
fn an_amount_that_an_entry_alone_states_bounds_its_tenant_and_nobody_else() {
    let own = [(tenant(1), [None, None, Some(5)])];
    let limits = [Limit::new([Some(100), None, None], 1.0).with_tenants(own, 1.0)];
    let all = [tenant(1), tenant(2), NOBODY];
    for who in all {
        let word = trued::charged(&limits, who, 0, MINUTE);
        trued::true_up(&limits, word, 0, 10, || MINUTE);
    }
    let lacked = all.map(|who| judge(&limits, who, 0, MINUTE).and_then(|no_room| no_room.amount));
    assert_eq!(lacked, [Some(LimitAmount::OutputTokens), None, None]);
    assert_eq!(limits[0].read().told, Some(30));
}

/// The admission's share parts an entry's amounts as it parts the limit's
/// own, and the limit's seconds of burst size an entry's bucket as they
/// size the limit's.
#[test]
fn the_share_parts_an_entrys_amounts_and_the_burst_sizes_its_bucket() {
    let own = [(tenant(1), [Some(40), None, None])];
    // A half of forty requests for the first tenant, and of ten for the others.
    let halved = [Limit::new([Some(10), None, None], 0.5).with_tenants(own, 0.5)];
    let passed = [tenant(1), tenant(2), NOBODY].map(|who| passes(&halved, who, 0).0);
    assert_eq!(passed, [20, 5, 5]);
    // Thirty seconds of forty requests a minute, and of ten.
    let short = [Limit::new([Some(10), None, None], 1.0)
        .with_tenants(own, 1.0)
        .bursting(30)];
    let passed = [tenant(1), tenant(2), NOBODY].map(|who| passes(&short, who, 0).0);
    assert_eq!(passed, [20, 5, 5]);
    // A second later the first tenant's bucket holds two thirds of a
    // request, and no whole one. Four seconds later it holds two whole ones.
    let first = |now| judge(&short, tenant(1), 0, now).is_none();
    assert!(!first(MINUTE + SECOND));
    assert_eq!((0..3).filter(|_| first(MINUTE + 4 * SECOND)).count(), 2);
}

/// A later document may bring an entry for a tenant that has spent, or
/// take one away. The tenant keeps what it has spent, a debt too, and is
/// judged by its new amounts at once.
#[test]
fn a_tenant_keeps_what_it_spent_where_a_document_brings_or_takes_its_entry() {
    let plain = || Limit::new([Some(2), None, None], 1.0);
    // The tenant spends the limit's two requests. An entry of five comes.
    let standing = plain();
    let two = (2, Some(LimitAmount::Requests));
    assert_eq!(passes(slice::from_ref(&standing), tenant(1), 0), two);
    let wider = plain().with_tenants([(tenant(1), [Some(5), None, None])], 1.0);
    wider.succeed(&standing);
    let more = passes(slice::from_ref(&wider), tenant(1), 0).0;
    assert_eq!(more, 3, "two of its five were spent");
    // The entry goes: the five it spent stand against the limit's two.
    let back = plain();
    back.succeed(&wider);
    assert_eq!(
        judge(slice::from_ref(&back), tenant(1), 0, MINUTE),
        Some(out_of(LimitAmount::Requests, 120)),
        "four requests fill again at two a minute"
    );

    // An answer of thirty tokens under ten a minute leaves a debt of twenty.
    let ten = Limit::new([None, Some(10), None], 1.0);
    let word = trued::charged(slice::from_ref(&ten), tenant(1), 5, MINUTE);
    trued::true_up(slice::from_ref(&ten), word, 30, 0, || MINUTE);
    assert_eq!(ten.spent(tenant(1)), Some(30.0));
    let own = [(tenant(1), [None, Some(40), None])];
    let forty = Limit::new([None, Some(10), None], 1.0).with_tenants(own, 1.0);
    forty.succeed(&ten);
    let limits = slice::from_ref(&forty);
    assert_eq!(judge(limits, tenant(1), 10, MINUTE), None, "ten are left");
    let lacked = judge(limits, tenant(1), 1, MINUTE).and_then(|no_room| no_room.amount);
    assert_eq!(lacked, Some(LimitAmount::Tokens));
}
