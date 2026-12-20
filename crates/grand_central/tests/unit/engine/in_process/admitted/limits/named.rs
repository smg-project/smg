//! A rate limit's `tenants` at the engine's own entry: a named tenant is judged by its own
//! amounts, by name or by fingerprint, and keeps what it spent across a changed document.

use super::*;
use crate::{
    document::TenantSpec,
    engine::{view::fingerprint, RefusalBlock},
};

/// The document `number`: each tenant has two requests a minute in `enforce`, refused with 529,
/// and `auth:vip` the amounts of `vip` where it states one.
fn naming_vip(number: u64, vip: Value) -> AppliedSpec {
    let limits = json!([{
        "requests_per_minute": 2,
        "mode": "enforce",
        "refusal": { "status": 529 },
        "tenants": vip,
    }]);
    let mut document = limiting(stock("round_robin"), number, limits);
    let listed = ("auth:vip".to_owned(), TenantSpec::default());
    document.tenants.extend([listed]);
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .answering_refusal_blocks();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates")
}

/// Whether the engine places one first decision of four body tokens for the tenant, stated by
/// name or by fingerprint, and the status of the block a refusal reads.
fn placer(engine: &'static InProcess) -> impl Fn(Option<&str>, u64) -> (bool, Option<u16>) {
    let members = PublishedList::new(pool(2));
    move |tenant, tenant_hash| {
        let kept: Cell<Option<RefusalBlock>> = Cell::new(None);
        let request = PlaceRequest {
            tenant_hash,
            refusal_block_kept: Some(&kept),
            ..asked(tenant, 0, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place(&request).is_ok();
        (
            placed,
            request.refusal_block().map(|block| block.status().as_u16()),
        )
    }
}

#[test]
fn a_named_tenant_is_judged_by_its_own_amount_by_name_or_by_fingerprint() {
    let vip = json!({ "auth:vip": { "requests_per_minute": 4 } });
    let engine = hosted_as(naming_vip(1, vip));
    let place = placer(engine);
    let (passed, refused) = ((true, None), (false, Some(529)));
    for answer in [passed, passed, refused] {
        assert_eq!(place(Some("auth:other"), 0), answer, "the limit's two");
    }
    for answer in [passed, passed] {
        assert_eq!(place(Some("auth:vip"), 0), answer, "its own four, by name");
    }
    let by_hash = fingerprint(b"auth:vip");
    for answer in [passed, passed, refused] {
        assert_eq!(place(None, by_hash), answer, "and by fingerprint");
    }
    assert_eq!(
        limits_of(engine),
        [([6, 2, 0, 0, 0], 2)],
        "six passed and two refused, in one counter a tenant"
    );
}

/// The limit states tokens and its named tenant overrides them with a smaller budget: that
/// tenant alone is refused for its tokens, and the refusal reads the limit's own block.
#[test]
fn a_named_tenants_own_amount_refuses_with_its_limits_block() {
    let limits = json!([{
        "requests_per_minute": 10,
        "tokens_per_minute": 100,
        "mode": "enforce",
        "refusal": { "status": 529 },
        "tenants": { "auth:vip": { "tokens_per_minute": 4 } },
    }]);
    let mut document = limiting(stock("round_robin"), 1, limits);
    document
        .tenants
        .insert("auth:vip".to_owned(), TenantSpec::default());
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .answering_refusal_blocks();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid");
    let engine = hosted_as(spec);
    let place = placer(engine);
    assert_eq!(
        place(Some("auth:vip"), 0),
        (true, None),
        "four tokens of four"
    );
    assert_eq!(
        place(Some("auth:vip"), 0),
        (false, Some(529)),
        "no token left"
    );
    assert_eq!(place(Some("auth:other"), 0), (true, None));
    assert_eq!(
        place(Some("auth:other"), 0),
        (true, None),
        "within the limit's 100 tokens"
    );
    let mut page = String::new();
    engine.render_series(&mut page);
    let refused = r#"smg_policy_admission_rate_limit_requests_total{admission="batch",rate_limit="0",result="refused",amount="tokens"} 1"#;
    assert!(page.lines().any(|line| line == refused), "{page}");
}

/// A document that changes a named tenant's amount takes force at once, and the tenant keeps
/// what it spent under the document before.
#[test]
fn an_applied_amount_of_a_named_tenant_keeps_what_the_tenant_spent() {
    let vip = |amount: u32| json!({ "auth:vip": { "requests_per_minute": amount } });
    let engine = hosted_as(naming_vip(1, vip(4)));
    let place = placer(engine);
    let passes = |asks: usize| {
        let placed = |_: &usize| place(Some("auth:vip"), 0).0;
        (0..asks).filter(placed).count()
    };
    assert_eq!(passes(3), 3);
    engine
        .apply(naming_vip(2, vip(6)))
        .expect("a number above the standing one");
    assert_eq!(passes(9), 3, "three of its six were spent");
    engine
        .apply(naming_vip(3, json!({})))
        .expect("a number above the standing one");
    assert_eq!(passes(9), 0, "six spent of the limit's two");
    assert_eq!(place(Some("auth:other"), 0), (true, None));
}
