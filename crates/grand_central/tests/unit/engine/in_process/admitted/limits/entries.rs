//! The cases of the amounts that a limit states for a named tenant, from
//! the document to the engine over worker lists.

use super::*;
use crate::{document::spec::TenantSpec, engine::decision::LimitAmount};

/// A tenant that a limit names is charged by the amounts of its entry,
/// and by the limit's own for an amount that its entry leaves out. Every
/// other tenant has the limit's amounts for itself, and the requests that
/// state no tenant share one budget of them.
#[test]
fn a_named_tenant_is_charged_by_its_own_amounts_and_the_others_by_the_limits() {
    // Each request is of four tokens.
    let limits = json!([{
        "requests_per_minute": 2,
        "tokens_per_minute": 12,
        "tenants": { "gold": { "requests_per_minute": 5 } }
    }]);
    let mut document = limiting(stock("round_robin"), 1, limits);
    document
        .tenants
        .insert("gold".to_owned(), TenantSpec::default());
    let engine = hosted(&document);
    // The section lists a tenant and states no highest band: the document
    // reads each request's tenant for the limit, and cuts no band.
    let reads = engine.in_force().spec.engine().asks_of_callers();
    assert_eq!(reads, (true, false));
    let members = PublishedList::new(pool(2));
    // How many of six requests of `tenant` are placed, and the amount that
    // kept the last of the others out.
    let placed = |tenant: Option<&'static str>| {
        let kept = Cell::new(None);
        let (mut placed, mut lacked) = (0, None);
        for _ in 0..6 {
            let request = PlaceRequest {
                refusal_amount_kept: Some(&kept),
                ..asked(tenant, 0, WorkerLists::Single(members.lent()))
            };
            if engine.place(&request).is_ok() {
                placed += 1;
            } else {
                lacked = request.refusal_amount();
            }
        }
        (placed, lacked)
    };
    let (requests, tokens) = (LimitAmount::Requests, LimitAmount::Tokens);
    // Three bodies fill the limit's twelve tokens, under its own five requests.
    assert_eq!(placed(Some("gold")), (3, Some(tokens)));
    assert_eq!(placed(Some("a")), (2, Some(requests)));
    assert_eq!(
        placed(Some("b")),
        (2, Some(requests)),
        "a budget of its own"
    );
    assert_eq!(placed(None), (2, Some(requests)), "one budget for nobody");
    assert_eq!(limits_of(engine), [([9, 15, 0], 3)]);
}
