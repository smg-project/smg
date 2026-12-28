//! Only the active policy's spending travels on Replicate.

mod receive;
mod send;

pub(super) use receive::{Incoming, Progress};
pub(super) use send::{table_changed, Miss, Pages, Samples};

use crate::{
    document::spec::{AppliedSpec, RateLimitBy},
    engine::framework::limits::Limit,
    service::proto::rate_limit_copy::By,
};

const PAGE_ROWS: usize = 32_768;

fn limits(spec: &AppliedSpec) -> impl Iterator<Item = (&str, usize, &Limit)> {
    spec.engine()
        .admitted()
        .into_iter()
        .flat_map(|admitted| admitted.rate_limits())
}

fn grouping(limit: &Limit) -> i32 {
    match limit.by() {
        RateLimitBy::Tenant => By::Tenant.into(),
        RateLimitBy::Admission => By::Admission.into(),
    }
}
