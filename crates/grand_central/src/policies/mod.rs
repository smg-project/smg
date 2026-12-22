//! The named policies, one file each; a file's `profile()` names its stages by their catalog names.

use crate::document::spec::FilterSpec;

pub mod bucket;
pub mod cache_aware;
pub mod consistent_hashing;
pub mod least_load;
pub mod manual;
pub mod passthrough;
pub mod power_of_two;
pub mod prefix_hash;
pub mod random;
pub mod round_robin;

fn standard_filters() -> Vec<FilterSpec> {
    vec![
        "healthy".into(),
        "not-overloaded".into(),
        "not-tried".into(),
    ]
}
