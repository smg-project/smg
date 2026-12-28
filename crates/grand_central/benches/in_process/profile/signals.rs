use std::{collections::HashMap, sync::Arc};

use smg_grand_central::document::PolicySpec;
use smg_worker::{
    identity::basic::Worker,
    worker::{NamedValue, WorkerLoadResponse},
};

/// The named signal the cell's document declares, in tokens.
const SIGNAL: &str = "kv_tokens_held";

pub(super) fn document() -> PolicySpec {
    let mut document = super::preset("least_load");
    costed(&mut document, "least_load");
    document
}

pub(super) fn pair_document() -> PolicySpec {
    let mut document = super::pair::of("least_load");
    costed(&mut document, "decode");
    document
}

pub(super) fn encode_document() -> PolicySpec {
    let mut document = super::encode::of("least_load");
    costed(&mut document, "decode");
    document
}

fn costed(document: &mut PolicySpec, profile: &str) {
    let tokens = serde_json::from_str(r#"{"unit":"tokens"}"#).expect("a signal");
    document.signals.insert(SIGNAL.into(), tokens);
    let cost = format!(
        r#"{{"least-cost":{{"terms":{{"load.waiting_uncached_tokens":1,"signal.{SIGNAL}":1}},
            "unreported":"missing-as-zero"}}}}"#
    );
    let profile = document.profiles.get_mut(profile);
    let profile = profile.expect("the document's profile");
    profile.score = vec![serde_json::from_str(&cost).expect("a scorer")];
}

pub(super) fn stated(
    document: &PolicySpec,
    workers: &[Arc<dyn Worker>],
    mut loads: HashMap<String, WorkerLoadResponse>,
) -> HashMap<String, WorkerLoadResponse> {
    if !document.signals.contains_key(SIGNAL) {
        return loads;
    }
    for (at, worker) in workers.iter().enumerate() {
        let report = loads.get_mut(worker.url()).expect("a report a worker");
        report.loads[0].values.push(NamedValue {
            name: SIGNAL.into(),
            unit: "tokens".into(),
            value: (super::mix(at as u64 * 16 + 5) % 65_536) as f64,
            age_ms: None,
        });
    }
    loads
}
