//! `--admission held|unheld|enforced|enforced-unheld`: the cell's binding
//! names an admission that is on, under `log-only` but for the two words
//! of `enforced`. It keeps one
//! pressure line a side of the binding's plan: the side's sends, against a
//! capacity no run reaches, so its gate stands open. Under `held` the
//! admission holds the band every
//! request of the bench states, band 0: each request is judged against
//! the lines and counted, and placed at once. Under `unheld` it holds the
//! bands under zero, as an admission that writes no range does: a request
//! pays its lists' words and one compare of its band. Under either, each
//! request takes its whole decision and its send is counted in the lines.
//! Under `enforced` the admission holds band 0 under `enforce`, and the
//! run's host says that it holds requests: each request books its part on
//! the lines ahead of its decision, and its send ends the booking. Under
//! `enforced-unheld` the admission holds the bands under zero under
//! `enforce`: a request pays what it pays under `unheld`, and the count
//! beside that word's is what the hold costs a band it does not hold.
//! The count beside the same run without the switch is what a log-only
//! admission costs the requests of its binding. A cell whose host adds no
//! stage takes the switch. An encode request's cell and a cell of three
//! sides do not: this build runs no admission under the plan `epd`.

use smg_grand_central::{
    document::{AppliedSpec, BindingAdmission, PolicySpec},
    stages::StageRegistry,
};

use super::Run;

/// Writes the run's admission into `document` and names it at the cell's
/// binding, the first: nothing where the run asks for none.
pub(super) fn named(run: &Run, document: &mut PolicySpec) {
    let Some(held) = run.admission else {
        return;
    };
    let binding = &mut document.bindings[0];
    // One line a side of the plan: a single request's one pool, or a
    // pair's two.
    let pools: &[&str] = if binding.profiles.is_empty() {
        &[""]
    } else {
        &[r#""pool":"prefill","#, r#""pool":"decode","#]
    };
    let line = |pool: &&str| format!(r#"{{{pool}"used":{{"sent.requests":1}},"capacity":1e9}}"#);
    let lines: Vec<_> = pools.iter().map(line).collect();
    let bands = if held { r#""priority":{"max":0},"# } else { "" };
    let mode = if run.enforced {
        r#""mode":"enforce","#
    } else {
        ""
    };
    let written = format!(
        r#"{{"enabled":true,{mode}{bands}"lines":[{}],"queue_timeout_ms":1000,"queue_size":8,"retry_after_s":{{"min":1,"max":2}}}}"#,
        lines.join(",")
    );
    let admission = serde_json::from_str(&written).expect("an admission");
    binding.admission = Some(BindingAdmission::Named("batch".to_owned()));
    document.admissions.insert("batch".to_owned(), admission);
}

/// `document` as the run's host applies it: by the cell's own validator,
/// and under a run that names an admission by the stock catalog of a host
/// that states each request's priority band, as an admission asks.
pub(super) fn applied(
    run: &Run,
    validated: fn(&PolicySpec) -> AppliedSpec,
    document: &PolicySpec,
) -> AppliedSpec {
    if run.admission.is_none() {
        return validated(document);
    }
    let catalog = StageRegistry::builtin().holding_labels();
    let catalog = catalog.following_first_decisions().stating_priorities();
    let catalog = if run.enforced {
        catalog.holding_requests()
    } else {
        catalog
    };
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    applied.expect("stock stages over one pool or a pair's two: no other cell takes an admission")
}

/// The word a run that names an admission adds to its result line.
pub(super) fn word(run: &Run) -> &'static str {
    match run.admission {
        Some(true) if run.enforced => " admission=enforced",
        Some(true) => " admission=held",
        Some(false) if run.enforced => " admission=enforced-unheld",
        Some(false) => " admission=unheld",
        None => "",
    }
}
