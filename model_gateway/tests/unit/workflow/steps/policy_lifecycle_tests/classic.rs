use super::*;

thread_local! {
    /// A case that made no context here ran under the engine and proves nothing.
    static STARTED: Cell<u32> = const { Cell::new(0) };
}

pub(super) fn app_context(config: RouterConfig) -> Arc<AppContext> {
    STARTED.set(STARTED.get() + 1);
    classic_app_context(config)
}

pub(super) fn policy_of(app_context: &AppContext, model: &str) -> Option<&'static str> {
    let policy = app_context.policy_registry.get_policy(model);
    policy.map(|policy| policy.name())
}

/// The case must make its context on this thread: one made on another thread would run under the
/// engine.
fn under_classic(case: fn()) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            CLASSIC.set(false);
        }
    }
    STARTED.set(0);
    CLASSIC.set(true);
    let _reset = Reset;
    case();
    assert!(STARTED.get() > 0, "the case made no classic context");
}

#[test]
fn classic_the_policy_leaves_with_the_last_worker_however_often_it_was_updated() {
    under_classic(the_policy_leaves_with_the_last_worker_however_often_it_was_updated);
}

#[test]
fn classic_an_update_that_lands_after_the_last_removal_builds_no_policy() {
    under_classic(an_update_that_lands_after_the_last_removal_builds_no_policy);
}

#[test]
fn classic_a_registration_of_a_known_url_is_the_same_worker() {
    under_classic(a_registration_of_a_known_url_is_the_same_worker);
}

#[test]
fn classic_the_policy_stays_while_another_worker_serves_the_model() {
    under_classic(the_policy_stays_while_another_worker_serves_the_model);
}

#[test]
fn classic_a_replacement_on_another_model_takes_the_old_models_policy() {
    under_classic(a_replacement_on_another_model_takes_the_old_models_policy);
}

#[test]
fn classic_the_policy_leaves_with_a_last_worker_that_serves_the_model_among_others() {
    under_classic(the_policy_leaves_with_a_last_worker_that_serves_the_model_among_others);
}

#[test]
fn classic_a_replacement_that_lists_a_model_fewer_takes_its_policy() {
    under_classic(a_replacement_that_lists_a_model_fewer_takes_its_policy);
}

#[test]
fn classic_a_model_an_endpoint_stopped_listing_leaves_with_its_last_worker() {
    under_classic(a_model_an_endpoint_stopped_listing_leaves_with_its_last_worker);
}

#[test]
fn classic_a_removal_asks_after_every_model_its_worker_was_registered_with() {
    under_classic(a_removal_asks_after_every_model_its_worker_was_registered_with);
}

#[test]
fn classic_a_replacement_asks_after_a_model_its_worker_stopped_listing() {
    under_classic(a_replacement_asks_after_a_model_its_worker_stopped_listing);
}

#[test]
fn classic_a_replacement_that_renames_the_model_takes_the_old_ids_policy() {
    under_classic(a_replacement_that_renames_the_model_takes_the_old_ids_policy);
}

#[test]
fn classic_a_removal_takes_the_policy_of_the_worker_a_replacement_put_in_its_place() {
    under_classic(a_removal_takes_the_policy_of_the_worker_a_replacement_put_in_its_place);
}

#[test]
fn classic_a_mesh_import_removed_here_leaves_the_local_workers_policy() {
    under_classic(a_mesh_import_removed_here_leaves_the_local_workers_policy);
}
