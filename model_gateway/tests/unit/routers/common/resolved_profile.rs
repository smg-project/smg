//! The provider profile a route applies, from its one resolution of the name a request carries.

use openai_protocol::profile::ProviderProfile;

use super::resolved_model_profile;

/// An alias and a served name the configuration does not know are read as a configured alias
/// of the same names is: the profiles come first from the names alone, then from the alias
/// table, where the route reads what request validation does.
#[test]
fn an_alias_reads_as_a_configured_alias_of_the_same_names_does() {
    use ProviderProfile::{DeepSeek, Generic, Kimi, OpenAi};
    // Names unique to this test: the alias table is process-wide.
    let aliases = [
        ("alias-rule/fast", "deepseek-v4-pro", DeepSeek),
        (
            "gpt-4o-alias-rule",
            "deepseek-ai/DeepSeek-V4.1-Flash",
            DeepSeek,
        ),
        (
            "glm-5.3-alias-rule",
            "alias-rule/deepseek-v4-flash",
            DeepSeek,
        ),
        (
            "alias-rule/deepseek-v4-pro",
            "/models/alias-rule-opaque",
            DeepSeek,
        ),
        ("alias-rule/kimi-k3", "gpt-5.4-alias-rule", Kimi),
        ("gpt-4o-alias-rule-two", "/models/alias-rule-local", Generic),
        ("alias-rule/opaque", "gpt-5.4-alias-rule-two", OpenAi),
    ];
    let resolve = || aliases.map(|(alias, served, _)| resolved_model_profile(alias, Some(served)));
    let resolved = resolve();
    assert_eq!(resolved, aliases.map(|(.., profile)| profile));

    ProviderProfile::register_model_aliases(aliases.map(|(alias, served, _)| (alias, served)));
    let validated = aliases.map(|(alias, ..)| ProviderProfile::for_model(alias));
    assert_eq!(resolved, validated);
    assert_eq!(resolve(), validated);
}

/// A name the registry resolves to no alias is read as request validation reads it: a
/// configured alias of that name is followed at the route as it is at validation.
#[test]
fn a_name_that_is_no_alias_reads_as_request_validation_reads_it() {
    use ProviderProfile::{DeepSeek, OpenAi};
    // Names unique to this test: the alias table is process-wide.
    const SERVED: &str = "gpt-5.4-profile-rule-beside-an-alias";
    ProviderProfile::register_model_aliases([(SERVED, "deepseek-v4-pro")]);
    let names = [
        SERVED,
        "profile-rule/deepseek-v4-pro",
        "gpt-5.4-profile-rule",
    ];
    let routed = names.map(|name| resolved_model_profile(name, None));
    assert_eq!(routed, [DeepSeek, DeepSeek, OpenAi]);
    assert_eq!(routed, names.map(ProviderProfile::for_model));
}

/// The aliases of a served name that is a configured alias itself. The route reads request
/// validation's profile of the alias or of the served name, never a third: the alias's for
/// every configured alias, a chain recorded in either order, and wherever the two are alike.
#[test]
fn the_route_reads_validations_profile_of_an_alias_wherever_validation_has_one() {
    use ProviderProfile::{Generic, Kimi, Minimax};
    // Names unique to this test: the alias table is process-wide.
    ProviderProfile::register_model_aliases([
        ("route-rule/prod", "route-rule/MiniMax-M3"),
        ("route-rule/fast", "route-rule/prod"),
        ("route-rule-two/fast", "route-rule-two/prod"),
        ("route-rule-two/prod", "route-rule-two/MiniMax-M3"),
        ("route-rule/deepseek-v4-pro", "route-rule/MiniMax-M3"),
        ("route-rule/shadowed", "route-rule/kimi-k3"),
    ]);
    // The alias and its served name, validation's reading of each, and the route's.
    let rows = [
        (
            "route-rule/fast",
            "route-rule/prod",
            Generic,
            Minimax,
            Generic,
        ),
        (
            "route-rule-two/fast",
            "route-rule-two/prod",
            Generic,
            Minimax,
            Generic,
        ),
        // From here on, names only a worker's card declares.
        (
            "route-rule/MiniMax-card",
            "route-rule/deepseek-v4-pro",
            Minimax,
            Minimax,
            Minimax,
        ),
        (
            "route-rule/card",
            "route-rule/deepseek-v4-pro",
            Generic,
            Minimax,
            Minimax,
        ),
        (
            "route-rule/kimi-card",
            "route-rule/shadowed",
            Kimi,
            Kimi,
            Kimi,
        ),
        (
            "route-rule/card",
            "route-rule/shadowed",
            Generic,
            Kimi,
            Generic,
        ),
    ];
    let read = rows.map(|(alias, served, ..)| {
        (
            ProviderProfile::for_model(alias),
            ProviderProfile::for_model(served),
            resolved_model_profile(alias, Some(served)),
        )
    });
    assert_eq!(
        read,
        rows.map(|(.., alias, served, route)| (alias, served, route))
    );
}
