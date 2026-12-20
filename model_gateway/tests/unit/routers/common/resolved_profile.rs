//! Unit tests for `resolved_model_profile`.

use openai_protocol::profile::ProviderProfile;

use super::resolved_model_profile;

#[test]
fn an_alias_reads_as_a_configured_alias_of_the_same_names_does() {
    use ProviderProfile::{DeepSeek, Generic, Kimi, OpenAi};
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

#[test]
fn a_name_that_is_no_alias_reads_as_request_validation_reads_it() {
    use ProviderProfile::{DeepSeek, OpenAi};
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

#[test]
fn the_route_reads_validations_profile_of_an_alias_wherever_validation_has_one() {
    use ProviderProfile::{Generic, Kimi, Minimax, OpenAi};
    ProviderProfile::register_model_aliases([
        ("route-rule/prod", "route-rule/MiniMax-M3"),
        ("route-rule/fast", "route-rule/prod"),
        ("route-rule-two/fast", "route-rule-two/prod"),
        ("route-rule-two/prod", "route-rule-two/MiniMax-M3"),
        ("route-rule/deepseek-v4-pro", "route-rule/MiniMax-M3"),
        ("route-rule/shadowed", "route-rule/kimi-k3"),
        ("route-rule/inactive-fast", "route-rule/MiniMax-M3"),
        ("route-rule/inactive/kimi-k3", "route-rule/MiniMax-M3"),
        ("route-rule/contract/deepseek-v4-pro", "route-rule/bound"),
        ("route-rule/bound", "route-rule/MiniMax-M3"),
    ]);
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
        (
            "route-rule/inactive-fast",
            "route-rule/gpt-4o",
            Minimax,
            OpenAi,
            OpenAi,
        ),
        (
            "route-rule/inactive/kimi-k3",
            "route-rule/gpt-4o",
            Minimax,
            OpenAi,
            OpenAi,
        ),
        (
            "route-rule/card/kimi-k3",
            "route-rule/prod",
            Kimi,
            Minimax,
            Kimi,
        ),
        (
            "route-rule/card/kimi-k3",
            "route-rule/bound",
            Kimi,
            Minimax,
            Minimax,
        ),
        (
            "route-rule/card/kimi-k3",
            "route-rule/deepseek-v4-pro",
            Kimi,
            Minimax,
            Minimax,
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
