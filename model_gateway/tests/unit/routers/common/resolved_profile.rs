//! The provider profile of a request, from its route's one resolution of the name it carries.

use openai_protocol::profile::ProviderProfile;

use super::resolved_model_profile;

/// An alias the configuration does not know is read as a configured alias of the same names
/// is: the profiles come first from the names alone, then from the alias table.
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
    let resolved = aliases.map(|(alias, served, _)| resolved_model_profile(alias, Some(served)));
    assert_eq!(resolved, aliases.map(|(.., profile)| profile));

    ProviderProfile::register_model_aliases(aliases.map(|(alias, served, _)| (alias, served)));
    let configured = aliases.map(|(alias, ..)| ProviderProfile::for_model(alias));
    assert_eq!(resolved, configured);
}

/// A name that is no alias is read as the model a worker serves under it: its own profile,
/// beside a configured alias of the same name.
#[test]
fn a_name_that_is_no_alias_is_read_as_a_served_model() {
    // A name unique to this test: the alias table is process-wide.
    const SERVED: &str = "gpt-5.4-profile-rule-beside-an-alias";
    ProviderProfile::register_model_aliases([(SERVED, "deepseek-v4-pro")]);
    assert_eq!(
        ProviderProfile::for_model(SERVED),
        ProviderProfile::DeepSeek
    );
    assert_eq!(
        resolved_model_profile(SERVED, None),
        ProviderProfile::OpenAi
    );
    assert_eq!(
        resolved_model_profile("deepseek-v4-pro", None),
        ProviderProfile::DeepSeek
    );
}
