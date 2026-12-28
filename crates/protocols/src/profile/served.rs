//! What the registered workers record of the models they serve: the checkpoint behind a name that
//! does not tell it, and the model behind an alias of a model card.

use std::{
    collections::BTreeSet,
    sync::{Arc, OnceLock, RwLock},
};

use super::{kimi, zai, Names, ProviderProfile, Registered, REGISTRY};

/// The `model_type`s that tell one release, under the names the version rules read. Any other
/// type tells a family alone.
const RELEASES: [(&str, &str); 6] = [
    ("kimi_k3", "kimi-k3"),
    ("kimi_k31", "kimi-k3.1"),
    ("glm53_flash", "glm-5.3-flash"),
    ("glm_loop", "glm-5.4"),
    ("deepseek_v4", "deepseek-v4-pro"),
    ("deepseek_v41", "deepseek-v4.1-flash"),
];

/// What the workers that serve a model tell of it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServedModel {
    /// What they loaded, as [`ProviderProfile::checkpoint_name`] names it.
    pub checkpoints: BTreeSet<String>,
    /// The other names a request reaches the model under.
    pub aliases: BTreeSet<String>,
}

impl ServedModel {
    /// The vendor every checkpoint names. A pool that serves another model too has none: the
    /// vendor's rules would refuse requests the other model takes.
    fn vendor(&self) -> Option<ProviderProfile> {
        let mut named = self
            .checkpoints
            .iter()
            .map(|name| ProviderProfile::from_model_segments(name));
        let vendor = named.next().filter(|first| first.is_vendor_contract())?;
        named.all(|other| other == vendor).then_some(vendor)
    }
}

impl ProviderProfile {
    /// Whether `name` tells which of the vendor's releases it is.
    fn tells_release(self, name: &str) -> bool {
        match self {
            Self::Kimi => kimi::is_k2_name(name) || kimi::is_k3_name(name),
            Self::Zai => zai::is_versioned_glm_name(name),
            Self::Minimax => name.contains(|c: char| c.is_ascii_digit()),
            Self::DeepSeek => true,
            Self::OpenAi | Self::Generic => false,
        }
    }

    /// The name whose rules a checkpoint follows: the release its `model_type` tells, else the last
    /// segment of its path where that names a model of the type's vendor, else the type's family.
    pub fn checkpoint_name<'a>(
        path: Option<&'a str>,
        model_type: Option<&'a str>,
    ) -> Option<&'a str> {
        let model_type = model_type.filter(|model_type| !model_type.is_empty());
        let mut releases = RELEASES.iter();
        if let Some((_, name)) = releases.find(|(release, _)| model_type == Some(release)) {
            return Some(name);
        }
        let family = model_type.and_then(|t| t.split(|c: char| !c.is_ascii_alphabetic()).next());
        let path = path.and_then(|path| path.trim_end_matches('/').rsplit('/').next());
        path.filter(|name| {
            let vendor = Self::from_model_segments(name);
            vendor.is_vendor_contract()
                && family.is_none_or(|family| Self::from_model_segments(family) == vendor)
        })
        .or(family)
    }

    /// Record what the workers of `model` tell of it, in place of what they told before; an empty
    /// `told` forgets the model. The checkpoints decide the contract only where neither the
    /// model's own name nor a configured alias ([`Self::register_model_aliases`]) does.
    pub fn set_served_model(model: &str, told: &ServedModel) {
        Self::set_served_model_in(&REGISTRY, model, told);
    }

    fn set_served_model_in(entries: &OnceLock<RwLock<Names>>, model: &str, told: &ServedModel) {
        let own = Self::from_model_segments(model);
        let configured = entries.get().and_then(|names| {
            let names = names.read().unwrap_or_else(|e| e.into_inner());
            names.configured.get(model)?.served_contract()
        });
        let loaded = told.vendor().filter(|vendor| {
            let own_decides =
                own.is_vendor_contract() && (own != *vendor || own.tells_release(model));
            configured.is_none() && !own_decides
        });
        let profile = configured.or(loaded).unwrap_or(own);

        let mut recorded = Vec::new();
        if let Some(profile) = loaded {
            tracing::info!(
                model,
                ?profile,
                checkpoints = ?told.checkpoints,
                "requests for this model follow the rules of its checkpoint's vendor"
            );
            let names = told.checkpoints.iter();
            recorded.push((
                model.to_owned(),
                Registered::Contract {
                    profile,
                    vendor_names: names.map(|name| Arc::from(name.as_str())).collect(),
                },
            ));
        }
        for alias in &told.aliases {
            let named = Self::from_model_segments(alias);
            // On a model of no known vendor, an alias that names one keeps its own reading.
            if !profile.is_vendor_contract() && (named == profile || named.is_vendor_contract()) {
                continue;
            }
            recorded.push((
                alias.clone(),
                Registered::Alias {
                    served: Arc::from(model),
                    profile,
                    own_contract: false,
                    contract: None,
                    contract_names: Vec::new(),
                },
            ));
        }
        if recorded.is_empty() && entries.get().is_none() {
            return;
        }
        let names = entries.get_or_init(RwLock::default);
        let served = &mut names.write().unwrap_or_else(|e| e.into_inner()).served;
        served.retain(|name, held| {
            let names_model =
                matches!(held, Registered::Alias { served, .. } if **served == *model);
            name != model && !names_model
        });
        served.extend(recorded);
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::*;
    use crate::{chat::ChatCompletionRequest, profile::for_model_in};

    fn told<const C: usize, const A: usize>(
        checkpoints: [&str; C],
        aliases: [&str; A],
    ) -> ServedModel {
        ServedModel {
            checkpoints: checkpoints.map(str::to_owned).into(),
            aliases: aliases.map(str::to_owned).into(),
        }
    }

    fn refusal_code(model: &str, fields: &Value) -> Option<String> {
        let mut body = json!({"model": model, "messages": [{"role": "user", "content": "hi"}]});
        let fields = fields.as_object().expect("fields").clone();
        body.as_object_mut().expect("a body").extend(fields);
        let mut request: ChatCompletionRequest = serde_json::from_value(body).expect("a request");
        let profile = ProviderProfile::for_model(model);
        profile.normalize_chat(&mut request);
        let refused = profile.validate_chat(&request).err()?;
        Some(refused.code.into_owned())
    }

    #[test]
    fn a_checkpoint_is_named_by_the_release_of_its_type_or_by_its_path_or_its_family() {
        for (path, model_type, name) in [
            ("/mnt/models", "kimi_k3", "kimi-k3"),
            ("moonshotai/Kimi-K3.1-Pro", "kimi_k31", "kimi-k3.1"),
            ("zai-org/GLM-5.3-Flash", "glm5_next", "GLM-5.3-Flash"),
            ("/models/MiniMax-M3/", "", "MiniMax-M3"),
            ("/mnt/models", "glm_moe_dsa", "glm"),
            // Another family's model in a folder named for a vendor.
            ("/models/kimi-k3-distill", "qwen3_moe", "qwen"),
        ] {
            assert_eq!(
                ProviderProfile::checkpoint_name(Some(path), Some(model_type)),
                Some(name),
                "{path} {model_type}"
            );
        }
        assert_eq!(
            ProviderProfile::checkpoint_name(Some("/mnt/models"), None),
            None
        );
        for (model_type, name) in RELEASES {
            let vendor = ProviderProfile::from_model_segments(name);
            assert!(vendor.is_vendor_contract(), "{model_type}");
            assert!(vendor.tells_release(name), "{model_type}");
        }
    }

    #[test]
    fn a_model_and_its_alias_follow_the_checkpoint_until_it_is_forgotten() {
        const FOO: &str = "served-follow/foo";
        const BAR: &str = "served-follow/bar";
        let cold = json!({"temperature": 0.3});
        let medium = json!({"thinking": {"type": "enabled", "effort": "medium"}});
        for (checkpoint, medium_refused) in [
            ("Kimi-K3", Some("thinking_effort_invalid".to_owned())),
            ("kimi-k3.1", None),
        ] {
            ProviderProfile::set_served_model(FOO, &told([checkpoint], [BAR]));
            for name in [FOO, BAR] {
                assert_eq!(ProviderProfile::for_model(name), ProviderProfile::Kimi);
                assert_eq!(
                    refusal_code(name, &cold).as_deref(),
                    Some("temperature_not_allowed"),
                    "{name} on {checkpoint}"
                );
                assert_eq!(refusal_code(name, &medium), medium_refused, "{name}");
            }
        }
        ProviderProfile::set_served_model(FOO, &told(["Kimi-K3"], []));
        assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Kimi);
        assert_eq!(ProviderProfile::for_model(BAR), ProviderProfile::Generic);
        ProviderProfile::set_served_model(FOO, &ServedModel::default());
        assert_eq!(refusal_code(FOO, &cold), None);
    }

    #[test]
    fn a_pool_takes_only_the_rules_all_its_checkpoints_share() {
        const POOL: &str = "served-pool/foo";
        for (checkpoints, profile) in [
            (["Kimi-K2", "Kimi-K3"], ProviderProfile::Kimi),
            (["Kimi-K3", "qwen"], ProviderProfile::Generic),
            (["Kimi-K3", "MiniMax-M3"], ProviderProfile::Generic),
        ] {
            ProviderProfile::set_served_model(POOL, &told(checkpoints, []));
            assert_eq!(ProviderProfile::for_model(POOL), profile, "{checkpoints:?}");
            assert_eq!(
                refusal_code(POOL, &json!({"temperature": 0.3})),
                None,
                "{checkpoints:?}"
            );
        }
    }

    #[test]
    fn a_release_in_the_name_and_a_configured_alias_come_before_the_checkpoint() {
        const NAMED: &str = "served-order/kimi-k2-prod";
        const UNVERSIONED: &str = "served-order/kimi-prod-2";
        const CONFIGURED: &str = "served-order/foo";
        ProviderProfile::register_model_aliases([("served-order/MiniMax-M3", CONFIGURED)]);
        for model in [NAMED, UNVERSIONED, CONFIGURED] {
            ProviderProfile::set_served_model(model, &told(["Kimi-K3"], []));
        }
        let cold = json!({"temperature": 0.3});
        assert_eq!(refusal_code(NAMED, &cold), None);
        assert_eq!(
            refusal_code(UNVERSIONED, &cold).as_deref(),
            Some("temperature_not_allowed")
        );
        assert_eq!(
            ProviderProfile::for_model(CONFIGURED),
            ProviderProfile::Minimax
        );
    }

    #[test]
    fn an_alias_reads_as_the_model_it_names_where_that_model_is_known() {
        use ProviderProfile::{DeepSeek, Generic, Kimi};
        for (model, alias, profile) in [
            (
                "served-alias/deepseek-v4-pro",
                "served-alias/glm-5.3",
                DeepSeek,
            ),
            ("served-alias/llama", "gpt-4o-served-alias", Generic),
            ("served-alias/unknown", "served-alias/kimi-k3", Kimi),
        ] {
            ProviderProfile::set_served_model(model, &told([], [alias]));
            assert_eq!(ProviderProfile::for_model(alias), profile, "{alias}");
        }
    }

    #[test]
    fn models_whose_names_tell_their_rules_leave_the_table_unset() {
        let local = OnceLock::new();
        for (model, told) in [
            ("moonshotai/Kimi-K3", told(["Kimi-K3"], [])),
            ("llama-prod", told(["llama"], ["llama-3"])),
            ("llama-prod", ServedModel::default()),
        ] {
            ProviderProfile::set_served_model_in(&local, model, &told);
        }
        assert!(local.get().is_none());
        ProviderProfile::set_served_model_in(&local, "foo", &told(["Kimi-K3"], []));
        assert_eq!(for_model_in(&local, "foo"), ProviderProfile::Kimi);
    }
}
