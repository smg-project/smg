//! What the registered workers record of the models they serve: the checkpoint behind a name that
//! does not tell it, and the model behind an alias of a model card.

use std::{
    collections::{BTreeSet, HashMap},
    sync::{Arc, OnceLock, RwLock},
};

use super::{kimi, minimax, zai, Names, ProviderProfile, Registered, REGISTRY};
use crate::UNKNOWN_MODEL_ID;

/// The `model_type`s that tell one release. Any other type tells a family alone.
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
    /// What they loaded, as [`ProviderProfile::checkpoint_release`] names it.
    pub checkpoints: BTreeSet<&'static str>,
    /// The other names a request reaches the model under.
    pub aliases: BTreeSet<String>,
}

impl ServedModel {
    /// The vendor of every checkpoint. A pool that serves another model too, or one that is not
    /// known, has none: the vendor's rules would refuse requests the other model takes.
    fn vendor(&self) -> Option<ProviderProfile> {
        let releases = self.checkpoints.iter();
        let mut vendors = releases.map(|release| ProviderProfile::from_model_segments(release));
        let vendor = vendors.next().filter(|first| first.is_vendor_contract())?;
        vendors.all(|other| other == vendor).then_some(vendor)
    }
}

impl ProviderProfile {
    /// One name for all the names that the version rules read alike, so that a pool of any size
    /// has few. A rule for another release needs its row here.
    fn release_named(name: &str) -> &'static str {
        match Self::from_model_segments(name) {
            Self::Kimi if kimi::is_k31_name(name) => "kimi-k3.1",
            Self::Kimi if kimi::is_k3_name(name) => "kimi-k3",
            Self::Kimi if kimi::is_k2_name(name) => "kimi-k2",
            Self::Kimi => "kimi",
            Self::Zai if zai::is_glm54_name(name) => "glm-5.4",
            Self::Zai if zai::is_flash_name(name) => "glm-5.3-flash",
            Self::Zai if zai::is_glm53_name(name) => "glm-5.3",
            Self::Zai if zai::uses_sampling_defaults(name) => "glm-5",
            Self::Zai if zai::is_versioned_glm_name(name) => "glm-4",
            Self::Zai => "glm",
            Self::Minimax if minimax::is_m31_flash_name(name) => "minimax-m3.1-flash",
            Self::Minimax if minimax::is_versioned_name(name) => "minimax-m3",
            Self::Minimax => "minimax",
            Self::DeepSeek => "deepseek-v4-pro",
            Self::OpenAi | Self::Generic => UNKNOWN_MODEL_ID,
        }
    }

    /// The release a checkpoint is: the one its `model_type` tells, else what the last segment of
    /// its path names where that is a model of the type's vendor, else the type's family.
    /// [`UNKNOWN_MODEL_ID`] stands for a checkpoint of no known vendor.
    pub fn checkpoint_release(path: Option<&str>, model_type: Option<&str>) -> &'static str {
        let mut releases = RELEASES.iter();
        if let Some((_, name)) = releases.find(|(release, _)| model_type == Some(release)) {
            return name;
        }
        let segment = path.and_then(|path| path.trim_end_matches('/').rsplit('/').next());
        let named = Self::release_named(segment.unwrap_or_default());
        let Some(model_type) = model_type.filter(|model_type| !model_type.is_empty()) else {
            return named;
        };
        let family = model_type.split(|c: char| !c.is_ascii_alphabetic()).next();
        let family = Self::release_named(family.unwrap_or_default());
        if Self::from_model_segments(named) == Self::from_model_segments(family) {
            named
        } else {
            family
        }
    }

    /// Record what the workers of `model` tell of it, in place of what they told before; an empty
    /// `told` forgets the model. A version in the model's own name or in a configured alias
    /// ([`Self::register_model_aliases`]) comes before the checkpoints. An alias has the model's
    /// contract, and its own name's version only where the model's is not known.
    pub fn set_served_model(model: &str, told: &ServedModel) {
        Self::set_served_model_in(&REGISTRY, model, told);
    }

    fn set_served_model_in(entries: &OnceLock<RwLock<Names>>, model: &str, told: &ServedModel) {
        let recorded = match entries.get() {
            None => Self::recorded(&HashMap::new(), model, told),
            Some(names) => {
                let names = names.read().unwrap_or_else(|e| e.into_inner());
                Self::recorded(&names.configured, model, told)
            }
        };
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

    /// The entries of `model` and its aliases, without an alias that already reads as its model.
    fn recorded(
        configured: &HashMap<String, Registered>,
        model: &str,
        told: &ServedModel,
    ) -> Vec<(String, Registered)> {
        let versioned = |release: &&str| release.contains(|c: char| c.is_ascii_digit());
        let contract = configured
            .get(model)
            .and_then(|held| Some((held.served_contract()?, held.served_contract_names())));
        // What the names it is configured under say of the model, else what its own says.
        let (said, named): (_, BTreeSet<_>) = match contract {
            Some((profile, names)) => (
                profile,
                names.iter().map(|name| Self::release_named(name)).collect(),
            ),
            None => (
                Self::from_model_segments(model),
                [Self::release_named(model)].into(),
            ),
        };
        let decided = named.iter().any(versioned);
        let vendor = told.vendor();
        let loaded =
            vendor.filter(|vendor| !decided && (!said.is_vendor_contract() || said == *vendor));
        let (profile, releases) = match loaded {
            Some(vendor) => (vendor, &told.checkpoints),
            None => (said, &named),
        };
        let known = releases.len() == 1 && releases.iter().all(versioned);

        let mut recorded = Vec::new();
        if let Some(profile) = loaded {
            tracing::info!(
                model,
                ?profile,
                checkpoints = ?told.checkpoints,
                "requests for this model follow the rules of its checkpoint's vendor"
            );
            let vendor_names = told.checkpoints.iter().map(|name| Arc::from(*name));
            recorded.push((
                model.to_owned(),
                Registered::Contract {
                    profile,
                    vendor_names: vendor_names.collect(),
                },
            ));
        } else if !decided && vendor.is_none() && told.checkpoints.len() > 1 {
            tracing::warn!(
                model,
                checkpoints = ?told.checkpoints,
                "requests for this model follow no checkpoint's rules: its workers loaded models \
                 of several vendors, or one does not tell what it loaded"
            );
        }
        for alias in &told.aliases {
            let named = Self::from_model_segments(alias);
            let own_contract = named == profile && profile.is_vendor_contract() && !known;
            let alike = own_contract || *releases == BTreeSet::from([Self::release_named(alias)]);
            // A name can give a vendor's rules to a model of no known vendor.
            let gives = named.is_vendor_contract() && !profile.is_vendor_contract();
            if !configured.contains_key(alias) && (gives || (named == profile && alike)) {
                continue;
            }
            recorded.push((
                alias.clone(),
                Registered::Alias {
                    served: Arc::from(model),
                    profile,
                    own_contract,
                    contract: None,
                    contract_names: Vec::new(),
                },
            ));
        }
        recorded
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::*;
    use crate::{chat::ChatCompletionRequest, profile::for_model_in};

    fn told<const C: usize, const A: usize>(
        checkpoints: [&'static str; C],
        aliases: [&str; A],
    ) -> ServedModel {
        ServedModel {
            checkpoints: checkpoints.into(),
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
    fn a_checkpoint_is_the_release_of_its_type_or_of_its_path_or_its_family() {
        for (path, model_type, release) in [
            ("/mnt/models", Some("kimi_k3"), "kimi-k3"),
            ("moonshotai/Kimi-K3.1-Pro", Some("kimi_k31"), "kimi-k3.1"),
            ("zai-org/GLM-5.3-Flash", Some("glm5_next"), "glm-5.3-flash"),
            ("/models/MiniMax-M3/", Some(""), "minimax-m3"),
            ("/mnt/models", Some("glm_moe_dsa"), "glm"),
            // Another family's model in a folder named for a vendor.
            (
                "/models/kimi-k3-distill",
                Some("qwen3_moe"),
                UNKNOWN_MODEL_ID,
            ),
            ("Qwen/Qwen3-8B", None, UNKNOWN_MODEL_ID),
            ("/mnt/models", None, UNKNOWN_MODEL_ID),
        ] {
            assert_eq!(
                ProviderProfile::checkpoint_release(Some(path), model_type),
                release,
                "{path} {model_type:?}"
            );
        }
        assert_eq!(
            ProviderProfile::checkpoint_release(None, None),
            UNKNOWN_MODEL_ID
        );
    }

    #[test]
    fn every_rule_reads_a_name_and_its_release_alike() {
        let rules: [fn(&str) -> bool; 9] = [
            kimi::is_k2_name,
            kimi::is_k3_name,
            kimi::is_k31_name,
            zai::is_versioned_glm_name,
            zai::uses_sampling_defaults,
            zai::is_forced_thinking_name,
            zai::is_flash_name,
            zai::is_glm54_name,
            minimax::is_m31_flash_name,
        ];
        let names = [
            "Kimi-K2-Instruct",
            "kimi_k2.7",
            "Kimi-K3.10",
            "Kimi-Linear-48B",
            "GLM-4.5-Air",
            "GLM-4.6",
            "GLM-5.2",
            "GLM-5.3-FlashX",
            "GLM-5.30",
            "glm_loop",
            "glm-prod-2",
            "MiniMax-M3.1",
            "MiniMax-M3.1-Flash-FP8",
            "MiniMax-Text-01",
            "llama",
        ];
        for name in names.into_iter().chain(RELEASES.map(|(_, name)| name)) {
            let release = ProviderProfile::release_named(name);
            let vendor = ProviderProfile::from_model_segments;
            assert_eq!(vendor(release), vendor(name), "{name}");
            let read = |name| rules.map(|rule| rule(name));
            assert_eq!(read(release), read(name), "{name} as {release}");
        }
    }

    #[test]
    fn a_model_and_its_alias_follow_the_checkpoint_until_it_is_forgotten() {
        const FOO: &str = "served-follow/foo";
        const BAR: &str = "served-follow/bar";
        // The configuration knew the alias before a worker told what its model is.
        ProviderProfile::register_model_aliases([(BAR, FOO)]);
        let cold = json!({"temperature": 0.3});
        let medium = json!({"thinking": {"type": "enabled", "effort": "medium"}});
        for (checkpoint, medium_refused) in [
            ("kimi-k3", Some("thinking_effort_invalid".to_owned())),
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
        ProviderProfile::set_served_model(FOO, &told(["kimi-k3"], []));
        assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Kimi);
        assert_eq!(ProviderProfile::for_model(BAR), ProviderProfile::Generic);
        ProviderProfile::set_served_model(FOO, &ServedModel::default());
        assert_eq!(refusal_code(FOO, &cold), None);
    }

    #[test]
    fn a_pool_takes_only_the_rules_all_its_checkpoints_share() {
        const POOL: &str = "served-pool/foo";
        for (checkpoints, profile) in [
            (["kimi-k2", "kimi-k3"], ProviderProfile::Kimi),
            (["kimi-k3", "minimax-m3"], ProviderProfile::Generic),
            (["kimi-k3", UNKNOWN_MODEL_ID], ProviderProfile::Generic),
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
        const CONFIGURED: &str = "served-order/foo";
        const FAMILY: &str = "served-order/bar";
        ProviderProfile::register_model_aliases([
            ("served-order/MiniMax-M3", CONFIGURED),
            ("served-order/kimi-fast", FAMILY),
        ]);
        ProviderProfile::set_served_model(CONFIGURED, &told(["kimi-k3"], []));
        assert_eq!(
            ProviderProfile::for_model(CONFIGURED),
            ProviderProfile::Minimax
        );
        for (model, checkpoint, follows) in [
            (FAMILY, "kimi-k3", true),
            ("served-order/kimi-prod-2", "kimi-k3", true),
            ("served-order/kimi-k2-prod", "kimi-k3", false),
            ("served-order/minimax-prod-2", "minimax-m3.1-flash", true),
            ("served-order/MiniMax-M3-prod", "minimax-m3.1-flash", false),
        ] {
            ProviderProfile::set_served_model(model, &told([checkpoint], []));
            let refused = refusal_code(model, &json!({"temperature": 0.3})).is_some();
            let profile = ProviderProfile::for_model(model);
            let reads_checkpoint = refused || profile.allows_small_initial_deltas(model);
            assert_eq!(reads_checkpoint, follows, "{model}");
        }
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
    fn an_alias_has_the_version_of_a_model_whose_release_is_known() {
        const REDIRECTED: &str = "served-known/kimi-k3";
        const CONFIGURED: &str = "served-known/kimi-k3.1";
        const PROD: &str = "served-known/prod";
        ProviderProfile::register_model_aliases([
            (REDIRECTED, "served-known/deepseek-v4-pro"),
            (CONFIGURED, PROD),
        ]);
        let cold = json!({"temperature": 0.3});
        let medium = json!({"thinking": {"type": "enabled", "effort": "medium"}});
        let refused = |code: &str| Some(code.to_owned());
        for (model, checkpoint, alias, fields, code) in [
            ("served-known/Kimi-K2", "kimi-k2", REDIRECTED, &cold, None),
            (
                PROD,
                "kimi-k3.1",
                "served-known/kimi-k3-prod",
                &medium,
                None,
            ),
            (
                "served-known/foo",
                "kimi-k3",
                "served-known/kimi-prod",
                &cold,
                refused("temperature_not_allowed"),
            ),
            (
                "served-known/bar",
                "kimi-k3",
                "served-known/kimi-k2-prod",
                &cold,
                refused("temperature_not_allowed"),
            ),
        ] {
            ProviderProfile::set_served_model(model, &told([checkpoint], [alias]));
            assert_eq!(ProviderProfile::for_model(alias), ProviderProfile::Kimi);
            assert_eq!(refusal_code(alias, fields), code, "{alias} of {model}");
        }
    }

    #[test]
    fn an_alias_keeps_its_own_version_where_the_release_of_its_model_is_not_known() {
        const PROD: &str = "served-version/prod";
        const FLASH: &str = "served-version/glm-5.3-flash";
        const OLDER: &str = "served-version/glm-5.2";
        let is_flash = |name| ProviderProfile::for_model(name).supports_chat_tool_references(name);
        ProviderProfile::register_model_aliases([(FLASH, PROD), (OLDER, PROD)]);
        assert_eq!([FLASH, OLDER].map(is_flash), [true, false]);
        ProviderProfile::set_served_model(PROD, &told(["glm"], [FLASH, OLDER]));
        assert_eq!([FLASH, OLDER].map(is_flash), [true, false]);
    }

    #[test]
    fn a_live_alias_reads_as_its_model_whatever_it_is_configured_for() {
        const PROD: &str = "served-moved/prod";
        const ALIASES: [&str; 2] = ["served-moved/fast", "served-moved/MiniMax-M3"];
        let elsewhere = "served-moved/deepseek-v4-pro";
        ProviderProfile::register_model_aliases(ALIASES.map(|alias| (alias, elsewhere)));
        for (checkpoints, profile) in [
            (["kimi-k3", "kimi-k3.1"], ProviderProfile::Kimi),
            (["kimi-k3", UNKNOWN_MODEL_ID], ProviderProfile::Generic),
        ] {
            ProviderProfile::set_served_model(PROD, &told(checkpoints, ALIASES));
            let read = ALIASES.map(ProviderProfile::for_model);
            assert_eq!(read, [profile; 2], "{checkpoints:?}");
        }
    }

    #[test]
    fn models_whose_names_tell_their_rules_leave_the_table_unset() {
        let local = OnceLock::new();
        for (model, told) in [
            ("moonshotai/Kimi-K3", told(["kimi-k3"], ["kimi-k3-fast"])),
            (
                "llama-prod",
                told([UNKNOWN_MODEL_ID], ["llama-3", "kimi-k3"]),
            ),
            ("llama-prod", ServedModel::default()),
        ] {
            ProviderProfile::set_served_model_in(&local, model, &told);
        }
        assert!(local.get().is_none());
        ProviderProfile::set_served_model_in(&local, "foo", &told(["kimi-k3"], []));
        assert_eq!(for_model_in(&local, "foo"), ProviderProfile::Kimi);
    }
}
