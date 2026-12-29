//! What the registered workers record of the models they serve: the checkpoint behind a name that
//! does not tell it, and the model behind an alias of a model card. It comes before the configured
//! aliases, as it says where a request for a name goes now.

use std::{
    collections::{BTreeSet, HashMap},
    sync::{Arc, OnceLock, RwLock},
};

use super::{kimi, minimax, zai, ProviderProfile, REGISTRY};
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

#[derive(Default)]
struct Served {
    /// The model that a request for an alias reaches.
    aliases: HashMap<String, Arc<str>>,
    /// What the workers of a model loaded, where that decides its rules: releases of one vendor.
    loaded: HashMap<String, (ProviderProfile, BTreeSet<&'static str>)>,
}

/// Unset, and so without a lock to take, while every name served tells its own rules.
static SERVED: OnceLock<RwLock<Served>> = OnceLock::new();

fn read<R>(of: impl FnOnce(&Served) -> Option<R>) -> Option<R> {
    let served = SERVED.get()?.read().unwrap_or_else(|e| e.into_inner());
    of(&served)
}

pub(super) fn behind(alias: &str) -> Option<Arc<str>> {
    read(|served| served.aliases.get(alias).cloned())
}

pub(super) fn loaded<R>(
    model: &str,
    of: impl FnOnce(ProviderProfile, &BTreeSet<&'static str>) -> R,
) -> Option<R> {
    read(|served| {
        let (vendor, releases) = served.loaded.get(model)?;
        Some(of(*vendor, releases))
    })
}

pub(super) fn versioned(release: &str) -> bool {
    release.contains(|c: char| c.is_ascii_digit())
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
    /// ([`Self::register_model_aliases`]) comes before the checkpoints. An alias is judged as
    /// [`Self::for_resolved_model`] judges it for the route.
    pub fn set_served_model(model: &str, told: &ServedModel) {
        Self::set_served_model_in(&SERVED, model, told);
    }

    fn set_served_model_in(entries: &OnceLock<RwLock<Served>>, model: &str, told: &ServedModel) {
        let configured = REGISTRY
            .get()
            .map(|names| names.read().unwrap_or_else(|e| e.into_inner()));
        let configured = |name: &str| configured.as_ref()?.get(name);
        // What the names it is configured under say of the model, else what its own says.
        let by_name = |name: &str| (Self::from_model_segments(name), Self::release_named(name));
        let contract = configured(model)
            .and_then(|held| Some((held.served_contract()?, held.served_contract_names())));
        let (said, decided) = match contract {
            Some((profile, names)) => (
                profile,
                names
                    .iter()
                    .any(|name| versioned(Self::release_named(name))),
            ),
            None => (by_name(model).0, versioned(by_name(model).1)),
        };
        let vendor = told.vendor();
        let loaded =
            vendor.filter(|vendor| !decided && (!said.is_vendor_contract() || said == *vendor));
        if let Some(vendor) = loaded {
            tracing::info!(
                model,
                ?vendor,
                checkpoints = ?told.checkpoints,
                "requests for this model follow the rules of its checkpoint's vendor"
            );
        } else if !decided && vendor.is_none() && told.checkpoints.len() > 1 {
            tracing::warn!(
                model,
                checkpoints = ?told.checkpoints,
                "requests for this model follow no checkpoint's rules: its workers loaded models \
                 of several vendors, or one does not tell what it loaded"
            );
        }
        // An alias that alone reads as it does before its model needs no entry.
        let named = loaded.is_none() && configured(model).is_none();
        let aliases = told.aliases.iter().filter(|alias| {
            let (own, of) = (by_name(alias), by_name(model));
            let gives = own.0.is_vendor_contract() && !of.0.is_vendor_contract();
            !(named && configured(alias).is_none() && (own == of || gives))
        });
        let aliases: Vec<_> = aliases
            .map(|alias| (alias.clone(), Arc::from(model)))
            .collect();
        if loaded.is_none() && aliases.is_empty() && entries.get().is_none() {
            return;
        }
        let served = entries.get_or_init(RwLock::default);
        let served = &mut *served.write().unwrap_or_else(|e| e.into_inner());
        served.aliases.retain(|_, held| **held != *model);
        served.aliases.extend(aliases);
        match loaded {
            Some(vendor) => {
                let releases = told.checkpoints.clone();
                served.loaded.insert(model.to_owned(), (vendor, releases));
            }
            None => {
                served.loaded.remove(model);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::*;
    use crate::chat::ChatCompletionRequest;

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
    fn a_pool_and_its_alias_take_only_the_rules_all_its_checkpoints_share() {
        const POOL: &str = "served-pool/foo";
        const ALIAS: &str = "served-pool/kimi-k3.1";
        let cold = json!({"temperature": 0.3});
        let medium = json!({"thinking": {"type": "enabled", "effort": "medium"}});
        for (checkpoints, cold_refused, medium_refused) in [
            (["kimi-k3", "kimi-k3.1"], true, true),
            (["kimi-k2", "kimi-k3"], false, false),
        ] {
            ProviderProfile::set_served_model(POOL, &told(checkpoints, [ALIAS]));
            for name in [POOL, ALIAS] {
                assert_eq!(ProviderProfile::for_model(name), ProviderProfile::Kimi);
                assert_eq!(refusal_code(name, &cold).is_some(), cold_refused, "{name}");
                assert_eq!(
                    refusal_code(name, &medium).is_some(),
                    medium_refused,
                    "{name}"
                );
            }
        }
        for other in ["minimax-m3", UNKNOWN_MODEL_ID] {
            ProviderProfile::set_served_model(POOL, &told(["kimi-k3", other], []));
            assert_eq!(ProviderProfile::for_model(POOL), ProviderProfile::Generic);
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
        // The name of this model is configured for another one too.
        const CHAINED: &str = "served-version/chained";
        const CHAINED_FLASH: &str = "served-version/chained/glm-5.3-flash";
        let is_flash = |name| ProviderProfile::for_model(name).supports_chat_tool_references(name);
        ProviderProfile::register_model_aliases([
            (FLASH, PROD),
            (OLDER, PROD),
            (CHAINED_FLASH, CHAINED),
            (CHAINED, "served-version/backup"),
        ]);
        let names = [FLASH, OLDER, CHAINED_FLASH];
        assert_eq!(names.map(is_flash), [true, false, true]);
        ProviderProfile::set_served_model(PROD, &told(["glm"], [FLASH, OLDER]));
        ProviderProfile::set_served_model(CHAINED, &told(["glm"], [CHAINED_FLASH]));
        assert_eq!(names.map(is_flash), [true, false, true]);
    }

    #[test]
    fn a_live_alias_reads_as_its_model_whatever_it_is_configured_for() {
        const PROD: &str = "served-moved/prod";
        const FAST: &str = "served-moved/fast";
        const VENDOR: &str = "served-moved/MiniMax-M3";
        const AGREES: &str = "served-moved/kimi-k3";
        let elsewhere = "served-moved/deepseek-v4-pro";
        ProviderProfile::register_model_aliases([
            (FAST, elsewhere),
            (VENDOR, elsewhere),
            (AGREES, "served-moved/Kimi-K3"),
        ]);
        let read = |checkpoints| {
            ProviderProfile::set_served_model(PROD, &told(checkpoints, [FAST, VENDOR, AGREES]));
            [FAST, VENDOR, AGREES].map(ProviderProfile::for_model)
        };
        use ProviderProfile::{Generic, Kimi};
        assert_eq!(read(["kimi-k3", "kimi-k3.1"]), [Kimi; 3]);
        // A name can still give its vendor's rules to a model of no known vendor.
        assert_eq!(
            read(["kimi-k3", UNKNOWN_MODEL_ID]),
            [Generic, Generic, Kimi]
        );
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
        assert!(local.get().is_some());
    }
}
