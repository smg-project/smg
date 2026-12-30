//! What the registered workers record of the models they serve: the checkpoint behind a name that
//! does not tell it, and the model behind an alias of a model card. It comes before the configured
//! aliases, as it says where a request for a name goes now.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{Arc, Mutex, OnceLock, RwLock},
};

use super::{kimi, minimax, zai, ProviderProfile, REGISTRY};
use crate::UNKNOWN_MODEL_ID;

type Release = (ProviderProfile, &'static str, fn(&str) -> bool);

/// The releases that the version rules tell apart, from a vendor's fewest rules to its most. A name
/// has the last one that takes it. A rule for another release needs its row here.
const RELEASES: [Release; 14] = [
    (ProviderProfile::Kimi, "kimi", |_| true),
    (ProviderProfile::Kimi, "kimi-k2", kimi::is_k2_name),
    (ProviderProfile::Kimi, "kimi-k3", kimi::is_k3_name),
    (ProviderProfile::Kimi, "kimi-k3.1", kimi::is_k31_name),
    (ProviderProfile::Zai, "glm", |_| true),
    (ProviderProfile::Zai, "glm-4", zai::is_versioned_glm_name),
    (ProviderProfile::Zai, "glm-5", zai::uses_sampling_defaults),
    (ProviderProfile::Zai, "glm-5.3", zai::is_glm53_name),
    (ProviderProfile::Zai, "glm-5.3-flash", zai::is_flash_name),
    (ProviderProfile::Zai, "glm-5.4", zai::is_glm54_name),
    (ProviderProfile::Minimax, "minimax", |_| true),
    (
        ProviderProfile::Minimax,
        "minimax-m3",
        minimax::is_versioned_name,
    ),
    (
        ProviderProfile::Minimax,
        "minimax-m3.1-flash",
        minimax::is_m31_flash_name,
    ),
    (ProviderProfile::DeepSeek, "deepseek-v4-pro", |_| true),
];

/// The `model_type`s that tell one release. Any other type tells a family alone.
const MODEL_TYPES: [(&str, &str); 8] = [
    ("kimi_k2", "kimi-k2"),
    ("kimi_k25", "kimi-k2"),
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

/// What is known of a name that the workers serve, all of one moment.
#[derive(Clone)]
pub(super) struct Live {
    /// The model that a request for the name reaches.
    model: Arc<str>,
    pub(super) profile: ProviderProfile,
    /// The release the workers of the model loaded, where that decides the rules.
    loaded: Option<&'static str>,
}

impl Live {
    pub(super) fn is_of(&self, model: &str) -> bool {
        *self.model == *model
    }

    pub(super) fn holds(&self, name: &str, matches: impl Fn(&str) -> bool) -> bool {
        self.profile
            .is_live_series(name, Some(&self.model), self.loaded, matches)
    }
}

type Names = HashMap<String, Live>;

/// Unset, and so without a lock to take, while every name served tells its own rules.
static SERVED: OnceLock<RwLock<Names>> = OnceLock::new();

pub(super) fn live(name: &str) -> Option<Live> {
    let served = SERVED.get()?.read().unwrap_or_else(|e| e.into_inner());
    served.get(name).cloned()
}

/// The model that the route found behind a name, and the release its workers loaded.
pub(super) struct Found<'a> {
    /// `None` where the request was parsed as this very model.
    pub(super) model: Option<Cow<'a, str>>,
    pub(super) loaded: Option<&'static str>,
}

/// A model that took its name over from an alias has the alias's entry until the next event, and
/// the request was parsed as the alias. So it goes on as one: of the model itself where the names
/// of that tell its rules, else of the one the alias had.
pub(super) fn found<'a>(requested: &'a str, canonical: Option<&'a str>) -> Found<'a> {
    let model = canonical.unwrap_or(requested);
    let (model, loaded) = match live(model) {
        Some(own) if own.is_of(model) => (canonical.map(Cow::Borrowed), own.loaded),
        Some(alias) if canonical.is_none() => {
            if Named::of(requested).leaves_open(alias.profile) {
                (Some(alias.model.to_string().into()), alias.loaded)
            } else {
                (Some(requested.into()), None)
            }
        }
        _ => (canonical.map(Cow::Borrowed), None),
    };
    Found { model, loaded }
}

pub(super) fn versioned(release: &str) -> bool {
    release.contains(|c: char| c.is_ascii_digit())
}

/// What the names of a model say of it: those it is configured under, else its own.
struct Named {
    vendor: ProviderProfile,
    releases: Vec<&'static str>,
}

impl Named {
    fn of(model: &str) -> Self {
        let configured = REGISTRY.get().and_then(|names| {
            let names = names.read().unwrap_or_else(|e| e.into_inner());
            let held = names.get(model)?;
            let releases = held.served_contract_names().iter();
            Some(Self {
                vendor: held.served_contract()?,
                releases: releases
                    .map(|name| ProviderProfile::release_named(name))
                    .collect(),
            })
        });
        configured.unwrap_or_else(|| Self {
            vendor: ProviderProfile::from_model_segments(model),
            releases: vec![ProviderProfile::release_named(model)],
        })
    }

    fn tells_release(&self) -> bool {
        self.releases.iter().all(|release| versioned(release))
    }

    fn tells_other_vendor(&self, vendor: ProviderProfile) -> bool {
        self.vendor.is_vendor_contract() && self.vendor != vendor
    }

    fn leaves_open(&self, vendor: ProviderProfile) -> bool {
        !self.tells_release() && !self.tells_other_vendor(vendor)
    }

    fn contradicts(&self, loaded: &str) -> bool {
        let vendor = ProviderProfile::from_model_segments(loaded);
        let told = self.releases.iter().any(|release| versioned(release));
        let other_release = || told && versioned(loaded) && !self.releases.contains(&loaded);
        vendor.is_vendor_contract() && (self.tells_other_vendor(vendor) || other_release())
    }
}

impl ProviderProfile {
    /// One name for all the names that the version rules read alike.
    fn release_named(name: &str) -> &'static str {
        let vendor = Self::from_model_segments(name);
        let mut releases = RELEASES.iter().rev();
        let named = releases.find(|(of, _, takes)| *of == vendor && takes(name));
        named.map_or(UNKNOWN_MODEL_ID, |(_, release, _)| release)
    }

    /// The release a checkpoint is: the one its `model_type` tells, else what the last segment of
    /// its path names where that is a model of the type's vendor, else the type's family.
    /// [`UNKNOWN_MODEL_ID`] stands for a checkpoint of no known vendor.
    pub fn checkpoint_release(path: Option<&str>, model_type: Option<&str>) -> &'static str {
        let mut types = MODEL_TYPES.iter();
        if let Some((_, name)) = types.find(|(of, _)| model_type == Some(of)) {
            return Self::release_named(name);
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

    /// Record what the workers of each model tell of it, in place of what they told before. An
    /// empty [`ServedModel`] forgets the model. A version in the model's own name comes before the
    /// checkpoints, as do, where that names no vendor, its configured aliases where each tells one
    /// ([`Self::register_model_aliases`]). An alias is judged as the route judges it.
    pub fn set_served_models(told: &BTreeMap<&str, &ServedModel>) {
        if told.is_empty() {
            return;
        }
        // One writer at a time: the names it finds to replace are still there when it does.
        static WRITER: Mutex<()> = Mutex::new(());
        let _writer = WRITER.lock().unwrap_or_else(|e| e.into_inner());
        Self::set_served_models_in(&SERVED, told);
    }

    fn set_served_models_in(
        entries: &OnceLock<RwLock<Names>>,
        told: &BTreeMap<&str, &ServedModel>,
    ) {
        let configured = |name: &str| {
            REGISTRY.get().is_some_and(|names| {
                let names = names.read().unwrap_or_else(|e| e.into_inner());
                names.contains_key(name)
            })
        };
        let mut recorded = Vec::new();
        for (&model, told) in told {
            let loaded = Self::loaded_release(model, told);
            let mut record = |name: &str| {
                let live = Live {
                    model: Arc::from(model),
                    profile: Self::for_live_alias(name, model, loaded),
                    loaded,
                };
                recorded.push((name.to_owned(), live));
            };
            if loaded.is_some() {
                record(model);
            }
            let plain = loaded.is_none() && !configured(model);
            for alias in &told.aliases {
                // An alias that reads as its model by its name alone needs no entry, nor does one
                // that gives its vendor's rules to a model of no known vendor.
                let of = |name| (Self::from_model_segments(name), Self::release_named(name));
                let (named, own) = (of(alias), of(model));
                let gives = named.0.is_vendor_contract() && !own.0.is_vendor_contract();
                if !plain || configured(alias) || !(named == own || gives) {
                    record(alias);
                }
            }
        }
        // Searched under the shared lock, so that the parser waits for the change alone.
        let replaced = entries.get().map(|served| {
            let served = served.read().unwrap_or_else(|e| e.into_inner());
            let aliases: BTreeSet<_> = told.values().flat_map(|told| &told.aliases).collect();
            let names = served.iter().filter(|(name, live)| {
                let told = |model: &str| told.contains_key(model);
                told(name) || told(&live.model) || aliases.contains(name)
            });
            names.map(|(name, _)| name.clone()).collect::<Vec<_>>()
        });
        let replaced = replaced.unwrap_or_default();
        if replaced.is_empty() && recorded.is_empty() {
            return;
        }
        let served = entries.get_or_init(RwLock::default);
        let mut served = served.write().unwrap_or_else(|e| e.into_inner());
        for name in &replaced {
            served.remove(name);
        }
        served.extend(recorded);
    }

    /// The release that decides the rules of `model`: the one with the fewest rules of all that
    /// its workers loaded.
    fn loaded_release(model: &str, told: &ServedModel) -> Option<&'static str> {
        let named = Named::of(model);
        // One release stands for all that the rules read alike, as `minimax-m3` for M2.
        let read_as = &told.checkpoints;
        if read_as.iter().any(|loaded| named.contradicts(loaded)) {
            tracing::warn!(
                model,
                ?read_as,
                "requests for this model follow its name or its configured aliases, not what \
                 some of its workers loaded"
            );
            return None;
        }
        if named.tells_release() {
            return None;
        }
        let Some(vendor) = told.vendor() else {
            if read_as.len() > 1 {
                tracing::warn!(
                    model,
                    ?read_as,
                    "requests for this model follow no checkpoint's rules: its workers loaded \
                     models of several vendors, or one does not tell what it loaded"
                );
            }
            return None;
        };
        tracing::info!(
            model,
            ?vendor,
            ?read_as,
            "requests for this model follow the rules of its checkpoint's vendor"
        );
        let mut releases = RELEASES.iter().map(|(_, release, _)| *release);
        releases.find(|release| read_as.contains(release))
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

    fn set(model: &str, told: &ServedModel) {
        ProviderProfile::set_served_models(&BTreeMap::from([(model, told)]));
    }

    fn parse(model: &str, fields: &Value) -> Result<ChatCompletionRequest, String> {
        let mut body = json!({"model": model, "messages": [{"role": "user", "content": "hi"}]});
        let fields = fields.as_object().expect("fields").clone();
        body.as_object_mut().expect("a body").extend(fields);
        let mut request: ChatCompletionRequest = serde_json::from_value(body).expect("a request");
        let profile = ProviderProfile::for_model(model);
        profile.normalize_chat(&mut request);
        let refused = profile.validate_chat(&request).err();
        refused.map_or(Ok(request), |refused| Err(refused.code.into_owned()))
    }

    fn refusal_code(model: &str, fields: &Value) -> Option<String> {
        parse(model, fields).err()
    }

    #[test]
    fn a_checkpoint_is_the_release_of_its_type_or_of_its_path_or_its_family() {
        for (path, model_type, release) in [
            ("/mnt/models", Some("kimi_k2"), "kimi-k2"),
            ("/mnt/models", Some("kimi_k25"), "kimi-k2"),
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
        let rules: [fn(&str) -> bool; 7] = [
            kimi::is_k3_name,
            kimi::is_k31_name,
            zai::uses_sampling_defaults,
            zai::is_forced_thinking_name,
            zai::is_flash_name,
            zai::is_glm54_name,
            minimax::is_m31_flash_name,
        ];
        let read = |name| rules.map(|rule| rule(name));
        for pair in RELEASES.windows(2).filter(|pair| pair[0].0 == pair[1].0) {
            let (fewer, more) = (read(pair[0].1), read(pair[1].1));
            let kept = fewer.iter().zip(more).all(|(held, holds)| !held || holds);
            assert!(kept, "{} has every rule of {}", pair[1].1, pair[0].1);
        }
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
        let releases = RELEASES.map(|(_, release, _)| release);
        let typed = MODEL_TYPES.map(|(_, release)| release);
        for name in names.into_iter().chain(releases).chain(typed) {
            let release = ProviderProfile::release_named(name);
            let vendor = ProviderProfile::from_model_segments;
            assert_eq!(vendor(release), vendor(name), "{name}");
            let versioned = [zai::is_versioned_glm_name, kimi::is_k2_name].map(|is| is(name));
            assert_eq!(read(release), read(name), "{name} as {release}");
            assert_eq!(
                [zai::is_versioned_glm_name, kimi::is_k2_name].map(|is| is(release)),
                versioned
            );
        }
    }

    #[test]
    fn a_model_and_its_alias_follow_the_checkpoint_until_it_is_forgotten() {
        const FOO: &str = "served-follow/foo";
        const BAR: &str = "served-follow/bar";
        ProviderProfile::register_model_aliases([(BAR, FOO)]);
        let cold = json!({"temperature": 0.3});
        let medium = json!({"thinking": {"type": "enabled", "effort": "medium"}});
        for (checkpoint, medium_refused) in [
            ("kimi-k3", Some("thinking_effort_invalid".to_owned())),
            ("kimi-k3.1", None),
        ] {
            set(FOO, &told([checkpoint], [BAR]));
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
        set(FOO, &told(["kimi-k3"], []));
        assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Kimi);
        assert_eq!(ProviderProfile::for_model(BAR), ProviderProfile::Generic);
        set(FOO, &ServedModel::default());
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
            set(POOL, &told(checkpoints, [ALIAS]));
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
            set(POOL, &told(["kimi-k3", other], []));
            assert_eq!(ProviderProfile::for_model(POOL), ProviderProfile::Generic);
        }
    }

    #[test]
    fn a_release_in_the_name_and_a_configured_alias_come_before_the_checkpoint() {
        const CONFIGURED: &str = "served-order/foo";
        const FAMILY: &str = "served-order/bar";
        const BOTH: &str = "served-order/baz";
        ProviderProfile::register_model_aliases([
            ("served-order/MiniMax-M3", CONFIGURED),
            ("served-order/kimi-fast", FAMILY),
            ("served-order/kimi-k3", BOTH),
            ("served-order/kimi-prod", BOTH),
        ]);
        set(CONFIGURED, &told(["kimi-k3"], []));
        assert_eq!(
            ProviderProfile::for_model(CONFIGURED),
            ProviderProfile::Minimax
        );
        for (model, checkpoint, follows) in [
            (FAMILY, "kimi-k3", true),
            (BOTH, "kimi-k3", true),
            (BOTH, "kimi-k3.1", false),
            ("served-order/kimi-prod-2", "kimi-k3", true),
            ("served-order/kimi-k2-prod", "kimi-k3", false),
            ("served-order/minimax-prod-2", "minimax-m3.1-flash", true),
            ("served-order/MiniMax-M3-prod", "minimax-m3.1-flash", false),
        ] {
            set(model, &told([checkpoint], []));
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
            set(model, &told([], [alias]));
            assert_eq!(ProviderProfile::for_model(alias), profile, "{alias}");
        }
    }

    #[test]
    fn an_alias_has_the_version_of_a_model_whose_release_is_known() {
        const REDIRECTED: &str = "served-known/kimi-k3";
        const CONFIGURED: &str = "served-known/kimi-k3.1";
        const PROD: &str = "served-known/prod";
        const FAST: &str = "served-known/fast";
        ProviderProfile::register_model_aliases([
            (REDIRECTED, "served-known/deepseek-v4-pro"),
            (CONFIGURED, PROD),
            ("served-known/kimi-k2-fast", FAST),
        ]);
        let cold = json!({"temperature": 0.3});
        let medium = json!({"thinking": {"type": "enabled", "effort": "medium"}});
        let refused = |code: &str| Some(code.to_owned());
        for (model, checkpoint, alias, fields, code) in [
            ("served-known/Kimi-K2", "kimi-k2", REDIRECTED, &cold, None),
            (FAST, "kimi-k2", "served-known/kimi-k3-fast", &cold, None),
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
            set(model, &told([checkpoint], [alias]));
            assert_eq!(ProviderProfile::for_model(alias), ProviderProfile::Kimi);
            assert_eq!(refusal_code(alias, fields), code, "{alias} of {model}");
        }
    }

    #[test]
    fn an_alias_keeps_its_own_version_where_the_release_of_its_model_is_not_known() {
        const PROD: &str = "served-version/prod";
        const FLASH: &str = "served-version/glm-5.3-flash";
        const OLDER: &str = "served-version/glm-5.2";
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
        set(PROD, &told(["glm"], [FLASH, OLDER]));
        set(CHAINED, &told(["glm"], [CHAINED_FLASH]));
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
            set(PROD, &told(checkpoints, [FAST, VENDOR, AGREES]));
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
    fn a_model_takes_over_the_alias_of_its_name() {
        const OWNER: &str = "served-taken/owner";
        const PROD: &str = "served-taken/prod";
        for (checkpoint, profile) in [
            ("glm-5.3", ProviderProfile::Zai),
            (UNKNOWN_MODEL_ID, ProviderProfile::Generic),
        ] {
            set(OWNER, &told(["kimi-k3"], [PROD]));
            assert_eq!(ProviderProfile::for_model(PROD), ProviderProfile::Kimi);
            set(PROD, &told([checkpoint], []));
            assert_eq!(ProviderProfile::for_model(PROD), profile);
        }
    }

    #[test]
    fn a_model_that_took_over_an_alias_has_the_rules_of_its_names_or_else_of_the_alias() {
        use ProviderProfile::{Kimi, Zai};
        const PRO: &str = "deepseek-v4-pro";
        ProviderProfile::register_model_aliases([
            ("served-handoff/kimi-k3-fast", "served-handoff/configured"),
            ("served-handoff/glm-prod", "served-handoff/kimi-k3-away"),
        ]);
        let cold = json!({"temperature": 0.3});
        let greedy = json!({"top_p": 0});
        let medium = json!({"thinking": {"type": "enabled", "effort": "medium"}});
        let too_low = Some("decimal_below_min_value");
        let not_of_k3 = Some("thinking_effort_invalid");
        for (name, owner, checkpoint, fields, profile, code) in [
            ("prod", "foo", "glm-5.4", &greedy, Zai, None),
            ("live", "GLM-5.4", UNKNOWN_MODEL_ID, &greedy, Zai, None),
            ("glm-5.2", "foo", "glm-5.4", &greedy, Zai, too_low),
            ("kimi-k3", "bar", "kimi-k3.1", &medium, Kimi, not_of_k3),
            ("configured", "bar", "kimi-k3.1", &medium, Kimi, not_of_k3),
            ("glm-5.3", PRO, PRO, &json!({}), Zai, None),
            ("glm-prod", "baz", "minimax-m3", &cold, Zai, None),
        ] {
            let [name, owner] = [name, owner].map(|name| format!("served-handoff/{name}"));
            set(&owner, &told([checkpoint], [&name]));
            let mut request = parse(&name, fields).expect("the owner takes it");
            let sampling = (request.top_p, request.top_k);
            if fields == &greedy {
                assert_eq!(sampling, (Some(1.0), Some(1)), "{name}");
            }

            let routed = ProviderProfile::for_resolved_model(&name, None);
            assert_eq!(routed, profile, "{name}");
            let prepared = routed.prepare_resolved_chat(&mut request, &name, None);
            let refused = prepared.err().map(|refused| refused.code);
            assert_eq!(refused.as_deref(), code, "{name}");
            if code.is_none() && fields == &greedy {
                assert_eq!((request.top_p, request.top_k), sampling, "{name}");
            }
        }
    }

    #[test]
    fn a_model_that_took_over_an_alias_reads_the_request_again() {
        const PRO: &str = "served-reread/deepseek-v4-pro";
        set("served-reread/foo", &told(["minimax-m3"], [PRO]));
        let off = json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"});
        let mut request = parse(PRO, &off).expect("MiniMax takes it");
        let routed = ProviderProfile::for_resolved_model(PRO, None);
        let prepared = routed.prepare_resolved_chat(&mut request, PRO, None);
        assert_eq!(prepared, Ok(()));
        // DeepSeek's template reads the effort before the toggle, unless this says no.
        let kwargs = request.chat_template_kwargs.unwrap_or_default();
        assert_eq!(kwargs.get("thinking"), Some(&json!(false)));
    }

    #[test]
    fn a_name_that_becomes_an_alias_keeps_nothing_of_the_model_it_was() {
        const PROD: &str = "served-became/prod";
        set(PROD, &told(["kimi-k3"], []));
        assert_eq!(ProviderProfile::for_model(PROD), ProviderProfile::Kimi);
        set("served-became/llama", &told([UNKNOWN_MODEL_ID], [PROD]));
        assert_eq!(ProviderProfile::for_model(PROD), ProviderProfile::Generic);
    }

    #[test]
    fn a_request_whose_name_changes_hands_is_read_by_one_model_alone() {
        const PRO: &str = "served-change/deepseek-v4-pro";
        let off = json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"});
        set("served-change/foo", &told(["minimax-m3"], [PRO]));
        let mut request = parse(PRO, &off).expect("MiniMax takes it");
        // The event comes between ingress and the route.
        set("served-change/foo", &ServedModel::default());
        let resolved = ProviderProfile::resolve(PRO, None);
        assert_eq!(resolved.prepare_chat(&mut request), Ok(()));
        let kwargs = request.chat_template_kwargs.unwrap_or_default();
        assert_eq!(kwargs.get("thinking"), Some(&json!(false)));

        const PROD: &str = "served-change/prod";
        set("served-change/bar", &told(["glm-5.3"], [PROD]));
        let mut request = parse(PROD, &json!({"reasoning_effort": "medium"})).expect("GLM's");
        let resolved = ProviderProfile::resolve(PROD, None);
        set(PROD, &told(["deepseek-v4-pro"], []));
        assert_eq!(resolved.prepare_chat(&mut request), Ok(()));
        assert_eq!(request.reasoning_effort.as_deref(), Some("high"));

        const BAZ: &str = "served-change/baz";
        set(BAZ, &told(["minimax-m3"], []));
        let root = json!({"messages": [{"role": "root", "content": "be brief"}, {"role": "user", "content": "hi"}]});
        let mut request = parse(BAZ, &root).expect("MiniMax takes a root message");
        set(BAZ, &told(["kimi-k3"], []));
        let refused = ProviderProfile::resolve(BAZ, None).prepare_chat(&mut request);
        assert_eq!(
            refused.map_err(|e| e.code.into_owned()),
            Err("invalid_role".to_owned())
        );
    }

    #[test]
    fn names_contradict_a_checkpoint_of_another_vendor_or_release() {
        const FOO: &str = "served-contradict/foo";
        ProviderProfile::register_model_aliases([("served-contradict/kimi-k3", FOO)]);
        for (model, checkpoint, contradict) in [
            (FOO, "kimi-k3", false),
            (FOO, "kimi", false),
            (FOO, UNKNOWN_MODEL_ID, false),
            (FOO, "kimi-k3.1", true),
            (FOO, "glm", true),
            ("GLM-5.3", "glm-5.4", true),
            ("kimi-prod", "kimi-k3", false),
            ("kimi-prod", UNKNOWN_MODEL_ID, false),
            ("kimi-prod", "glm-5.4", true),
            ("llama-prod", "glm-5.4", false),
        ] {
            let said = Named::of(model).contradicts(checkpoint);
            assert_eq!(said, contradict, "{model} on {checkpoint}");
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
            ProviderProfile::set_served_models_in(&local, &BTreeMap::from([(model, &told)]));
        }
        assert!(local.get().is_none());
        let foo = told(["kimi-k3"], []);
        ProviderProfile::set_served_models_in(&local, &BTreeMap::from([("foo", &foo)]));
        assert!(local.get().is_some());
    }
}
