use std::collections::BTreeMap;

use super::{
    BindingSpec, ExplainSpec, KeySourceSpec, PlanName, PlansSpec, PolicySpec, ProfileNames,
    RoutingKeySpec, SpecError, ViewSpec, API_VERSION,
};
pub use crate::names::PRESETS;
use crate::policies;

/// Must be the gateway's routing-key header; the host feeds the key it resolved under it.
pub const MANUAL_SESSION_HEADER: &str = "x-smg-routing-key";

/// Must match how the gateway's policy of that name reads its key sources at its defaults.
fn preset_routing_key(name: &str) -> Option<RoutingKeySpec> {
    let header = |name: &str, client| KeySourceSpec {
        header: Some(name.to_string()),
        client,
        ..KeySourceSpec::default()
    };
    let sources = match name {
        "prefix_hash" => policies::prefix_hash::key_sources(header),
        "consistent_hashing" => policies::consistent_hashing::key_sources(header),
        "manual" => policies::manual::key_sources(header),
        _ => return None,
    };
    Some(RoutingKeySpec {
        sources,
        strip_lineage: false,
    })
}

impl PolicySpec {
    /// A spec of one preset profile bound to every model under the `single` plan.
    pub fn preset(name: &str) -> Result<Self, SpecError> {
        let profile = match name {
            "random" => policies::random::profile(),
            "round_robin" => policies::round_robin::profile(),
            "passthrough" => policies::passthrough::profile(),
            "power_of_two" => policies::power_of_two::profile(),
            "least_load" => policies::least_load::profile(),
            "consistent_hashing" => policies::consistent_hashing::profile(),
            "prefix_hash" => policies::prefix_hash::profile(),
            "manual" => policies::manual::profile(),
            "cache_aware" => policies::cache_aware::profile(),
            "bucket" => policies::bucket::profile(),
            other => return Err(SpecError::UnknownPreset(other.to_string())),
        };
        let manual = name == "manual";
        let mut sessions = BTreeMap::new();
        if manual {
            sessions.insert(name.to_string(), policies::manual::sessions());
        }
        let view = ViewSpec {
            headers: if manual {
                policies::manual::view_headers()
            } else {
                vec![]
            },
            routing_key: preset_routing_key(name),
            ..ViewSpec::default()
        };
        let mut profiles = BTreeMap::new();
        profiles.insert(name.to_string(), profile);
        Ok(Self {
            api_version: API_VERSION.to_string(),
            generation: 1,
            kind: None,
            for_copies: Default::default(),
            view,
            index: BTreeMap::new(),
            signals: BTreeMap::new(),
            plugins: BTreeMap::new(),
            profiles,
            sessions,
            admissions: BTreeMap::new(),
            tenants: BTreeMap::new(),
            plans: PlansSpec::default(),
            bindings: vec![BindingSpec {
                profile: Some(ProfileNames::One(name.to_string())),
                sessions: manual.then(|| name.to_string()),
                ..BindingSpec::default()
            }],
            explain: ExplainSpec::default(),
        })
    }

    /// A pair spec: `prefill` and `decode` presets under the `pd-pair` plan, with the capacity and
    /// room filters in front of each side.
    pub fn pair_presets(prefill: &str, decode: &str) -> Result<Self, SpecError> {
        let mut spec = Self::preset(prefill)?;
        let decode_spec = Self::preset(decode)?;
        let mut prefill_profile = spec.profiles.remove(prefill).ok_or(SpecError::Empty)?;
        prefill_profile.filter.insert(2, "has-capacity".into());
        let mut decode_profile = decode_spec
            .profiles
            .get(decode)
            .cloned()
            .ok_or(SpecError::Empty)?;
        decode_profile.filter.insert(2, "has-room".into());
        spec.profiles.clear();
        // A pair of presets names no sticky rule: the first preset's own
        // goes with the binding that named it.
        spec.sessions.clear();
        spec.profiles.insert("prefill".into(), prefill_profile);
        spec.profiles.insert("decode".into(), decode_profile);
        let mut sides = BTreeMap::new();
        sides.insert("prefill".to_string(), "prefill".to_string());
        sides.insert("decode".to_string(), "decode".to_string());
        spec.bindings = vec![BindingSpec {
            plan: Some(PlanName::PdPair),
            profile: Some(ProfileNames::Sides(sides)),
            ..BindingSpec::default()
        }];
        // One request, one key: the sides' session sources are the one
        // header, and the hash ring's side adds its client sources.
        spec.view.routing_key = [prefill, decode]
            .into_iter()
            .filter_map(preset_routing_key)
            .max_by_key(|key| key.sources.len());
        Ok(spec)
    }

    /// An encode-prefill-decode spec: the `encode` preset over the encode pool and the pair presets
    /// of [`PolicySpec::pair_presets`], under the `epd` plan.
    pub fn epd_presets(encode: &str, prefill: &str, decode: &str) -> Result<Self, SpecError> {
        let mut spec = Self::pair_presets(prefill, decode)?;
        let encode_profile = Self::preset(encode)?
            .profiles
            .remove(encode)
            .ok_or(SpecError::Empty)?;
        spec.profiles.insert("encode".into(), encode_profile);
        let binding = spec.bindings.first_mut().ok_or(SpecError::Empty)?;
        binding.plan = Some(PlanName::Epd);
        if let Some(ProfileNames::Sides(sides)) = &mut binding.profile {
            sides.insert("encode".to_string(), "encode".to_string());
        }
        Ok(spec)
    }
}
