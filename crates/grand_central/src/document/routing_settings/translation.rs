use std::{cmp::Ordering, collections::BTreeMap, mem, slice};

use serde::Serialize;

use super::{
    unsupported, ConnectionModeSetting, Labelled, LoadMetricSetting, ModeSettings, PolicySettings,
    RoutingSettings, RoutingSettingsError,
};
use crate::{
    document::spec::{
        Admission, AdmissionLoadLimit, Assignment, BindingSpec, BoundedLoadParams, BucketParams,
        ConsistentHashParams, IndexKind, IndexSpec, KeySourceSpec, KvPressureParams,
        LeastLoadParams, OverloadSpec, PolicySpec, PrefixAffinityParams, ProfileNames, ProfileSpec,
        Recovery, RoutingKeySpec, RulePlaced, ScoreSpec, ScoreStage, SessionsSpec, SpecError,
        SpillParams, ViewSpec, WarmupSliceParams, MANUAL_SESSION_HEADER, MAX_HEADERS,
        MAX_KEY_SOURCES,
    },
    engine::view::threshold_permille,
    policies::{
        bucket,
        cache_aware::{
            Gates, DEFAULT_THRESHOLD, DEFAULT_WARMUP_BLOCKS, DEFAULT_WARMUP_DIVERT_EVERY,
            DEFAULT_WARMUP_SECS, DEFAULT_WARMUP_SHARE, DEFAULT_WARMUP_THIN_RATIO,
        },
        consistent_hashing::target_source,
        manual,
        power_of_two::PowerOfTwoMetric,
    },
    stages::scorers::{
        DEFAULT_KV_PRESSURE_WEIGHT, DEFAULT_MEAN_PREFILL_TOKENS, DEFAULT_THROUGHPUT,
    },
};

impl ModeSettings {
    fn prefill_policy<'a>(&'a self, main: &'a PolicySettings) -> &'a PolicySettings {
        match self {
            Self::PrefillDecode { prefill_policy, .. }
            | Self::EncodePrefillDecode { prefill_policy, .. } => {
                prefill_policy.as_ref().unwrap_or(main)
            }
            Self::Regular | Self::Provider(_) => main,
        }
    }

    fn decode_policy<'a>(&'a self, main: &'a PolicySettings) -> &'a PolicySettings {
        match self {
            Self::PrefillDecode { decode_policy, .. }
            | Self::EncodePrefillDecode { decode_policy, .. } => {
                decode_policy.as_ref().unwrap_or(main)
            }
            Self::Regular | Self::Provider(_) => main,
        }
    }

    fn encode_policy<'a>(&'a self, unnamed: &'a PolicySettings) -> &'a PolicySettings {
        match self {
            Self::EncodePrefillDecode { encode_policy, .. } => {
                encode_policy.as_ref().unwrap_or(unnamed)
            }
            Self::Regular | Self::PrefillDecode { .. } | Self::Provider(_) => unnamed,
        }
    }
}

static ENCODE_DEFAULT: PolicySettings = PolicySettings::ConsistentHashing;

const ENCODE_SIDE: &str = "encode";

type Side<'a> = (&'static str, &'a PolicySettings);

pub(super) type Planned<'a> = (PolicySpec, Vec<Vec<Side<'a>>>);

pub(super) fn presets(config: &RoutingSettings) -> Result<Planned<'_>, RoutingSettingsError> {
    let (mode, main) = (&config.mode, &config.policy);
    let (prefill, decode) = (mode.prefill_policy(main), mode.decode_policy(main));
    let regular = || -> Result<_, RoutingSettingsError> {
        Ok((PolicySpec::preset(main.name())?, vec![(main.name(), main)]))
    };
    let (document, sides) = match mode {
        ModeSettings::Regular => regular()?,
        ModeSettings::PrefillDecode {
            prefill_policy: _,
            decode_policy: _,
        } => (
            PolicySpec::pair_presets(prefill.name(), decode.name())?,
            vec![("prefill", prefill), ("decode", decode)],
        ),
        ModeSettings::EncodePrefillDecode {
            encode_policy: _,
            prefill_policy: _,
            decode_policy: _,
        } => {
            let encode = mode.encode_policy(&ENCODE_DEFAULT);
            (
                PolicySpec::epd_presets(encode.name(), prefill.name(), decode.name())?,
                vec![
                    (ENCODE_SIDE, encode),
                    ("prefill", prefill),
                    ("decode", decode),
                ],
            )
        }
        ModeSettings::Provider(_) => match config.provider_alone() {
            Some(provider) => return Err(provider_mode(provider)),
            None => regular()?,
        },
    };
    Ok((document, vec![sides]))
}

/// In HTTP pair mode even a single router needs both families: the gateway routes token counts to
/// one prefill worker under the main policy.
pub(super) fn both_families(
    config: &RoutingSettings,
) -> Result<Option<Planned<'_>>, RoutingSettingsError> {
    let (mode, main) = (&config.mode, &config.policy);
    let (both, encode) = match mode {
        ModeSettings::Regular | ModeSettings::Provider(_) => (config.enable_igw, None),
        ModeSettings::PrefillDecode {
            prefill_policy: _,
            decode_policy: _,
        } => (
            config.enable_igw || config.connection_mode == ConnectionModeSetting::Http,
            None,
        ),
        ModeSettings::EncodePrefillDecode {
            encode_policy: _,
            prefill_policy: _,
            decode_policy: _,
        } => (config.enable_igw, Some(mode.encode_policy(&ENCODE_DEFAULT))),
    };
    if !both {
        return Ok(None);
    }
    families(mode, main, encode).map(Some)
}

pub(super) fn three_sided<'a>(
    mode: &'a ModeSettings,
    main: &'a PolicySettings,
    many_routers: bool,
) -> Result<Option<Planned<'a>>, RoutingSettingsError> {
    let encode_mode = matches!(mode, ModeSettings::EncodePrefillDecode { .. });
    if !many_routers || encode_mode {
        return Ok(None);
    }
    families(mode, main, Some(&ENCODE_DEFAULT)).map(Some)
}

fn families<'a>(
    mode: &'a ModeSettings,
    main: &'a PolicySettings,
    encode: Option<&'a PolicySettings>,
) -> Result<Planned<'a>, RoutingSettingsError> {
    let (prefill, decode) = (mode.prefill_policy(main), mode.decode_policy(main));
    let mut sides = vec![("prefill", prefill), ("decode", decode)];
    let mut document = match encode {
        Some(encode) => {
            sides.insert(0, (ENCODE_SIDE, encode));
            PolicySpec::epd_presets(encode.name(), prefill.name(), decode.name())?
        }
        None => PolicySpec::pair_presets(prefill.name(), decode.name())?,
    };
    let single = PolicySpec::preset(main.name())?;
    document.profiles.extend(single.profiles);
    document.sessions.extend(single.sessions);
    document.bindings.extend(single.bindings);
    Ok((document, vec![sides, vec![(main.name(), main)]]))
}

/// Identify the plan before adding labels. Only the mode's own plan has one binding.
/// The two plans with two bindings differ in their first plan name.
pub(super) fn written_from((planned, bindings): &Planned<'_>, document: &PolicySpec) -> bool {
    let leads = |spec: &PolicySpec| spec.bindings.first().map(|binding| binding.plan);
    bindings.len() == document.bindings.len() && leads(planned) == leads(document)
}

pub(super) fn written<'a>(
    config: &'a RoutingSettings,
    planned: Planned<'a>,
    lends_rings: bool,
) -> Result<PolicySpec, RoutingSettingsError> {
    written_with(config, planned, &[], lends_rings)
}

/// A host may omit a refused label and retry. Attribute only unsupported settings
/// and disagreements to the label so a mismatch with the presets stays visible.
pub(super) fn label_refused(
    model: &str,
    policy: &PolicySettings,
    refusal: RoutingSettingsError,
) -> RoutingSettingsError {
    match refusal {
        RoutingSettingsError::UnsupportedSetting { .. }
        | RoutingSettingsError::Disagreement { .. } => RoutingSettingsError::Label {
            model: model.to_owned(),
            policy: policy.name().to_owned(),
            reason: refusal.to_string(),
        },
        RoutingSettingsError::NoStage { .. }
        | RoutingSettingsError::NoPart { .. }
        | RoutingSettingsError::Document(_)
        | RoutingSettingsError::Label { .. } => refusal,
    }
}

fn label_side<'a>(
    model: &str,
    policy: &'a PolicySettings,
    config: &RoutingSettings,
    document: &mut PolicySpec,
    shared: &mut Shared<'a>,
) -> Result<(Bound, Option<IndexNumbers>), RoutingSettingsError> {
    let name = policy.name();
    let count = document.profiles.len() + 1;
    if count > usize::from(u16::MAX) {
        let bound = SpecError::TooManyProfiles {
            count,
            max: u16::MAX,
        };
        return Err(RoutingSettingsError::Label {
            model: model.to_owned(),
            policy: name.to_owned(),
            reason: bound.to_string(),
        });
    }
    let preset = PolicySpec::preset(name)?.profiles.remove(name);
    let preset = preset.ok_or(RoutingSettingsError::NoPart {
        policy: name,
        part: "profile",
    })?;
    let own_name = RoutingSettings::label_profile(name, model);
    let profile = document.profiles.entry(own_name).or_insert(preset);
    let of_settings = shared.index.take();
    let written = write_policy(policy, config, profile, shared);
    let own = mem::replace(&mut shared.index, of_settings);
    written?;
    if matches!(policy, PolicySettings::Manual { .. }) {
        shared.bound.manual_sides.push("single");
    }
    if let Some(sources) = key_sources(policy, config)? {
        shared.bound.keys.push((name, sources));
    }
    if override_places(policy, config) {
        shared.bound.overridden.push("single");
    }
    Ok((mem::take(&mut shared.bound), own))
}

/// Append new headers once, in order. A label that adds none must not be blamed
/// for a view that the settings already put over the limit.
fn label_binding(
    model: &str,
    policy: &PolicySettings,
    side: Bound,
    config: &RoutingSettings,
    view_headers: &mut Vec<String>,
    key: Option<&RoutingKeySpec>,
    rules: &mut BTreeMap<String, SessionsSpec>,
) -> Result<BindingSpec, RoutingSettingsError> {
    let name = policy.name();
    let mut binding =
        PolicySpec::preset(name)?
            .bindings
            .pop()
            .ok_or(RoutingSettingsError::NoPart {
                policy: name,
                part: "binding",
            })?;
    model.clone_into(&mut binding.matcher.model);
    let named = RoutingSettings::label_profile(name, model);
    binding.profile = Some(ProfileNames::One(named));
    binding.sessions = None;
    let mut headers = Vec::new();
    side.write(config, 1, &mut binding, &mut headers, key, rules)?;
    headers.retain(|header| !view_headers.contains(header));
    let count = view_headers.len() + headers.len();
    if !headers.is_empty() && count > MAX_HEADERS {
        let bound = SpecError::TooManyHeaders {
            count,
            max: MAX_HEADERS,
        };
        return Err(RoutingSettingsError::Label {
            model: model.to_owned(),
            policy: policy.name().to_owned(),
            reason: bound.to_string(),
        });
    }
    view_headers.extend(headers);
    Ok(binding)
}

pub(super) fn written_with<'a>(
    config: &'a RoutingSettings,
    (mut document, bindings): Planned<'a>,
    labels: &'a [Labelled<'a>],
    lends_rings: bool,
) -> Result<PolicySpec, RoutingSettingsError> {
    if bindings.iter().any(|sides| sides.len() > 1) {
        document.plans.pd_pair.pairing = config.pd_pairing_mode;
    }
    let mut shared = Shared::default();
    let mut bound = Vec::with_capacity(bindings.len());
    for sides in &bindings {
        for &(side, policy) in sides {
            let profile =
                document
                    .profiles
                    .get_mut(side)
                    .ok_or_else(|| RoutingSettingsError::NoPart {
                        policy: policy.name(),
                        part: "profile",
                    })?;
            // Encoders place items without the request key or a session rule.
            // The gateway's `validate_encode_policy` likewise rejects `manual` here.
            if side == ENCODE_SIDE {
                if matches!(policy, PolicySettings::Manual { .. }) {
                    return Err(unsupported(
                        "encode_policy",
                        policy.name(),
                        "a session rule places no item: an item goes to its encoder by its side's policy",
                    ));
                }
                shared.bound.encode_side = true;
            }
            // Unset `decode_policy` borrows `config.policy` directly.
            if side == "decode"
                && std::ptr::eq(policy, &config.policy)
                && config.pd_runtime == Some("sglang")
                && matches!(policy, PolicySettings::CacheAware { .. })
            {
                let mut check = Shared::default();
                (check.block_size, check.boundaries, check.index) =
                    (shared.block_size, shared.boundaries, shared.index);
                write_policy(policy, config, profile, &mut check)?;
                let mut probe = PolicySpec::pair_presets("round_robin", "cache_aware")?;
                probe.profiles.insert("decode".into(), profile.clone());
                check.write(&mut probe)?;
                probe.validate()?;
                (profile.score, profile.pick) = (vec!["least-load".into()], "best".into());
                if let Some(p) = document.profiles.remove("decode") {
                    document.profiles.insert("least_load".into(), p);
                }
                if let Some(ProfileNames::Sides(s)) = &mut document.bindings[0].profile {
                    s.insert("decode".into(), "least_load".into());
                }
            } else {
                write_policy(policy, config, profile, &mut shared)?;
            }
            if side != ENCODE_SIDE {
                if matches!(policy, PolicySettings::Manual { .. }) {
                    shared.bound.manual_sides.push(side);
                }
                if let Some(sources) = key_sources(policy, config)? {
                    shared.bound.keys.push((policy.name(), sources));
                }
                if override_places(policy, config) {
                    shared.bound.overridden.push(side);
                }
            }
        }
        bound.push((sides.len(), mem::take(&mut shared.bound)));
    }
    // Try to size short rings before labels so a conflicting label gets the refusal by name.
    if shared.block_size.is_none() {
        shared.block_size = size_of_short_rings(&shared, &document.view, &bound);
    }
    let encode_mode = matches!(config.mode, ModeSettings::EncodePrefillDecode { .. });
    if !lends_rings && (!config.enable_igw || encode_mode) {
        rings_keep_their_depths(&shared, &document.view, &bound)?;
    }
    let single = bindings.iter().rposition(|sides| sides.len() == 1);
    let mut sides_of_labels = Vec::with_capacity(labels.len());
    let mut indexes_of_labels = Vec::with_capacity(labels.len());
    // Read settings first so a conflicting key list is attributed to the label.
    let mut keys = KeyLists::default();
    keys.read(bound.iter_mut().map(|(_, bound)| bound), config)?;
    if single.is_some() {
        for (model, policy) in labels {
            let refused = |refusal: RoutingSettingsError| label_refused(model, policy, refusal);
            let (mut side, index) =
                label_side(model, policy, config, &mut document, &mut shared).map_err(refused)?;
            keys.read([&mut side], config).map_err(refused)?;
            let side = (1, side);
            if !lends_rings && policy.name() != config.policy.name() {
                rings_keep_their_depths(&shared, &document.view, slice::from_ref(&side))
                    .map_err(refused)?;
            }
            sides_of_labels.push(side);
            indexes_of_labels.push((*model, index));
        }
    }
    shared.write(&mut document)?;
    for (model, index) in indexes_of_labels {
        let Some(index) = index.map(index_spec) else {
            continue;
        };
        let answered = document.index_for(model).map(|(_, held)| held.clone());
        if answered.unwrap_or_default() != index {
            document.index.insert(model.to_owned(), index);
        }
    }
    if document.bindings.is_empty() || document.bindings.len() != bound.len() {
        return Err(RoutingSettingsError::NoPart {
            policy: config.policy.name(),
            part: "binding",
        });
    }
    let key = keys.one_key();
    document.sessions.clear();
    for binding in &mut document.bindings {
        binding.sessions = None;
    }
    for (binding, (sides, bound)) in document.bindings.iter_mut().zip(bound) {
        let (headers, rules) = (&mut document.view.headers, &mut document.sessions);
        bound.write(config, sides, binding, headers, key.as_ref(), rules)?;
    }
    if let Some(single) = single {
        for (at, ((model, policy), (_, side))) in labels.iter().zip(sides_of_labels).enumerate() {
            let (headers, rules) = (&mut document.view.headers, &mut document.sessions);
            let binding = label_binding(model, policy, side, config, headers, key.as_ref(), rules)
                .map_err(|refusal| label_refused(model, policy, refusal))?;
            document.bindings.insert(single + at, binding);
        }
    }
    document.view.routing_key = key;
    write_overload_limits(&mut document, config, config.worker_overload_shed);
    Ok(document)
}

/// Without a size from a policy in the plan, a prefix shorter than a default block gives a
/// block-based ring no key and fails validation.
fn size_of_short_rings(
    shared: &Shared<'_>,
    view: &ViewSpec,
    bound: &[(usize, Bound)],
) -> Option<usize> {
    let silent = Gates::default().block_size;
    let rings = || {
        let sides = bound.iter();
        sides.flat_map(|(_, binding)| binding.rings.iter().copied())
    };
    if rings().all(|depth| view.compare_depth(depth, silent) != Ordering::Less) {
        return None;
    }
    let boundaries = shared.boundaries.unwrap_or_default();
    let boundaries = boundaries.iter().map(|&at| u32::try_from(at).ok());
    let depths: Vec<u32> = rings().map(Some).chain(boundaries).collect::<Option<_>>()?;
    let size = depths.iter().copied().fold(0, common_divisor);
    let held = |&depth: &u32| view.compare_depth(depth, size) == Ordering::Equal;
    let size = depths.iter().all(held).then_some(size)?;
    usize::try_from(size).ok()
}

fn common_divisor(left: u32, right: u32) -> u32 {
    match left.checked_rem(right) {
        Some(rest) => common_divisor(right, rest),
        None => left,
    }
}

fn rings_keep_their_depths(
    shared: &Shared<'_>,
    view: &ViewSpec,
    bound: &[(usize, Bound)],
) -> Result<(), RoutingSettingsError> {
    let Some(named) = shared.block_size else {
        return Ok(());
    };
    let silent = usize::try_from(Gates::default().block_size).unwrap_or(usize::MAX);
    let own = |binding: &Bound| binding.block_size.unwrap_or(silent);
    let ends_whole = |depth: u32| {
        u32::try_from(named).is_ok_and(|named| {
            depth.checked_rem(named) == Some(0)
                && view.compare_depth(depth, named) == Ordering::Equal
        })
    };
    let boundaries = shared.boundaries.unwrap_or_default();
    let counts_in = |binding: &Bound| {
        let rings = binding.rings.iter().map(|&depth| Some(depth));
        let boundaries = boundaries.iter().map(|&at| u32::try_from(at).ok());
        rings
            .chain(boundaries)
            .all(|depth| depth.is_some_and(ends_whole))
    };
    match bound.iter().find(|(_, binding)| {
        !binding.rings.is_empty() && own(binding) != named && !counts_in(binding)
    }) {
        Some((_, binding)) => Err(unsupported(
            "block_size",
            format!("{} and {named}", own(binding)),
            "a prefix ring counts its key in the document's one block size, and its depth or a cache boundary ends on no whole block of the size another binding's policy names, or holds more of those blocks than a request carries",
        )),
        None => Ok(()),
    }
}

fn provider_mode(mode: &'static str) -> RoutingSettingsError {
    unsupported(
        "mode",
        mode,
        "a provider mode places its requests by no routing policy",
    )
}

fn write_policy<'a>(
    policy: &'a PolicySettings,
    config: &RoutingSettings,
    profile: &mut ProfileSpec,
    shared: &mut Shared<'a>,
) -> Result<(), RoutingSettingsError> {
    let name = policy.name();
    match policy {
        PolicySettings::Random
        | PolicySettings::RoundRobin
        | PolicySettings::Passthrough
        | PolicySettings::ConsistentHashing => Ok(()),
        PolicySettings::PowerOfTwo { load_metric } => {
            let metric = match *load_metric {
                LoadMetricSetting::ExpectedWait => PowerOfTwoMetric::ExpectedWait,
                LoadMetricSetting::Requests => PowerOfTwoMetric::Requests,
                LoadMetricSetting::LeastRequests => PowerOfTwoMetric::LeastRequests,
                LoadMetricSetting::ResidentTokens { request_tokens } => {
                    PowerOfTwoMetric::ResidentTokens {
                        request_tokens: narrow("load_metric.request_tokens", request_tokens)?,
                    }
                }
            };
            let form = PolicySpec::power_of_two(metric)?
                .profiles
                .remove(name)
                .ok_or(RoutingSettingsError::NoPart {
                    policy: name,
                    part: "profile",
                })?;
            (profile.score, profile.pick) = (form.score, form.pick);
            Ok(())
        }
        PolicySettings::LeastLoad {
            kv_pressure_weight,
            mean_prefill_tokens,
            default_throughput,
        } => {
            let kv_pressure_weight = narrow_f32("kv_pressure_weight", *kv_pressure_weight)?;
            let default_throughput = narrow_f32("default_throughput", *default_throughput)?;
            let written = LeastLoadParams {
                kv_pressure_weight: unless(kv_pressure_weight, DEFAULT_KV_PRESSURE_WEIGHT),
                mean_prefill_tokens: unless(*mean_prefill_tokens, DEFAULT_MEAN_PREFILL_TOKENS),
                default_throughput: unless(default_throughput, DEFAULT_THROUGHPUT),
                ..LeastLoadParams::default()
            };
            if written != LeastLoadParams::default() {
                restage(profile, name, "least-load", written.weight, |weight| {
                    ScoreStage::LeastLoad(LeastLoadParams { weight, ..written })
                })?;
            }
            Ok(())
        }
        PolicySettings::Bucket {
            balance_abs_threshold,
            balance_rel_threshold,
            bucket_adjust_interval_secs,
        } => {
            let written = BucketParams {
                abs_threshold: unless(
                    threshold(*balance_abs_threshold),
                    bucket::DEFAULT_ABS_THRESHOLD,
                ),
                rel_threshold: unless(*balance_rel_threshold, bucket::DEFAULT_REL_THRESHOLD),
                adjust_interval_s: unless(
                    narrow("bucket_adjust_interval_secs", *bucket_adjust_interval_secs)?,
                    bucket::DEFAULT_ADJUST_INTERVAL_S,
                ),
                ..BucketParams::default()
            };
            if written != BucketParams::default() {
                restage(profile, name, "bucket", written.weight, |weight| {
                    ScoreStage::Bucket(BucketParams { weight, ..written })
                })?;
            }
            Ok(())
        }
        PolicySettings::Manual {
            eviction_interval_secs,
            max_idle_secs,
            assignment_mode,
        } => {
            // The caller must also record the side in `manual_sides`.
            share(
                &mut shared.bound.manual,
                (*eviction_interval_secs, *max_idle_secs, *assignment_mode),
                "eviction_interval_secs, max_idle_secs, assignment_mode",
            )
        }
        PolicySettings::PrefixHash {
            prefix_token_count,
            load_factor,
            balance_abs_threshold,
            cache_boundaries,
        } => {
            // The preset specifies depth, load factor and margin even at their defaults.
            let depth = narrow("prefix_token_count", *prefix_token_count)?;
            shared.bound.rings.push(depth);
            let prefix_tokens = Some(depth);
            let bounded_load = Some(BoundedLoadParams {
                factor: Some(*load_factor),
                abs_margin: Some(threshold(*balance_abs_threshold)),
            });
            let bare = ConsistentHashParams::default().weight;
            restage(profile, name, "consistent-hash", bare, |weight| {
                ScoreStage::ConsistentHash(ConsistentHashParams {
                    weight,
                    prefix_tokens,
                    bounded_load,
                    ..ConsistentHashParams::default()
                })
            })?;
            share(
                &mut shared.boundaries,
                cache_boundaries.as_slice(),
                "cache_boundaries",
            )
        }
        PolicySettings::CacheAware {
            cache_threshold,
            balance_abs_threshold,
            balance_rel_threshold,
            balance_prefix_margin_tokens,
            balance_uncached_credit,
            eviction_interval_secs,
            max_tree_size,
            block_size,
            balance_token_usage_threshold,
            overload_token_usage_threshold,
            overlap_decay,
            selection_temperature,
            cache_index,
            cache_ttl_secs,
            cache_boundaries,
            selection_policy,
            selection_accounting_ttl_ms,
        } => {
            if let Some(named) = selection_policy.as_deref() {
                return Err(unsupported(
                    "selection_policy",
                    named,
                    "the document names a picker, and no selection policy but the default",
                ));
            }
            // Omitted values must match the controller's default gates.
            let gates = Gates::default();
            let spill = SpillParams {
                abs: unless(threshold(*balance_abs_threshold), gates.abs),
                rel: unless(*balance_rel_threshold, gates.rel),
                prefix_margin_tokens: unless(
                    *balance_prefix_margin_tokens,
                    gates.prefix_margin_tokens,
                ),
                uncached_credit: unless(*balance_uncached_credit, false),
            };
            // The classic hash index counts any boundary hit, however small its share.
            let match_threshold = match cache_index {
                IndexKind::Hash => 0.0,
                IndexKind::Tree => *cache_threshold,
            };
            // The classic hash policy picks by least expected wait among holders of the
            // request's deepest boundary. Decay would also rank them by backlog.
            let decay = match cache_index {
                IndexKind::Hash => 0.0,
                IndexKind::Tree => *overlap_decay,
            };
            let affinity = PrefixAffinityParams {
                threshold: unless(match_threshold, DEFAULT_THRESHOLD),
                decay: unless(decay, 0.0),
                temperature: unless(*selection_temperature, 0.0),
                accounting_ttl_ms: unless(*selection_accounting_ttl_ms, 0),
                spill: unless(spill, SpillParams::default()),
                ..PrefixAffinityParams::default()
            };
            if affinity != PrefixAffinityParams::default() {
                restage(
                    profile,
                    name,
                    "prefix-affinity",
                    affinity.weight,
                    |weight| {
                        ScoreStage::PrefixAffinity(PrefixAffinityParams { weight, ..affinity })
                    },
                )?;
            }
            let pressure = KvPressureParams {
                spread: unless(*balance_token_usage_threshold, gates.kv_spread),
                ceiling: unless(*overload_token_usage_threshold, gates.kv_ceiling),
                ..KvPressureParams::default()
            };
            if pressure != KvPressureParams::default() {
                restage(profile, name, "kv-pressure", pressure.weight, |weight| {
                    ScoreStage::KvPressure(KvPressureParams { weight, ..pressure })
                })?;
            }
            let warmup = WarmupSliceParams {
                weight: 8.0,
                secs: unless(config.worker_warmup_secs, DEFAULT_WARMUP_SECS),
                share: unless(config.worker_warmup_share, DEFAULT_WARMUP_SHARE),
                blocks: unless(
                    narrow("worker_warmup_blocks", config.worker_warmup_blocks)?,
                    DEFAULT_WARMUP_BLOCKS,
                ),
                thin_ratio: unless(config.worker_warmup_thin_ratio, DEFAULT_WARMUP_THIN_RATIO),
                divert_every: unless(
                    config.worker_warmup_divert_every,
                    DEFAULT_WARMUP_DIVERT_EVERY,
                ),
                miss_share: unless(*cache_threshold, DEFAULT_THRESHOLD),
                ..WarmupSliceParams::default()
            };
            // Classic hashing reserves no warm-up share; defaults read as absent, so write the
            // slice only for a positive off-default value or an out-of-range fraction to validate.
            let (s, tr) = (config.worker_warmup_share, config.worker_warmup_thin_ratio);
            let unit = |v| (0.0..=1.0).contains(&v);
            let bad = !(unit(s) && unit(tr) && unit(*cache_threshold));
            let asked = *cache_index == IndexKind::Tree
                && (warmup.secs > Some(0)
                    || warmup.share > Some(0.0)
                    || warmup.blocks > Some(0)
                    || warmup.thin_ratio > Some(0.0)
                    || warmup.divert_every > Some(0));
            let active = (config.worker_warmup_secs > 0 || tr > 0.0)
                && (s > 0.0 || config.worker_warmup_divert_every > 0);
            if bad || (asked && active) {
                let stage = ScoreStage::WarmupSlice(warmup).into();
                profile.score.insert(0, stage);
            }
            share(&mut shared.block_size, *block_size, "block_size")?;
            shared.bound.block_size = Some(*block_size);
            share(
                &mut shared.boundaries,
                cache_boundaries.as_slice(),
                "cache_boundaries",
            )?;
            let unset = IndexSpec {
                kind: *cache_index,
                ..IndexSpec::default()
            };
            // Two sides agree where one states the default and the other nothing.
            let ttl_s = cache_ttl_secs
                .map(|secs| narrow("cache_ttl_secs", secs))
                .transpose()?
                .filter(|ttl_s| *ttl_s != unset.ttl_seconds());
            share(
                &mut shared.index,
                (
                    *cache_index,
                    ttl_s,
                    narrow("max_tree_size", *max_tree_size)?,
                    narrow("eviction_interval_secs", *eviction_interval_secs)?,
                ),
                "cache_index, cache_ttl_secs, max_tree_size, eviction_interval_secs",
            )
        }
    }
}

/// Preserve the preset weight. For a stage named without parameters, the caller
/// must supply the controller's default weight as `bare`.
fn restage(
    profile: &mut ProfileSpec,
    policy: &'static str,
    stage: &'static str,
    bare: f32,
    written: impl FnOnce(f32) -> ScoreStage,
) -> Result<(), RoutingSettingsError> {
    let missing = RoutingSettingsError::NoStage { policy, stage };
    let Some(entry) = profile.score.iter_mut().find(|entry| entry.name() == stage) else {
        return Err(missing);
    };
    let weight = match entry {
        ScoreSpec::Name(_) => bare,
        ScoreSpec::Params(preset) => preset.weight(),
        ScoreSpec::Added { .. } => return Err(missing),
    };
    *entry = written(weight).into();
    Ok(())
}

pub(super) fn refuse_non_finite(config: &RoutingSettings) -> Result<(), RoutingSettingsError> {
    let (mode, main) = (&config.mode, &config.policy);
    let policies = [
        main,
        mode.prefill_policy(main),
        mode.decode_policy(main),
        mode.encode_policy(main),
    ];
    fin("worker_warmup_share", config.worker_warmup_share)?;
    fin("worker_warmup_thin_ratio", config.worker_warmup_thin_ratio)?;
    let usage = config.worker_overload_token_usage.unwrap_or(0.0);
    fin("worker_overload_token_usage", usage)?;
    policies.into_iter().try_for_each(|policy| match policy {
        PolicySettings::CacheAware {
            cache_threshold,
            balance_rel_threshold,
            balance_token_usage_threshold: bal_usage,
            overload_token_usage_threshold: ovl_usage,
            overlap_decay,
            selection_temperature,
            ..
        } => {
            fin("cache_threshold", *cache_threshold)?;
            fin("balance_rel_threshold", *balance_rel_threshold)?;
            fin("balance_token_usage_threshold", *bal_usage)?;
            fin("overload_token_usage_threshold", *ovl_usage)?;
            fin("overlap_decay", *overlap_decay)?;
            fin("selection_temperature", *selection_temperature)
        }
        PolicySettings::LeastLoad {
            kv_pressure_weight,
            default_throughput,
            ..
        } => {
            narrow_f32("kv_pressure_weight", *kv_pressure_weight)?;
            narrow_f32("default_throughput", *default_throughput).map(|_| ())
        }
        PolicySettings::Bucket {
            balance_rel_threshold,
            ..
        } => fin("balance_rel_threshold", *balance_rel_threshold),
        PolicySettings::PrefixHash { load_factor, .. } => fin("load_factor", *load_factor),
        _ => Ok(()),
    })
}

fn fin(setting: &'static str, value: impl Into<f64>) -> Result<(), RoutingSettingsError> {
    let value = value.into();
    value
        .is_finite()
        .then_some(())
        .ok_or_else(|| unsupported(setting, value, "must be a finite number"))
}

fn narrow_f32(setting: &'static str, value: f64) -> Result<f32, RoutingSettingsError> {
    fin(setting, value)?;
    let narrowed = value as f32;
    (narrowed.is_finite() && (value == 0.0 || narrowed != 0.0))
        .then_some(narrowed)
        .ok_or_else(|| unsupported(setting, value, "past the document's range"))
}

/// `silent` is the value implied by omitting the field.
fn unless<T: PartialEq>(value: T, silent: T) -> Option<T> {
    (value != silent).then_some(value)
}

fn narrow<T, U>(setting: &'static str, value: U) -> Result<T, RoutingSettingsError>
where
    T: TryFrom<U>,
    U: Copy + ToString,
{
    T::try_from(value).map_err(|_| unsupported(setting, value, "past the document's range"))
}

/// No load reaches `u32::MAX`, so clamping larger balance thresholds preserves decisions.
fn threshold(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Session rules reserve `u32::MAX` seconds for permanent pins.
fn seconds(setting: &'static str, secs: u64) -> Result<u32, RoutingSettingsError> {
    narrow(setting, secs).and_then(|narrowed: u32| {
        unless(narrowed, u32::MAX).ok_or_else(|| {
            unsupported(
                setting,
                secs,
                "the document reads this many seconds as for ever",
            )
        })
    })
}

/// Returns `(ttl_s, sweep_s)` in seconds; if either setting is zero the map never sweeps and
/// existing keys stay pinned indefinitely.
fn pin_times(
    (idle_setting, max_idle_secs): (&'static str, u64),
    (sweep_setting, eviction_interval_secs): (&'static str, u64),
) -> Result<(u32, u32), RoutingSettingsError> {
    if max_idle_secs == 0 || eviction_interval_secs == 0 {
        return Ok((u32::MAX, u32::MAX));
    }
    Ok((
        seconds(idle_setting, max_idle_secs)?,
        seconds(sweep_setting, eviction_interval_secs)?,
    ))
}

/// Index kind, entry lifetime in seconds, size limit and sweep interval in seconds.
type IndexNumbers = (IndexKind, Option<u32>, u64, u32);

#[derive(Default)]
struct Shared<'a> {
    block_size: Option<usize>,
    boundaries: Option<&'a [usize]>,
    index: Option<IndexNumbers>,
    bound: Bound,
}

#[derive(Default)]
struct Bound {
    /// Manual sweep interval and idle time in seconds, then assignment mode.
    manual: Option<(u64, u64, Assignment)>,
    manual_sides: Vec<&'static str>,
    encode_side: bool,
    overridden: Vec<&'static str>,
    keys: Vec<(&'static str, RoutingKeySpec)>,
    block_size: Option<usize>,
    rings: Vec<u32>,
}

fn spelled<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value).unwrap_or_else(|unspelled| unspelled.to_string())
}

fn share<T: PartialEq + Serialize>(
    held: &mut Option<T>,
    value: T,
    setting: &'static str,
) -> Result<(), RoutingSettingsError> {
    match held {
        Some(held) if *held != value => Err(unsupported(
            setting,
            format!("{} and {}", spelled(held), spelled(&value)),
            "two sides name two values and the document holds one for every side",
        )),
        Some(_) | None => {
            *held = Some(value);
            Ok(())
        }
    }
}

impl Shared<'_> {
    fn write(self, document: &mut PolicySpec) -> Result<(), RoutingSettingsError> {
        if let Some(block_size) = self.block_size {
            document.view.block_size = unless(
                narrow("block_size", block_size)?,
                Gates::default().block_size,
            );
        }
        if let Some(boundaries) = self.boundaries {
            document.view.boundaries = boundaries
                .iter()
                .map(|at| narrow("cache_boundaries", *at))
                .collect::<Result<_, _>>()?;
        }
        let index = self.index.map(index_spec);
        if let Some(index) = index.and_then(|index| unless(index, IndexSpec::default())) {
            document.index.insert("*".to_string(), index);
        }
        Ok(())
    }
}

/// A zero sweep interval disables gateway sweeps, so use an unreachable tree size and an interval
/// beyond process lifetime, since the spec requires positive values.
fn index_spec((kind, ttl_s, max_size, sweep_s): IndexNumbers) -> IndexSpec {
    let (max_size, sweep_s) = match (sweep_s, kind) {
        // A hash index keeps its size: its records trim on write, not by sweep.
        (0, IndexKind::Hash) => (max_size, u32::MAX),
        (0, _) => (u64::MAX, u32::MAX),
        _ => (max_size, sweep_s),
    };
    IndexSpec {
        kind,
        ttl_s,
        max_size,
        sweep_s,
        peer_reads: None,
    }
}

impl Bound {
    fn write(
        self,
        config: &RoutingSettings,
        sides: usize,
        binding: &mut BindingSpec,
        view_headers: &mut Vec<String>,
        key: Option<&RoutingKeySpec>,
        rules: &mut BTreeMap<String, SessionsSpec>,
    ) -> Result<(), RoutingSettingsError> {
        let Some((eviction_interval_secs, max_idle_secs, assignment_mode)) = self.manual else {
            if !self.overridden.is_empty() {
                let placed = sides - usize::from(self.encode_side);
                let named = (self.overridden.len() < placed).then(|| {
                    self.overridden
                        .iter()
                        .map(|&side| side.to_owned())
                        .collect()
                });
                let rule = SessionsSpec {
                    sides: named,
                    ..override_rule(config)?
                };
                binding.sessions = Some(named_rule(rules, "sticky", rule));
                // The in-flight cap counts requests by key text. List session headers
                // in the view so their values are available.
                *view_headers = key.map(session_headers).unwrap_or_default();
            }
            return Ok(());
        };
        let pair = sides - usize::from(self.encode_side);
        let named = if self.manual_sides.len() < pair {
            if !self.overridden.is_empty() {
                return Err(unsupported(
                    "routing_key_override.enabled",
                    true,
                    "the sticky sessions' rule and the manual policy's rule would stand on the two sides of one pair, and a binding holds one rule: run the manual policy on both sides, run consistent_hashing in its place, or switch the override off",
                ));
            }
            let named = self.manual_sides.iter().map(|&side| side.to_owned());
            Some(named.collect())
        } else {
            None
        };
        let list = key.ok_or(RoutingSettingsError::NoPart {
            policy: "manual",
            part: "key sources",
        })?;
        let headers = session_headers(list);
        let (ttl_s, sweep_s) = pin_times(
            ("max_idle_secs", max_idle_secs),
            ("eviction_interval_secs", eviction_interval_secs),
        )?;
        view_headers.clone_from(&headers);
        // Keep the manual preset's `RulePlaced::Told`: the gateway's manual policy places keyed
        // requests itself.
        let rule = SessionsSpec {
            ttl_s,
            sweep_s,
            assignment: assignment_mode,
            sides: named,
            ..manual::sessions()
        };
        binding.sessions = Some(named_rule(rules, "manual", rule));
        Ok(())
    }
}

fn named_rule(
    rules: &mut BTreeMap<String, SessionsSpec>,
    base: &str,
    rule: SessionsSpec,
) -> String {
    let mut name = base.to_owned();
    for next in 2_usize.. {
        match rules.get(&name) {
            Some(held) if *held == rule => return name,
            Some(_) => name = format!("{base}_{next}"),
            None => break,
        }
    }
    rules.insert(name.clone(), rule);
    name
}

#[derive(Default)]
struct KeyLists {
    named: Option<(&'static str, RoutingKeySpec)>,
    unnamed: Option<&'static str>,
}

impl KeyLists {
    fn read<'a>(
        &mut self,
        bindings: impl IntoIterator<Item = &'a mut Bound>,
        config: &RoutingSettings,
    ) -> Result<(), RoutingSettingsError> {
        let written = self.named.is_some();
        for bound in bindings {
            self.read_binding(bound)?;
        }
        match &self.named {
            Some((_, list)) if !written => within_a_block(list, config),
            _ => Ok(()),
        }
    }

    fn read_binding(&mut self, bound: &mut Bound) -> Result<(), RoutingSettingsError> {
        let (mut silent, mut speaking) = (None, None);
        for (policy, list) in mem::take(&mut bound.keys) {
            let (own, other) = if list.sources.is_empty() {
                (&mut silent, speaking)
            } else {
                (&mut speaking, silent)
            };
            if let Some(other) = other {
                return Err(two_lists(other, policy));
            }
            own.get_or_insert(policy);
            if !list.sources.is_empty() {
                self.read_list(policy, list)?;
            }
        }
        silent.map_or(Ok(()), |policy| self.read_none(policy))
    }

    fn read_list(
        &mut self,
        policy: &'static str,
        list: RoutingKeySpec,
    ) -> Result<(), RoutingSettingsError> {
        if let Some(unnamed) = self.unnamed {
            return Err(two_lists(unnamed, policy));
        }
        let Some((first, key)) = &mut self.named else {
            self.named = Some((policy, list));
            return Ok(());
        };
        let of_session = |source: &&KeySourceSpec| !source.client && !source.target;
        let same = list.strip_lineage == key.strip_lineage
            && (list.sources.iter().filter(of_session)).eq(key.sources.iter().filter(of_session));
        if !same {
            return Err(two_lists(first, policy));
        }
        if list.sources.len() > key.sources.len() {
            *key = list;
        }
        Ok(())
    }

    fn read_none(&mut self, policy: &'static str) -> Result<(), RoutingSettingsError> {
        if let Some((first, _)) = &self.named {
            return Err(two_lists(first, policy));
        }
        self.unnamed.get_or_insert(policy);
        Ok(())
    }

    fn one_key(self) -> Option<RoutingKeySpec> {
        self.named.map(|(_, list)| list)
    }
}

fn two_lists(first: &str, second: &str) -> RoutingSettingsError {
    unsupported(
        "policy",
        format!("{first} and {second}"),
        "the two sides read two lists of key sources and a spec names one",
    )
}

/// Exclude client and target sources; `view.headers` rejects `cookie`.
fn session_headers(key: &RoutingKeySpec) -> Vec<String> {
    let of_session = |source: &&KeySourceSpec| !source.client && !source.target;
    let named = key.sources.iter().filter(of_session);
    named.filter_map(|source| source.header.clone()).collect()
}

fn within_a_block(
    key: &RoutingKeySpec,
    config: &RoutingSettings,
) -> Result<(), RoutingSettingsError> {
    let of_session = |source: &&KeySourceSpec| !source.client && !source.target;
    if key.sources.iter().filter(of_session).count() > MAX_KEY_SOURCES {
        return Err(unsupported(
            "routing_key_override.headers",
            spelled(&config.routing_key_override.headers),
            "a spec names eight sources of its key at most",
        ));
    }
    Ok(())
}

/// The two headers the hash ring reads as a client's key, in its order.
const CLIENT_HEADERS: [&str; 2] = ["x-forwarded-for", "cookie"];

/// `None` means the policy reads no key; an empty list means it reads a key but has no configured
/// source.
fn key_sources(
    policy: &PolicySettings,
    config: &RoutingSettings,
) -> Result<Option<RoutingKeySpec>, RoutingSettingsError> {
    let overridden = config.routing_key_override.enabled;
    let hint = match policy {
        PolicySettings::Manual { .. } | PolicySettings::ConsistentHashing => true,
        PolicySettings::PrefixHash { .. } if !overridden => false,
        _ if override_places(policy, config) => false,
        // Keep this exhaustive: an unhandled override would lose both key and rule.
        PolicySettings::PrefixHash { .. }
        | PolicySettings::Random
        | PolicySettings::RoundRobin
        | PolicySettings::Passthrough
        | PolicySettings::CacheAware { .. }
        | PolicySettings::PowerOfTwo { .. }
        | PolicySettings::LeastLoad { .. }
        | PolicySettings::Bucket { .. } => {
            return if overridden {
                Err(unsupported(
                    "routing_key_override.enabled",
                    true,
                    "the sticky sessions' rule has no document under this policy yet",
                ))
            } else {
                Ok(None)
            };
        }
    };
    let header = |name: &str, client| KeySourceSpec {
        header: Some(name.to_string()),
        client,
        ..KeySourceSpec::default()
    };
    let reads = |sources: &[KeySourceSpec], name: &str| {
        sources
            .iter()
            .any(|source| source.header.as_deref() == Some(name))
    };
    let mut sources: Vec<KeySourceSpec> = Vec::new();
    for name in &config.routing_key_override.headers {
        let name = name.to_ascii_lowercase();
        if !reads(&sources, &name) {
            sources.push(header(&name, false));
        }
    }
    if hint && !reads(&sources, MANUAL_SESSION_HEADER) {
        if overridden {
            return Err(unsupported(
                "routing_key_override.headers",
                spelled(&config.routing_key_override.headers),
                "under the override the routing key header is read as sent behind these headers, and a spec strips every source or none; include x-smg-routing-key in the list",
            ));
        }
        sources.push(header(MANUAL_SESSION_HEADER, false));
    }
    if overridden {
        sources.push(KeySourceSpec {
            rid: true,
            ..KeySourceSpec::default()
        });
    }
    if matches!(policy, PolicySettings::ConsistentHashing) {
        sources.extend(CLIENT_HEADERS.map(|name| header(name, true)));
        sources.push(target_source());
    }
    Ok(Some(RoutingKeySpec {
        sources,
        strip_lineage: overridden,
    }))
}

/// Match the gateway's `sticky_for` per role.
fn override_places(policy: &PolicySettings, config: &RoutingSettings) -> bool {
    config.routing_key_override.enabled && placed_by_the_rule(policy)
}

fn placed_by_the_rule(policy: &PolicySettings) -> bool {
    matches!(
        policy,
        PolicySettings::PrefixHash { .. }
            | PolicySettings::Random
            | PolicySettings::RoundRobin
            | PolicySettings::PowerOfTwo { .. }
            | PolicySettings::LeastLoad { .. }
            | PolicySettings::Passthrough
            | PolicySettings::Bucket { .. }
            | PolicySettings::CacheAware { .. }
    )
}

pub(super) fn override_lands(
    mode: &ModeSettings,
    main: &PolicySettings,
    overridden: bool,
    many_routers: bool,
) -> bool {
    let policies = [main, mode.prefill_policy(main), mode.decode_policy(main)];
    many_routers && overridden && policies.into_iter().any(placed_by_the_rule)
}

/// Match the gateway's in-flight limit per key per worker.
const OVERRIDE_INFLIGHT_CAP: u16 = 2;

fn override_rule(config: &RoutingSettings) -> Result<SessionsSpec, RoutingSettingsError> {
    let sticky = &config.routing_key_override;
    let (ttl_s, sweep_s) = pin_times(
        ("routing_key_override.max_idle_secs", sticky.max_idle_secs),
        (
            "routing_key_override.eviction_interval_secs",
            sticky.eviction_interval_secs,
        ),
    )?;
    Ok(SessionsSpec {
        ttl_s,
        sweep_s,
        assignment: sticky.assignment_mode,
        inflight_cap: OVERRIDE_INFLIGHT_CAP,
        issue_session_id: false,
        recovery: match sticky.assignment_mode {
            Assignment::Delegate => Recovery::Latest,
            Assignment::Random | Assignment::MinLoad | Assignment::MinGroup => Recovery::Original,
        },
        rule_placed: RulePlaced::Untold,
        sides: None,
    })
}

fn limit_entries((waiting, usage): (Option<usize>, Option<f64>)) -> Vec<AdmissionLoadLimit> {
    [
        waiting.map(|waiting| {
            let waiting = u32::try_from(waiting).unwrap_or(u32::MAX);
            AdmissionLoadLimit::for_threshold("load.queued", f64::from(waiting))
        }),
        usage.map(|usage| {
            let permille = threshold_permille(usage);
            AdmissionLoadLimit::for_threshold("load.active_kv_permille", f64::from(permille))
        }),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn write_overload_limits(document: &mut PolicySpec, config: &RoutingSettings, shed: bool) {
    let of = |b: &BindingSpec| config.overload_thresholds_for(b.plan.unwrap_or_default());
    let overload = OverloadSpec {
        enabled: document.bindings.iter().any(|b| of(b) != (None, None)),
        shed_when_all_vetoed: shed,
        ..OverloadSpec::default()
    };
    let overload = unless(overload, OverloadSpec::default());
    for binding in &mut document.bindings {
        binding.overload.clone_from(&overload);
        let limits = limit_entries(of(binding));
        if limits.is_empty() {
            continue;
        }
        let plan = binding.plan.unwrap_or_default();
        let name = format!("worker_load_{}", plan.name().replace('-', "_"));
        let roles = plan
            .sides()
            .iter()
            .map(|role| ((*role).to_owned(), limits.clone()));
        document
            .admissions
            .entry(name.clone())
            .or_insert_with(|| Admission {
                load_limits: roles.collect(),
                ..Admission::default()
            });
        binding.admission = Some(name);
    }
}
