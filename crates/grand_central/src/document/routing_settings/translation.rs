//! Translate gateway routing settings into a policy spec.
//! [`RoutingSettings::policy_document`] tries [`three_sided`], [`both_families`], then [`presets`].
//! [`written_with`] applies the settings and any labels the plan can bind.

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

/// Encode defaults to hashing item content and never inherits the main policy.
static ENCODE_DEFAULT: PolicySettings = PolicySettings::ConsistentHashing;

const ENCODE_SIDE: &str = "encode";

/// A profile of the document and the policy that decides it.
type Side<'a> = (&'static str, &'a PolicySettings);

/// A document and, binding by binding, the sides its plan runs.
pub(super) type Planned<'a> = (PolicySpec, Vec<Vec<Side<'a>>>);

/// One binding for the mode's own family. In multi-router provider mode the regular
/// preset describes self-hosted workers. A provider alone has no routing policy.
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

/// Multi-router gateways serve pairs and single workers over any transport.
/// In encode mode the first binding also includes encode.
///
/// In HTTP pair mode, even a single router needs both families. The gateway
/// routes token counts to one prefill worker under the main policy. Pair mode
/// over gRPC or ZMQ and encode mode count tokens without a worker. For a single
/// router an unused binding would still impose the main policy's requirements.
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

/// Multi-router gateways mount the three-sided router in every mode for models
/// with an encode pool. Outside encode mode, try adding [`ENCODE_DEFAULT`] to the
/// same pair and single profiles as [`both_families`]. In encode mode that plan
/// already includes encode. A single router mounts it only in encode mode.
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

/// Single requests skip the first binding because it has no single side.
/// They use the main policy, which also supplies each unspecified prefill or decode policy.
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

/// Apply the settings without labels. The overload switch and shed word land on every
/// binding, and the thresholds as load limits of each binding's roles. As in
/// [`written_with`], `lends_rings` means the host lends its ring to every request placed by a ring
/// ([`StageRegistry::lending_rings`](crate::stages::StageRegistry::lending_rings)).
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

/// Give each labelled model its own profile ([`RoutingSettings::label_profile`])
/// so models do not share a stage. Return its index separately to preserve the
/// settings' shared index.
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
    key: &OneKey,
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
    // Any session rule must belong to this spec. The preset's rule stays with its spec.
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

/// Apply the settings first, then insert model-specific bindings in label order
/// just ahead of the catch-all single binding. Without that binding, skip labels.
/// Check profile and header limits per label with the spec's own errors so a host
/// can omit just the offending label. Keyed sides must agree across labels and
/// settings ([`KeyLists`]). Every binding gets the same overload switch and shed setting.
///
/// When `lends_rings` is set, the host cuts prompt heads in tokens like the gateway.
/// Its rings, including labels' rings, can coexist with any block size, so skip
/// [`rings_keep_their_depths`].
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
            write_policy(policy, config, profile, &mut shared)?;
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
    // A token-count binding must preserve pair keys, and a single binding must preserve
    // encode mode's ring depths. Other multi-router plans share one size across fleets
    // without this check. The sticky override reads no blocks and changes neither case.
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
            // Check new block-based label rings even on multi-router gateways. Main-policy
            // labels inherit that side's checks. Other labels can only add the default size.
            if !lends_rings && policy.name() != config.policy.name() {
                rings_keep_their_depths(&shared, &document.view, slice::from_ref(&side))
                    .map_err(refused)?;
            }
            sides_of_labels.push(side);
            indexes_of_labels.push((*model, index));
        }
    }
    shared.write(&mut document)?;
    // Override the shared index (or its default) only for models whose index differs.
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
    // Rebuild both rules and references together under this spec's names.
    document.sessions.clear();
    for binding in &mut document.bindings {
        binding.sessions = None;
    }
    for (binding, (sides, bound)) in document.bindings.iter_mut().zip(bound) {
        let (headers, rules) = (&mut document.view.headers, &mut document.sessions);
        bound.write(config, sides, binding, headers, &key, rules)?;
    }
    if let Some(single) = single {
        for (at, ((model, policy), (_, side))) in labels.iter().zip(sides_of_labels).enumerate() {
            let (headers, rules) = (&mut document.view.headers, &mut document.sessions);
            let binding = label_binding(model, policy, side, config, headers, &key, rules)
                .map_err(|refusal| label_refused(model, policy, refusal))?;
            document.bindings.insert(single + at, binding);
        }
    }
    document.view.routing_key = key.list.filter(|_| key.in_view);
    write_overload_limits(
        &mut document,
        config.overload_thresholds(),
        config.worker_overload_shed,
    );
    Ok(document)
}

/// Without a size from a policy in the plan, a prefix shorter than a default block
/// gives a block-based ring no key and fails validation. The gateway hashes that many
/// tokens. The greatest common divisor preserves all ring depths and cache boundaries
/// with the largest possible blocks. Use it only if each fits the view's block limit
/// ([`ViewSpec::compare_depth`]). Otherwise, or if no ring is short, leave the size unset.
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

/// A block-based prefix ring names no size. Its key ends at the last whole block
/// at or below its depth or a cache boundary. When [`written_with`] checks a size
/// from another binding, each depth and boundary must align and fit the block limit.
/// Failure can force a fallback to the mode's own family or a label refusal.
/// A size named within the same binding stays subject to the spec's own checks.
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
            // Keep the side's filters when switching metrics.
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
            let written = LeastLoadParams {
                kv_pressure_weight: unless(*kv_pressure_weight as f32, DEFAULT_KV_PRESSURE_WEIGHT),
                mean_prefill_tokens: unless(*mean_prefill_tokens, DEFAULT_MEAN_PREFILL_TOKENS),
                default_throughput: unless(*default_throughput as f32, DEFAULT_THROUGHPUT),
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
                // Like the classic policy, the stage draws among holders at this temperature.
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
            // Classic hashing reserves no warm-up share for newcomers alongside older
            // workers. Disable both age and thinness tests to keep turns with their holder.
            let (warmup_secs, warmup_thin_ratio) = match cache_index {
                IndexKind::Hash => (0, 0.0),
                IndexKind::Tree => (config.worker_warmup_secs, config.worker_warmup_thin_ratio),
            };
            let warmup = WarmupSliceParams {
                secs: unless(warmup_secs, DEFAULT_WARMUP_SECS),
                share: unless(config.worker_warmup_share, DEFAULT_WARMUP_SHARE),
                blocks: unless(
                    narrow("worker_warmup_blocks", config.worker_warmup_blocks)?,
                    DEFAULT_WARMUP_BLOCKS,
                ),
                thin_ratio: unless(warmup_thin_ratio, DEFAULT_WARMUP_THIN_RATIO),
                divert_every: unless(
                    config.worker_warmup_divert_every,
                    DEFAULT_WARMUP_DIVERT_EVERY,
                ),
                // For either index, warm-up judges misses from cache events, which have
                // no boundary keys. Use the configured threshold even for hash.
                miss_share: unless(*cache_threshold, DEFAULT_THRESHOLD),
                ..WarmupSliceParams::default()
            };
            if warmup != WarmupSliceParams::default() {
                restage(profile, name, "warmup-slice", warmup.weight, |weight| {
                    ScoreStage::WarmupSlice(WarmupSliceParams { weight, ..warmup })
                })?;
            }
            share(&mut shared.block_size, *block_size, "block_size")?;
            shared.bound.block_size = Some(*block_size);
            share(
                &mut shared.boundaries,
                cache_boundaries.as_slice(),
                "cache_boundaries",
            )?;
            share(
                &mut shared.index,
                (
                    *cache_index,
                    narrow("cache_ttl_secs", *cache_ttl_secs)?,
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

/// Return `(ttl_s, sweep_s)` in seconds. The override uses the manual policy's map,
/// which forgets idle keys at the next sweep after expiry. If either setting is zero,
/// the map never sweeps and existing keys stay pinned indefinitely.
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
type IndexNumbers = (IndexKind, u32, u64, u32);

/// The first side to name a shared value sets it. Later sides must agree.
/// Labels share block size and boundaries but keep separate indexes ([`label_side`]).
#[derive(Default)]
struct Shared<'a> {
    block_size: Option<usize>,
    boundaries: Option<&'a [usize]>,
    index: Option<IndexNumbers>,
    /// What the sides of the binding being written share.
    bound: Bound,
}

/// Settings shared within one binding. [`KeyLists`] compares sources across bindings.
#[derive(Default)]
struct Bound {
    /// Manual sweep interval and idle time in seconds, then assignment mode.
    manual: Option<(u64, u64, Assignment)>,
    manual_sides: Vec<&'static str>,
    /// Exclude encode from the side count for both kinds of session rule.
    encode_side: bool,
    /// With the override on, other non-encode sides handle their own keys ([`override_places`]).
    overridden: Vec<&'static str>,
    /// Policy and sources for each keyed side, in side order.
    keys: Vec<(&'static str, RoutingKeySpec)>,
    block_size: Option<usize>,
    /// Prefix ring depths in tokens ([`rings_keep_their_depths`]).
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

/// A zero sweep interval disables gateway sweeps, the only time the gateway trims
/// its tree. The spec requires positive sizes and intervals, so use an unreachable
/// tree size and an interval beyond process lifetime. Hash records still trim on
/// write, least used first. Lent maps have no size limit. Their sweep drops keys
/// whose holders have all expired, and the gateway starts no such sweep at zero.
fn index_spec((kind, ttl_s, max_size, sweep_s): IndexNumbers) -> IndexSpec {
    let (max_size, sweep_s) = match (sweep_s, kind) {
        (0, IndexKind::Hash) => (max_size, u32::MAX),
        (0, _) => (u64::MAX, u32::MAX),
        _ => (max_size, sweep_s),
    };
    IndexSpec {
        kind,
        ttl_s,
        max_size,
        sweep_s,
    }
}

impl Bound {
    /// A binding can name at most one session rule. It can cover a single request
    /// or one or both sides of a pair, each with its own session. Encode is excluded.
    /// Name the covered side when its partner uses its own profile, as in the gateway.
    /// Two manual sides must agree on settings. A manual side cannot share a binding
    /// with a side placed by the sticky override.
    fn write(
        self,
        config: &RoutingSettings,
        sides: usize,
        binding: &mut BindingSpec,
        view_headers: &mut Vec<String>,
        key: &OneKey,
        rules: &mut BTreeMap<String, SessionsSpec>,
    ) -> Result<(), RoutingSettingsError> {
        let Some((eviction_interval_secs, max_idle_secs, assignment_mode)) = self.manual else {
            if !self.overridden.is_empty() {
                // Beside `consistent_hashing`, restrict the override to its partner.
                // With two such sides there is no override rule.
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
                *view_headers = key.list.as_ref().map(session_headers).unwrap_or_default();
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
        let list = key.list.as_ref().ok_or(RoutingSettingsError::NoPart {
            policy: "manual",
            part: "key sources",
        })?;
        let headers = session_headers(list);
        let by_rule = !key.in_view;
        let sticky_header = headers
            .first()
            .filter(|_| by_rule)
            .cloned()
            .unwrap_or_default();
        let (ttl_s, sweep_s) = pin_times(
            ("max_idle_secs", max_idle_secs),
            ("eviction_interval_secs", eviction_interval_secs),
        )?;
        view_headers.clone_from(&headers);
        // Keep the manual preset's `RulePlaced::Told`. The gateway's manual policy
        // places keyed requests itself, and no stage counts under its picker.
        // When the rule supplies just one header, `sticky_header` alone suffices.
        let rule = SessionsSpec {
            sticky_header,
            headers: if by_rule && headers.len() > 1 {
                headers
            } else {
                Vec::new()
            },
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

/// Bindings reuse equal rules under the same base name. Suffix only on collision.
fn named_rule(
    rules: &mut BTreeMap<String, SessionsSpec>,
    base: &str,
    rule: SessionsSpec,
) -> String {
    let mut name = base.to_owned();
    // Each skipped name consumes one distinct entry, bounding the search.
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

/// The spec's one list of key sources, and where the document writes it.
struct OneKey {
    list: Option<RoutingKeySpec>,
    /// Without a `view.routing_key` block, manual rules supply their own headers.
    in_view: bool,
}

/// A spec names key sources once. A binding's manual rule can list plain headers
/// of default length, even alongside `prefix_hash`. Use `view.routing_key` if any
/// nonempty list needs more than plain headers or its binding lacks a manual rule.
/// All rules then omit their own headers.
///
/// Ignore sides without a key reader (ring, rule or canary). A keyed binding with
/// no sources can coexist with manual rules that list their own headers. It cannot
/// coexist with a view block, which would give its prompt-only ring a key.
#[derive(Default)]
struct KeyLists {
    /// First policy to name a source and the longest compatible list.
    named: Option<(&'static str, RoutingKeySpec)>,
    /// The first policy of a binding whose keyed sides name no source.
    unnamed: Option<&'static str>,
    /// First policy requiring `view.routing_key`.
    in_view: Option<&'static str>,
}

impl KeyLists {
    /// Consume each side's list once, in binding order. Check the view limit on
    /// first use only, since compatible lists have identical session sources.
    fn read<'a>(
        &mut self,
        bindings: impl IntoIterator<Item = &'a mut Bound>,
        config: &RoutingSettings,
    ) -> Result<(), RoutingSettingsError> {
        let written = self.in_view.is_some();
        for bound in bindings {
            self.read_binding(bound)?;
        }
        match &self.named {
            Some((_, list)) if self.in_view.is_some() && !written => within_a_block(list, config),
            _ => Ok(()),
        }
    }

    /// Within a binding, keyed sides cannot mix empty and nonempty lists.
    fn read_binding(&mut self, bound: &mut Bound) -> Result<(), RoutingSettingsError> {
        let by_rule = bound.manual.is_some();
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
                self.read_list(policy, list, by_rule)?;
            }
        }
        silent.map_or(Ok(()), |policy| self.read_none(policy))
    }

    /// Session sources must match in order, content and suffix handling. Only
    /// `consistent_hashing` uses client and target sources, so keep its longer list.
    /// `by_rule` means the binding has a manual rule.
    fn read_list(
        &mut self,
        policy: &'static str,
        list: RoutingKeySpec,
        by_rule: bool,
    ) -> Result<(), RoutingSettingsError> {
        let plain = |source: &KeySourceSpec| {
            !source.rid && source.max_bytes.is_none() && !source.client && !source.target
        };
        if !(by_rule && !list.strip_lineage && list.sources.iter().all(plain)) {
            if let Some(unnamed) = self.unnamed {
                return Err(two_lists(unnamed, policy));
            }
            self.in_view.get_or_insert(policy);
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
        if let Some(view) = self.in_view {
            return Err(two_lists(view, policy));
        }
        self.unnamed.get_or_insert(policy);
        Ok(())
    }

    fn one_key(self) -> OneKey {
        OneKey {
            list: self.named.map(|(_, list)| list),
            in_view: self.in_view.is_some(),
        }
    }
}

/// Report conflicting policies in the order their sides were read.
fn two_lists(first: &str, second: &str) -> RoutingSettingsError {
    unsupported(
        "policy",
        format!("{first} and {second}"),
        "the two sides read two lists of key sources and a spec names one",
    )
}

/// Both rule kinds need the list's session headers in order in `view.headers`.
/// Exclude client and target sources. In particular, `view.headers` rejects `cookie`.
fn session_headers(key: &RoutingKeySpec) -> Vec<String> {
    let of_session = |source: &&KeySourceSpec| !source.client && !source.target;
    let named = key.sources.iter().filter(of_session);
    named.filter_map(|source| source.header.clone()).collect()
}

/// Only session sources count toward the view block's limit of eight.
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

/// `None` means the policy reads no key. An empty list means it reads a key
/// but has no configured source ([`KeyLists`]). The routers of a multi-router
/// gateway share one sticky map and use the same source order as a single router.
///
/// # Invariants
/// - Try configured headers first, lowercase and once each. With the override, try the
///   request ID last for sessions and strip turn and retry suffixes from every session source.
/// - With the override, reject an unlisted routing key header for `manual` and
///   `consistent_hashing`. The gateway reads it verbatim, but a spec strips all or none.
/// - Without the override, `manual` and `consistent_hashing` fall back to the routing key
///   header. `prefix_hash` reads only configured headers. Other policies read no key.
/// - With no session key, `consistent_hashing` can use a client key without lifting a veto.
///   It reads configured `x-forwarded-for` capped for sessions and whole for clients.
/// - All bindings share any [`target_source`]. Only a `consistent_hashing` profile
///   acts on the target number, per side ([`KeySourceSpec::target`]).
fn key_sources(
    policy: &PolicySettings,
    config: &RoutingSettings,
) -> Result<Option<RoutingKeySpec>, RoutingSettingsError> {
    let overridden = config.routing_key_override.enabled;
    let hint = match policy {
        PolicySettings::Manual { .. } | PolicySettings::ConsistentHashing => true,
        PolicySettings::PrefixHash { .. } if !overridden => false,
        _ if override_places(policy, config) => false,
        // Keep this exhaustive. The guards cover `prefix_hash` with and without the
        // override. An unhandled override would lose both key and rule.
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
                "under the override the routing key header is read as sent behind these headers, and a spec strips every source or none",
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

/// Match the gateway's `sticky_for` per role. `manual` and `consistent_hashing`
/// handle keys themselves. For other policies the enabled override handles keyed
/// requests. Only `prefix_hash` among them also reads a key in a stage ([`KeySourceSpec::rid`]).
///
/// # Invariants
/// - Prefix hash uses a header key instead of the prompt. With an ID key it uses
///   the prompt. For frames predating the ID flag, the controller hashes the ID key.
/// - Under `delegate`, keyless requests, first requests and those at the cap share
///   round-robin turns by row, then eligible worker if needed. Following a pin takes none.
/// - Power of two and least load see requests placed solely by the rule in the gateway's
///   worker count but exclude them from dispatches booked since the load report.
/// - Bucket uses booked sizes for prefill and draws for other roles. It books on issue
///   and skips requests placed solely by the rule, as on a gateway pin hit.
/// - Cache-aware routing records prompts placed by the profile, including in lent
///   trees or maps. Neither a followed pin nor the rule's own assignment records one.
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

/// When the override covers the main, prefill or decode policy on a multi-router
/// gateway, validate the two-family spec so failure can fall back to the mode's
/// own plan ([`RoutingSettings::policy_document`]). Labels do not decide the plan.
pub(super) fn override_lands(
    mode: &ModeSettings,
    main: &PolicySettings,
    overridden: bool,
    many_routers: bool,
) -> bool {
    let policies = [main, mode.prefill_policy(main), mode.decode_policy(main)];
    many_routers && overridden && policies.into_iter().any(placed_by_the_rule)
}

/// Match the gateway's in-flight limit per key per worker. At the cap, reassign
/// the next request but move the pin only to another worker below the cap.
const OVERRIDE_INFLIGHT_CAP: u16 = 2;

/// The default `delegate` calls the policy for a key's first request and at the cap.
/// When the pinned worker stops taking requests, its replacement leads under `delegate`.
/// Other assignments put the replacement behind the original, which leads on recovery.
/// Only the override here uses [`RulePlaced::Untold`]. As in the gateway, stages hear
/// neither issue nor dispatch for requests the rule places alone, even on a controller.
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
        sticky_header: String::new(),
        headers: Vec::new(),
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

/// Share one admission per plan or disable the standalone controller's default thresholds.
fn write_overload_limits(
    document: &mut PolicySpec,
    (waiting, usage): (Option<usize>, Option<f64>),
    shed: bool,
) {
    let limits: Vec<AdmissionLoadLimit> = [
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
    .collect();
    let overload = OverloadSpec {
        enabled: !limits.is_empty(),
        shed_when_all_vetoed: shed,
        ..OverloadSpec::default()
    };
    let overload = unless(overload, OverloadSpec::default());
    for binding in &mut document.bindings {
        binding.overload.clone_from(&overload);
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
