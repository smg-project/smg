//! Per-provider protocol profiles.
//!
//! A profile owns the request rules a provider's vendor-acceptance contract
//! enforces beyond (or instead of) the OpenAI baseline. Profiles are selected
//! from the request's model id and applied during request validation, so every
//! entry point using `ValidatedJson` gets them for free.
//!
//! Precedence for what a profile encodes: provider verifier > vendor manual >
//! live API behavior.
//!
//! A profile also shapes the request before validation: message-level
//! extension structs that belong to another provider are dropped (see
//! [`crate::ext::ProviderExt`]). Provider fields typed directly onto content
//! parts, such as MiniMax's `max_long_side_pixel` and `fps`, are not covered
//! by that pass and are forwarded as sent.

mod deepseek;
mod kimi;
mod minimax;
mod openai;
mod zai;

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, OnceLock, RwLock},
};

use crate::{
    chat::{thinking_from_reasoning_effort, ChatCompletionRequest, ChatMessage, ThinkingType},
    common::{invalid, validate_stop_limit, StringOrArray, Tool, ToolChoice, DEFAULT_STOP_LIMIT},
    ext::{
        kimi::{KimiAssistantExt, KimiDeveloperExt, KimiSystemExt, KimiUserExt},
        ProviderExt,
    },
    responses::{IncludeField, ReasoningEffort, ResponsesRequest, ServiceTier},
};

#[derive(Clone, Copy, Debug)]
enum ThinkingBeforeProjection {
    NoKwargs,
    Missing,
    Null,
}

/// Values a profile changed or resolved before dispatch.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChatProfileRewrites {
    flash_sampling: Option<(Option<f32>, Option<f32>, Option<i32>)>,
    reasoning_effort: Option<ReasoningEffort>,
    thinking_effort: Option<ReasoningEffort>,
    adaptive: bool,
    projected_thinking: Option<ThinkingBeforeProjection>,
    tool_references: Option<bool>,
}

impl ChatProfileRewrites {
    fn restore_sampling(
        self,
        req: &mut ChatCompletionRequest,
        k3: bool,
    ) -> Result<(), validator::ValidationError> {
        let Some(sampling) = self.flash_sampling else {
            return Ok(());
        };
        (req.temperature, req.top_p, req.top_k) = sampling;
        if let Some(k) = req.top_k {
            crate::sampling_params::validate_top_k_value(k)
                .map_err(|e| crate::common::on_field(e, "top_k"))?;
        }
        // Ingress checked Flash's overrides, not these values. K3 applies its own stricter
        // temperature and nucleus bounds below and keeps its vendor-specific error codes.
        if !k3 {
            if let Some(p) = req.top_p {
                crate::sampling_params::validate_top_p_value(p)
                    .map_err(|e| crate::common::on_field(e, "top_p"))?;
            }
            if let Some(t) = req
                .temperature
                .filter(|&t| !crate::chat::is_valid_temperature(t))
            {
                let code = if t < 0.0 {
                    "decimal_below_min_value"
                } else {
                    "decimal_above_max_value"
                };
                return Err(crate::common::invalid_at(
                    "temperature",
                    code,
                    "temperature must be between 0 and 2",
                ));
            }
        }
        Ok(())
    }

    fn restore_thinking(self, req: &mut ChatCompletionRequest) {
        if let (Some(before), Some(kwargs)) =
            (self.projected_thinking, &mut req.chat_template_kwargs)
        {
            match before {
                ThinkingBeforeProjection::Null => {
                    if let Some(value) = kwargs.get_mut("thinking") {
                        *value = serde_json::Value::Null;
                    }
                }
                ThinkingBeforeProjection::NoKwargs | ThinkingBeforeProjection::Missing => {
                    kwargs.remove("thinking");
                    if matches!(before, ThinkingBeforeProjection::NoKwargs) && kwargs.is_empty() {
                        req.chat_template_kwargs = None;
                    }
                }
            }
        }
        if let (Some(alias), Some(effort)) = (self.reasoning_effort, &mut req.reasoning_effort) {
            alias.as_str().clone_into(effort);
        }
        if let Some(thinking) = &mut req.thinking {
            if let (Some(alias), Some(effort)) = (self.thinking_effort, &mut thinking.effort) {
                alias.as_str().clone_into(effort);
            }
            if self.adaptive {
                thinking.r#type = Some(ThinkingType::Adaptive);
            }
        }
    }
}

fn map_chat_efforts(req: &mut ChatCompletionRequest, level: fn(&str) -> Option<&'static str>) {
    let rewrite = |effort: &mut String| {
        let mapped = level(effort)?;
        if mapped == effort {
            return None;
        }
        let original = ReasoningEffort::parse(effort);
        debug_assert!(original.is_some(), "unrecorded effort alias: {effort}");
        mapped.clone_into(effort);
        original
    };
    if let Some(original) = req.reasoning_effort.as_mut().and_then(rewrite) {
        req.profile_rewrites
            .get_or_insert_default()
            .reasoning_effort
            .get_or_insert(original);
    }
    if let Some(original) = req
        .thinking
        .as_mut()
        .and_then(|t| t.effort.as_mut())
        .and_then(rewrite)
    {
        req.profile_rewrites
            .get_or_insert_default()
            .thinking_effort
            .get_or_insert(original);
    }
}

/// What the configured model aliases record for a name. An alias is resolved
/// into the request's model id before the response side reads it, so the
/// served name has to select the profile its vendor-named alias does, or a
/// request that entered under the vendor name loses the profile half-way; and
/// a profile's reading of a version from the model name (Kimi K3, the Z.ai
/// GLM-5.3 and GLM-5.4 series) goes through the same record ([`served_under`]), so a
/// request under an opaque alias of a versioned model is read as that model.
enum Registered {
    /// A configured alias: the served model id it resolves to, that model's
    /// profile for a one-step lookup and whether to use the alias itself for
    /// version checks. Between two K3-family names the target sets the version.
    Alias {
        served: Arc<str>,
        profile: ProviderProfile,
        own_contract: bool,
        /// Contract this name carries as a served model from its own aliases.
        contract: Option<ProviderProfile>,
        contract_names: Vec<Arc<str>>,
    },
    /// A served model whose own name selects no vendor contract and which
    /// takes one from the vendor-named aliases it is served under: the
    /// profile, and every alias of that vendor. A version read from the name
    /// consults them all and holds only when they agree, so the reading does
    /// not depend on the order the aliases were configured in, and an
    /// ambiguous configuration (one checkpoint under the names of two
    /// versions) leaves the opaque name the reading it had before any alias.
    Contract {
        profile: ProviderProfile,
        vendor_names: Vec<Arc<str>>,
    },
}

impl Registered {
    /// The contract the name takes as a model a worker serves under it.
    fn served_contract(&self) -> Option<ProviderProfile> {
        match self {
            Self::Alias { contract, .. } => *contract,
            Self::Contract { profile, .. } => Some(*profile),
        }
    }

    fn served_contract_names(&self) -> &[Arc<str>] {
        match self {
            Self::Alias { contract_names, .. } => contract_names,
            Self::Contract { vendor_names, .. } => vendor_names,
        }
    }
}

/// The registered names, recorded once at startup from the configured model
/// aliases ([`ProviderProfile::register_model_aliases`]). Backed directly by
/// [`OnceLock`]: `REGISTRY.get()` is a single `Acquire` load returning `None`
/// until the first non-empty registration, so empty-registry lookups skip the
/// `RwLock` with zero extra atomic checks on non-empty registries.
static REGISTRY: OnceLock<RwLock<HashMap<String, Registered>>> = OnceLock::new();

#[inline]
fn for_model_in(
    entries: &OnceLock<RwLock<HashMap<String, Registered>>>,
    model: &str,
) -> ProviderProfile {
    match entries.get() {
        None => ProviderProfile::from_model_segments(model),
        Some(lock) => for_model_registered(model, lock),
    }
}

#[inline(never)]
fn for_model_registered(
    model: &str,
    lock: &RwLock<HashMap<String, Registered>>,
) -> ProviderProfile {
    let registered = lock
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(model)
        .map(|registered| match registered {
            Registered::Alias { profile, .. } | Registered::Contract { profile, .. } => *profile,
        });
    registered.unwrap_or_else(|| ProviderProfile::from_model_segments(model))
}

fn is_registered(model: &str) -> bool {
    REGISTRY.get().is_some_and(|lock| {
        lock.read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(model)
    })
}

/// Whether `model` is served under a name that satisfies `names`. An alias naming its
/// vendor keeps its own name unless both names are in the K3 family. Otherwise use
/// the target's name, or its vendor aliases for an opaque name where they agree.
fn served_under(model: &str, names: impl Fn(&str) -> bool) -> bool {
    served_under_in(&REGISTRY, model, names)
}

fn with_contract_names<R>(
    entries: &OnceLock<RwLock<HashMap<String, Registered>>>,
    model: &str,
    single: impl FnOnce(&str) -> R,
    all_vendor: impl FnOnce(&[Arc<str>]) -> R,
) -> R {
    let Some(lock) = entries.get() else {
        return single(model);
    };
    let registry = lock.read().unwrap_or_else(|e| e.into_inner());
    match registry.get(model) {
        None
        | Some(Registered::Alias {
            own_contract: true, ..
        }) => single(model),
        Some(Registered::Alias { served, .. }) => match registry.get(served.as_ref()) {
            Some(Registered::Contract { vendor_names, .. }) => all_vendor(vendor_names),
            _ => single(served),
        },
        Some(Registered::Contract { vendor_names, .. }) => all_vendor(vendor_names),
    }
}

/// Evaluate `N` name predicates against the names that carry `model`'s contract under one
/// registry read lock.
fn served_under_each<const N: usize>(model: &str, predicates: [fn(&str) -> bool; N]) -> [bool; N] {
    with_contract_names(
        &REGISTRY,
        model,
        |name| predicates.map(|p| p(name)),
        |vendor_names| predicates.map(|p| vendor_names.iter().all(|name| p(name))),
    )
}

fn served_under_in(
    entries: &OnceLock<RwLock<HashMap<String, Registered>>>,
    model: &str,
    names: impl Fn(&str) -> bool,
) -> bool {
    with_contract_names(
        entries,
        model,
        |name| names(name),
        |vendor_names| vendor_names.iter().all(|name| names(name)),
    )
}

/// The live model's own registered names, never its outbound alias. They can decide a
/// version only when all identify the same family; mixed names keep the request's reading.
fn served_series(model: &str, family: fn(&str) -> bool, matches: fn(&str) -> bool) -> Option<bool> {
    if family(model) {
        return Some(matches(model));
    }
    let registry = REGISTRY.get()?.read().unwrap_or_else(|e| e.into_inner());
    let names = registry.get(model)?.served_contract_names();
    if names.is_empty() || !names.iter().all(|name| family(name)) {
        return None;
    }
    let first = matches(names.first()?);
    names
        .iter()
        .skip(1)
        .all(|name| matches(name) == first)
        .then_some(first)
}

/// Provider dialect for a request, selected from the model id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderProfile {
    /// The default: a model whose id selects no vendor contract, which is
    /// every self-hosted deployment. Only the structural rules of core
    /// validation apply; strict schemas, `json_object` prompts and tool-message
    /// pairing go through to the engine, whose grammar compiler validates
    /// what it needs.
    Generic,
    /// OpenAI's own hosted models ([`is_openai_vendor_model`]): the public
    /// API's structured-output and tool-message rules on top of core
    /// validation.
    OpenAi,
    /// Kimi/Moonshot contract (Kimi-Vendor-Verifier).
    Kimi,
    /// MiniMax contract (MiniMax-Provider-Verifier).
    Minimax,
    /// z.ai / GLM contract (providers-verifier `golden/zai`).
    Zai,
    /// DeepSeek V4 / V4.1 Chat contract (deepseek-provider-verifier).
    DeepSeek,
}

impl ProviderProfile {
    /// Tools the profile lets messages declare on top of the request-level
    /// `tools`: Kimi K3's dynamic tools on system and developer messages, in
    /// message order. Empty for profiles without message-declared tools, so
    /// a foreign `tools` field on a message never widens the tool set.
    pub fn dynamic_tools<'a>(
        self,
        req: &'a ChatCompletionRequest,
    ) -> Box<dyn Iterator<Item = &'a Tool> + 'a> {
        match self {
            ProviderProfile::Kimi => Box::new(kimi::dynamic_tools(req)),
            ProviderProfile::DeepSeek
            | ProviderProfile::Minimax
            | ProviderProfile::Zai
            | ProviderProfile::OpenAi
            | ProviderProfile::Generic => Box::new(std::iter::empty()),
        }
    }

    /// Whether responses are scanned for tool calls even when the request
    /// declares no tools. MiniMax's verifier expects a tool the conversation
    /// established (a retry after a transient tool error, say) to come back
    /// as a `tool_calls` finish without any tool inventory; the model's
    /// tool-call markup is a dedicated token, so scanning every response is
    /// unambiguous. Other profiles keep the parser gated on declared tools.
    pub fn parses_tool_calls_without_tools(self) -> bool {
        matches!(self, ProviderProfile::Minimax)
    }

    /// The tools this contract's prompt lists for a request that declares
    /// `declared` under `choice`, where the contract fixes them: DeepSeek's
    /// API lists only the tools the choice lets the model call (see
    /// `deepseek.rs`). `None` where the prompt lists what the gateway renders
    /// by default, and for a request that declares no tool. Only the prompt
    /// follows it: the output constraint and the response reader read the
    /// request's own tools.
    pub fn prompt_tools(self, declared: &[Tool], choice: Option<&ToolChoice>) -> Option<Vec<Tool>> {
        if declared.is_empty() {
            return None;
        }
        match self {
            ProviderProfile::DeepSeek => deepseek::prompt_tools(declared, choice?),
            ProviderProfile::Kimi
            | ProviderProfile::Minimax
            | ProviderProfile::Zai
            | ProviderProfile::OpenAi
            | ProviderProfile::Generic => None,
        }
    }

    /// Select the profile for a model id.
    ///
    /// A registered alias or served model id takes the profile recorded for
    /// it at startup ([`Self::register_model_aliases`]): an alias resolves to
    /// its served model's profile, so the profile is the same before and
    /// after the alias is resolved into the served name. Otherwise the name
    /// decides, the way the tool and reasoning parser factories match: any
    /// `/`-separated segment that starts with a vendor marker selects the
    /// profile, so `kimi-k3`, `/models/Kimi-K3`, `moonshotai/kimi-k2` and
    /// `openrouter/moonshotai/kimi-k2` all resolve to Kimi; OpenAI's own
    /// model ids ([`is_openai_vendor_model`]: `gpt-4o`, `openai/gpt-4.1`,
    /// `chatgpt-4o-latest`, `o3-mini`) resolve to OpenAI. Any other id is the
    /// default profile: a self-hosted model, whose extensions from another
    /// vendor are dropped with a warning and whose `root` message is rejected
    /// outright (that role needs a MiniMax model id or alias). DeepSeek is
    /// narrower: only the calibrated V4 / V4.1 model segments and the
    /// `deepseek-flash` alias select its profile; older versions and
    /// unrecognized suffixes keep the default.
    #[inline]
    pub fn for_model(model: &str) -> Self {
        #[cfg(all(test, feature = "axum"))]
        count_for_model_call();
        for_model_in(&REGISTRY, model)
    }

    /// With no alias, keep the requested profile. For a live alias, use the served model's
    /// contract without following an outbound mapping on that name. A literal vendor alias
    /// can supply the contract only when the served model has none of its own and ingress
    /// recognized that same vendor.
    pub fn for_resolved_model(requested: &str, canonical: Option<&str>) -> Self {
        let Some(served) = canonical else {
            return Self::for_model(requested);
        };
        let own = Self::for_served_model(served);
        if own.is_vendor_contract() {
            return own;
        }
        let literal = Self::from_model_segments(requested);
        if literal.is_vendor_contract() && Self::for_model(requested) == literal {
            literal
        } else {
            own
        }
    }

    /// Validate vendor-scoped Responses fields at ingress without consulting the profile
    /// registry when none are present.
    pub(crate) fn validate_responses_ingress(
        req: &ResponsesRequest,
    ) -> Result<(), validator::ValidationError> {
        if deepseek::has_responses_only_fields(req) && Self::for_model(&req.model) != Self::DeepSeek
        {
            deepseek::reject_responses_only_fields(req, true)?;
        }
        Ok(())
    }

    /// Map a Responses `reasoning.effort` for a converted Chat prompt under this profile. A value
    /// that [`Self::validate_responses_reasoning_effort`] refuses comes back as sent.
    pub fn responses_reasoning_effort<'a>(
        self,
        requested: &str,
        canonical: Option<&str>,
        effort: &'a str,
    ) -> &'a str {
        self.validate_responses_reasoning_effort(requested, canonical, effort)
            .unwrap_or(effort)
    }

    /// The level a converted Chat prompt takes for a Responses `reasoning.effort`, or its refusal.
    ///
    /// GLM-5.3 and GLM-5.4 refuse `none`; DeepSeek maps `ultra` to `max` and others refuse `ultra`.
    pub fn validate_responses_reasoning_effort<'a>(
        self,
        requested: &str,
        canonical: Option<&str>,
        effort: &'a str,
    ) -> Result<&'a str, validator::ValidationError> {
        if effort == ReasoningEffort::Ultra.as_str() {
            return match self {
                Self::DeepSeek => Ok(ReasoningEffort::Max.as_str()),
                Self::Generic | Self::OpenAi | Self::Kimi | Self::Minimax | Self::Zai => {
                    Err(crate::common::invalid_at(
                        "reasoning.effort",
                        "invalid_value",
                        "Invalid 'reasoning.effort': 'ultra' is supported only for DeepSeek models.",
                    ))
                }
            };
        }
        if self == Self::Zai
            && self.is_resolved_responses_series(
                requested,
                canonical,
                zai::is_versioned_glm_name,
                zai::is_forced_thinking_name,
            )
        {
            return zai::glm53_level(effort)
                .ok_or_else(|| zai::invalid_prompt_effort("reasoning.effort"));
        }
        Ok(effort)
    }

    /// Validate and normalize a Responses request for the resolved target model.
    pub fn prepare_resolved_responses(
        self,
        req: &mut ResponsesRequest,
        requested: &str,
        canonical: Option<&str>,
    ) -> Result<Option<&'static str>, validator::ValidationError> {
        let effective = self.effective_dispatch_profile(requested, canonical);
        match effective {
            Self::DeepSeek => {
                if matches!(req.service_tier, Some(ServiceTier::Fast)) {
                    req.service_tier = None;
                }
                if req.max_tool_calls == Some(0) {
                    req.max_tool_calls = None;
                }
                if let Some(reasoning) = req.reasoning.as_mut() {
                    if reasoning.effort == Some(ReasoningEffort::Ultra) {
                        reasoning.effort = Some(ReasoningEffort::Max);
                    }
                }
                if req.top_logprobs.is_some_and(|count| count > 0) {
                    let include = req.include.get_or_insert_with(Vec::new);
                    if !include.contains(&IncludeField::MessageOutputTextLogprobs) {
                        include.push(IncludeField::MessageOutputTextLogprobs);
                    }
                }
            }
            Self::Generic | Self::OpenAi | Self::Kimi | Self::Minimax | Self::Zai => {
                let recheck_zero_calls =
                    canonical.is_some() || Self::for_model(requested) == Self::DeepSeek;
                deepseek::reject_responses_only_fields(req, recheck_zero_calls)?;
            }
        }
        match req.reasoning.as_ref().and_then(|r| r.effort) {
            Some(effort) => effective
                .validate_responses_reasoning_effort(requested, canonical, effort.as_str())
                .map(Some),
            None => Ok(None),
        }
    }

    /// Whether Responses `developer` items map to the `user` role (`deepseek-v4-pro` only).
    pub fn uses_user_role_for_responses_developer(
        self,
        requested: &str,
        canonical: Option<&str>,
    ) -> bool {
        let effective = self.effective_dispatch_profile(requested, canonical);
        effective == Self::DeepSeek
            && effective.is_resolved_responses_series(
                requested,
                canonical,
                deepseek::is_deepseek_name,
                deepseek::is_v4_pro_name,
            )
    }

    // Responses has no ingress version check, so a directly served opaque name can prefer its
    // bound vendor contract without undoing an ingress decision (unlike Chat's is_resolved_series).
    fn is_resolved_responses_series(
        self,
        requested: &str,
        canonical: Option<&str>,
        family: fn(&str) -> bool,
        matches: fn(&str) -> bool,
    ) -> bool {
        match canonical {
            None => served_series(requested, family, matches)
                .unwrap_or_else(|| served_under(requested, matches)),
            Some(served) => served_series(served, family, matches).unwrap_or_else(|| {
                Self::from_model_segments(requested) == self && matches(requested)
            }),
        }
    }

    /// The level a prompt takes for a Messages `output_config.effort`, or its refusal.
    ///
    /// GLM-5.3 and GLM-5.4 refuse `none`, keeping direct opaque aliases on `is_resolved_series`.
    pub fn validate_messages_effort<'a>(
        self,
        requested: &str,
        canonical: Option<&str>,
        effort: &'a str,
    ) -> Result<&'a str, validator::ValidationError> {
        self.prompt_effort("output_config.effort", requested, canonical, effort)
    }

    fn prompt_effort<'a>(
        self,
        field: &str,
        requested: &str,
        canonical: Option<&str>,
        effort: &'a str,
    ) -> Result<&'a str, validator::ValidationError> {
        if self == Self::Zai
            && self.is_resolved_series(requested, canonical, zai::is_forced_thinking_name)
        {
            return zai::glm53_level(effort).ok_or_else(|| zai::invalid_prompt_effort(field));
        }
        Ok(effort)
    }

    /// Resolve the active dispatch profile: a directly served vendor model shadows any startup
    /// alias on its name, while registered contracts and opaque aliases keep their bound profile.
    pub fn effective_dispatch_profile(self, requested: &str, canonical: Option<&str>) -> Self {
        if canonical.is_some_and(|served| served != requested) {
            return self;
        }
        let own = Self::for_served_model(requested);
        if own != Self::Generic {
            own
        } else if canonical.is_some() {
            for_model_in(&REGISTRY, requested)
        } else {
            self
        }
    }

    /// Maximum number of Chat Completions `stop` sequences accepted under this profile.
    pub(crate) const fn chat_stop_limit(self) -> usize {
        match self {
            ProviderProfile::DeepSeek => deepseek::MAX_CHAT_STOP_SEQUENCES,
            ProviderProfile::Generic
            | ProviderProfile::OpenAi
            | ProviderProfile::Kimi
            | ProviderProfile::Minimax
            | ProviderProfile::Zai => DEFAULT_STOP_LIMIT,
        }
    }

    /// Ingress `stop` count limit for Chat Completions, accepting unregistered SGLang
    /// `base:adapter` selectors whose base resolves to DeepSeek while exact registered names keep
    /// their own limit.
    pub(crate) fn chat_stop_limit_for_ingress(self, model: &str) -> usize {
        if let Some((base, adapter)) = model.rsplit_once(':') {
            if !adapter.trim().is_empty() && !is_registered(model) {
                return self
                    .chat_stop_limit()
                    .max(for_model_in(&REGISTRY, base).chat_stop_limit());
            }
        }
        self.chat_stop_limit()
    }

    /// Validate a Chat Completions `stop` field against this profile's count limit.
    pub fn validate_chat_stop(
        self,
        stop: &StringOrArray,
    ) -> Result<(), validator::ValidationError> {
        validate_stop_limit(stop, self.chat_stop_limit())
            .map_err(|err| crate::common::on_field(err, "stop"))
    }

    /// Whether an unaliased Chat Completions request may still need [`Self::prepare_resolved_chat`]
    /// because a directly served model ID can shadow a startup alias or retain an unstripped
    /// `:adapter` selector whose ingress stop limit was relaxed.
    pub fn needs_unaliased_chat_check(self, req: &ChatCompletionRequest) -> bool {
        (self == Self::Kimi && req.thinking.is_some())
            || (req.stop.is_some()
                && (self == Self::DeepSeek
                    || self.chat_stop_limit_for_ingress(&req.model) > self.chat_stop_limit()))
    }

    /// Recheck `tool_choice` and the served model's stop limit. Live aliases recover original
    /// thinking inputs and non-Flash sampling. DeepSeek projects thinking; Kimi and MiniMax
    /// default to streaming usage. K3 checks sampling, `n`, thinking and strict tools. GLM checks
    /// thinking and fills defaults; GLM-5.3/5.4 map efforts and Flash/GLM-5.4 apply `do_sample`,
    /// zero `top_p`, and tool-reference rules. Stripped message extensions cannot be recovered.
    pub fn prepare_resolved_chat(
        self,
        req: &mut ChatCompletionRequest,
        requested: &str,
        canonical: Option<&str>,
    ) -> Result<(), validator::ValidationError> {
        if let Some(tool_choice) = &req.tool_choice {
            crate::chat::validate_tool_choice(req, self, tool_choice)?;
        }
        let routed = canonical.is_some();
        if let Some(stop) = &req.stop {
            let stop_profile = self.effective_dispatch_profile(requested, canonical);
            if stop_profile != Self::DeepSeek {
                stop_profile.validate_chat_stop(stop)?;
            }
        }
        let flash =
            self == Self::Zai && self.is_resolved_series(requested, canonical, zai::is_flash_name);
        let k3 =
            self == Self::Kimi && self.is_resolved_series(requested, canonical, kimi::is_k3_name);
        if let Some(original) = req.profile_rewrites.take() {
            if !flash {
                original.restore_sampling(req, k3)?;
            }
            if routed || k3 || self == Self::Zai {
                original.restore_thinking(req);
            }
        }
        if matches!(self, Self::Kimi | Self::Minimax) {
            default_stream_usage(req);
        }
        match self {
            Self::DeepSeek if routed => {
                deepseek::normalize_thinking(req);
                validate_deepseek_chat(req)
            }
            Self::Minimax if routed => validate_minimax_chat(req),
            Self::Zai => {
                let forced_thinking = flash
                    || self.is_resolved_series(requested, canonical, zai::is_forced_thinking_name);
                if (req.temperature.is_none() || req.top_p.is_none())
                    && (forced_thinking
                        || self.is_resolved_series(
                            requested,
                            canonical,
                            zai::uses_sampling_defaults,
                        ))
                {
                    zai::apply_sampling_defaults(req);
                }
                if flash {
                    zai::apply_flash_sampling(req);
                    zai::validate_flash_sampling(req)?;
                }
                zai::validate_thinking(req, forced_thinking)?;
                if routed {
                    zai::validate_tools_and_content(req)?;
                }
                if forced_thinking {
                    zai::map_glm53_efforts(req);
                }
                zai::project_clear_thinking(req);
                req.profile_rewrites.get_or_insert_default().tool_references = Some(flash);
                Ok(())
            }
            Self::Kimi if k3 => {
                kimi::apply_k3_defaults(req);
                kimi::validate_k3(req, || {
                    self.is_resolved_series(requested, canonical, kimi::is_k31_name)
                })
            }
            _ => Ok(()),
        }
    }

    fn is_resolved_series(
        self,
        requested: &str,
        canonical: Option<&str>,
        matches: fn(&str) -> bool,
    ) -> bool {
        // Only a live target can impose K3 rules on a K2 name or GLM-5.3 rules on a GLM-5.2
        // name. A K3.1 alias cannot give K3 a fourth effort level, nor can an alias grant Flash.
        let family = match self {
            // A K2 directory cannot cancel a K3 checkpoint. On opaque targets only
            // unanimous K3 names can decide the minor version.
            Self::Kimi
                if canonical.is_some_and(|id| kimi::is_k2_name(id) && !kimi::is_k3_name(id)) =>
            {
                return false
            }
            Self::Kimi => kimi::is_k3_name,
            Self::Zai => zai::is_versioned_glm_name,
            _ => return false,
        };
        let Some(served) = canonical else {
            // A direct version wins only at dispatch: a route can refuse what ingress
            // accepted but cannot undo an earlier refusal. Opaque ids retain alias inference.
            return if family(requested) {
                matches(requested)
            } else {
                served_under(requested, matches)
            };
        };
        served_series(served, family, matches)
            .unwrap_or_else(|| Self::from_model_segments(requested) == self && matches(requested))
    }

    fn for_served_model(model: &str) -> Self {
        let Some(lock) = REGISTRY.get() else {
            return Self::from_model_segments(model);
        };
        let contract = lock
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(model)
            .and_then(Registered::served_contract);
        contract.unwrap_or_else(|| Self::from_model_segments(model))
    }

    /// Whether a model id selects the GLM-5.3-Flash or GLM-5.4 Chat Completions
    /// tool-reference syntax. Opaque model names can inherit the contract
    /// through the registered aliases.
    pub fn supports_chat_tool_references(self, model: &str) -> bool {
        self == Self::Zai && zai::uses_flash_contract(model)
    }

    /// Whether a chat request allows Flash or GLM-5.4 tool references, honoring the
    /// resolved decision from [`Self::prepare_resolved_chat`] before falling back to `req.model`.
    pub fn supports_chat_tool_references_for(self, req: &ChatCompletionRequest) -> bool {
        if self != Self::Zai {
            return false;
        }
        req.profile_rewrites
            .and_then(|rewrites| rewrites.tool_references)
            .unwrap_or_else(|| self.supports_chat_tool_references(&req.model))
    }

    /// MiniMax-M3.1-Flash permits small text deltas at the start of a chat stream.
    /// Opaque names inherit this contract only when their vendor names agree.
    pub fn allows_small_initial_deltas(self, model: &str) -> bool {
        const FLASH: &str = "MiniMax-M3.1-Flash";
        self == Self::Minimax
            && served_under(model, |name| {
                name.split('/').any(|segment| {
                    starts_with_ignore_ascii_case(segment, FLASH)
                        && !segment[FLASH.len()..].starts_with(|c: char| c.is_ascii_alphanumeric())
                })
            })
    }

    /// The thinking on/off preference the profile reads from a request's
    /// effective `reasoning_effort` (`thinking.effort`, else the top-level
    /// field) when the request states no `thinking.type`. The OpenAI reading
    /// ([`thinking_from_reasoning_effort`]: `none` and `minimal` switch
    /// thinking off, every other value leaves the template's default) for
    /// every profile but MiniMax, whose contract reads `none` as thinking off
    /// (the request answers as one with `thinking.type: disabled` does: no
    /// reasoning, `reasoning_tokens` 0) and `minimal` as its lowest named
    /// level, `low`, thinking on. Which values reach the template is the
    /// profile's second reading, [`Self::template_reasoning_effort`].
    pub fn thinking_from_reasoning_effort(self, reasoning_effort: Option<&str>) -> Option<bool> {
        match self {
            ProviderProfile::Minimax => match reasoning_effort {
                Some("none") => Some(false),
                _ => None,
            },
            _ => thinking_from_reasoning_effort(reasoning_effort),
        }
    }

    /// The `reasoning_effort` the prompt is rendered with, from the request's
    /// effective effort and the thinking preference the prompt renders with
    /// (the typed toggle, else [`Self::thinking_from_reasoning_effort`]): the
    /// value as sent under every profile but MiniMax, where the template owns
    /// the level-to-value mapping, defaulting and validation. The MiniMax
    /// templates write the value into an effort tag the model reads
    /// literally, and the contract names the levels: `low`, `medium`, `high`,
    /// `xhigh` and `max` reach the template, `minimal` reaches it as `low`;
    /// any other value renders no effort (`none` switches thinking off
    /// instead, an unknown level is the default depth), and no effort is
    /// rendered while thinking is off, where the contract ignores it.
    pub fn template_reasoning_effort(
        self,
        reasoning_effort: Option<&str>,
        thinking: Option<bool>,
    ) -> Option<&str> {
        let effort = reasoning_effort?;
        match self {
            ProviderProfile::Minimax => {
                if thinking == Some(false) {
                    return None;
                }
                if effort == minimax::EFFORT_MINIMAL {
                    return Some(minimax::EFFORT_LOW);
                }
                minimax::EFFORT_LEVELS.contains(&effort).then_some(effort)
            }
            _ => Some(effort),
        }
    }

    /// The thinking preference an explicit template switch in the request's
    /// `chat_template_kwargs` states, read by the profile that knows its
    /// templates' key: under MiniMax `thinking_mode` `enabled` / `disabled`
    /// (the templates' own tri-state switch; `adaptive` or any other value
    /// leaves the default); `None` under every other profile, whose
    /// templates' switches the gateway reads from the template text instead.
    /// The gateway applies it where the template reads that key (its detected
    /// thinking key is `thinking_mode`), as the backed plan and the parser do
    /// for the mode: there the explicit switch ranks above the typed toggle
    /// and the effort, as the template renders it; elsewhere it is inert and
    /// the typed toggle and the effort decide.
    pub fn thinking_from_template_kwargs(
        self,
        kwargs: Option<&HashMap<String, serde_json::Value>>,
    ) -> Option<bool> {
        match self {
            ProviderProfile::Minimax => match kwargs?.get(minimax::THINKING_MODE_KEY)?.as_str()? {
                minimax::THINKING_MODE_ENABLED => Some(true),
                minimax::THINKING_MODE_DISABLED => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    /// Record the configured model aliases (`alias -> served model id`).
    ///
    /// A served model id whose own name selects no vendor contract takes the
    /// contract of a vendor-named alias (Kimi, MiniMax, z.ai, DeepSeek) it is
    /// served under, whichever of its names a request carries; when two
    /// aliases of one served model name different vendors, the first wins and
    /// the conflict is logged. An OpenAI-looking alias (`gpt-4o=local-model`)
    /// is compatibility naming for OpenAI clients, not a contract: it binds
    /// nothing, and because every alias resolves to its served model's
    /// profile, a request naming such an alias is judged as the self-hosted
    /// model it reaches, not under the public API's rules.
    ///
    /// Version checks read an opaque model through its vendor names and a cross-vendor
    /// alias through its target. A same-vendor alias keeps its own name at ingress unless
    /// both names are in the K3 family, in which case the target sets the version. A K2
    /// alias does not become K3 until the self-hosted route confirms a live K3 target.
    pub fn register_model_aliases<'a>(aliases: impl IntoIterator<Item = (&'a str, &'a str)>) {
        Self::register_aliases_in(&REGISTRY, aliases);
    }

    fn register_aliases_in<'a>(
        entries: &OnceLock<RwLock<HashMap<String, Registered>>>,
        aliases: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) {
        let aliases: Vec<(&str, &str)> = aliases.into_iter().collect();
        if aliases.is_empty() {
            return;
        }
        if let Some(lock) = entries.get() {
            let mut map = lock.write().unwrap_or_else(|e| e.into_inner());
            Self::insert_aliases(&mut map, &aliases);
            return;
        }
        // Populate the first batch inside `get_or_init` so readers never see an
        // empty `RwLock`; if another thread won the race, apply `first` under write.
        let mut first = Some(aliases);
        let lock = entries.get_or_init(|| {
            let mut map = HashMap::new();
            if let Some(batch) = first.take() {
                Self::insert_aliases(&mut map, &batch);
            }
            RwLock::new(map)
        });
        if let Some(batch) = first {
            let mut map = lock.write().unwrap_or_else(|e| e.into_inner());
            Self::insert_aliases(&mut map, &batch);
        }
    }

    fn insert_aliases(map: &mut HashMap<String, Registered>, aliases: &[(&str, &str)]) {
        // First the served models' contracts, from their own names or their
        // vendor-named aliases ...
        for (alias, canonical) in aliases {
            let own = Self::from_model_segments(canonical);
            if own.is_vendor_contract() {
                continue;
            }
            let profile = Self::from_model_segments(alias);
            if !profile.is_vendor_contract() {
                continue;
            }
            match map.get_mut(*canonical) {
                Some(Registered::Contract {
                    profile: existing,
                    vendor_names,
                }) => {
                    if *existing != profile {
                        tracing::warn!(
                            canonical,
                            alias,
                            kept = ?existing,
                            ignored = ?profile,
                            "model alias names a different vendor than an earlier alias of the same served model"
                        );
                    } else if !vendor_names.iter().any(|name| name.as_ref() == *alias) {
                        vendor_names.push(Arc::from(*alias));
                    }
                }
                // The name is a configured alias too: keep its contract beside the alias.
                Some(Registered::Alias {
                    contract,
                    contract_names,
                    ..
                }) => {
                    let existing = *contract.get_or_insert(profile);
                    if existing != profile {
                        tracing::warn!(canonical, alias, kept = ?existing, ignored = ?profile,
                            "model alias names a different vendor than an earlier alias of the same served model");
                    } else if !contract_names.iter().any(|name| name.as_ref() == *alias) {
                        contract_names.push(Arc::from(*alias));
                    }
                }
                None => {
                    map.insert(
                        (*canonical).to_string(),
                        Registered::Contract {
                            profile,
                            vendor_names: vec![Arc::from(*alias)],
                        },
                    );
                }
            }
        }
        // ... then every alias resolves to its served model's profile, as
        // `for_served_model` reads it: an alias of that name is not followed.
        for (alias, canonical) in aliases {
            let profile = map
                .get(*canonical)
                .and_then(Registered::served_contract)
                .unwrap_or_else(|| Self::from_model_segments(canonical));
            let (contract, contract_names) = match map.remove(*alias) {
                Some(Registered::Contract {
                    profile,
                    vendor_names,
                }) => (Some(profile), vendor_names),
                Some(Registered::Alias {
                    contract,
                    contract_names,
                    ..
                }) => (contract, contract_names),
                None => (None, Vec::new()),
            };
            let own = Self::from_model_segments(alias);
            let use_target_version =
                profile == Self::Kimi && kimi::is_k3_name(alias) && kimi::is_k3_name(canonical);
            map.insert(
                (*alias).to_string(),
                Registered::Alias {
                    served: Arc::from(*canonical),
                    profile,
                    own_contract: own.is_vendor_contract() && own == profile && !use_target_version,
                    contract,
                    contract_names,
                },
            );
        }
    }

    /// Whether this is a vendor's contract (Kimi, MiniMax, z.ai, DeepSeek)
    /// that an alias may bind to a served model; the default profile and
    /// OpenAI's are not: the former is the absence of a contract, the latter
    /// follows OpenAI's own model names only.
    fn is_vendor_contract(self) -> bool {
        matches!(
            self,
            ProviderProfile::Kimi
                | ProviderProfile::Minimax
                | ProviderProfile::Zai
                | ProviderProfile::DeepSeek
        )
    }

    /// The vendor a model id names in one of its `/`-separated segments,
    /// read in one walk: the first segment naming a vendor decides; with
    /// none, the id is OpenAI's own when a segment is OpenAI's and no
    /// segment is `gpt-oss` (the rule of [`is_openai_vendor_model`]).
    ///
    /// Every name a segment is tested against starts with one of nine
    /// letters, so a segment's first byte selects the few tests that can
    /// hold for it, and a segment that starts with none of them (most
    /// segments of a self-hosted id) is passed without a comparison. A chat
    /// request is read through here once in the entry check, and again on the
    /// serving stages. A name added under a new first letter needs its arm in
    /// `from_model_segments_scan` (and `is_openai_vendor_model_scan` for
    /// OpenAI names): external lists check their first letters when the crate
    /// is built, and the tests compare the plain reading of every test on
    /// every segment.
    fn from_model_segments(model: &str) -> Self {
        let bytes = model.as_bytes();
        if bytes.len() < MIN_VENDOR_SEGMENT_LEN {
            return ProviderProfile::Generic;
        }
        from_model_segments_scan(bytes)
    }

    /// Shape the request for dispatch under this profile: the provider's own
    /// normalization first (MiniMax merges the root messages into one leading
    /// root), then every message drops any foreign extension struct so it never
    /// reaches a backend or chat template. Runs from `Normalizable::normalize`;
    /// `ValidatedJson` calls the mirroring `normalize_generic_chat_and_check_root`
    /// and `normalize_non_generic_chat` helpers, so every buffered request is
    /// covered while streamed pass-through forwards the raw body and skips it.
    /// `normalize` migrates deprecated `functions` and `function_call` first,
    /// so rules read `tools` and `tool_choice` alone; direct callers migrate
    /// first. Only message-level extension structs are covered (see module
    /// docs), dropped extensions are logged once per request, and the profile
    /// applies its contract defaults to fields the client omitted.
    pub fn normalize_chat(self, req: &mut ChatCompletionRequest) {
        match self {
            ProviderProfile::Generic | ProviderProfile::OpenAi => {
                strip_foreign_chat_extensions(req, self);
            }
            ProviderProfile::Kimi => normalize_kimi_chat(req),
            ProviderProfile::DeepSeek => normalize_deepseek_chat(req),
            ProviderProfile::Minimax => normalize_minimax_chat(req),
            ProviderProfile::Zai => normalize_zai_chat(req),
        }
    }

    /// Shape a chat request for an upstream server that renders the prompt
    /// itself, the way the HTTP routers forward it: a field the vendor's API
    /// reads through an alias goes out as the level it reads. DeepSeek's effort
    /// names `minimal`, `medium`, `xhigh` and `ultra` are such fields (sent as
    /// `low`, `high`, `high` and `max`, the levels every upstream knows; the
    /// table lives with the profile), held to that reading here whatever path
    /// the body took; every other profile forwards the request
    /// [`Self::normalize_chat`] produced as it is.
    pub fn normalize_chat_for_upstream(self, req: &mut ChatCompletionRequest) {
        match self {
            ProviderProfile::DeepSeek => deepseek::alias_effort_for_upstream(req),
            ProviderProfile::Kimi
            | ProviderProfile::Minimax
            | ProviderProfile::Zai
            | ProviderProfile::OpenAi
            | ProviderProfile::Generic => {}
        }
    }

    /// The call id of a tool result the assistant turn right before it did
    /// not issue, or already answered, under the contracts that refuse such a
    /// history (OpenAI's and DeepSeek's); `None` otherwise. The rule a history
    /// the gateway assembles (the Responses conversions build one from input
    /// items and stored turns) is held to: every tool result answers a call of
    /// the assistant turn right before it at most once, so a result with no
    /// call before it at all, whether it opens the history or follows another
    /// role, answers nothing and is refused as the public API refuses it, not
    /// sent to the engine as a turn the model never asked for. The gateway's
    /// history loader keeps a stored turn with its calls and drops a stored
    /// result whose call did not survive the reload (a chain cut at a depth
    /// cap, at an expired or deleted record or at another tenant's; a
    /// conversation window), so a result with no call before it is the
    /// client's. A stored chain that already holds a duplicate result (from
    /// before this check or from a non-contract profile) is not rewritten on
    /// reload and is refused here as well. The chat endpoint's own history
    /// gets the full pairing rule, unanswered calls included, through
    /// [`Self::validate_chat`].
    pub fn unanswerable_tool_result(self, messages: &[ChatMessage]) -> Option<&str> {
        if !matches!(self, ProviderProfile::OpenAi | ProviderProfile::DeepSeek) {
            return None;
        }
        // Unanswered call ids of the assistant turn right before the current
        // message, for a turn of up to `SCANNED_CALL_IDS` calls: empty when
        // it issued none, when another role spoke since, or when `index`
        // holds them.
        let mut pending: Vec<&str> = Vec::new();
        // The unanswered ids as a set instead, for a turn of more than
        // `SCANNED_CALL_IDS` calls: each of its results costs one probe, not
        // a search of the list, so a turn of many calls is read in
        // proportion to its size.
        let mut index: Option<HashSet<&str>> = None;
        for message in messages {
            match message {
                ChatMessage::Assistant { tool_calls, .. } => {
                    pending.clear();
                    let calls = tool_calls.as_deref().unwrap_or_default();
                    if calls.len() > SCANNED_CALL_IDS {
                        #[cfg(test)]
                        count_call_ids_read(calls.len());
                        index = Some(calls.iter().map(|call| call.id.as_str()).collect());
                    } else {
                        index = None;
                        pending.extend(calls.iter().map(|call| call.id.as_str()));
                    }
                }
                ChatMessage::Tool { tool_call_id, .. } => {
                    let id = tool_call_id.as_str();
                    let answered = match &mut index {
                        Some(index) => {
                            #[cfg(test)]
                            count_call_ids_read(1);
                            index.remove(id)
                        }
                        None => {
                            let before = pending.len();
                            pending.retain(|known| {
                                #[cfg(test)]
                                count_call_ids_read(1);
                                *known != id
                            });
                            pending.len() != before
                        }
                    };
                    if !answered {
                        return Some(id);
                    }
                }
                _ => {
                    pending.clear();
                    index = None;
                }
            }
        }
        None
    }

    /// Contract rules applied on top of core validation.
    #[inline]
    pub fn validate_chat(
        self,
        req: &ChatCompletionRequest,
    ) -> Result<(), validator::ValidationError> {
        match self {
            ProviderProfile::Generic => reject_root(req),
            ProviderProfile::Kimi => validate_kimi_chat(req),
            ProviderProfile::Minimax => validate_minimax_chat(req),
            ProviderProfile::Zai => validate_zai_chat(req),
            ProviderProfile::DeepSeek => validate_deepseek_chat(req),
            ProviderProfile::OpenAi => validate_openai_chat(req),
        }
    }

    #[cfg(feature = "axum")]
    #[inline(never)]
    pub(crate) fn normalize_non_generic_chat(self, req: &mut ChatCompletionRequest) {
        match self {
            ProviderProfile::Generic | ProviderProfile::OpenAi => {
                strip_foreign_chat_extensions(req, self);
            }
            ProviderProfile::Kimi => normalize_kimi_chat(req),
            ProviderProfile::DeepSeek => normalize_deepseek_chat(req),
            ProviderProfile::Minimax => normalize_minimax_chat(req),
            ProviderProfile::Zai => normalize_zai_chat(req),
        }
    }

    #[inline(never)]
    pub(crate) fn is_valid_non_generic_chat(self, req: &ChatCompletionRequest) -> bool {
        match self {
            ProviderProfile::Generic => reject_root(req).is_ok(),
            ProviderProfile::Kimi => validate_kimi_chat(req).is_ok(),
            ProviderProfile::Minimax => validate_minimax_chat(req).is_ok(),
            ProviderProfile::Zai => validate_zai_chat(req).is_ok(),
            ProviderProfile::DeepSeek => validate_deepseek_chat(req).is_ok(),
            ProviderProfile::OpenAi => validate_openai_chat(req).is_ok(),
        }
    }
}

/// Single-pass on the extension-free `Generic` path: strips any foreign
/// message extensions and reports whether any message uses the MiniMax-only `root` role.
#[cfg(feature = "axum")]
#[inline]
pub(crate) fn normalize_generic_chat_and_check_root_parts(
    model: &str,
    messages: &mut [ChatMessage],
) -> bool {
    let () = ALL_CHAT_EXTENSIONS_ARE_KIMI;
    let mut has_root = false;
    let mut tail = messages;
    while let Some((first, rest)) = tail.split_first_mut() {
        let populated = if let ChatMessage::User { ext, .. } = first {
            !ext.is_empty()
        } else if let ChatMessage::System { ext, .. } = first {
            !ext.is_empty()
        } else {
            match first {
                ChatMessage::Assistant { ext, .. } => !ext.is_empty(),
                ChatMessage::Developer { ext, .. } => !ext.is_empty(),
                ChatMessage::Root { .. } => {
                    has_root = true;
                    false
                }
                ChatMessage::Tool { .. }
                | ChatMessage::Function { .. }
                | ChatMessage::User { .. }
                | ChatMessage::System { .. } => false,
            }
        };
        if populated {
            drop_foreign_chat_extensions(model, ProviderProfile::Generic, first, rest);
            if !has_root {
                has_root = rest.iter().any(|m| matches!(m, ChatMessage::Root { .. }));
            }
            return has_root;
        }
        tail = rest;
    }
    has_root
}

#[cfg(feature = "axum")]
#[inline]
pub(crate) fn normalize_generic_chat_and_check_root(req: &mut ChatCompletionRequest) -> bool {
    normalize_generic_chat_and_check_root_parts(&req.model, &mut req.messages)
}

const ALL_CHAT_EXTENSIONS_ARE_KIMI: () = {
    assert!(matches!(KimiSystemExt::PROFILE, ProviderProfile::Kimi));
    assert!(matches!(KimiUserExt::PROFILE, ProviderProfile::Kimi));
    assert!(matches!(KimiAssistantExt::PROFILE, ProviderProfile::Kimi));
    assert!(matches!(KimiDeveloperExt::PROFILE, ProviderProfile::Kimi));
};

#[inline]
pub(crate) fn strip_foreign_chat_extensions_parts(
    model: &str,
    messages: &mut [ChatMessage],
    active: ProviderProfile,
) {
    let () = ALL_CHAT_EXTENSIONS_ARE_KIMI;
    let mut tail = messages;
    while let Some((first, rest)) = tail.split_first_mut() {
        let populated = match first {
            ChatMessage::System { ext, .. } => !ext.is_empty(),
            ChatMessage::User { ext, .. } => !ext.is_empty(),
            ChatMessage::Assistant { ext, .. } => !ext.is_empty(),
            ChatMessage::Developer { ext, .. } => !ext.is_empty(),
            ChatMessage::Tool { .. } | ChatMessage::Function { .. } | ChatMessage::Root { .. } => {
                false
            }
        };
        if populated {
            drop_foreign_chat_extensions(model, active, first, rest);
            return;
        }
        tail = rest;
    }
}

#[inline]
fn strip_foreign_chat_extensions(req: &mut ChatCompletionRequest, active: ProviderProfile) {
    strip_foreign_chat_extensions_parts(&req.model, &mut req.messages, active);
}

#[inline]
fn clear_if_populated<E: ProviderExt>(ext: &mut E) -> bool {
    if ext.is_empty() {
        return false;
    }
    ext.clear();
    true
}

#[inline]
fn clear_chat_extension_bit(message: &mut ChatMessage) -> u8 {
    match message {
        ChatMessage::System { ext, .. } => u8::from(clear_if_populated(ext)) * DROPPED_SYSTEM,
        ChatMessage::User { ext, .. } => u8::from(clear_if_populated(ext)) * DROPPED_USER,
        ChatMessage::Assistant { ext, .. } => u8::from(clear_if_populated(ext)) * DROPPED_ASSISTANT,
        ChatMessage::Developer { ext, .. } => u8::from(clear_if_populated(ext)) * DROPPED_DEVELOPER,
        ChatMessage::Tool { .. } | ChatMessage::Function { .. } | ChatMessage::Root { .. } => 0,
    }
}

#[cold]
#[inline(never)]
fn drop_foreign_chat_extensions(
    model: &str,
    active: ProviderProfile,
    first: &mut ChatMessage,
    rest: &mut [ChatMessage],
) {
    let () = ALL_CHAT_EXTENSIONS_ARE_KIMI;
    debug_assert_ne!(active, ProviderProfile::Kimi);
    let mut dropped_mask = clear_chat_extension_bit(first);
    let mut dropped_count = usize::from(dropped_mask != 0);
    for message in rest {
        let bit = clear_chat_extension_bit(message);
        dropped_count += usize::from(bit != 0);
        dropped_mask |= bit;
    }
    if dropped_count > 0 {
        // One line per request with distinct roles so client-controlled message counts stay bounded.
        tracing::warn!(
            model = %model,
            active = ?active,
            dropped = dropped_count,
            roles = %DROPPED_ROLES[usize::from(dropped_mask & 0x0f)],
            "dropped message extensions that belong to another provider's profile"
        );
    }
}

/// MiniMax ends every stream with a usage chunk. Kimi's verifier (KVV `tests/prompt_tokens`)
/// reads usage even when `stream_options` is absent. Both honor an explicit opt-out.
fn default_stream_usage(req: &mut ChatCompletionRequest) {
    if req.stream {
        req.stream_options
            .get_or_insert_default()
            .include_usage
            .get_or_insert(true);
    }
}

#[inline(never)]
fn normalize_kimi_chat(req: &mut ChatCompletionRequest) {
    let () = ALL_CHAT_EXTENSIONS_ARE_KIMI;
    kimi::normalize_chat(req);
}

#[inline(never)]
fn normalize_deepseek_chat(req: &mut ChatCompletionRequest) {
    deepseek::normalize_chat(req);
    strip_foreign_chat_extensions(req, ProviderProfile::DeepSeek);
}

#[inline(never)]
fn normalize_minimax_chat(req: &mut ChatCompletionRequest) {
    minimax::normalize_chat(req);
    default_stream_usage(req);
    strip_foreign_chat_extensions(req, ProviderProfile::Minimax);
}

#[inline(never)]
fn normalize_zai_chat(req: &mut ChatCompletionRequest) {
    zai::normalize_chat(req);
    strip_foreign_chat_extensions(req, ProviderProfile::Zai);
}

#[inline(never)]
fn validate_kimi_chat(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    reject_root(req)?;
    kimi::validate_chat(req)
}

#[inline(never)]
fn validate_minimax_chat(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    minimax::validate_chat(req)
}

#[inline(never)]
fn validate_zai_chat(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    reject_root(req)?;
    zai::validate_chat(req)
}

#[inline(never)]
fn validate_deepseek_chat(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    reject_root(req)?;
    openai::validate_tool_message_pairing(&req.messages)?;
    deepseek::validate_chat(req)
}

// Keep in sync with `chat::typed_poll_chat`, which mirrors the two-field OpenAi subset.
#[inline(never)]
fn validate_openai_chat(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    reject_root(req)?;
    openai::validate_chat(req)
}

/// Bitmask entries for message roles whose foreign extensions were stripped by
/// [`ProviderProfile::normalize_chat`], ordered alphabetically for logging.
const DROPPED_ASSISTANT: u8 = 1 << 0;
const DROPPED_DEVELOPER: u8 = 1 << 1;
const DROPPED_SYSTEM: u8 = 1 << 2;
const DROPPED_USER: u8 = 1 << 3;

const DROPPED_ROLES: [&str; 16] = [
    "",
    "assistant",
    "developer",
    "assistant,developer",
    "system",
    "assistant,system",
    "developer,system",
    "assistant,developer,system",
    "user",
    "assistant,user",
    "developer,user",
    "assistant,developer,user",
    "system,user",
    "assistant,system,user",
    "developer,system,user",
    "assistant,developer,system,user",
];

/// The count of call ids of one assistant turn up to which a tool result
/// searches their list; a turn of more calls answers its results from a set.
const SCANNED_CALL_IDS: usize = 128;

#[cfg(all(test, feature = "axum"))]
thread_local! {
    /// Count of [`ProviderProfile::for_model`] calls on this thread, used by
    /// unit tests to assert single-lookup extraction inside `ValidatedJson`.
    static FOR_MODEL_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, feature = "axum"))]
fn count_for_model_call() {
    FOR_MODEL_CALLS.with(|count| count.set(count.get() + 1));
}

#[cfg(all(test, feature = "axum"))]
fn for_model_calls() -> u64 {
    FOR_MODEL_CALLS.with(std::cell::Cell::get)
}

#[cfg(test)]
thread_local! {
    /// The call ids this thread read to find the calls of tool results: the
    /// work a unit test counts, with the harness running each test on a
    /// thread of its own.
    static CALL_IDS_READ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Counts `ids` call ids read on this thread.
#[cfg(test)]
fn count_call_ids_read(ids: usize) {
    CALL_IDS_READ.with(|count| count.set(count.get() + ids as u64));
}

/// The call ids this thread read to find the calls of tool results so far.
#[cfg(test)]
fn call_ids_read() -> u64 {
    CALL_IDS_READ.with(std::cell::Cell::get)
}

/// Shortest `/`-separated segment that can match a vendor or OpenAI rule (`o1`, `o3`, `o4`).
const MIN_VENDOR_SEGMENT_LEN: usize = 2;

const OPENAI_G_PREFIX: &str = "gpt-";
const OPENAI_C_PREFIXES: [&str; 3] = ["chatgpt-", "codex-", "computer-use-preview"];
const OPENAI_T_PREFIX: &str = "text-embedding-";
const OPENAI_O_PREFIX: &str = "omni-moderation";
const OPENAI_O_EXACT: &str = "openai";

const _: () = assert!(
    every_name_starts_with(&[OPENAI_G_PREFIX], b"g")
        && every_name_starts_with(&OPENAI_C_PREFIXES, b"c")
        && every_name_starts_with(&[OPENAI_T_PREFIX], b"t")
        && every_name_starts_with(&[OPENAI_O_PREFIX, OPENAI_O_EXACT], b"o")
        && every_name_is_valid_segment(&OPENAI_C_PREFIXES, MIN_VENDOR_SEGMENT_LEN)
        && every_name_is_valid_segment(
            &[
                OPENAI_G_PREFIX,
                OPENAI_T_PREFIX,
                OPENAI_O_PREFIX,
                OPENAI_O_EXACT,
                "gpt-oss",
                "kimi",
                "moonshot",
                "minimax",
                "abab",
                "zai",
                "z-ai",
                "glm",
            ],
            MIN_VENDOR_SEGMENT_LEN,
        )
);

/// Case-insensitive ASCII prefix test that does not allocate.
fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
}

#[inline]
fn eq_ascii_ci(bytes: &[u8], lower: &[u8]) -> bool {
    debug_assert!(is_lower_ascii_segment(lower));
    if bytes.len() != lower.len() {
        return false;
    }
    let mut i = 0;
    while i < lower.len() {
        let b = bytes[i];
        let l = lower[i];
        if l.is_ascii_lowercase() {
            if (b | 0x20) != l {
                return false;
            }
        } else if b != l {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
fn starts_with_ascii_ci(bytes: &[u8], lower: &[u8]) -> bool {
    bytes.len() >= lower.len() && eq_ascii_ci(&bytes[..lower.len()], lower)
}

#[inline]
fn matches_segment_prefix(rem: &[u8], lower: &[u8]) -> bool {
    starts_with_ascii_ci(rem, lower) && (rem.len() == lower.len() || rem[lower.len()] == b'/')
}

#[inline]
fn is_openai_o_prefix(rem: &[u8]) -> bool {
    is_openai_reasoning_prefix(rem)
        || matches_segment_prefix(rem, OPENAI_O_EXACT.as_bytes())
        || starts_with_ascii_ci(rem, OPENAI_O_PREFIX.as_bytes())
}

#[inline]
fn is_openai_c_segment(rem: &[u8]) -> bool {
    OPENAI_C_PREFIXES
        .iter()
        .any(|prefix| starts_with_ascii_ci(rem, prefix.as_bytes()))
}

#[inline]
fn slash_mask_u64(chunk: [u8; 8]) -> u64 {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const SLASH: u64 = u64::from_le_bytes([b'/'; 8]);
    let x = u64::from_le_bytes(chunk) ^ SLASH;
    x.wrapping_sub(LO) & !x & HI
}

#[inline]
fn find_slash(bytes: &[u8], start: usize) -> usize {
    let tail = &bytes[start..];
    let mut i = start;
    if tail.len() >= 8 {
        let (chunks, _) = tail.as_chunks::<8>();
        let (pairs, rem_chunk) = chunks.as_chunks::<2>();
        for &[lo, hi] in pairs {
            let (m0, m1) = (slash_mask_u64(lo), slash_mask_u64(hi));
            if (m0 | m1) != 0 {
                return i + if m0 != 0 {
                    m0.trailing_zeros() >> 3
                } else {
                    8 + (m1.trailing_zeros() >> 3)
                } as usize;
            }
            i += 16;
        }
        if let Some(&chunk) = rem_chunk.first() {
            let m = slash_mask_u64(chunk);
            if m != 0 {
                return i + (m.trailing_zeros() >> 3) as usize;
            }
            i += 8;
        }
        if i < bytes.len() {
            if let Some(&last) = tail.last_chunk::<8>() {
                let m = slash_mask_u64(last);
                if m != 0 {
                    return bytes.len() - 8 + (m.trailing_zeros() >> 3) as usize;
                }
            }
        }
        return bytes.len();
    }
    while i < bytes.len() && bytes[i] != b'/' {
        i += 1;
    }
    i
}

#[inline(never)]
fn from_model_segments_scan(bytes: &[u8]) -> ProviderProfile {
    let len = bytes.len();
    let mut openai = false;
    let mut gpt_oss = false;
    let mut start = 0;
    while start < len {
        let rem = &bytes[start..];
        if rem[0] == b'/' {
            start += 1;
            continue;
        }
        match rem[0] | 0x20 {
            b'k' if starts_with_ascii_ci(rem, b"kimi") => return ProviderProfile::Kimi,
            b'm' if starts_with_ascii_ci(rem, b"moonshot") => return ProviderProfile::Kimi,
            b'm' if starts_with_ascii_ci(rem, b"minimax") => return ProviderProfile::Minimax,
            b'a' if starts_with_ascii_ci(rem, b"abab") => return ProviderProfile::Minimax,
            b'z' if starts_with_ascii_ci(rem, b"zai") || starts_with_ascii_ci(rem, b"z-ai") => {
                return ProviderProfile::Zai;
            }
            b'g' if starts_with_ascii_ci(rem, b"glm") => return ProviderProfile::Zai,
            b'g' if starts_with_ascii_ci(rem, OPENAI_G_PREFIX.as_bytes()) => {
                if starts_with_ascii_ci(&rem[OPENAI_G_PREFIX.len()..], b"oss") {
                    gpt_oss = true;
                } else {
                    openai = true;
                }
            }
            b'd' => {
                let end = find_slash(bytes, start);
                if deepseek::matches_model_bytes(&bytes[start..end]) {
                    return ProviderProfile::DeepSeek;
                }
                start = end + 1;
                continue;
            }
            b'o' if !openai && is_openai_o_prefix(rem) => openai = true,
            b'c' if !openai && is_openai_c_segment(rem) => openai = true,
            b't' if !openai && starts_with_ascii_ci(rem, OPENAI_T_PREFIX.as_bytes()) => {
                openai = true;
            }
            _ => {}
        }
        start = find_slash(bytes, start) + 1;
    }
    if openai && !gpt_oss {
        ProviderProfile::OpenAi
    } else {
        ProviderProfile::Generic
    }
}

/// The effort fields a request has, `reasoning_effort` and
/// `thinking.effort`. A profile writes its levels into them through this.
fn effort_fields(req: &mut ChatCompletionRequest) -> impl Iterator<Item = &mut String> {
    [
        req.reasoning_effort.as_mut(),
        req.thinking
            .as_mut()
            .and_then(|thinking| thinking.effort.as_mut()),
    ]
    .into_iter()
    .flatten()
}

/// Whether the model id names one of OpenAI's own hosted models: `gpt-*`
/// (but not the open-weight `gpt-oss-*`), `chatgpt-*`, `codex-*`, the
/// `o1`/`o3`/`o4` reasoning series, `computer-use-preview`, or a model behind
/// an `openai` route segment such as `openai/gpt-4.1`.
///
/// The rules the public OpenAI API enforces on request *content* beyond the
/// schema (a strict-mode schema must pin `additionalProperties: false` on
/// every object node; a `json_object` format needs the word "json" in the
/// prompt) hold for those models only. A self-hosted model passes such
/// requests through to the engine, whose grammar compiler decides what it can
/// constrain, so the gateway does not refuse ahead of it.
pub fn is_openai_vendor_model(model: &str) -> bool {
    let bytes = model.as_bytes();
    if bytes.len() < MIN_VENDOR_SEGMENT_LEN {
        return false;
    }
    is_openai_vendor_model_scan(bytes)
}

#[inline(never)]
fn is_openai_vendor_model_scan(bytes: &[u8]) -> bool {
    let len = bytes.len();
    let mut openai = false;
    let mut start = 0;
    while start < len {
        let rem = &bytes[start..];
        if rem[0] == b'/' {
            start += 1;
            continue;
        }
        match rem[0] | 0x20 {
            b'g' => {
                if starts_with_ascii_ci(rem, OPENAI_G_PREFIX.as_bytes()) {
                    if starts_with_ascii_ci(&rem[OPENAI_G_PREFIX.len()..], b"oss") {
                        return false;
                    }
                    openai = true;
                }
            }
            b'o' => {
                if !openai && is_openai_o_prefix(rem) {
                    openai = true;
                }
            }
            b'c' => {
                if !openai && is_openai_c_segment(rem) {
                    openai = true;
                }
            }
            b't' if !openai && starts_with_ascii_ci(rem, OPENAI_T_PREFIX.as_bytes()) => {
                openai = true;
            }
            _ => {}
        }
        start = find_slash(bytes, start) + 1;
    }
    openai
}

/// Whether every name starts with one of `letters`, whatever its case: the
/// compile-time check that ties external name lists to their arms in
/// `from_model_segments_scan` and `is_openai_vendor_model_scan`.
const fn every_name_starts_with(names: &[&str], letters: &[u8]) -> bool {
    let mut name = 0;
    while name < names.len() {
        let first = names[name].as_bytes()[0].to_ascii_lowercase();
        let mut letter = 0;
        while letter < letters.len() && letters[letter] != first {
            letter += 1;
        }
        if letter == letters.len() {
            return false;
        }
        name += 1;
    }
    true
}

const fn is_lower_ascii_segment(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if !b.is_ascii() || b.is_ascii_uppercase() || b == b'/' {
            return false;
        }
        i += 1;
    }
    true
}

const fn every_name_is_valid_segment(names: &[&str], min_len: usize) -> bool {
    let mut i = 0;
    while i < names.len() {
        let b = names[i].as_bytes();
        if b.len() < min_len || !is_lower_ascii_segment(b) {
            return false;
        }
        i += 1;
    }
    true
}

/// `o1`, `o3`, `o4-mini`, `o3-pro-2025-06-10`: an `o`, the series digit, then
/// the end of the segment or a dash.
#[inline]
fn is_openai_reasoning_prefix(rem: &[u8]) -> bool {
    rem.len() >= 2
        && (rem[0] | 0x20) == b'o'
        && matches!(rem[1], b'1' | b'3' | b'4')
        && (rem.len() == 2 || rem[2] == b'-' || rem[2] == b'/')
}

/// The `root` role is a MiniMax-only extension; other dialects reject it the
/// way their reference APIs do.
#[inline]
fn reject_root(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    if req
        .messages
        .iter()
        .any(|m| matches!(m, ChatMessage::Root { .. }))
    {
        return Err(root_role_error());
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn root_role_error() -> validator::ValidationError {
    invalid("invalid_role", "invalid role: root")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_values_survive_normalization_but_are_not_wire_fields() {
        let mut req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "preserve-input/glm-5.3-flash",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.6, "top_p": 0.95, "do_sample": false,
        }))
        .expect("chat request");
        ProviderProfile::Zai.normalize_chat(&mut req);
        ProviderProfile::Zai.normalize_chat(&mut req);
        let wire = serde_json::to_value(&req).expect("serialize chat");
        assert!(wire.get("profile_rewrites").is_none());
        assert_eq!(wire["top_p"], 1.0);
        ProviderProfile::Kimi
            .prepare_resolved_chat(
                &mut req,
                "preserve-input/glm-5.3-flash",
                Some("preserve-input/kimi-k3"),
            )
            .expect("valid K3 sampling");
        assert_eq!(
            (req.temperature, req.top_p, req.top_k),
            (Some(0.6), Some(0.95), None)
        );
        assert_eq!(
            (req.n, req.frequency_penalty, req.presence_penalty),
            (Some(1), Some(0.0), Some(0.0))
        );
        let mut supplied = wire;
        supplied["profile_rewrites"] = serde_json::json!({"adaptive":true});
        let parsed: ChatCompletionRequest = serde_json::from_value(supplied).expect("chat request");
        assert!(parsed.profile_rewrites.is_none());
    }

    #[test]
    fn a_flash_alias_does_not_replace_the_live_models_sampling_defaults() {
        const ALIAS: &str = "restore-defaults/glm-5.3-flash";
        for (target, expected) in [
            ("restore-defaults/glm-5.2", (Some(1.0), Some(0.95))),
            ("restore-defaults/glm-4.5", (None, None)),
            ("restore-defaults/kimi-k2", (None, None)),
        ] {
            let mut req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": ALIAS, "messages":[{"role":"user", "content":"hi"}], "do_sample":false
            }))
            .expect("chat");
            ProviderProfile::Zai.normalize_chat(&mut req);
            let profile = ProviderProfile::for_resolved_model(ALIAS, Some(target));
            profile
                .prepare_resolved_chat(&mut req, ALIAS, Some(target))
                .expect("valid sampling");
            assert_eq!((req.temperature, req.top_p), expected, "{target}");
            assert_eq!(req.top_k, None);
        }
    }

    #[test]
    fn a_resolved_series_reads_thinking_before_deepseek_aliases_it() {
        let model = "preserve-thinking/deepseek-v4-pro";
        for (target, fields, code) in [
            (
                "kimi-k3",
                serde_json::json!({"thinking":{"type":"adaptive"}}),
                "thinking_type_not_supported",
            ),
            (
                "kimi-k3",
                serde_json::json!({"thinking":{"effort":"medium"}}),
                "thinking_effort_invalid",
            ),
            (
                "glm-5.3",
                serde_json::json!({"reasoning_effort":"ultra"}),
                "reasoning_effort_not_allowed",
            ),
        ] {
            let mut body = fields;
            body["model"] = serde_json::json!(model);
            body["messages"] = serde_json::json!([{"role":"user", "content":"hi"}]);
            let mut req: ChatCompletionRequest =
                serde_json::from_value(body).expect("chat request");
            ProviderProfile::DeepSeek.normalize_chat(&mut req);
            let profile = ProviderProfile::for_resolved_model(model, Some(target));
            let err = profile
                .prepare_resolved_chat(&mut req, model, Some(target))
                .expect_err("original input is invalid for the resolved series");
            assert_eq!(err.code, code);
        }
    }

    #[test]
    fn prepare_resolved_chat_enforces_glm54_rules_under_live_aliases() {
        use serde_json::json;
        const ALIAS: &str = "opaque-live-alias";
        const LOOP_CHECKPOINT: &str = "opaque-live-glm-loop-checkpoint";
        const SHADOWED_PROD: &str = "shadowed-glm54-ref/prod";
        ProviderProfile::register_model_aliases([
            ("glm_loop-live-vendor-alias", LOOP_CHECKPOINT),
            (SHADOWED_PROD, "shadowed-glm54-ref/glm-5.4"),
        ]);
        let zai = ProviderProfile::Zai;
        let chat = |model: &str, mut fields: serde_json::Value| -> ChatCompletionRequest {
            fields["model"] = json!(model);
            fields["messages"] = json!([{"role": "user", "content": "hi"}]);
            serde_json::from_value(fields).expect("chat request")
        };

        for target in [
            "zai-org/GLM-5.4",
            "zai-org/GLM-5.4-FP8",
            "org/GLM_LOOP",
            LOOP_CHECKPOINT,
        ] {
            assert_eq!(
                ProviderProfile::for_resolved_model(ALIAS, Some(target)),
                zai,
                "{target}"
            );

            let ok_cases = [
                (json!({}), (Some(1.0), Some(0.95), None)),
                (
                    json!({"do_sample": false, "temperature": 0.7, "top_p": 0.8}),
                    (Some(0.0), Some(1.0), Some(1)),
                ),
            ];
            for (fields, expected) in ok_cases {
                let mut req = chat(ALIAS, fields);
                zai.prepare_resolved_chat(&mut req, ALIAS, Some(target))
                    .expect("valid GLM-5.4");
                assert_eq!(
                    (req.temperature, req.top_p, req.top_k),
                    expected,
                    "{target}"
                );
                assert!(zai.supports_chat_tool_references_for(&req), "{target}");
            }

            for (effort, mapped) in [
                ("minimal", "low"),
                ("medium", "high"),
                ("xhigh", "max"),
                ("low", "low"),
                ("high", "high"),
                ("max", "max"),
            ] {
                let mut req = chat(
                    ALIAS,
                    json!({
                        "reasoning_effort": effort,
                        "thinking": {"type": "enabled", "effort": effort}
                    }),
                );
                zai.prepare_resolved_chat(&mut req, ALIAS, Some(target))
                    .expect("valid GLM-5.4 effort");
                assert_eq!(req.reasoning_effort.as_deref(), Some(mapped), "{target}");
                assert_eq!(
                    req.thinking.as_ref().and_then(|t| t.effort.as_deref()),
                    Some(mapped),
                    "{target}"
                );
                assert_eq!(
                    zai.responses_reasoning_effort(target, None, effort),
                    mapped,
                    "{target}"
                );
                assert_eq!(
                    zai.responses_reasoning_effort(ALIAS, Some(target), effort),
                    mapped,
                    "resolved {target}"
                );
                assert_eq!(
                    zai.validate_responses_reasoning_effort(target, None, effort)
                        .ok(),
                    Some(mapped),
                    "{target} {effort}"
                );
                assert_eq!(
                    zai.validate_responses_reasoning_effort(ALIAS, Some(target), effort)
                        .ok(),
                    Some(mapped),
                    "resolved {target} {effort}"
                );
            }

            let direct_err = zai
                .validate_responses_reasoning_effort(target, None, "none")
                .expect_err("direct GLM-5.4 Responses effort none must fail");
            assert_eq!(direct_err.code, "reasoning_effort_not_allowed", "{target}");
            let resolved_err = zai
                .validate_responses_reasoning_effort(ALIAS, Some(target), "none")
                .expect_err("aliased GLM-5.4 Responses effort none must fail");
            assert_eq!(
                resolved_err.code, "reasoning_effort_not_allowed",
                "resolved {target}"
            );

            let bad_cases = [
                (
                    json!({"thinking": {"type": "disabled"}}),
                    "thinking_disabled_not_supported",
                ),
                (
                    json!({"thinking": {"type": "adaptive"}}),
                    "thinking_type_not_supported",
                ),
                (json!({"temperature": 1.2}), "temperature_out_of_range"),
                (json!({"do_sample": "false"}), "invalid_flash_boolean"),
                (
                    json!({"reasoning_effort": "none"}),
                    "reasoning_effort_not_allowed",
                ),
                (
                    json!({"thinking": {"type": "enabled", "effort": "none"}}),
                    "reasoning_effort_not_allowed",
                ),
            ];
            for (fields, expected_code) in bad_cases {
                let mut req = chat(ALIAS, fields);
                let err = zai
                    .prepare_resolved_chat(&mut req, ALIAS, Some(target))
                    .expect_err("invalid");
                assert_eq!(err.code, expected_code, "{target}");
            }

            let mut clear_req = chat(
                ALIAS,
                json!({"thinking": {"type": "enabled", "clear_thinking": false}}),
            );
            zai.prepare_resolved_chat(&mut clear_req, ALIAS, Some(target))
                .expect("valid clear_thinking");
            assert_eq!(
                clear_req.chat_template_kwargs.as_ref().unwrap()["clear_thinking"],
                json!(false),
                "{target}"
            );
            let mut explicit_kwarg = chat(
                ALIAS,
                json!({
                    "thinking": {"type": "enabled", "clear_thinking": true},
                    "chat_template_kwargs": {"clear_thinking": false}
                }),
            );
            zai.prepare_resolved_chat(&mut explicit_kwarg, ALIAS, Some(target))
                .expect("explicit kwarg wins");
            assert_eq!(
                explicit_kwarg.chat_template_kwargs.as_ref().unwrap()["clear_thinking"],
                json!(false),
                "{target}"
            );
        }

        for direct in ["zai-org/GLM-5.4", "org/GLM_LOOP"] {
            let mut req = chat(direct, json!({"reasoning_effort": "medium"}));
            zai.prepare_resolved_chat(&mut req, direct, None)
                .expect("direct GLM-5.4");
            assert_eq!(req.reasoning_effort.as_deref(), Some("high"), "{direct}");
            assert_eq!((req.temperature, req.top_p), (Some(1.0), Some(0.95)));
            assert!(zai.supports_chat_tool_references_for(&req), "{direct}");
        }

        let mut card_alias = chat("glm-5.4", json!({}));
        zai.prepare_resolved_chat(&mut card_alias, "glm-5.4", Some("opaque-card-target"))
            .expect("card alias");
        card_alias.model = "opaque-card-target".to_string();
        assert!(zai.supports_chat_tool_references_for(&card_alias));
        let card_err = zai
            .validate_responses_reasoning_effort("glm-5.4", Some("opaque-card-target"), "none")
            .expect_err("GLM-5.4 card alias must reject Responses effort none");
        assert_eq!(card_err.code, "reasoning_effort_not_allowed");

        let mut shadowed = chat("glm-5.2", json!({}));
        zai.prepare_resolved_chat(&mut shadowed, "glm-5.2", Some(SHADOWED_PROD))
            .expect("shadowed glm-5.2");
        shadowed.model = SHADOWED_PROD.to_string();
        assert!(zai.supports_chat_tool_references(SHADOWED_PROD));
        assert!(!zai.supports_chat_tool_references_for(&shadowed));
        assert!(zai
            .validate_responses_reasoning_effort("glm-5.2", Some(SHADOWED_PROD), "none")
            .is_ok());
        for model in ["zai-org/GLM-5.3", "zai-org/GLM-5.3-Flash"] {
            let err = zai
                .validate_responses_reasoning_effort(model, None, "none")
                .expect_err("GLM-5.3 must reject Responses effort none");
            assert_eq!(err.code, "reasoning_effort_not_allowed", "{model}");
            assert_eq!(zai.responses_reasoning_effort(model, None, "none"), "none");
            let err = zai
                .validate_messages_effort(model, None, "none")
                .expect_err("GLM-5.3 must reject Messages effort none");
            assert!(err.to_string().contains("output_config.effort"), "{err}");
        }

        let mut req = chat("restore-defaults/glm-5.4", json!({"do_sample": false}));
        zai.normalize_chat(&mut req);
        assert_eq!(
            (req.temperature, req.top_p, req.top_k),
            (Some(0.0), Some(1.0), Some(1))
        );
        zai.prepare_resolved_chat(
            &mut req,
            "restore-defaults/glm-5.4",
            Some("restore-defaults/glm-5.2"),
        )
        .expect("valid GLM-5.2 sampling");
        assert_eq!(
            (req.temperature, req.top_p, req.top_k),
            (Some(1.0), Some(0.95), None)
        );
        assert!(!zai.supports_chat_tool_references_for(&req));
    }

    #[test]
    fn only_the_kimi_profile_exposes_message_declared_tools() {
        let request = |model: &str| -> ChatCompletionRequest {
            serde_json::from_value(serde_json::json!({
                "model": model,
                "messages": [
                    {"role": "system", "content": "", "tools": [
                        {"type": "function", "function": {"name": "get_weather"}}
                    ]},
                    {"role": "developer", "content": "", "tools": [
                        {"type": "function", "function": {"name": "get_time"}}
                    ]},
                    {"role": "user", "content": "hi"}
                ]
            }))
            .expect("request deserializes")
        };

        let kimi = request("kimi-k3");
        let names: Vec<&str> = ProviderProfile::for_model(&kimi.model)
            .dynamic_tools(&kimi)
            .map(|tool| tool.function.name.as_str())
            .collect();
        assert_eq!(names, ["get_weather", "get_time"]);

        for model in ["gpt-4o", "MiniMax-M2"] {
            let other = request(model);
            assert_eq!(
                ProviderProfile::for_model(&other.model)
                    .dynamic_tools(&other)
                    .count(),
                0,
                "{model} must not pick up message-declared tools"
            );
        }
    }

    #[test]
    fn a_vendor_named_alias_gives_the_served_model_its_vendor_profile() {
        // Names unique to this test: the alias table is process-wide.
        ProviderProfile::register_model_aliases([
            ("kimi-k3-public-name", "served-model-alpha"),
            ("gpt-4o-public-name", "served-model-beta"),
            // A second, disagreeing alias of the same served model is ignored.
            ("MiniMax-M3-public-name", "served-model-alpha"),
        ]);
        assert_eq!(
            ProviderProfile::for_model("served-model-alpha"),
            ProviderProfile::Kimi
        );
        // An OpenAI-looking alias is compatibility naming, not a contract:
        // the served model stays on the default profile, and a request
        // naming the alias is judged as that model, not under OpenAI's rules.
        assert_eq!(
            ProviderProfile::for_model("served-model-beta"),
            ProviderProfile::Generic
        );
        assert_eq!(
            ProviderProfile::for_model("gpt-4o-public-name"),
            ProviderProfile::Generic
        );
        assert_eq!(
            ProviderProfile::for_model("kimi-k3-public-name"),
            ProviderProfile::Kimi
        );
        assert_eq!(
            ProviderProfile::for_model("served-model-gamma"),
            ProviderProfile::Generic
        );

        // A request that entered under the vendor name and had its model id
        // rewritten to the served name keeps the profile's dynamic tools.
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "served-model-alpha",
            "messages": [
                {"role": "system", "content": "", "tools": [
                    {"type": "function", "function": {"name": "get_weather"}}
                ]},
                {"role": "user", "content": "hi"}
            ],
            "tool_choice": "required"
        }))
        .expect("request deserializes");
        let names: Vec<&str> = request
            .effective_tools()
            .map(|tool| tool.function.name.as_str())
            .collect();
        assert_eq!(names, ["get_weather"]);
        assert_eq!(request.callable_tools().len(), 1);
    }

    #[test]
    fn a_registered_name_is_read_through_the_names_that_carry_its_contract() {
        // Names unique to this test: the alias table is process-wide.
        ProviderProfile::register_model_aliases([
            (
                "opaque-alias-of-a-vendor-named-model",
                "kimi-k3-vendor-named-served-model",
            ),
            (
                "MiniMax-M3-first-public-name",
                "opaque-served-model-under-vendor-names",
            ),
            (
                "MiniMax-M3-second-public-name",
                "opaque-served-model-under-vendor-names",
            ),
            (
                "opaque-alias-of-the-opaque-served-model",
                "opaque-served-model-under-vendor-names",
            ),
        ]);
        // An opaque alias of a vendor-named served model is read as that model.
        assert!(served_under(
            "opaque-alias-of-a-vendor-named-model",
            |name| name == "kimi-k3-vendor-named-served-model"
        ));
        assert!(!served_under(
            "opaque-alias-of-a-vendor-named-model",
            |name| name == "opaque-alias-of-a-vendor-named-model"
        ));
        // An opaque served model, and an opaque alias of it, are read as the
        // vendor names it is served under, which have to agree; a
        // vendor-named alias is read as its own name.
        for model in [
            "opaque-served-model-under-vendor-names",
            "opaque-alias-of-the-opaque-served-model",
        ] {
            assert_eq!(ProviderProfile::for_model(model), ProviderProfile::Minimax);
            assert!(
                served_under(model, |name| name.starts_with("MiniMax-M3-")),
                "{model}"
            );
            assert!(
                !served_under(model, |name| name == "MiniMax-M3-first-public-name"),
                "{model}: the second public name disagrees"
            );
        }
        for model in [
            "MiniMax-M3-first-public-name",
            "MiniMax-M3-second-public-name",
        ] {
            assert_eq!(ProviderProfile::for_model(model), ProviderProfile::Minimax);
            assert!(served_under(model, |name| name == model), "{model}");
        }
        // One vendor's name for another vendor's model is read as that model.
        ProviderProfile::register_model_aliases([(
            "kimi-k2-name-of-a-minimax-model",
            "MiniMax-M3-served-under-a-kimi-name",
        )]);
        assert_eq!(
            ProviderProfile::for_model("kimi-k2-name-of-a-minimax-model"),
            ProviderProfile::Minimax
        );
        assert!(served_under("kimi-k2-name-of-a-minimax-model", |name| name
            == "MiniMax-M3-served-under-a-kimi-name"));
        // A name the table does not know is read as itself.
        assert!(served_under("unregistered-model", |name| name == "unregistered-model"));
    }

    /// Only an unambiguous Flash name relaxes MiniMax's packet size contract.
    #[test]
    fn small_initial_deltas_follow_the_m31_flash_aliases() {
        ProviderProfile::register_model_aliases([
            (
                "opaque-early-delta",
                "MiniMaxAI/MiniMax-M3.1-Flash-early-delta",
            ),
            ("MiniMax-M3.1-Flash-shared", "shared-early-delta"),
            ("MiniMax-M3-shared", "shared-early-delta"),
        ]);
        for (model, allowed) in [
            ("minimaxai/minimax-m3.1-flash", true),
            ("opaque-early-delta", true),
            ("shared-early-delta", false),
            ("MiniMax-M3", false),
            ("MiniMax-M3.1-Flashback", false),
            ("MiniMax-M3.1-Flash2", false),
        ] {
            assert_eq!(
                ProviderProfile::for_model(model).allows_small_initial_deltas(model),
                allowed,
                "{model}"
            );
        }
    }

    #[test]
    fn a_served_model_that_is_also_an_alias_keeps_its_contract_in_either_order() {
        // Names unique to this test: the alias table is process-wide.
        for (vendor_name, served, failover, vendor_name_first) in [
            (
                "first-order/deepseek-v4-pro",
                "served-registered-behind-its-vendor-name",
                "failover-of-the-first-order",
                true,
            ),
            (
                "second-order/deepseek-v4-pro",
                "served-registered-ahead-of-its-vendor-name",
                "failover-of-the-second-order",
                false,
            ),
        ] {
            let (vendor_alias, own_alias) = ((vendor_name, served), (served, failover));
            ProviderProfile::register_model_aliases(if vendor_name_first {
                [vendor_alias, own_alias]
            } else {
                [own_alias, vendor_alias]
            });
            assert_eq!(
                ProviderProfile::for_model(vendor_name),
                ProviderProfile::DeepSeek,
                "{vendor_name}"
            );
            // The served name keeps the contract beside its own alias, which
            // a request that names it still follows.
            assert_eq!(
                ProviderProfile::for_served_model(served),
                ProviderProfile::DeepSeek,
                "{served}"
            );
            assert_eq!(
                ProviderProfile::for_model(served),
                ProviderProfile::Generic,
                "{served}"
            );
        }
        // The same across two calls, the served name's own alias recorded
        // by the earlier one.
        const SERVED: &str = "served-recorded-by-an-earlier-call";
        const VENDOR_NAME: &str = "later-call/deepseek-v4-pro";
        ProviderProfile::register_model_aliases([(SERVED, "failover-of-the-earlier-call")]);
        ProviderProfile::register_model_aliases([(VENDOR_NAME, SERVED)]);
        assert_eq!(
            ProviderProfile::for_model(VENDOR_NAME),
            ProviderProfile::DeepSeek
        );
        assert_eq!(
            ProviderProfile::for_served_model(SERVED),
            ProviderProfile::DeepSeek
        );
    }

    /// The configuration's map hands a set of aliases over in an order that changes from start
    /// to start: each name reads the same in every order.
    #[test]
    fn a_set_of_aliases_reads_the_same_in_every_order_it_is_recorded_in() {
        use ProviderProfile::{DeepSeek, Generic, Minimax};
        fn orders(of: usize) -> Vec<Vec<usize>> {
            if of == 0 {
                return vec![Vec::new()];
            }
            let shorter = orders(of - 1).into_iter();
            shorter
                .flat_map(|order| {
                    (0..of).map(move |at| {
                        let mut longer = order.clone();
                        longer.insert(at, of - 1);
                        longer
                    })
                })
                .collect()
        }
        struct AliasSet<'a> {
            aliases: &'a [(&'a str, &'a str)],
            readings: &'a [(&'a str, ProviderProfile)],
        }
        let sets = [
            AliasSet {
                aliases: &[("fast", "prod"), ("prod", "MiniMax-M3")],
                readings: &[("fast", Generic), ("prod", Minimax)],
            },
            AliasSet {
                aliases: &[
                    ("fast", "deepseek-v4-pro"),
                    ("deepseek-v4-pro", "MiniMax-M3"),
                ],
                readings: &[("fast", DeepSeek), ("deepseek-v4-pro", Minimax)],
            },
            AliasSet {
                aliases: &[
                    ("vendor/MiniMax-M3", "prod"),
                    ("prod", "backup"),
                    ("fast", "prod"),
                    ("faster", "fast"),
                ],
                readings: &[
                    ("vendor/MiniMax-M3", Minimax),
                    ("prod", Generic),
                    ("fast", Minimax),
                    ("faster", Generic),
                ],
            },
        ];
        let mut differ = Vec::new();
        for (set, case) in sets.into_iter().enumerate() {
            for (nth, order) in orders(case.aliases.len()).into_iter().enumerate() {
                // A prefix unique to this order: the alias table is process-wide.
                let name = |name: &str| format!("every-order-{set}-{nth}/{name}");
                let recorded: Vec<(String, String)> = order
                    .iter()
                    .map(|&at| (name(case.aliases[at].0), name(case.aliases[at].1)))
                    .collect();
                ProviderProfile::register_model_aliases(
                    recorded
                        .iter()
                        .map(|(alias, served)| (alias.as_str(), served.as_str())),
                );
                let read: Vec<_> = case
                    .readings
                    .iter()
                    .map(|(alias, _)| (*alias, ProviderProfile::for_model(&name(alias))))
                    .collect();
                if read != *case.readings {
                    differ.push(format!("set {set} in the order {order:?}: {read:?}"));
                }
            }
        }
        assert!(differ.is_empty(), "{differ:#?}");
    }

    #[test]
    fn a_served_model_keeps_its_own_profile_beside_a_configured_alias_of_its_name() {
        const SERVED: &str = "gpt-5.4-served-beside-an-alias-of-its-name";
        const OPAQUE: &str = "/models/opaque-under-a-deepseek-name";
        const VENDOR_NAME: &str = "served-rule/deepseek-v4-pro";
        ProviderProfile::register_model_aliases([
            (SERVED, "deepseek-v4-pro"),
            (VENDOR_NAME, OPAQUE),
        ]);
        assert_eq!(
            ProviderProfile::for_model(SERVED),
            ProviderProfile::DeepSeek
        );
        assert_eq!(
            ProviderProfile::for_served_model(SERVED),
            ProviderProfile::OpenAi
        );
        assert_eq!(
            ProviderProfile::for_served_model(OPAQUE),
            ProviderProfile::DeepSeek
        );
        assert_eq!(
            ProviderProfile::from_model_segments(SERVED),
            ProviderProfile::OpenAi
        );
        assert_eq!(
            ProviderProfile::from_model_segments(OPAQUE),
            ProviderProfile::Generic
        );
        assert_eq!(
            ProviderProfile::from_model_segments(VENDOR_NAME),
            ProviderProfile::DeepSeek
        );
        assert_eq!(
            ProviderProfile::for_served_model("/models/unregistered-checkpoint"),
            ProviderProfile::Generic
        );
    }

    #[test]
    fn an_alias_binds_a_vendors_contract_and_no_other_profile() {
        for (profile, binds) in [
            (ProviderProfile::Kimi, true),
            (ProviderProfile::Minimax, true),
            (ProviderProfile::Zai, true),
            (ProviderProfile::DeepSeek, true),
            (ProviderProfile::OpenAi, false),
            (ProviderProfile::Generic, false),
        ] {
            assert_eq!(profile.is_vendor_contract(), binds, "{profile:?}");
        }
    }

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
        let resolve = || {
            aliases
                .map(|(alias, served, _)| ProviderProfile::for_resolved_model(alias, Some(served)))
        };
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
        let routed = names.map(|name| ProviderProfile::for_resolved_model(name, None));
        assert_eq!(routed, [DeepSeek, DeepSeek, OpenAi]);
        assert_eq!(routed, names.map(ProviderProfile::for_model));
    }

    #[test]
    fn a_live_target_uses_its_own_contract_instead_of_an_outbound_alias() {
        use ProviderProfile::{DeepSeek, Generic, Kimi, Minimax, OpenAi};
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
                DeepSeek,
            ),
            (
                "route-rule/card",
                "route-rule/deepseek-v4-pro",
                Generic,
                Minimax,
                DeepSeek,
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
                DeepSeek,
            ),
            (
                "route-rule/card/kimi-k3",
                "route-rule/deepseek-v4-pro",
                Kimi,
                Minimax,
                DeepSeek,
            ),
        ];
        let read = rows.map(|(alias, served, ..)| {
            (
                ProviderProfile::for_model(alias),
                ProviderProfile::for_model(served),
                ProviderProfile::for_resolved_model(alias, Some(served)),
            )
        });
        assert_eq!(
            read,
            rows.map(|(.., alias, served, route)| (alias, served, route))
        );
    }

    #[test]
    fn responses_reasoning_effort_maps_glm53_levels_under_aliases() {
        ProviderProfile::register_model_aliases([
            ("resp-glm/prod", "resp-glm/MiniMax-M3"),
            ("resp-glm/shadow-53", "zai-org/GLM-5.3"),
            ("resp-glm-52a/fast", "resp-glm-52a/prod"),
            ("resp-glm-52a/glm-5.2", "resp-glm-52a/prod"),
            ("resp-glm-52a/prod", "resp-glm-52a/glm-5.3"),
            ("resp-glm-52b/prod", "resp-glm-52b/glm-5.3"),
            ("resp-glm-52b/glm-5.2", "resp-glm-52b/prod"),
            ("resp-glm-52b/fast", "resp-glm-52b/prod"),
            ("resp-glm-53/fast", "resp-glm-53/prod"),
            ("resp-glm-53/glm-5.3", "resp-glm-53/prod"),
            ("resp-glm-53/prod", "resp-glm-53/glm-5.2"),
        ]);
        for (profile, requested, canonical, effort, expected) in [
            (
                ProviderProfile::Zai,
                "resp-glm/glm-5.3",
                Some("resp-glm/prod"),
                "minimal",
                "low",
            ),
            (
                ProviderProfile::Zai,
                "resp-glm/glm-5.3",
                Some("resp-glm/prod"),
                "medium",
                "high",
            ),
            (
                ProviderProfile::Zai,
                "resp-glm/glm-5.3",
                Some("resp-glm/prod"),
                "xhigh",
                "max",
            ),
            (
                ProviderProfile::Zai,
                "resp-glm/fast",
                Some("zai-org/GLM-5.3"),
                "minimal",
                "low",
            ),
            (
                ProviderProfile::Zai,
                "resp-glm/glm-4.5",
                Some("resp-glm/shadow-53"),
                "minimal",
                "minimal",
            ),
            (
                ProviderProfile::Zai,
                "resp-glm-52a/fast",
                Some("resp-glm-52a/prod"),
                "minimal",
                "minimal",
            ),
            (
                ProviderProfile::Zai,
                "resp-glm-52b/fast",
                Some("resp-glm-52b/prod"),
                "minimal",
                "minimal",
            ),
            (
                ProviderProfile::Zai,
                "resp-glm-53/fast",
                Some("resp-glm-53/prod"),
                "minimal",
                "low",
            ),
            (
                ProviderProfile::Generic,
                "resp-glm/prod",
                None,
                "minimal",
                "minimal",
            ),
        ] {
            assert_eq!(
                profile.responses_reasoning_effort(requested, canonical, effort),
                expected,
                "{requested} -> {canonical:?} ({effort})"
            );
        }
    }

    #[test]
    fn served_under_does_not_inherit_contract_names_from_an_aliased_target() {
        use validator::Validate;
        ProviderProfile::register_model_aliases([
            ("chat-glm52/fast", "chat-glm52/prod"),
            ("chat-glm52/glm-5.3", "chat-glm52/prod"),
            ("chat-glm52/prod", "chat-glm52/backup"),
            ("flash-leak/prod", "flash-leak/backup"),
            ("flash-leak/glm-5.3-flash", "flash-leak/backup"),
            ("flash-leak/backup", "flash-leak/spare"),
            ("active-53/fast", "active-53/prod"),
            ("active-53/glm-5.3", "active-53/prod"),
            ("active-flash/fast", "active-flash/prod"),
            ("active-flash/glm-5.3-flash", "active-flash/prod"),
        ]);
        let inactive_chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "chat-glm52/fast",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "disabled"}
        }))
        .expect("chat request");
        assert!(inactive_chat.validate().is_ok());
        assert!(!ProviderProfile::Zai.supports_chat_tool_references("flash-leak/prod"));
        assert!(served_under("active-53/fast", zai::is_glm53_name));
        assert!(ProviderProfile::Zai.supports_chat_tool_references("active-flash/fast"));
    }

    #[test]
    fn only_the_minimax_profile_parses_tool_calls_without_tools() {
        assert!(ProviderProfile::Minimax.parses_tool_calls_without_tools());
        assert!(!ProviderProfile::Kimi.parses_tool_calls_without_tools());
        assert!(!ProviderProfile::Zai.parses_tool_calls_without_tools());
        assert!(!ProviderProfile::OpenAi.parses_tool_calls_without_tools());
        assert!(!ProviderProfile::Generic.parses_tool_calls_without_tools());
    }

    #[test]
    fn openai_vendor_models_are_told_apart_from_self_hosted_ones() {
        for model in [
            "gpt-4.1",
            "gpt-5-nano",
            "GPT-4o-mini",
            "chatgpt-4o-latest",
            "o1",
            "o3-pro-2025-06-10",
            "o4-mini",
            "codex-mini-latest",
            "computer-use-preview",
            "openai/gpt-4.1",
            "openrouter/openai/o3",
        ] {
            assert!(is_openai_vendor_model(model), "{model}");
        }
        for model in [
            "Qwen/Qwen2.5-14B-Instruct",
            "meta-llama/Llama-3.3-70B-Instruct",
            "openai/gpt-oss-120b",
            "gpt-oss-20b",
            "gpt-4.1/gpt-oss-20b",
            "olmo-2",
            "o5",
            "m1",
            "",
        ] {
            assert!(!is_openai_vendor_model(model), "{model}");
        }
    }

    fn plain_starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
        s.get(..prefix.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
    }

    fn every_test_openai_segment(segment: &str) -> bool {
        let reasoning = {
            let mut chars = segment.chars();
            matches!(chars.next(), Some('o' | 'O'))
                && matches!(chars.next(), Some('1' | '3' | '4'))
                && matches!(chars.next(), None | Some('-'))
        };
        segment.eq_ignore_ascii_case(OPENAI_O_EXACT)
            || plain_starts_with_ignore_ascii_case(segment, OPENAI_G_PREFIX)
            || OPENAI_C_PREFIXES
                .iter()
                .any(|prefix| plain_starts_with_ignore_ascii_case(segment, prefix))
            || plain_starts_with_ignore_ascii_case(segment, OPENAI_T_PREFIX)
            || plain_starts_with_ignore_ascii_case(segment, OPENAI_O_PREFIX)
            || reasoning
    }

    fn every_test_openai_vendor_model(model: &str) -> bool {
        let mut openai = false;
        for segment in model.split('/') {
            if plain_starts_with_ignore_ascii_case(segment, "gpt-oss") {
                return false;
            }
            openai = openai || every_test_openai_segment(segment);
        }
        openai
    }

    /// The plain reading of a model id: every test on every segment, in the
    /// order the rule states them. [`ProviderProfile::from_model_segments`]
    /// reaches the same answer through each segment's first byte.
    fn every_test_on_every_segment(model: &str) -> ProviderProfile {
        let mut openai = false;
        let mut gpt_oss = false;
        for segment in model.split('/') {
            if deepseek::matches_model(segment) {
                return ProviderProfile::DeepSeek;
            }
            if plain_starts_with_ignore_ascii_case(segment, "kimi")
                || plain_starts_with_ignore_ascii_case(segment, "moonshot")
            {
                return ProviderProfile::Kimi;
            }
            if plain_starts_with_ignore_ascii_case(segment, "minimax")
                || plain_starts_with_ignore_ascii_case(segment, "abab")
            {
                return ProviderProfile::Minimax;
            }
            if plain_starts_with_ignore_ascii_case(segment, "glm")
                || plain_starts_with_ignore_ascii_case(segment, "zai")
                || plain_starts_with_ignore_ascii_case(segment, "z-ai")
            {
                return ProviderProfile::Zai;
            }
            gpt_oss = gpt_oss || plain_starts_with_ignore_ascii_case(segment, "gpt-oss");
            openai = openai || every_test_openai_segment(segment);
        }
        if openai && !gpt_oss {
            return ProviderProfile::OpenAi;
        }
        ProviderProfile::Generic
    }

    #[test]
    fn the_first_byte_reading_agrees_with_every_test_on_every_segment() {
        // Every name the rule knows, a few versions of each, and the same
        // names under another first letter, which must select nothing.
        const NAMES: [&str; 25] = [
            "deepseek-flash",
            "deepseek-v4-flash",
            "deepseek-v4-pro",
            "deepseek-v4.1-flash",
            "deepseek-v4.1-flash-1017",
            "deepseek-v4.1-flash-1214",
            "kimi",
            "moonshot",
            "minimax",
            "abab",
            "glm",
            "zai",
            "z-ai",
            "gpt-oss",
            "openai",
            "gpt-",
            "chatgpt-",
            "codex-",
            "computer-use-preview",
            "text-embedding-",
            "omni-moderation",
            "o1",
            "o3",
            "o4-mini",
            "o3-pro-2025-06-10",
        ];
        let mut segments: Vec<String> = ["", "models", "served-model", "Llama-3.3-70B", "é-model"]
            .map(String::from)
            .to_vec();
        for name in NAMES {
            for form in [name.to_string(), name.to_uppercase()] {
                segments.push(form.clone());
                segments.push(format!("{form}-x1"));
                // The same name behind another first letter.
                for letter in ["d", "k", "m", "a", "z", "g", "o", "c", "t", "x", "É"] {
                    segments.push(format!("{letter}{form}"));
                }
                // The name with its own first letter replaced.
                segments.push(format!("x{}", &form[1..]));
            }
        }
        // A segment either names a vendor, which ends the reading, or sets
        // the two OpenAI flags. Alone and beside each partner, in both
        // orders, a segment shows which it does under either reading.
        let mut read = 0usize;
        for segment in &segments {
            let mut ids = vec![segment.clone()];
            for partner in ["openai", "gpt-oss-120b", "kimi-k2", "models"] {
                ids.push(format!("{partner}/{segment}"));
                ids.push(format!("{segment}/{partner}"));
            }
            for model in &ids {
                assert_eq!(
                    ProviderProfile::from_model_segments(model),
                    every_test_on_every_segment(model),
                    "{model}"
                );
                assert_eq!(
                    is_openai_vendor_model(model),
                    every_test_openai_vendor_model(model),
                    "{model}"
                );
                read += 1;
            }
        }
        // Three segments: an OpenAI name, the open-weight exception and a
        // vendor name in every order.
        for model in [
            "openai/gpt-oss-120b/kimi-k2",
            "kimi-k2/openai/gpt-oss-120b",
            "gpt-oss-120b/kimi-k2/openai",
            "openai/models/gpt-4o",
            "gpt-oss/models/gpt-4o",
            "models/o3-mini/served",
        ] {
            assert_eq!(
                ProviderProfile::from_model_segments(model),
                every_test_on_every_segment(model),
                "{model}"
            );
            assert_eq!(
                is_openai_vendor_model(model),
                every_test_openai_vendor_model(model),
                "{model}"
            );
        }
        assert!(read > 6_000, "the corpus is {read} ids");
    }

    #[test]
    fn byte_segment_scan_matches_plain_reading_on_adversarial_inputs() {
        let long_prefix = "segment-".repeat(24);
        let long_suffix = "-tail".repeat(24);
        let mut adversarial: Vec<String> = [
            "",
            "/",
            "//",
            "///",
            "m",
            "M",
            "o",
            "g",
            "k",
            "d",
            "@",
            "[",
            "`",
            "{",
            "@1",
            "[pt-4o",
            "`imi",
            "{ai",
            "é",
            "o\u{00e9}",
            "o1\u{00e9}",
            "g\u{00e9}",
            "gpt-\u{00e9}",
            "\u{00f3}1",
            "模型/gpt-4o",
            "模型/Kimi-K3",
            "o1",
            "O1",
            "o2",
            "o3",
            "O3-",
            "o4",
            "O4-MINI",
            "o5",
            "o10",
            "o1a",
            "o1_mini",
            "o1:mini",
            "o1.mini",
            "gpt",
            "gpt:",
            "gpt_4o",
            "gpt.4o",
            "gpt-os",
            "gpt-oss",
            "GPT-OSS-120B",
            "openai",
            "OPENAI",
            "openai-extra",
            "openai:gpt-4",
            "openai_gpt",
            "kimi_k3",
            "kimi:k3",
            "z_ai",
            "z.ai",
            "deepseek-v3",
            "deepseek-flash-extra",
            "DeepSeek-V4.1-Flash-1017",
            "computer-use-previe",
            "computer-use-preview",
            "omni-moderation",
            "text-embedding-",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        for marker in [
            "o1",
            "gpt-4o",
            "gpt-oss-20b",
            "openai",
            "kimi-k3",
            "MiniMax-M3",
            "zai-org",
            "DeepSeek-V4.1-Flash",
            "qwen3-8b",
        ] {
            adversarial.push(format!("/{marker}"));
            adversarial.push(format!("{marker}/"));
            adversarial.push(format!("///{marker}///"));
            adversarial.push(format!("{long_prefix}/{marker}"));
            adversarial.push(format!("{marker}/{long_suffix}"));
            adversarial.push(format!("{long_prefix}/{marker}/{long_suffix}"));
        }
        adversarial.push(format!("{long_prefix}/{long_suffix}"));

        let pairs: &[&str] = &[
            "",
            "o1",
            "O3-mini",
            "o1\u{00e9}",
            "openai",
            "gpt-4o",
            "GPT-OSS-120B",
            "chatgpt-4o",
            "codex-mini",
            "text-embedding-3-small",
            "omni-moderation-latest",
            "kimi-k3",
            "MoonshotAI",
            "MiniMax-M3",
            "abab6.5",
            "z-ai",
            "GLM-5.3-Flash",
            "DeepSeek-V4.1-Flash",
            "deepseek-v3",
            "qwen3-8b",
            "@[`{",
            "é",
        ];
        for &a in pairs {
            for &b in pairs {
                adversarial.push(format!("{a}/{b}"));
                adversarial.push(format!("/{a}//{b}/"));
            }
        }
        for model in &adversarial {
            assert_eq!(
                ProviderProfile::from_model_segments(model),
                every_test_on_every_segment(model),
                "profile mismatch for {model:?}"
            );
            assert_eq!(
                is_openai_vendor_model(model),
                every_test_openai_vendor_model(model),
                "openai mismatch for {model:?}"
            );
        }
        assert!(adversarial.len() > 1_000, "cases={}", adversarial.len());
    }

    #[test]
    fn model_id_selects_profile() {
        for model in [
            "kimi-k3",
            "Kimi-K2.6",
            "/models/Kimi-K3",
            "moonshotai/kimi-k2",
            "openrouter/moonshotai/kimi-k2",
            "MoonshotAI/Kimi-K2-Instruct",
        ] {
            assert_eq!(
                ProviderProfile::for_model(model),
                ProviderProfile::Kimi,
                "{model}"
            );
        }
        for model in [
            "MiniMax-M3",
            "/models/MiniMax-M2",
            "MiniMaxAI/MiniMax-M2",
            "abab6.5s-chat",
        ] {
            assert_eq!(
                ProviderProfile::for_model(model),
                ProviderProfile::Minimax,
                "{model}"
            );
        }
        for model in [
            "glm-5.3-flash",
            "GLM-5.3-Flash",
            "zai-org/GLM-5.3-Flash",
            "/models/glm-4.7",
            "z-ai/glm-5",
        ] {
            assert_eq!(
                ProviderProfile::for_model(model),
                ProviderProfile::Zai,
                "{model}"
            );
        }
        for model in [
            "gpt-4o-mini",
            "GPT-5-nano",
            "openai/gpt-4o",
            "openrouter/openai/o3-mini",
            "chatgpt-4o-latest",
            "codex-mini-latest",
            "o1",
            "o4-mini-2025-04-16",
        ] {
            assert_eq!(
                ProviderProfile::for_model(model),
                ProviderProfile::OpenAi,
                "{model}"
            );
        }
        for model in [
            "",
            "/models/llama-3",
            "gpt-4.1/gpt-oss-20b",
            "qwen3-8b",
            "Qwen/Qwen3-VL-8B-Instruct",
            "gpt-oss-20b",
            "openai/gpt-oss-120b",
            "olmo-3-7b-instruct",
            "o1js-chat",
            "my-kimi-alias",
            "my-glm-alias",
            // ChatGLM predates the z.ai chat contract.
            "THUDM/chatglm3-6b",
        ] {
            assert_eq!(
                ProviderProfile::for_model(model),
                ProviderProfile::Generic,
                "{model}"
            );
        }
    }

    /// A forced tool choice with thinking on is the engine's to serve for a
    /// self-hosted DeepSeek V4 or V4.1 model (the gateway shapes the call's
    /// grammar for where the engine starts it); the vendor's own API refuses
    /// it by itself where it still does. The profile's other rules stay.
    #[test]
    fn a_forced_tool_choice_with_thinking_on_is_not_refused_for_deepseek_v4() {
        let request = |model: &str,
                       tool_choice: serde_json::Value,
                       extra: serde_json::Value|
         -> ChatCompletionRequest {
            let mut body = serde_json::json!({
                "model": model,
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
                "tool_choice": tool_choice,
            });
            body.as_object_mut()
                .expect("object")
                .extend(extra.as_object().cloned().unwrap_or_default());
            serde_json::from_value(body).expect("request deserializes")
        };
        let code = |profile: ProviderProfile, req: &ChatCompletionRequest| {
            profile
                .validate_chat(req)
                .err()
                .map(|error| error.code.to_string())
        };
        let named = serde_json::json!({"type": "function", "function": {"name": "get_weather"}});
        let thinking_on = [
            serde_json::json!({}),
            serde_json::json!({"thinking": {"type": "enabled"}}),
            serde_json::json!({"thinking": {"type": "adaptive"}}),
            serde_json::json!({"chat_template_kwargs": {"thinking": true}}),
            serde_json::json!({"reasoning_effort": "high"}),
        ];
        for model in [
            "deepseek-v4.1-flash",
            "deepseek-ai/DeepSeek-V4.1-Flash",
            "deepseek-flash",
            "deepseek-v4-pro",
        ] {
            let profile = ProviderProfile::for_model(model);
            assert_eq!(profile, ProviderProfile::DeepSeek, "{model}");
            for choice in [named.clone(), serde_json::json!("required")] {
                for extra in &thinking_on {
                    let mut req = request(model, choice.clone(), extra.clone());
                    profile.normalize_chat(&mut req);
                    assert_eq!(code(profile, &req), None, "{model} {choice} {extra}");
                }
            }
        }
    }

    /// A tool result no call of the assistant turn right before it issued is
    /// a malformed history under the DeepSeek contract, as under OpenAI's:
    /// the chat endpoint refuses it with the public API's code, and a history
    /// assembled elsewhere names the id, for an unknown id as for a result
    /// with no call before it at all; the generic profile leaves every shape
    /// to the engine.
    #[test]
    fn a_tool_result_without_its_call_is_refused_under_the_deepseek_contract() {
        let request = |model: &str, messages: serde_json::Value| -> ChatCompletionRequest {
            serde_json::from_value(serde_json::json!({"model": model, "messages": messages}))
                .expect("a chat request")
        };
        let wrong = |model: &str| {
            request(
                model,
                serde_json::json!([
                    {"role": "user", "content": "Add 17 and 25."},
                    {"role": "assistant", "content": null, "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "add_integers", "arguments": "{\"a\":17,\"b\":25}"}
                    }]},
                    {"role": "tool", "tool_call_id": "call_doesnotexist", "content": "42"}
                ]),
            )
        };
        let right = request(
            "deepseek-flash",
            serde_json::json!([
                {"role": "user", "content": "Add 17 and 25."},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "add_integers", "arguments": "{\"a\":17,\"b\":25}"}
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "42"}
            ]),
        );
        let code = |request: &ChatCompletionRequest| {
            ProviderProfile::for_model(&request.model)
                .validate_chat(request)
                .err()
                .map(|error| error.code.to_string())
        };
        assert_eq!(
            code(&wrong("deepseek-flash")).as_deref(),
            Some("tool_call_id_not_found")
        );
        assert_eq!(code(&right), None);
        assert_eq!(code(&wrong("local-model")), None);

        let deepseek = ProviderProfile::DeepSeek;
        assert_eq!(
            deepseek.unanswerable_tool_result(&wrong("deepseek-flash").messages),
            Some("call_doesnotexist")
        );
        assert_eq!(deepseek.unanswerable_tool_result(&right.messages), None);
        assert_eq!(
            ProviderProfile::Generic.unanswerable_tool_result(&wrong("local-model").messages),
            None
        );
        // The shapes a Responses history takes, under the same rule. A result
        // for one of two calls answers a call the turn before it issued.
        let two_calls_one_result = request(
            "deepseek-flash",
            serde_json::json!([
                {"role": "user", "content": "Add 17 and 25, then 3 and 4."},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_a", "type": "function",
                     "function": {"name": "add_integers", "arguments": "{\"a\":17,\"b\":25}"}},
                    {"id": "call_b", "type": "function",
                     "function": {"name": "add_integers", "arguments": "{\"a\":3,\"b\":4}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_b", "content": "7"}
            ]),
        );
        assert_eq!(
            deepseek.unanswerable_tool_result(&two_calls_one_result.messages),
            None
        );
        // A result with no call before it answers nothing: after the user's
        // message, as the first message ahead of the call it names, and after
        // a user turn that ended the turn it could have answered.
        let orphan = request(
            "deepseek-flash",
            serde_json::json!([
                {"role": "user", "content": "Add 17 and 25."},
                {"role": "tool", "tool_call_id": "call_a", "content": "42"}
            ]),
        );
        assert_eq!(
            deepseek.unanswerable_tool_result(&orphan.messages),
            Some("call_a")
        );
        let result_before_call = request(
            "deepseek-flash",
            serde_json::json!([
                {"role": "tool", "tool_call_id": "call_a", "content": "42"},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_a", "type": "function",
                    "function": {"name": "add_integers", "arguments": "{\"a\":17,\"b\":25}"}
                }]}
            ]),
        );
        assert_eq!(
            deepseek.unanswerable_tool_result(&result_before_call.messages),
            Some("call_a")
        );
        let user_between = request(
            "deepseek-flash",
            serde_json::json!([
                {"role": "user", "content": "Add 17 and 25."},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_a", "type": "function",
                    "function": {"name": "add_integers", "arguments": "{\"a\":17,\"b\":25}"}
                }]},
                {"role": "user", "content": "Never mind."},
                {"role": "tool", "tool_call_id": "call_a", "content": "42"}
            ]),
        );
        assert_eq!(
            deepseek.unanswerable_tool_result(&user_between.messages),
            Some("call_a")
        );
        assert_eq!(
            ProviderProfile::Generic.unanswerable_tool_result(&orphan.messages),
            None
        );
    }

    /// A history whose assistant turn issued more calls than a search of
    /// their list is worth answers its tool results from a set: each id is
    /// read once to index it and each result probes once, two reads a call
    /// at any size, where the search read the list once a result. A turn of
    /// up to 128 calls keeps the search (128 results in order read 8,256
    /// ids). Both name a result the turn did not issue and pass the others.
    #[test]
    fn a_turn_of_many_tool_calls_finds_each_result_in_two_reads_a_call() {
        let history = |calls: usize, stray: Option<&str>| -> ChatCompletionRequest {
            let ids: Vec<String> = (0..calls).map(|index| format!("call_{index:05}")).collect();
            let issued: Vec<serde_json::Value> = ids
                .iter()
                .map(|id| {
                    serde_json::json!({
                        "id": id, "type": "function",
                        "function": {"name": "add_integers", "arguments": "{}"}
                    })
                })
                .collect();
            let mut messages = vec![
                serde_json::json!({"role": "user", "content": "Add them."}),
                serde_json::json!({"role": "assistant", "content": null, "tool_calls": issued}),
            ];
            messages.extend(ids.iter().map(String::as_str).chain(stray).map(
                |id| serde_json::json!({"role": "tool", "tool_call_id": id, "content": "42"}),
            ));
            serde_json::from_value(
                serde_json::json!({"model": "local-model", "messages": messages}),
            )
            .expect("a chat request")
        };
        let profile = ProviderProfile::OpenAi;
        let reads = [128usize, 129, 1_000, 8_000].map(|calls| {
            let stray = history(calls, Some("call_stray"));
            assert_eq!(
                profile.unanswerable_tool_result(&stray.messages),
                Some("call_stray"),
                "{calls} calls and a result none of them issued"
            );
            let answered = history(calls, None);
            let before = call_ids_read();
            assert_eq!(
                profile.unanswerable_tool_result(&answered.messages),
                None,
                "{calls} calls, each answered"
            );
            call_ids_read() - before
        });
        assert_eq!(reads, [8_256, 258, 2_000, 16_000]);
    }

    /// The set of a long turn ends with its turn, as the list does: a result
    /// behind another role, or behind a later assistant turn that issued
    /// other calls, is not answered from the set of the turn before.
    #[test]
    fn the_calls_of_a_long_turn_end_with_the_turn() {
        let history = |between: serde_json::Value| -> ChatCompletionRequest {
            let issued: Vec<serde_json::Value> = (0..129)
                .map(|index| {
                    serde_json::json!({
                        "id": format!("call_{index:05}"), "type": "function",
                        "function": {"name": "add_integers", "arguments": "{}"}
                    })
                })
                .collect();
            serde_json::from_value(serde_json::json!({"model": "local-model", "messages": [
                {"role": "user", "content": "Add them."},
                {"role": "assistant", "content": null, "tool_calls": issued},
                between,
                {"role": "tool", "tool_call_id": "call_00000", "content": "42"}
            ]}))
            .expect("a chat request")
        };
        let profile = ProviderProfile::OpenAi;
        let user_between = history(serde_json::json!({"role": "user", "content": "Never mind."}));
        assert_eq!(
            profile.unanswerable_tool_result(&user_between.messages),
            Some("call_00000"),
            "another role spoke since the turn of 129 calls"
        );
        let short_turn_between = history(serde_json::json!({
            "role": "assistant", "content": null,
            "tool_calls": [{
                "id": "call_other", "type": "function",
                "function": {"name": "add_integers", "arguments": "{}"}
            }]
        }));
        assert_eq!(
            profile.unanswerable_tool_result(&short_turn_between.messages),
            Some("call_00000"),
            "a later turn of one call issued another id"
        );
    }

    #[test]
    fn duplicate_tool_results_for_an_answered_call_id_are_refused() {
        let history = |calls: &[&str], results: &[&str]| -> ChatCompletionRequest {
            let tool_calls: Vec<serde_json::Value> = calls
                .iter()
                .map(|id| {
                    serde_json::json!({
                        "id": id, "type": "function",
                        "function": {"name": "add_integers", "arguments": "{}"}
                    })
                })
                .collect();
            let mut messages = vec![
                serde_json::json!({"role": "user", "content": "Run tools."}),
                serde_json::json!({"role": "assistant", "content": null, "tool_calls": tool_calls}),
            ];
            messages.extend(results.iter().map(
                |id| serde_json::json!({"role": "tool", "tool_call_id": id, "content": "ok"}),
            ));
            serde_json::from_value(
                serde_json::json!({"model": "local-model", "messages": messages}),
            )
            .expect("a chat request")
        };

        let duplicate_with_unanswered = history(&["call_a", "call_b"], &["call_a", "call_a"]);
        let duplicate_single = history(&["call_a"], &["call_a", "call_a"]);
        let duplicate_issued_id = history(&["call_a", "call_a"], &["call_a", "call_a"]);
        let in_order = history(&["call_a", "call_b"], &["call_a", "call_b"]);
        let out_of_order = history(&["call_a", "call_b"], &["call_b", "call_a"]);
        let partial = history(&["call_a", "call_b"], &["call_b"]);

        let long_ids: Vec<String> = (0..=SCANNED_CALL_IDS)
            .map(|index| format!("call_{index:05}"))
            .collect();
        let long_refs: Vec<&str> = long_ids.iter().map(String::as_str).collect();
        let long_duplicate = history(&long_refs, &["call_00000", "call_00000"]);
        let long_reverse_refs: Vec<&str> = long_refs.iter().copied().rev().collect();
        let long_out_of_order = history(&long_refs, &long_reverse_refs);

        for profile in [ProviderProfile::OpenAi, ProviderProfile::DeepSeek] {
            assert_eq!(
                profile.unanswerable_tool_result(&duplicate_with_unanswered.messages),
                Some("call_a"),
                "{profile:?}: duplicate result with another call unanswered"
            );
            assert_eq!(
                profile.unanswerable_tool_result(&duplicate_single.messages),
                Some("call_a"),
                "{profile:?}: duplicate result for a single call"
            );
            assert_eq!(
                profile.unanswerable_tool_result(&duplicate_issued_id.messages),
                Some("call_a"),
                "{profile:?}: duplicate result when assistant repeated a call id"
            );
            assert_eq!(
                profile.unanswerable_tool_result(&long_duplicate.messages),
                Some("call_00000"),
                "{profile:?}: duplicate result above SCANNED_CALL_IDS"
            );
            assert_eq!(
                profile.unanswerable_tool_result(&in_order.messages),
                None,
                "{profile:?}: normal pairing"
            );
            assert_eq!(
                profile.unanswerable_tool_result(&out_of_order.messages),
                None,
                "{profile:?}: out-of-order pairing"
            );
            assert_eq!(
                profile.unanswerable_tool_result(&partial.messages),
                None,
                "{profile:?}: partial result"
            );
            assert_eq!(
                profile.unanswerable_tool_result(&long_out_of_order.messages),
                None,
                "{profile:?}: out-of-order pairing above SCANNED_CALL_IDS"
            );
        }

        for profile in [
            ProviderProfile::Kimi,
            ProviderProfile::Minimax,
            ProviderProfile::Zai,
            ProviderProfile::Generic,
        ] {
            assert_eq!(
                profile.unanswerable_tool_result(&duplicate_with_unanswered.messages),
                None,
                "{profile:?} leaves tool-result pairing to the engine"
            );
        }
    }

    #[test]
    fn empty_alias_registry_skips_rwlock_until_an_alias_is_registered() {
        let local: OnceLock<RwLock<HashMap<String, Registered>>> = OnceLock::new();
        assert!(local.get().is_none());

        assert_eq!(for_model_in(&local, "m"), ProviderProfile::Generic);
        assert_eq!(for_model_in(&local, "gpt-4o"), ProviderProfile::OpenAi);
        assert!(served_under_in(&local, "kimi-k3", |name| name == "kimi-k3"));
        assert!(
            local.get().is_none(),
            "reads on an empty registry must not initialize or lock the RwLock"
        );

        // An empty startup registration must preserve the lock-free fast path.
        ProviderProfile::register_aliases_in(&local, std::iter::empty());
        assert!(local.get().is_none());

        // Concurrent readers and a second writer racing the first non-empty
        // registration observe only linearizable states and lose no aliases.
        std::thread::scope(|scope| {
            let local_ref = &local;
            let readers: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(move || {
                        for _ in 0..500 {
                            let seen = for_model_in(local_ref, "served-concurrent");
                            assert!(
                                seen == ProviderProfile::Generic || seen == ProviderProfile::Kimi,
                                "unexpected profile {seen:?}"
                            );
                        }
                    })
                })
                .collect();
            let second_writer = scope.spawn(move || {
                ProviderProfile::register_aliases_in(
                    local_ref,
                    [("glm-5.3-concurrent", "served-glm-concurrent")],
                );
            });
            ProviderProfile::register_aliases_in(
                local_ref,
                [("kimi-k3-concurrent", "served-concurrent")],
            );
            second_writer.join().expect("second writer joined");
            for handle in readers {
                handle.join().expect("reader thread joined");
            }
        });

        assert!(local.get().is_some());
        assert_eq!(
            for_model_in(&local, "served-concurrent"),
            ProviderProfile::Kimi
        );
        assert_eq!(
            for_model_in(&local, "kimi-k3-concurrent"),
            ProviderProfile::Kimi
        );
        assert!(served_under_in(&local, "served-concurrent", |name| {
            name == "kimi-k3-concurrent"
        }));
        assert_eq!(
            for_model_in(&local, "served-glm-concurrent"),
            ProviderProfile::Zai
        );
    }

    #[test]
    fn standalone_validate_resolves_provider_profile_without_normalize() {
        use validator::{Validate, ValidateArgs};

        fn assert_validate_args<T: for<'a> ValidateArgs<'a, Args = ()>>() {}
        assert_validate_args::<ChatCompletionRequest>();

        let openai_both_limits: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "max_completion_tokens": 32
        }))
        .expect("deserializes");
        assert!(
            openai_both_limits.validate().is_err(),
            "direct validate() on OpenAI model must still enforce profile rules"
        );
        assert!(
            openai_both_limits.validate_with_args(()).is_err(),
            "ValidateArgs::validate_with_args(()) on ChatCompletionRequest must hold"
        );
        assert!(
            Some(openai_both_limits).validate_with_args(()).is_err(),
            "Option<ChatCompletionRequest> must remain ValidateArgs-compatible"
        );

        let kimi_bad_temp: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "kimi-k3",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.3
        }))
        .expect("deserializes");
        assert!(
            kimi_bad_temp.validate().is_err(),
            "direct validate() on Kimi K3 model must still enforce profile rules"
        );

        let zai_disabled: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "glm-5.3-flash",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "disabled"}
        }))
        .expect("deserializes");
        assert!(
            zai_disabled.validate().is_err(),
            "direct validate() on GLM-5.3 model must still enforce profile rules"
        );
    }

    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn validated_json_resolves_chat_provider_profile_once() {
        use axum::{body::Body, extract::FromRequest, http::Request};

        use crate::validated::ValidatedJson;

        for (body, expect_ok) in [
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
                true,
            ),
            (
                r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}"#,
                true,
            ),
            (
                r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"max_completion_tokens":16}"#,
                false,
            ),
            (
                r#"{"model":"kimi-k3","messages":[{"role":"user","content":"hi"}]}"#,
                true,
            ),
        ] {
            let req = Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .expect("request builds");
            let before = for_model_calls();
            let result = ValidatedJson::<ChatCompletionRequest>::from_request(req, &()).await;
            let calls = for_model_calls() - before;
            assert_eq!(result.is_ok(), expect_ok, "{body}");
            assert_eq!(
                calls, 1,
                "ValidatedJson must resolve ProviderProfile::for_model once per chat request, got {calls} for {body}"
            );
        }
    }

    #[cfg(feature = "axum")]
    #[test]
    fn reentrant_standalone_validate_during_normalize_chat_resolves_own_profile() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use axum::{body::Body, extract::FromRequest, http::Request};
        use validator::Validate;

        use crate::validated::{Normalizable, ValidatedJson};

        struct ReentrantSubscriber {
            fired: Arc<AtomicBool>,
            standalone_refused: Arc<AtomicBool>,
        }

        impl tracing::Subscriber for ReentrantSubscriber {
            fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }
            fn event(&self, _event: &tracing::Event<'_>) {
                if self.fired.swap(true, Ordering::SeqCst) {
                    return;
                }
                let mut openai_req: ChatCompletionRequest =
                    serde_json::from_value(serde_json::json!({
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 8,
                        "max_completion_tokens": 16
                    }))
                    .expect("deserializes");
                // Re-entrant standalone normalize() + validate() must neither
                // inherit the outer Generic profile nor corrupt it.
                openai_req.normalize();
                if openai_req.validate().is_err() {
                    self.standalone_refused.store(true, Ordering::SeqCst);
                }
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        let fired = Arc::new(AtomicBool::new(false));
        let standalone_refused = Arc::new(AtomicBool::new(false));
        let subscriber = ReentrantSubscriber {
            fired: Arc::clone(&fired),
            standalone_refused: Arc::clone(&standalone_refused),
        };
        let _guard = tracing::subscriber::set_default(subscriber);
        let _second = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        tracing::callsite::rebuild_interest_cache();

        // Outer Generic request triggers the dropped-extension warning during
        // `normalize_chat` and carries both token caps (allowed for Generic,
        // refused for OpenAI).
        let outer = serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "s", "tools": [{"type": "function", "function": {"name": "f"}}]},
                {"role": "user", "content": "hi"}
            ],
            "max_tokens": 8,
            "max_completion_tokens": 16
        })
        .to_string();
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(outer))
            .expect("request builds");

        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime builds");
        let outcome = runtime.block_on(ValidatedJson::<ChatCompletionRequest>::from_request(
            req,
            &(),
        ));
        assert!(
            fired.load(Ordering::SeqCst),
            "tracing subscriber must run during normalize_chat"
        );
        assert!(
            standalone_refused.load(Ordering::SeqCst),
            "re-entrant standalone OpenAI validate() must still refuse both token limits"
        );
        assert!(
            outcome.is_ok(),
            "outer Generic request must keep its own profile after re-entrant OpenAI normalize()"
        );
    }

    #[test]
    fn normalize_chat_drops_foreign_extensions_with_exact_role_mask() {
        use std::sync::Mutex;

        type CapturedEvents = Arc<Mutex<Vec<(Option<u64>, Option<String>)>>>;

        struct EventCapture(CapturedEvents);

        struct FieldRecorder {
            dropped: Option<u64>,
            roles: Option<String>,
        }

        impl tracing::field::Visit for FieldRecorder {
            fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
                if field.name() == "dropped" {
                    self.dropped = Some(value);
                }
            }
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "roles" {
                    self.roles = Some(format!("{value:?}"));
                }
            }
        }

        impl tracing::Subscriber for EventCapture {
            fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }
            fn event(&self, event: &tracing::Event<'_>) {
                let mut rec = FieldRecorder {
                    dropped: None,
                    roles: None,
                };
                event.record(&mut rec);
                if rec.dropped.is_some() || rec.roles.is_some() {
                    self.0
                        .lock()
                        .expect("events lock")
                        .push((rec.dropped, rec.roles));
                }
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        let events = Arc::new(Mutex::new(Vec::new()));
        let _guard = tracing::subscriber::set_default(EventCapture(Arc::clone(&events)));
        let _second = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        tracing::callsite::rebuild_interest_cache();

        let tool = serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
        let mut generic: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "qwen3-8b",
            "messages": [
                {"role": "system", "content": "s", "tools": tool},
                {"role": "user", "content": "u", "tools": tool},
                {"role": "assistant", "content": "a", "tools": tool},
                {"role": "developer", "content": "d", "tools": tool}
            ]
        }))
        .expect("deserializes");
        ProviderProfile::Generic.normalize_chat(&mut generic);
        for message in &generic.messages {
            match message {
                ChatMessage::System { ext, .. } => assert!(ext.tools.is_none()),
                ChatMessage::User { ext, .. } => assert!(ext.tools.is_none()),
                ChatMessage::Assistant { ext, .. } => assert!(ext.tools.is_none()),
                ChatMessage::Developer { ext, .. } => assert!(ext.tools.is_none()),
                _ => {}
            }
        }

        let mut user_only: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "qwen3-8b",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u", "tools": tool}
            ]
        }))
        .expect("deserializes");
        ProviderProfile::Generic.normalize_chat(&mut user_only);

        let recorded = events.lock().expect("events lock");
        assert_eq!(
            recorded.as_slice(),
            &[
                (Some(4), Some("assistant,developer,system,user".to_string())),
                (Some(1), Some("user".to_string())),
            ]
        );
    }

    #[test]
    fn normalize_chat_preserves_vendor_rules_and_kimi_extensions() {
        let tool = serde_json::json!([{"type": "function", "function": {"name": "f"}}]);

        let mut kimi: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "kimi-k3",
            "stream": true,
            "messages": [
                {"role": "system", "content": "", "tools": tool},
                {"role": "user", "content": "u", "tools": tool},
                {"role": "assistant", "content": "a", "tools": tool},
                {"role": "developer", "content": "d", "tools": tool}
            ]
        }))
        .expect("deserializes");
        ProviderProfile::Kimi.normalize_chat(&mut kimi);
        for message in &kimi.messages {
            match message {
                ChatMessage::System { ext, .. } => assert!(ext.tools.is_some()),
                ChatMessage::User { ext, .. } => assert!(ext.tools.is_some()),
                ChatMessage::Assistant { ext, .. } => assert!(ext.tools.is_some()),
                ChatMessage::Developer { ext, .. } => assert!(ext.tools.is_some()),
                _ => {}
            }
        }
        assert_eq!(kimi.temperature, Some(1.0));
        assert_eq!(
            kimi.stream_options.as_ref().and_then(|o| o.include_usage),
            Some(true)
        );

        let mut minimax: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "minimax-m2.5",
            "stream": true,
            "messages": [
                {"role": "user", "content": "u", "tools": tool},
                {"role": "root", "content": "r1"},
                {"role": "root", "content": "r2"}
            ]
        }))
        .expect("deserializes");
        ProviderProfile::Minimax.normalize_chat(&mut minimax);
        assert!(matches!(
            minimax.messages.first(),
            Some(ChatMessage::Root { .. })
        ));
        assert_eq!(minimax.messages.len(), 2);
        assert!(matches!(
            &minimax.messages[1],
            ChatMessage::User { ext, .. } if ext.tools.is_none()
        ));
        assert_eq!(
            minimax
                .stream_options
                .as_ref()
                .and_then(|o| o.include_usage),
            Some(true)
        );

        let mut deepseek: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "deepseek-v4",
            "reasoning_effort": "minimal",
            "thinking": {"type": "adaptive"},
            "messages": [
                {"role": "system", "content": "s", "tools": tool},
                {"role": "user", "content": "u"}
            ]
        }))
        .expect("deserializes");
        ProviderProfile::DeepSeek.normalize_chat(&mut deepseek);
        assert!(matches!(
            &deepseek.messages[0],
            ChatMessage::System { ext, .. } if ext.tools.is_none()
        ));
        assert_eq!(deepseek.reasoning_effort.as_deref(), Some("low"));
        assert!(deepseek
            .chat_template_kwargs
            .as_ref()
            .and_then(|k| k.get("thinking"))
            .is_some());

        let mut zai: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "glm-5.3-flash",
            "tool_stream": true,
            "thinking": {"type": "enabled", "clear_thinking": false},
            "messages": [
                {"role": "developer", "content": "d", "tools": tool},
                {"role": "user", "content": "u"}
            ]
        }))
        .expect("deserializes");
        ProviderProfile::Zai.normalize_chat(&mut zai);
        assert!(matches!(
            &zai.messages[0],
            ChatMessage::Developer { ext, .. } if ext.tools.is_none()
        ));
        assert!(!zai.other.contains_key("tool_stream"));
        assert_eq!(
            zai.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.get("clear_thinking")),
            Some(&serde_json::Value::Bool(false))
        );

        let mut openai: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a", "tools": tool},
                {"role": "user", "content": "u2", "tools": tool}
            ]
        }))
        .expect("deserializes");
        ProviderProfile::OpenAi.normalize_chat(&mut openai);
        assert!(matches!(
            &openai.messages[2],
            ChatMessage::Assistant { ext, .. } if ext.tools.is_none()
        ));
        assert!(matches!(
            &openai.messages[3],
            ChatMessage::User { ext, .. } if ext.tools.is_none()
        ));
    }

    #[test]
    fn chat_completion_request_json_schema_preserves_numeric_range_bounds() {
        let schema = serde_json::to_value(schemars::schema_for!(ChatCompletionRequest))
            .expect("schema serializes");
        let props = &schema["properties"];
        for (field, min, max) in [
            ("frequency_penalty", Some(-2.0), Some(2.0)),
            ("presence_penalty", Some(-2.0), Some(2.0)),
            ("temperature", Some(0.0), Some(2.0)),
            ("repetition_penalty", Some(0.0), Some(2.0)),
            ("min_p", Some(0.0), Some(1.0)),
            ("n", Some(1.0), Some(128.0)),
            ("max_tokens", Some(1.0), None),
            ("max_completion_tokens", Some(1.0), None),
            ("top_logprobs", Some(0.0), Some(20.0)),
            ("min_tokens", Some(0.0), None),
        ] {
            let prop = &props[field];
            assert_eq!(
                prop["minimum"].as_f64(),
                min,
                "{field} minimum mismatch: {prop}"
            );
            assert_eq!(
                prop["maximum"].as_f64(),
                max,
                "{field} maximum mismatch: {prop}"
            );
        }
    }

    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn validated_json_rejects_every_chat_field_validation_rule() {
        use axum::{
            body::Body,
            extract::FromRequest,
            http::{Request, StatusCode},
        };

        use crate::validated::ValidatedJson;

        for (body, expected_param, expected_code) in [
            (r#"{"model":"m","messages":[]}"#, "messages", "empty_array"),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"frequency_penalty":2.5}"#,
                "frequency_penalty",
                "decimal_above_max_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"logit_bias":{"1":101.0}}"#,
                "logit_bias",
                "integer_above_max_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#,
                "max_tokens",
                "integer_below_min_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":0}"#,
                "max_completion_tokens",
                "integer_below_min_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"n":129}"#,
                "n",
                "integer_above_max_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"presence_penalty":-2.5}"#,
                "presence_penalty",
                "decimal_below_min_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stop":""}"#,
                "stop",
                "invalid_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":2.5}"#,
                "temperature",
                "decimal_above_max_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"top_logprobs":21}"#,
                "top_logprobs",
                "integer_above_max_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"top_p":0.0}"#,
                "top_p",
                "decimal_below_min_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"verbosity":"loud"}"#,
                "verbosity",
                "unsupported_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"top_k":0}"#,
                "top_k",
                "invalid_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"min_p":1.5}"#,
                "min_p",
                "decimal_above_max_value",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"repetition_penalty":2.5}"#,
                "repetition_penalty",
                "decimal_above_max_value",
            ),
        ] {
            let req = Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .expect("request builds");
            let Err(response) =
                ValidatedJson::<ChatCompletionRequest>::from_request(req, &()).await
            else {
                panic!("expected 400 for {expected_param}: {body}");
            };
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("body reads");
            let envelope: serde_json::Value =
                serde_json::from_slice(&bytes).expect("json envelope");
            assert_eq!(envelope["error"]["param"], expected_param, "{envelope}");
            assert_eq!(envelope["error"]["code"], expected_code, "{envelope}");
        }
    }
}
