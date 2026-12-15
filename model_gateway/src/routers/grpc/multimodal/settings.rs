//! Resolve router-wide multimodal settings once at startup. Flags (`RouterConfig`) override
//! environment variables, which override defaults. A selected env value warns of deprecation
//! only if it has a named replacement flag. Support for those variables ends next minor release.

use std::{str::FromStr, sync::OnceLock};

use anyhow::{Context, Result};
use llm_multimodal::{
    jpeg_turbo::TurboJpegPolicy,
    media::{
        DEFAULT_FETCH_INITIAL_BACKOFF_MS, DEFAULT_FETCH_MAX_BACKOFF_MS, DEFAULT_FETCH_MAX_RETRIES,
        DEFAULT_FETCH_TIMEOUT, DEFAULT_VIDEO_FETCH_TIMEOUT,
    },
    MediaFetchRetryConfig,
};
use openai_protocol::worker::MmProcessingMode;
use tracing::warn;

use crate::config::{parse_listen_ip, RouterConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SettingSource {
    Flag,
    Env,
    Default,
}

impl SettingSource {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Flag => "flag",
            Self::Env => "env",
            Self::Default => "default",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Setting<T> {
    pub value: T,
    pub source: SettingSource,
}

impl<T> Setting<T> {
    fn from_default(value: T) -> Self {
        Self {
            value,
            source: SettingSource::Default,
        }
    }
}

const ENV_PROCESSING: &str = "SMG_MM_PROCESSING";
const ENV_PIXEL_CACHE_MB: &str = "SMG_MM_PIXEL_CACHE_MB";
const ENV_PIXEL_RDMA: &str = "SMG_MM_PIXEL_RDMA";
const ENV_RDMA_LISTEN_IP: &str = "SMG_RDMA_LISTEN_IP";
const ENV_RDMA_SLOT_TTL_S: &str = "SMG_RDMA_SLOT_TTL_S";
const ENV_LOG_MM_TIMING: &str = "SMG_LOG_MM_TIMING";
/// Workers also read this opt-in through [`mm_settings`] without flags, so it isn't deprecated.
const ENV_ALLOW_PRIVATE_MEDIA_HOSTS: &str = "SMG_MM_ALLOW_PRIVATE_MEDIA_HOSTS";
/// Env-only and on by default. Operators can restore two passes without rebuilding.
const ENV_ONE_PASS_WIRE: &str = "SMG_MM_ONE_PASS_WIRE";
/// Workers can read this policy from the environment when their launcher supplies none.
const ENV_TURBOJPEG: &str = "SMG_MM_TURBOJPEG";
const ENV_FETCH_TIMEOUT_MS: &str = "SMG_MM_FETCH_TIMEOUT_MS";
const ENV_VIDEO_FETCH_TIMEOUT_MS: &str = "SMG_MM_VIDEO_FETCH_TIMEOUT_MS";
const ENV_FETCH_MAX_RETRIES: &str = "SMG_MM_FETCH_MAX_RETRIES";
const ENV_FETCH_INITIAL_BACKOFF_MS: &str = "SMG_MM_FETCH_INITIAL_BACKOFF_MS";
const ENV_FETCH_MAX_BACKOFF_MS: &str = "SMG_MM_FETCH_MAX_BACKOFF_MS";
/// Reading invalid UTF-8 for these names fails startup. See [`strict`] for parse errors.
const STRICT_ENV: [&str; 7] = [
    ENV_PROCESSING,
    ENV_TURBOJPEG,
    ENV_FETCH_TIMEOUT_MS,
    ENV_VIDEO_FETCH_TIMEOUT_MS,
    ENV_FETCH_MAX_RETRIES,
    ENV_FETCH_INITIAL_BACKOFF_MS,
    ENV_FETCH_MAX_BACKOFF_MS,
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MultimodalSettings {
    /// Where media for vLLM gRPC workers is fetched and preprocessed.
    pub processing: Setting<MmProcessingMode>,
    /// Host DRAM for router-preprocessed media in MiB (0 disables caching). Fewer images fit
    /// with one-pass wire bytes (2× neutral patch size at half precision, 4× at float32).
    pub pixel_cache_mb: Setting<usize>,
    /// Legacy RDMA pixel switch. Prefer `--multimodal-tensor-transport rdma`.
    pub pixel_rdma: Setting<bool>,
    /// Listener IP for the RDMA metadata exchange; unset keeps the inline path.
    pub rdma_listen_ip: Setting<Option<String>>,
    /// Full-TTL override for leased RDMA slots, in seconds.
    pub rdma_slot_ttl_s: Setting<Option<u64>>,
    /// Per-request multimodal timing at INFO.
    pub log_mm_timing: Setting<bool>,
    /// Flag only. The router checks client media URLs by host name, including every redirect.
    /// `None` allows any host that passes the address policy.
    pub allowed_media_domains: Setting<Option<Vec<String>>>,
    /// When off (default), reject client media URLs naming or resolving to non-public addresses
    /// (including loopback, link-local and private addresses) before connecting.
    pub allow_private_media_hosts: Setting<bool>,
    /// Write images in one pass when `ImageWireFacts::dtype` gives all candidates a common
    /// float dtype. Off forces two passes with identical bytes.
    pub one_pass_wire: Setting<bool>,
    /// If the router cannot load libjpeg-turbo, `Require` stops startup and `Prefer` warns
    /// once and uses the pure-Rust decoder.
    pub turbojpeg: Setting<TurboJpegPolicy>,
    /// Video URL fetch budget in milliseconds.
    pub video_fetch_timeout_ms: Setting<u64>,
    /// Image/audio URL fetch budget in milliseconds.
    pub fetch_timeout_ms: Setting<u64>,
    /// Maximum retries for transient media URL fetch failures (`0` disables retries).
    pub fetch_max_retries: Setting<u32>,
    /// Initial backoff delay before the first media URL fetch retry, in milliseconds.
    pub fetch_initial_backoff_ms: Setting<u64>,
    /// Maximum backoff delay between media URL fetch retries, in milliseconds.
    pub fetch_max_backoff_ms: Setting<u64>,
}

impl Default for MultimodalSettings {
    fn default() -> Self {
        Self {
            processing: Setting::from_default(MmProcessingMode::Auto),
            pixel_cache_mb: Setting::from_default(0),
            pixel_rdma: Setting::from_default(false),
            rdma_listen_ip: Setting::from_default(None),
            rdma_slot_ttl_s: Setting::from_default(None),
            log_mm_timing: Setting::from_default(false),
            allowed_media_domains: Setting::from_default(None),
            allow_private_media_hosts: Setting::from_default(false),
            one_pass_wire: Setting::from_default(true),
            turbojpeg: Setting::from_default(TurboJpegPolicy::Prefer),
            video_fetch_timeout_ms: Setting::from_default(
                DEFAULT_VIDEO_FETCH_TIMEOUT.as_millis() as u64
            ),
            fetch_timeout_ms: Setting::from_default(DEFAULT_FETCH_TIMEOUT.as_millis() as u64),
            fetch_max_retries: Setting::from_default(DEFAULT_FETCH_MAX_RETRIES),
            fetch_initial_backoff_ms: Setting::from_default(DEFAULT_FETCH_INITIAL_BACKOFF_MS),
            fetch_max_backoff_ms: Setting::from_default(DEFAULT_FETCH_MAX_BACKOFF_MS),
        }
    }
}

impl MultimodalSettings {
    /// Use the process environment. See `env_text` for invalid UTF-8.
    pub(crate) fn resolve(config: &RouterConfig) -> Result<Self> {
        Self::resolve_with(config, process_env)
    }

    /// Supply an env reader so tests can leave the process environment alone.
    /// Return `None` for unset variables and an error for refused reads. Any reader error stops
    /// startup, as does a parse error in a selected `STRICT_ENV` value.
    pub(crate) fn resolve_with(
        config: &RouterConfig,
        env: impl Fn(&str) -> Result<Option<String>>,
    ) -> Result<Self> {
        let defaults = Self::default();
        let env_nonempty = |name: &str| -> Result<Option<String>> {
            Ok(env(name)?
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty()))
        };

        let switch_setting =
            |flag_value: bool, env_name: &str, flag_name: Option<&str>| -> Result<Setting<bool>> {
                Ok(resolve(
                    flag_value.then_some(true),
                    env_nonempty(env_name)?,
                    env_name,
                    flag_name,
                    Setting::from_default(false),
                    switch,
                ))
            };

        let fetch_initial_backoff_ms = positive_ms_setting(
            config.mm_fetch_initial_backoff_ms,
            "mm_fetch_initial_backoff_ms",
            if config.mm_fetch_initial_backoff_ms.is_some() {
                None
            } else {
                env_nonempty(ENV_FETCH_INITIAL_BACKOFF_MS)?
            },
            ENV_FETCH_INITIAL_BACKOFF_MS,
            defaults.fetch_initial_backoff_ms,
        )?;
        let fetch_max_backoff_ms = positive_ms_setting(
            config.mm_fetch_max_backoff_ms,
            "mm_fetch_max_backoff_ms",
            if config.mm_fetch_max_backoff_ms.is_some() {
                None
            } else {
                env_nonempty(ENV_FETCH_MAX_BACKOFF_MS)?
            },
            ENV_FETCH_MAX_BACKOFF_MS,
            defaults.fetch_max_backoff_ms,
        )?;
        let initial_name = setting_label(
            fetch_initial_backoff_ms.source,
            "mm_fetch_initial_backoff_ms",
            ENV_FETCH_INITIAL_BACKOFF_MS,
        );
        let max_name = setting_label(
            fetch_max_backoff_ms.source,
            "mm_fetch_max_backoff_ms",
            ENV_FETCH_MAX_BACKOFF_MS,
        );
        anyhow::ensure!(
            fetch_max_backoff_ms.value >= fetch_initial_backoff_ms.value,
            "{max_name} ({}) must be >= {initial_name} ({})",
            fetch_max_backoff_ms.value,
            fetch_initial_backoff_ms.value
        );

        Ok(Self {
            processing: strict(
                config.mm_processing,
                env_nonempty(ENV_PROCESSING)?,
                ENV_PROCESSING,
                Some("--mm-processing"),
                defaults.processing,
            )?,
            pixel_cache_mb: resolve(
                config.mm_pixel_cache_mb,
                env_nonempty(ENV_PIXEL_CACHE_MB)?,
                ENV_PIXEL_CACHE_MB,
                Some("--mm-pixel-cache-mb"),
                defaults.pixel_cache_mb,
                |raw| number(raw, ENV_PIXEL_CACHE_MB, "pixel cache stays off"),
            ),
            pixel_rdma: switch_setting(
                config.mm_pixel_rdma,
                ENV_PIXEL_RDMA,
                Some("--mm-pixel-rdma"),
            )?,
            rdma_listen_ip: resolve(
                config
                    .rdma_listen_ip
                    .as_deref()
                    .map(str::trim)
                    .filter(|ip| !ip.is_empty())
                    .map(|ip| Some(ip.to_string())),
                env_nonempty(ENV_RDMA_LISTEN_IP)?,
                ENV_RDMA_LISTEN_IP,
                Some("--rdma-listen-ip"),
                defaults.rdma_listen_ip,
                |ip| listen_ip(ip, ENV_RDMA_LISTEN_IP, "the lane stays on the inline path"),
            ),
            rdma_slot_ttl_s: resolve(
                config.rdma_slot_ttl_s.map(Some),
                env_nonempty(ENV_RDMA_SLOT_TTL_S)?,
                ENV_RDMA_SLOT_TTL_S,
                Some("--rdma-slot-ttl-s"),
                defaults.rdma_slot_ttl_s,
                |raw| number(raw, ENV_RDMA_SLOT_TTL_S, "using the derived TTL").map(Some),
            ),
            log_mm_timing: switch_setting(
                config.log_mm_timing,
                ENV_LOG_MM_TIMING,
                Some("--log-mm-timing"),
            )?,
            allowed_media_domains: config
                .mm_allowed_media_domains
                .clone()
                .filter(|domains| !domains.is_empty())
                .map_or(defaults.allowed_media_domains, |domains| {
                    flag(Some(domains))
                }),
            allow_private_media_hosts: switch_setting(
                config.mm_allow_private_media_hosts,
                ENV_ALLOW_PRIVATE_MEDIA_HOSTS,
                None,
            )?,
            one_pass_wire: resolve(
                None,
                env_nonempty(ENV_ONE_PASS_WIRE)?,
                ENV_ONE_PASS_WIRE,
                None,
                defaults.one_pass_wire,
                |raw| {
                    two_way_switch_or_warn(
                        raw,
                        ENV_ONE_PASS_WIRE,
                        "the one-pass wire write stays on",
                    )
                },
            ),
            fetch_timeout_ms: positive_ms_setting(
                config.mm_fetch_timeout_ms,
                "mm_fetch_timeout_ms",
                env_nonempty(ENV_FETCH_TIMEOUT_MS)?,
                ENV_FETCH_TIMEOUT_MS,
                defaults.fetch_timeout_ms,
            )?,
            video_fetch_timeout_ms: positive_ms_setting(
                config.mm_video_fetch_timeout_ms,
                "mm_video_fetch_timeout_ms",
                env_nonempty(ENV_VIDEO_FETCH_TIMEOUT_MS)?,
                ENV_VIDEO_FETCH_TIMEOUT_MS,
                defaults.video_fetch_timeout_ms,
            )?,
            fetch_max_retries: strict(
                config.mm_fetch_max_retries,
                if config.mm_fetch_max_retries.is_some() {
                    None
                } else {
                    env_nonempty(ENV_FETCH_MAX_RETRIES)?
                },
                ENV_FETCH_MAX_RETRIES,
                None,
                defaults.fetch_max_retries,
            )?,
            fetch_initial_backoff_ms,
            fetch_max_backoff_ms,
            turbojpeg: strict(
                config.mm_turbojpeg,
                env_nonempty(ENV_TURBOJPEG)?,
                ENV_TURBOJPEG,
                None,
                defaults.turbojpeg,
            )?,
        })
    }

    pub(crate) fn media_fetch_retry_config(&self) -> MediaFetchRetryConfig {
        MediaFetchRetryConfig {
            max_retries: self.fetch_max_retries.value,
            initial_backoff_ms: self.fetch_initial_backoff_ms.value,
            max_backoff_ms: self.fetch_max_backoff_ms.value,
            ..MediaFetchRetryConfig::default()
        }
    }
}

fn setting_label<'a>(source: SettingSource, config_name: &'a str, env_name: &'a str) -> &'a str {
    if source == SettingSource::Env {
        env_name
    } else {
        config_name
    }
}

/// Resolve a positive millisecond setting without deprecating its env spelling.
fn positive_ms_setting(
    flag: Option<u64>,
    config_name: &str,
    env: Option<String>,
    name: &str,
    default: Setting<u64>,
) -> Result<Setting<u64>> {
    let setting = strict(flag, env, name, None, default)?;
    let name = setting_label(setting.source, config_name, name);
    anyhow::ensure!(setting.value > 0, "{name} must be positive");
    Ok(setting)
}

/// For processes given no policy, read `SMG_MM_TURBOJPEG` as strictly as the router.
/// Unset or blank means `prefer`. Invalid UTF-8 or a misspelt policy fails startup so a
/// mistyped `require` cannot silently select the fallback decoder.
pub(crate) fn turbojpeg_policy_from_env() -> Result<TurboJpegPolicy> {
    turbojpeg_policy(process_env(ENV_TURBOJPEG)?)
}

fn turbojpeg_policy(env_value: Option<String>) -> Result<TurboJpegPolicy> {
    let env_value = env_value
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let defaults = MultimodalSettings::default();
    Ok(strict(None, env_value, ENV_TURBOJPEG, None, defaults.turbojpeg)?.value)
}

fn process_env(name: &str) -> Result<Option<String>> {
    env_text(name, std::env::var(name))
}

/// Invalid UTF-8 is an error naming the variable for `STRICT_ENV`. For other names,
/// warn and treat it as unset. Without a flag, this keeps the default, as a parse failure does.
fn env_text(name: &str, read: Result<String, std::env::VarError>) -> Result<Option<String>> {
    match read {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(raw)) if STRICT_ENV.contains(&name) => Err(
            anyhow::anyhow!("{name} is set to a value that is not valid UTF-8 ({raw:?})"),
        ),
        Err(std::env::VarError::NotUnicode(raw)) => {
            warn!(value = ?raw, "{name} is not valid UTF-8; leaving its default");
            Ok(None)
        }
    }
}

/// Reject an invalid env value when selected. A warning is easy to miss and a default
/// could preprocess media meant for forwarding or decode pixels the operator would refuse.
fn strict<T>(
    flag_value: Option<T>,
    env_value: Option<String>,
    env_name: &str,
    flag_name: Option<&str>,
    default: Setting<T>,
) -> Result<Setting<T>>
where
    T: FromStr,
    T::Err: std::fmt::Display,
{
    Ok(match (flag_value, env_value) {
        (Some(value), _) => flag(value),
        (None, Some(raw)) => {
            let value = raw
                .parse::<T>()
                .map_err(|message| anyhow::anyhow!("{message}"))
                .context(env_name.to_string())?;
            if let Some(flag_name) = flag_name {
                deprecated(env_name, flag_name);
            }
            from_env(value)
        }
        (None, None) => default,
    })
}

/// If parsing fails, use the default. The parser decides whether to warn.
fn resolve<T>(
    flag_value: Option<T>,
    env_value: Option<String>,
    env_name: &str,
    flag_name: Option<&str>,
    default: Setting<T>,
    parse: impl FnOnce(&str) -> Option<T>,
) -> Setting<T> {
    if let Some(value) = flag_value {
        return flag(value);
    }
    match env_value.as_deref().and_then(parse) {
        Some(value) => {
            if let Some(flag_name) = flag_name {
                deprecated(env_name, flag_name);
            }
            from_env(value)
        }
        None => default,
    }
}

/// Only the on spellings of [`two_way_switch`] override the default. Ignore other
/// spellings silently so a typo in a legacy switch cannot prevent startup.
fn switch(raw: &str) -> Option<bool> {
    two_way_switch(raw).filter(|&on| on)
}

fn two_way_switch(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Warn on unknown spellings because leaving a default-on switch enabled can defeat a rollback.
fn two_way_switch_or_warn(raw: &str, env_name: &str, consequence: &str) -> Option<bool> {
    let parsed = two_way_switch(raw);
    if parsed.is_none() {
        warn!(value = %raw, "{env_name} is not an on/off spelling; {consequence}");
    }
    parsed
}

fn number<N: FromStr>(raw: &str, env_name: &str, consequence: &str) -> Option<N> {
    let parsed = raw.parse::<N>().ok();
    if parsed.is_none() {
        warn!(value = %raw, "{env_name} is not a number; {consequence}");
    }
    parsed
}

/// Use the flag validator's `parse_listen_ip` rule for the env address too.
fn listen_ip(raw: &str, env_name: &str, consequence: &str) -> Option<Option<String>> {
    match parse_listen_ip(raw) {
        Ok(_) => Some(Some(raw.to_string())),
        Err(_) => {
            warn!(value = %raw, "{env_name} is not an IP address; {consequence}");
            None
        }
    }
}

fn deprecated(env_name: &str, flag_name: &str) {
    warn!(
        "{env_name} is deprecated in favour of {flag_name}; env support ends in the next minor \
         release"
    );
}

fn flag<T>(value: T) -> Setting<T> {
    Setting {
        value,
        source: SettingSource::Flag,
    }
}

fn from_env<T>(value: T) -> Setting<T> {
    Setting {
        value,
        source: SettingSource::Env,
    }
}

static SETTINGS: OnceLock<MultimodalSettings> = OnceLock::new();

/// Seed the process-wide settings from the resolved router config. Call once
/// at startup before serving; idempotent (first call wins).
pub(crate) fn init_mm_settings(settings: MultimodalSettings) {
    let _ = SETTINGS.set(settings);
}

/// Without [`init_mm_settings`] (tests or embedded use), resolve lazily from env and defaults.
/// See `resolve_unseeded_with` for how invalid settings fall back.
pub(crate) fn mm_settings() -> &'static MultimodalSettings {
    SETTINGS.get_or_init(|| resolve_unseeded_with(process_env))
}

/// Embedded use has no startup error boundary. Retry without strict settings that fail
/// in isolation so other env values can survive.
fn resolve_unseeded_with(env: impl Fn(&str) -> Result<Option<String>>) -> MultimodalSettings {
    let config = RouterConfig::default();
    MultimodalSettings::resolve_with(&config, &env).unwrap_or_else(|error| {
        warn!(error = %error, "unreadable multimodal env setting; using its default");
        let invalid: Vec<_> = STRICT_ENV
            .into_iter()
            .filter(|key| {
                MultimodalSettings::resolve_with(&config, |name| {
                    if name == *key {
                        env(name)
                    } else {
                        Ok(None)
                    }
                })
                .is_err()
            })
            .collect();
        MultimodalSettings::resolve_with(&config, |name| {
            if invalid.contains(&name) {
                Ok(None)
            } else {
                env(name)
            }
        })
        .or_else(|_| {
            // Individually valid bounds can violate `max >= initial` together. Retry without
            // both to preserve unrelated settings such as `allow_private_media_hosts`.
            MultimodalSettings::resolve_with(&config, |name| {
                if invalid.contains(&name)
                    || matches!(
                        name,
                        ENV_FETCH_INITIAL_BACKOFF_MS | ENV_FETCH_MAX_BACKOFF_MS
                    )
                {
                    Ok(None)
                } else {
                    env(name)
                }
            })
        })
        .unwrap_or_default()
    })
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/settings/tests.rs"]
mod tests;
