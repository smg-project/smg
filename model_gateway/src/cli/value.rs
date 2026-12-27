//! The API-key parsers name only the shape in a refusal: their value is the credential.

use openai_protocol::worker::{MmProcessingMode, TransportMode};
use smg_auth::Role;
use smg_service_discovery::ModelIdSource;

use crate::config::{
    AccessLogField, ConfigError, ConfigResult, PowerOfTwoLoadMetric, TurboJpegPolicy,
};

pub(crate) fn parse_transport_mode(value: &str) -> Result<TransportMode, String> {
    TransportMode::parse(value)
        .ok_or_else(|| format!("invalid value '{value}'; expected inline, shm, auto, or rdma"))
}

pub(crate) fn parse_power_of_two_load_metric(value: &str) -> Result<PowerOfTwoLoadMetric, String> {
    PowerOfTwoLoadMetric::parse(value).ok_or_else(|| {
        format!(
            "invalid value '{value}'; expected expected_wait, requests, least_requests, \
             or resident_tokens:<request_tokens>"
        )
    })
}

pub(crate) fn parse_access_log_field(value: &str) -> Result<AccessLogField, String> {
    value.parse()
}

pub(crate) fn parse_mm_processing(value: &str) -> Result<MmProcessingMode, String> {
    MmProcessingMode::parse(value)
        .ok_or_else(|| format!("invalid value '{value}'; expected auto, router, or worker"))
}

pub(crate) fn parse_mm_turbojpeg(value: &str) -> Result<TurboJpegPolicy, String> {
    TurboJpegPolicy::parse(value)
        .ok_or_else(|| format!("invalid value '{value}'; expected prefer or require"))
}

pub(crate) fn parse_positive_usize(value: &str) -> Result<usize, String> {
    match value.parse::<usize>() {
        Ok(n) if n >= 1 => Ok(n),
        Ok(_) => Err(format!("invalid value '{value}'; expected a count >= 1")),
        Err(err) => Err(format!("invalid value '{value}': {err}")),
    }
}

fn parse_usize_in_range(value: &str, max: usize) -> Result<usize, String> {
    match value.parse::<usize>() {
        Ok(n) if (1..=max).contains(&n) => Ok(n),
        Ok(n) => Err(format!("invalid value '{n}'; expected 1..={max}")),
        Err(err) => Err(format!("invalid value '{value}': {err}")),
    }
}

/// Parse a ratio in `(0.0, 1.0]`. Zero is excluded because a `>=` threshold of
/// 0.0 would mark every worker overloaded unconditionally.
pub(crate) fn parse_unit_fraction(value: &str) -> Result<f64, String> {
    match value.parse::<f64>() {
        Ok(v) if v > 0.0 && v <= 1.0 => Ok(v),
        Ok(_) => Err(format!(
            "invalid value '{value}'; expected a fraction in (0.0, 1.0]"
        )),
        Err(err) => Err(format!("invalid value '{value}': {err}")),
    }
}

pub(crate) fn parse_job_queue_capacity(value: &str) -> Result<usize, String> {
    parse_usize_in_range(value, 1_000_000)
}

pub(crate) fn parse_job_queue_concurrency(value: &str) -> Result<usize, String> {
    parse_usize_in_range(value, 100_000)
}

pub(crate) fn parse_model_id_from(s: &str) -> Result<String, String> {
    ModelIdSource::parse(s)?;
    Ok(s.to_string())
}

pub(crate) fn parse_routing_key_header(s: &str) -> Result<String, String> {
    http::header::HeaderName::try_from(s)
        .map(|name| name.as_str().to_string())
        .map_err(|e| format!("Invalid header name '{s}': {e}"))
}

pub(crate) fn parse_model_alias(s: &str) -> Result<String, String> {
    let Some((alias, canonical)) = s.split_once('=') else {
        return Err(format!(
            "Invalid model-alias value '{s}'. Expected: <alias>=<canonical>"
        ));
    };
    if alias.is_empty() || canonical.is_empty() {
        return Err(format!(
            "Invalid model-alias value '{s}'. Alias and canonical model ID must be non-empty"
        ));
    }
    if alias == canonical {
        return Err(format!(
            "Invalid model-alias value '{s}'. Alias must differ from the canonical model ID"
        ));
    }
    Ok(s.to_string())
}

/// A malformed entry is an error, never dropped: an empty map grants the gateway's admin role to
/// any token whose roles claim says `admin`.
pub(crate) fn parse_role_mapping(mapping: &str) -> ConfigResult<(String, Role)> {
    let parts: Vec<&str> = mapping.splitn(2, '=').collect();
    if parts.len() != 2 {
        return Err(ConfigError::InvalidValue {
            field: "jwt-role-mapping".to_string(),
            value: mapping.to_string(),
            reason: "expected 'idp_role=gateway_role'".to_string(),
        });
    }
    let idp_role = parts[0].to_string();
    let gateway_role = match parts[1].to_lowercase().as_str() {
        "admin" => Role::Admin,
        "user" => Role::User,
        _ => {
            return Err(ConfigError::InvalidValue {
                field: "jwt-role-mapping".to_string(),
                value: mapping.to_string(),
                reason: "the gateway role must be 'admin' or 'user'".to_string(),
            });
        }
    };
    Ok((idp_role, gateway_role))
}
