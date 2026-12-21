use std::path::Path;

use smg_auth::{ApiKeyEntry, Role};

use super::{ConfigError, ConfigResult, TenantApiKeyEntry};

#[derive(Debug, Clone, Copy)]
pub struct SecretFile {
    pub what: &'static str,
    pub field: &'static str,
    pub entry: &'static str,
}

pub const API_KEY_FILE: SecretFile = SecretFile {
    what: "the shared API key",
    field: "api-key-file",
    entry: "",
};

pub const TENANT_API_KEYS_FILE: SecretFile = SecretFile {
    what: "the tenant API keys",
    field: "tenant-api-keys-file",
    entry: "tenant_id:key",
};

pub const CONTROL_PLANE_API_KEYS_FILE: SecretFile = SecretFile {
    what: "the control-plane API keys",
    field: "control-plane-api-keys-file",
    entry: "id:name:role:key",
};

impl SecretFile {
    /// Keep file contents out of `reason`. The error identifies the file by path.
    pub fn bad_file(&self, path: &Path, reason: &str) -> ConfigError {
        ConfigError::InvalidValue {
            field: self.field.to_string(),
            value: path.display().to_string(),
            reason: reason.to_string(),
        }
    }

    fn read(&self, path: &Path) -> ConfigResult<String> {
        std::fs::read_to_string(path)
            .map_err(|e| self.bad_file(path, &format!("the file cannot be read: {e}")))
    }

    /// The file's value with surrounding whitespace trimmed; an error when it is empty or holds
    /// more than one line.
    pub fn value(&self, path: &Path) -> ConfigResult<String> {
        let content = self.read(path)?;
        let value = content.trim();
        if value.is_empty() {
            return Err(self.bad_file(path, "the file is empty"));
        }
        if value.lines().count() > 1 {
            return Err(self.bad_file(
                path,
                "the file holds more than one line; it must hold the value alone",
            ));
        }
        Ok(value.to_string())
    }

    /// Reject files with no entries because an empty key list would leave guarded routes open.
    pub fn entries(&self, path: &Path) -> ConfigResult<Vec<String>> {
        let content = self.read(path)?;
        let entries = entries_of(&content, &['\n']);
        if entries.is_empty() {
            return Err(self.bad_file(
                path,
                &format!(
                    "the file holds no entry; one {} per line, blank and # lines skipped",
                    self.entry
                ),
            ));
        }
        Ok(entries)
    }
}

/// Split on the given separators, trim entries and skip empty entries and those starting with `#`.
pub fn entries_of(text: &str, separators: &[char]) -> Vec<String> {
    text.split(separators)
        .map(str::trim)
        .filter(|entry| !entry.is_empty() && !entry.starts_with('#'))
        .map(str::to_string)
        .collect()
}

/// The fields of an `id:name:role:key` control-plane key entry, for a language binding that builds
/// its own entry.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ControlPlaneApiKeyParts<'a> {
    pub id: &'a str,
    pub name: &'a str,
    pub key: &'a str,
    pub role: Role,
}

impl std::fmt::Debug for ControlPlaneApiKeyParts<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ControlPlaneApiKeyParts")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("key", &"<redacted>")
            .field("role", &self.role)
            .finish()
    }
}

/// Reject malformed entries without echoing them, as they contain the key.
pub fn control_plane_api_key_parts(key_str: &str) -> ConfigResult<ControlPlaneApiKeyParts<'_>> {
    let parts: Vec<&str> = key_str.splitn(4, ':').collect();
    if parts.len() != 4 {
        return Err(ConfigError::InvalidValue {
            field: "control-plane-api-keys".to_string(),
            value: "<redacted>".to_string(),
            reason: "expected 'id:name:role:key'".to_string(),
        });
    }
    let role = match parts[2].to_lowercase().as_str() {
        "admin" => Role::Admin,
        "user" => Role::User,
        // The field is not named either: with the fields out of order it is the credential.
        _ => {
            return Err(ConfigError::InvalidValue {
                field: "control-plane-api-keys".to_string(),
                value: "<redacted>".to_string(),
                reason: "the role must be 'admin' or 'user'".to_string(),
            });
        }
    };
    Ok(ControlPlaneApiKeyParts {
        id: parts[0],
        name: parts[1],
        key: parts[3],
        role,
    })
}

/// Parses an `id:name:role:key` entry into an [`ApiKeyEntry`], which keeps only the key's hash.
pub fn parse_control_plane_api_key(key_str: &str) -> ConfigResult<ApiKeyEntry> {
    let parts = control_plane_api_key_parts(key_str)?;
    Ok(ApiKeyEntry::new(
        parts.id, parts.name, parts.key, parts.role,
    ))
}

/// Checks only the `:`; `ConfigValidator::tenant_credentials` checks the whole set for empty fields
/// and duplicate keys.
pub fn parse_tenant_api_key(key_str: &str) -> ConfigResult<TenantApiKeyEntry> {
    let Some((tenant_id, key)) = key_str.split_once(':') else {
        return Err(ConfigError::InvalidValue {
            field: "tenant-api-key".to_string(),
            value: "<redacted>".to_string(),
            reason: "expected 'tenant_id:key' (missing ':' separator)".to_string(),
        });
    };

    Ok(TenantApiKeyEntry {
        tenant_id: tenant_id.trim().to_string(),
        key: key.trim().to_string(),
    })
}

#[cfg(test)]
#[path = "../../tests/unit/config/secrets/tests.rs"]
mod tests;
