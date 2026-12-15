//! CLI startup and key reload share the same file parsing rules.

use std::path::Path;

use smg_auth::{ApiKeyEntry, Role};

use super::{ConfigError, ConfigResult, TenantApiKeyEntry};

#[derive(Debug, Clone, Copy)]
pub struct SecretFile {
    pub what: &'static str,
    /// The `ConfigError` field a bad file is reported under.
    pub field: &'static str,
    /// Expected entry format for errors, empty for single values.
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

    /// Trim surrounding whitespace, including the newline editors often append. Require one
    /// nonempty line to catch a misplaced key list or concatenated secrets.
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

    /// Read one entry per line with [`entries_of`]. Reject files with no entries because an
    /// empty key list would leave guarded routes open.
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

/// A language binding can build its own entry with the key as supplied.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ControlPlaneApiKeyParts<'a> {
    pub id: &'a str,
    pub name: &'a str,
    pub key: &'a str,
    pub role: Role,
}

/// Redact the key in logs and assertion failures.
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

/// Reject malformed `id:name:role:key` entries without echoing them, as they contain the key.
/// Dropping a key could leave the control plane open or lock out an operator.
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

/// [`ApiKeyEntry`] stores only the hash of the key parsed by [`control_plane_api_key_parts`].
pub fn parse_control_plane_api_key(key_str: &str) -> ConfigResult<ApiKeyEntry> {
    let parts = control_plane_api_key_parts(key_str)?;
    Ok(ApiKeyEntry::new(
        parts.id, parts.name, parts.key, parts.role,
    ))
}

/// Check only the `:` in `tenant_id:key`. Reject a missing separator without echoing possible
/// plaintext credentials. Dropping entries could disable auth entirely with an empty `AuthConfig`.
/// At startup and reload, `ConfigValidator::tenant_credentials` checks the whole set for empty
/// fields and duplicate keys, including entries from config files and language bindings.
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
