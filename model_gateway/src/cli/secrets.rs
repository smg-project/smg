//! Resolve serving, tenant and control-plane keys and store URLs from flags, environment or files.

use std::path::{Path, PathBuf};

use crate::{
    config::{
        secrets::{
            entries_of, SecretFile, API_KEY_FILE, CONTROL_PLANE_API_KEYS_FILE, TENANT_API_KEYS_FILE,
        },
        ConfigError, ConfigResult,
    },
    server::posture::SecretSource,
};

/// Flags take precedence over their environment variables for both values and file paths.
/// Reject a value or list alongside a file. Ranking them could silently select a stale secret.
/// Errors may name sources and paths, never secret values.
pub(crate) struct SecretSetting {
    rules: SecretFile,
    flag: &'static str,
    env: &'static str,
    file_flag: &'static str,
    file_env: &'static str,
}

pub(crate) const API_KEY_SETTING: SecretSetting = SecretSetting {
    rules: API_KEY_FILE,
    flag: "--api-key",
    env: "SMG_API_KEY",
    file_flag: "--api-key-file",
    file_env: "SMG_API_KEY_FILE",
};

pub(crate) const TENANT_API_KEYS_SETTING: SecretSetting = SecretSetting {
    rules: TENANT_API_KEYS_FILE,
    flag: "--tenant-api-key",
    env: "SMG_TENANT_API_KEYS",
    file_flag: "--tenant-api-keys-file",
    file_env: "SMG_TENANT_API_KEYS_FILE",
};

pub(crate) const CONTROL_PLANE_API_KEYS_SETTING: SecretSetting = SecretSetting {
    rules: CONTROL_PLANE_API_KEYS_FILE,
    flag: "--control-plane-api-keys",
    env: "CONTROL_PLANE_API_KEYS",
    file_flag: "--control-plane-api-keys-file",
    file_env: "CONTROL_PLANE_API_KEYS_FILE",
};

pub(crate) const POSTGRES_DB_URL_SETTING: SecretSetting = SecretSetting {
    rules: SecretFile {
        what: "the PostgreSQL connection URL",
        field: "postgres-db-url-file",
        entry: "",
    },
    flag: "--postgres-db-url",
    env: "SMG_POSTGRES_DB_URL",
    file_flag: "--postgres-db-url-file",
    file_env: "SMG_POSTGRES_DB_URL_FILE",
};

pub(crate) const REDIS_URL_SETTING: SecretSetting = SecretSetting {
    rules: SecretFile {
        what: "the Redis connection URL",
        field: "redis-url-file",
        entry: "",
    },
    flag: "--redis-url",
    env: "SMG_REDIS_URL",
    file_flag: "--redis-url-file",
    file_env: "SMG_REDIS_URL_FILE",
};

/// Return `None` only for an unset variable. Reject non-UTF-8 values by variable name.
/// Tests supply a lookup to avoid changing the process environment.
pub(crate) type EnvLookup<'a> = &'a dyn Fn(&str) -> ConfigResult<Option<String>>;

pub(crate) fn process_env(name: &str) -> ConfigResult<Option<String>> {
    env_value(name, std::env::var_os(name))
}

pub(crate) fn env_value(
    name: &str,
    raw: Option<std::ffi::OsString>,
) -> ConfigResult<Option<String>> {
    raw.map(|value| {
        value.into_string().map_err(|_| ConfigError::InvalidValue {
            field: name.to_string(),
            value: "<not UTF-8>".to_string(),
            reason: "set, but its value is not UTF-8".to_string(),
        })
    })
    .transpose()
}

impl SecretSetting {
    pub(crate) fn file(
        &self,
        flag_value: Option<&Path>,
        env: EnvLookup<'_>,
    ) -> ConfigResult<Option<PathBuf>> {
        Ok(match flag_value {
            Some(path) => Some(path.to_path_buf()),
            None => env(self.file_env)?.map(PathBuf::from),
        })
    }

    fn given_twice(&self) -> ConfigError {
        ConfigError::IncompatibleConfig {
            reason: format!(
                "{} is given twice, by {} (or {}) and by {} (or {}); give one source",
                self.rules.what, self.flag, self.env, self.file_flag, self.file_env
            ),
        }
    }

    /// Trim environment values and read files with [`SecretFile::value`]. Without a file,
    /// empty flag or environment values pass through for rejection during validation.
    pub(crate) fn resolve_value(
        &self,
        flag_value: Option<&str>,
        file_flag_value: Option<&Path>,
        env: EnvLookup<'_>,
    ) -> ConfigResult<Option<(String, SecretSource)>> {
        let value = match flag_value {
            Some(value) => Some((value.to_string(), SecretSource::Flag)),
            None => {
                env(self.env)?.map(|value| (value.trim().to_string(), SecretSource::Environment))
            }
        };
        match (value, self.file(file_flag_value, env)?) {
            (Some(_), Some(_)) => Err(self.given_twice()),
            (Some(value), None) => Ok(Some(value)),
            (None, None) => Ok(None),
            (None, Some(path)) => Ok(Some((self.rules.value(&path)?, SecretSource::File))),
        }
    }

    /// Use repeated flags as given. For environment values, split on commas and newlines
    /// with [`entries_of`] and reject empty lists for the same reason as [`SecretFile::entries`].
    pub(crate) fn resolve_entries(
        &self,
        flag_values: &[String],
        file_flag_value: Option<&Path>,
        env: EnvLookup<'_>,
    ) -> ConfigResult<Option<(Vec<String>, SecretSource)>> {
        let value = if flag_values.is_empty() {
            match env(self.env)? {
                Some(text) => {
                    let entries = entries_of(&text, &[',', '\n']);
                    if entries.is_empty() {
                        return Err(ConfigError::InvalidValue {
                            field: self.env.to_string(),
                            value: "<empty>".to_string(),
                            reason: format!(
                                "set but holds no entry; {} are {} entries separated by ',' or a newline",
                                self.rules.what, self.rules.entry
                            ),
                        });
                    }
                    Some((entries, SecretSource::Environment))
                }
                None => None,
            }
        } else {
            Some((flag_values.to_vec(), SecretSource::Flag))
        };
        match (value, self.file(file_flag_value, env)?) {
            (Some(_), Some(_)) => Err(self.given_twice()),
            (Some(value), None) => Ok(Some(value)),
            (None, None) => Ok(None),
            (None, Some(path)) => Ok(Some((self.rules.entries(&path)?, SecretSource::File))),
        }
    }
}
