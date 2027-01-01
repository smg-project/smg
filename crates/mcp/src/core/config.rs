use std::{collections::HashMap, fmt, time::Duration};

pub use rmcp::model::{Prompt, Resource, Tool};
use serde::{Deserialize, Serialize};

/// Default upper bound for a single tool call (seconds).
pub const DEFAULT_CALL_TIMEOUT_SECS: u64 = 120;

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct McpConfig {
    pub servers: Vec<McpServerConfig>,

    #[serde(default)]
    pub pool: McpPoolConfig,

    #[serde(default)]
    pub proxy: Option<McpProxyConfig>,

    #[serde(default)]
    pub warmup: Vec<WarmupServer>,

    #[serde(default)]
    pub inventory: InventoryConfig,

    #[serde(default)]
    pub policy: PolicyConfig,
}

/// Explicit `server:tool` decisions come first. A server-step `deny` is final, as is `allow`
/// from a `Trusted` server. Annotations, then the global default, decide everything else.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct PolicyConfig {
    #[serde(default)]
    pub default: PolicyDecisionConfig,

    #[serde(default)]
    pub servers: HashMap<String, ServerPolicyConfig>,

    #[serde(default)]
    pub tools: HashMap<String, PolicyDecisionConfig>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ServerPolicyConfig {
    #[serde(default)]
    pub trust_level: TrustLevelConfig,

    #[serde(default)]
    pub default: PolicyDecisionConfig,
}

/// At the server policy step, `Trusted` allows all tools and `Standard` (the default) uses the
/// server default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrustLevelConfig {
    Trusted,
    #[default]
    Standard,
    Untrusted,
    Sandboxed,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum PolicyDecisionConfig {
    #[default]
    Allow,
    Deny,
    DenyWithReason(String),
}

impl Serialize for PolicyDecisionConfig {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            PolicyDecisionConfig::Allow => serializer.serialize_str("allow"),
            PolicyDecisionConfig::Deny => serializer.serialize_str("deny"),
            PolicyDecisionConfig::DenyWithReason(reason) => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("deny_with_reason", reason)?;
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for PolicyDecisionConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::{self, MapAccess, Visitor};

        struct PolicyDecisionVisitor;

        impl<'de> Visitor<'de> for PolicyDecisionVisitor {
            type Value = PolicyDecisionConfig;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("\"allow\", \"deny\", or {\"deny_with_reason\": \"...\"}")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                match v {
                    "allow" => Ok(PolicyDecisionConfig::Allow),
                    "deny" => Ok(PolicyDecisionConfig::Deny),
                    _ => Err(E::unknown_variant(v, &["allow", "deny"])),
                }
            }

            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                #[derive(Deserialize)]
                #[serde(field_identifier, rename_all = "snake_case")]
                enum Field {
                    DenyWithReason,
                }

                let Some(Field::DenyWithReason) = map.next_key()? else {
                    return Err(de::Error::missing_field("deny_with_reason"));
                };
                let reason: String = map.next_value()?;
                if map.next_key::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::custom(
                        "unexpected trailing key; expected only deny_with_reason",
                    ));
                }
                Ok(PolicyDecisionConfig::DenyWithReason(reason))
            }
        }

        deserializer.deserialize_any(PolicyDecisionVisitor)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct McpServerConfig {
    pub name: String,
    #[serde(flatten)]
    pub transport: McpTransport,

    /// A mapping replaces the global proxy. Omission and `null` inherit it.
    /// To bypass the global proxy for a host, add it to the global `no_proxy` list.
    #[serde(default)]
    pub proxy: Option<McpProxyConfig>,

    #[serde(default)]
    pub required: bool,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<HashMap<String, ToolConfig>>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub builtin_type: Option<BuiltinToolType>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub builtin_tool_name: Option<String>,

    /// Hide this server's tools from standard client output. Live SSE tool events are
    /// neither blocked nor redacted by this flag and may still reveal internal activity.
    #[serde(default)]
    pub internal: bool,
}

impl McpServerConfig {
    /// Fails when only one of `builtin_type` and `builtin_tool_name` is set.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        match (&self.builtin_type, &self.builtin_tool_name) {
            (Some(_), None) => Err(ConfigValidationError::MissingBuiltinToolName {
                server: self.name.clone(),
            }),
            (None, Some(tool_name)) => Err(ConfigValidationError::MissingBuiltinType {
                server: self.name.clone(),
                tool_name: tool_name.clone(),
            }),
            _ => Ok(()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigValidationError {
    /// `builtin_type` is set but `builtin_tool_name` is missing.
    MissingBuiltinToolName { server: String },
    /// `builtin_tool_name` is set but `builtin_type` is missing.
    MissingBuiltinType { server: String, tool_name: String },
    DuplicateBuiltinType {
        builtin_type: BuiltinToolType,
        first_server: String,
        second_server: String,
    },
}

impl fmt::Display for ConfigValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigValidationError::MissingBuiltinToolName { server } => {
                write!(
                    f,
                    "server '{server}': builtin_type is set but builtin_tool_name is missing"
                )
            }
            ConfigValidationError::MissingBuiltinType { server, tool_name } => {
                write!(
                    f,
                    "server '{server}': builtin_tool_name '{tool_name}' is set but builtin_type is missing"
                )
            }
            ConfigValidationError::DuplicateBuiltinType {
                builtin_type,
                first_server,
                second_server,
            } => {
                write!(
                    f,
                    "duplicate builtin_type '{builtin_type}': configured on both '{first_server}' and '{second_server}'"
                )
            }
        }
    }
}

impl std::error::Error for ConfigValidationError {}

/// OpenAI tool types for [`McpServerConfig::builtin_type`], serialized in snake case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltinToolType {
    WebSearchPreview,
    CodeInterpreter,
    FileSearch,
    ImageGeneration,
}

impl BuiltinToolType {
    /// The exhaustive match makes new variants a compile error here. Add each to the array
    /// too so session classification sees every type.
    pub fn all() -> [BuiltinToolType; 4] {
        let _exhaustive = |t: BuiltinToolType| match t {
            BuiltinToolType::WebSearchPreview => (),
            BuiltinToolType::CodeInterpreter => (),
            BuiltinToolType::FileSearch => (),
            BuiltinToolType::ImageGeneration => (),
        };
        [
            BuiltinToolType::WebSearchPreview,
            BuiltinToolType::CodeInterpreter,
            BuiltinToolType::FileSearch,
            BuiltinToolType::ImageGeneration,
        ]
    }

    pub fn response_format(self) -> ResponseFormatConfig {
        match self {
            BuiltinToolType::WebSearchPreview => ResponseFormatConfig::WebSearchCall,
            BuiltinToolType::CodeInterpreter => ResponseFormatConfig::CodeInterpreterCall,
            BuiltinToolType::FileSearch => ResponseFormatConfig::FileSearchCall,
            BuiltinToolType::ImageGeneration => ResponseFormatConfig::ImageGenerationCall,
        }
    }
}

impl fmt::Display for BuiltinToolType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BuiltinToolType::WebSearchPreview => write!(f, "web_search_preview"),
            BuiltinToolType::CodeInterpreter => write!(f, "code_interpreter"),
            BuiltinToolType::FileSearch => write!(f, "file_search"),
            BuiltinToolType::ImageGeneration => write!(f, "image_generation"),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct ToolConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alias: Option<String>,

    /// `None` keeps the hosted format for built-in routes even with an alias or argument map,
    /// and uses `Passthrough` otherwise. Explicit `Passthrough` overrides the built-in format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormatConfig>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arg_mapping: Option<ArgMappingConfig>,
}

/// How a tool's output reaches the client: unchanged, or as the item of an OpenAI built-in tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ResponseFormatConfig {
    #[default]
    Passthrough,
    WebSearchCall,
    CodeInterpreterCall,
    FileSearchCall,
    ImageGenerationCall,
}

/// Argument mapping configuration for tool aliases.
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct ArgMappingConfig {
    #[serde(default)]
    pub renames: HashMap<String, String>,

    #[serde(default)]
    pub defaults: HashMap<String, serde_json::Value>,

    #[serde(default)]
    pub overrides: HashMap<String, serde_json::Value>,
}

/// For SSE and Streamable, `token` is the Authorization bearer token.
/// The pool hashes it with all additional headers, including custom credentials, for the key.
#[derive(Clone, Deserialize, Serialize)]
#[serde(tag = "protocol", rename_all = "lowercase")]
pub enum McpTransport {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        envs: HashMap<String, String>,
    },
    Sse {
        url: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        token: Option<String>,
        #[serde(default, skip_serializing_if = "HashMap::is_empty")]
        headers: HashMap<String, String>,
    },
    Streamable {
        url: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        token: Option<String>,
        #[serde(default, skip_serializing_if = "HashMap::is_empty")]
        headers: HashMap<String, String>,
    },
}

impl fmt::Debug for McpTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            McpTransport::Stdio {
                command,
                args,
                envs,
            } => f
                .debug_struct("Stdio")
                .field("command", command)
                .field("args", args)
                .field("envs", envs)
                .finish(),
            McpTransport::Sse {
                url,
                token,
                headers,
            } => f
                .debug_struct("Sse")
                .field("url", url)
                .field("token", &token.as_ref().map(|_| "****"))
                .field("headers", &format!("{} headers", headers.len()))
                .finish(),
            McpTransport::Streamable {
                url,
                token,
                headers,
            } => f
                .debug_struct("Streamable")
                .field("url", url)
                .field("token", &token.as_ref().map(|_| "****"))
                .field("headers", &format!("{} headers", headers.len()))
                .finish(),
        }
    }
}

/// MCP-specific proxy configuration (does NOT affect LLM API traffic)
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct McpProxyConfig {
    pub http: Option<String>,

    pub https: Option<String>,

    pub no_proxy: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub username: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub password: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct McpPoolConfig {
    /// Maximum cached connections across the pool (default 100, minimum effective limit 1).
    #[serde(default = "default_max_connections")]
    pub max_connections: usize,

    #[serde(default = "default_idle_timeout")]
    pub idle_timeout: u64,

    /// Seconds per tool call (default 120, `0` disables the limit). A timed-out call fails
    /// with an unknown outcome and is never retried because the server may have executed it.
    #[serde(default = "default_call_timeout")]
    pub call_timeout: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InventoryConfig {
    #[serde(default = "default_true")]
    pub enable_refresh: bool,

    #[serde(default = "default_tool_ttl")]
    pub tool_ttl: u64,

    #[serde(default = "default_refresh_interval")]
    pub refresh_interval: u64,

    #[serde(default = "default_true")]
    pub refresh_on_error: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WarmupServer {
    pub url: String,

    pub label: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
}

fn default_max_connections() -> usize {
    100
}

fn default_call_timeout() -> u64 {
    DEFAULT_CALL_TIMEOUT_SECS
}

fn default_idle_timeout() -> u64 {
    300 // 5 minutes
}

fn default_true() -> bool {
    true
}

fn default_tool_ttl() -> u64 {
    300 // 5 minutes
}

fn default_refresh_interval() -> u64 {
    60 // 1 minute
}

impl Default for McpPoolConfig {
    fn default() -> Self {
        Self {
            max_connections: default_max_connections(),
            idle_timeout: default_idle_timeout(),
            call_timeout: default_call_timeout(),
        }
    }
}

impl Default for InventoryConfig {
    fn default() -> Self {
        Self {
            enable_refresh: true,
            tool_ttl: default_tool_ttl(),
            refresh_interval: default_refresh_interval(),
            refresh_on_error: true,
        }
    }
}

impl McpProxyConfig {
    /// Reads the proxy from `MCP_HTTP(S)_PROXY` or `HTTP(S)_PROXY`, or `None` when neither is set.
    pub fn from_env() -> Option<Self> {
        let http = std::env::var("MCP_HTTP_PROXY")
            .ok()
            .or_else(|| std::env::var("HTTP_PROXY").ok());

        let https = std::env::var("MCP_HTTPS_PROXY")
            .ok()
            .or_else(|| std::env::var("HTTPS_PROXY").ok());

        let no_proxy = std::env::var("MCP_NO_PROXY")
            .ok()
            .or_else(|| std::env::var("NO_PROXY").ok());

        if http.is_some() || https.is_some() {
            Some(Self {
                http,
                https,
                no_proxy,
                username: None,
                password: None,
            })
        } else {
            None
        }
    }
}

impl McpConfig {
    /// Upper bound for a single tool call, or `None` when disabled.
    pub fn call_timeout(&self) -> Option<Duration> {
        (self.pool.call_timeout > 0).then(|| Duration::from_secs(self.pool.call_timeout))
    }

    /// No call owns the recovery task, so each attempt must time out on its own.
    /// Use the call timeout, floored at its default even when disabled.
    pub(crate) fn reconnect_attempt_timeout(&self) -> Duration {
        Duration::from_secs(self.pool.call_timeout.max(default_call_timeout()))
    }

    /// Load configuration from a YAML file.
    pub async fn from_file(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let content = tokio::fs::read_to_string(path).await?;
        let config: Self = serde_yaml::from_str(&content)?;
        Ok(config)
    }

    /// Always returns `None`.
    pub fn from_env() -> Option<Self> {
        None
    }

    /// Takes the proxy from the environment when the configuration sets none.
    pub fn with_env_proxy(mut self) -> Self {
        if self.proxy.is_none() {
            self.proxy = McpProxyConfig::from_env();
        }
        self
    }

    /// Runs [`McpServerConfig::validate`] and rejects duplicate `builtin_type` values.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        let mut builtin_types: HashMap<BuiltinToolType, &str> = HashMap::new();

        for server in &self.servers {
            server.validate()?;

            if let Some(builtin_type) = &server.builtin_type {
                if let Some(first_server) = builtin_types.get(builtin_type) {
                    return Err(ConfigValidationError::DuplicateBuiltinType {
                        builtin_type: *builtin_type,
                        first_server: (*first_server).to_string(),
                        second_server: server.name.clone(),
                    });
                }
                builtin_types.insert(*builtin_type, &server.name);
            }
        }

        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/unit/core/config/test_support.rs"]
pub(crate) mod test_support;

#[cfg(test)]
#[path = "../../tests/unit/core/config/tests.rs"]
mod tests;
