use std::{fmt, sync::Arc, time::Duration};

use serde::{Deserialize, Serialize};
use tokio::time::Instant;

use crate::{annotations::ToolAnnotations, core::config::Tool, tenant::TenantId};

/// Category of a tool for filtering and visibility control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ToolCategory {
    #[default]
    Static,
    Alias,
    Dynamic,
    Custom,
    Builtin,
}

/// Synthetic `server_key` used by alias entries.
pub const ALIAS_SERVER_KEY: &str = "alias";

/// Unique tool identifier: `server_key:tool_name`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct QualifiedToolName {
    server_key: Arc<str>,
    tool_name: Arc<str>,
}

impl QualifiedToolName {
    pub fn new(server_key: impl AsRef<str>, tool_name: impl AsRef<str>) -> Self {
        Self {
            server_key: Arc::from(server_key.as_ref()),
            tool_name: Arc::from(tool_name.as_ref()),
        }
    }

    /// Parses `server:tool` at the first colon, or `None` when there is no colon.
    pub fn parse(s: &str) -> Option<Self> {
        let (server, tool) = s.split_once(':')?;
        Some(Self::new(server, tool))
    }

    pub fn server_key(&self) -> &str {
        &self.server_key
    }

    pub fn tool_name(&self) -> &str {
        &self.tool_name
    }
}

impl fmt::Display for QualifiedToolName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.server_key, self.tool_name)
    }
}

impl Serialize for QualifiedToolName {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for QualifiedToolName {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct QualifiedToolNameVisitor;
        impl serde::de::Visitor<'_> for QualifiedToolNameVisitor {
            type Value = QualifiedToolName;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string")
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                QualifiedToolName::parse(v).ok_or_else(|| E::custom("expected format: server:tool"))
            }

            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                let s = std::str::from_utf8(v)
                    .map_err(|_| E::invalid_value(serde::de::Unexpected::Bytes(v), &self))?;
                self.visit_str(s)
            }
        }
        deserializer.deserialize_str(QualifiedToolNameVisitor)
    }
}

/// Target of a tool alias (e.g., `web_search` → `brave:brave_web_search`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AliasTarget {
    pub target: QualifiedToolName,
    pub arg_mapping: Option<ArgMapping>,
}

impl AliasTarget {
    pub fn new(target: QualifiedToolName) -> Self {
        Self {
            target,
            arg_mapping: None,
        }
    }

    #[must_use]
    pub fn with_arg_mapping(mut self, mapping: ArgMapping) -> Self {
        self.arg_mapping = Some(mapping);
        self
    }
}

/// How a tool alias rewrites a call's arguments: renames, defaults and overrides.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ArgMapping {
    pub renames: Vec<(String, String)>,
    pub defaults: Vec<(String, serde_json::Value)>,
    pub overrides: Vec<(String, serde_json::Value)>,
}

impl ArgMapping {
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_rename(mut self, from: impl Into<String>, to: impl Into<String>) -> Self {
        self.renames.push((from.into(), to.into()));
        self
    }

    #[must_use]
    pub fn with_default(mut self, name: impl Into<String>, value: serde_json::Value) -> Self {
        self.defaults.push((name.into(), value));
        self
    }

    #[must_use]
    pub fn with_override(mut self, name: impl Into<String>, value: serde_json::Value) -> Self {
        self.overrides.push((name.into(), value));
        self
    }
}

/// Tool entry with metadata for approval, caching, and multi-tenancy.
#[derive(Debug, Clone)]
pub struct ToolEntry {
    pub qualified_name: QualifiedToolName,
    pub tool: Tool,
    pub category: ToolCategory,
    pub annotations: ToolAnnotations,
    pub tenant_id: Option<TenantId>,
    pub alias_target: Option<AliasTarget>,
    pub arg_mapping: Option<ArgMapping>,
    pub cached_at: Instant,
    pub ttl: Option<Duration>,
    /// Position in its server's `tools/list` order; `None` for an entry not made by a listing,
    /// which sorts after listed ones.
    pub position: Option<usize>,
}

impl ToolEntry {
    pub fn new(qualified_name: QualifiedToolName, tool: Tool) -> Self {
        Self {
            qualified_name,
            tool,
            category: ToolCategory::default(),
            annotations: ToolAnnotations::default(),
            tenant_id: None,
            alias_target: None,
            arg_mapping: None,
            cached_at: Instant::now(),
            ttl: None,
            position: None,
        }
    }

    pub fn from_server_tool(server_key: impl AsRef<str>, tool: Tool) -> Self {
        let qualified_name = QualifiedToolName::new(server_key, tool.name.as_ref());
        Self::new(qualified_name, tool)
    }

    #[must_use]
    pub fn with_category(mut self, category: ToolCategory) -> Self {
        self.category = category;
        self
    }

    #[must_use]
    pub fn with_annotations(mut self, annotations: ToolAnnotations) -> Self {
        self.annotations = annotations;
        self
    }

    #[must_use]
    pub fn with_tenant(mut self, tenant_id: TenantId) -> Self {
        self.tenant_id = Some(tenant_id);
        self
    }

    #[must_use]
    pub fn with_alias(mut self, target: AliasTarget) -> Self {
        self.alias_target = Some(target);
        self.category = ToolCategory::Alias;
        self
    }

    #[must_use]
    pub fn with_arg_mapping(mut self, mapping: ArgMapping) -> Self {
        self.arg_mapping = Some(mapping);
        self
    }

    #[must_use]
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl);
        self
    }

    #[must_use]
    pub fn with_position(mut self, position: usize) -> Self {
        self.position = Some(position);
        self
    }

    pub fn is_expired(&self) -> bool {
        self.ttl
            .map(|ttl| self.cached_at.elapsed() > ttl)
            .unwrap_or(false)
    }

    pub fn server_key(&self) -> &str {
        &self.qualified_name.server_key
    }

    pub fn tool_name(&self) -> &str {
        &self.qualified_name.tool_name
    }
}

#[cfg(test)]
#[path = "../../tests/unit/inventory/types/tests.rs"]
mod tests;
