use std::sync::Arc;

use dashmap::DashMap;
use smg_mcp::{inventory::ALIAS_SERVER_KEY, McpServerConfig, QualifiedToolName};
use tracing::debug;

use super::ResponseFormat;

/// Returns `Passthrough` for unknown tools; a session hit with a registry miss may mean
/// `populate_from_server_config` never ran for that server.
pub fn lookup_tool_format(
    session: &smg_mcp::McpToolSession<'_>,
    registry: &FormatRegistry,
    exposed_name: &str,
) -> ResponseFormat {
    let Some(qn) = session.qualified_name_for_exposed(exposed_name) else {
        return ResponseFormat::Passthrough;
    };
    let format = registry.lookup(&qn);
    if format == ResponseFormat::Passthrough && !registry.contains(&qn) {
        debug!(
            exposed_name = %exposed_name,
            server_key = %qn.server_key(),
            tool_name = %qn.tool_name(),
            "FormatRegistry miss for session-exposed tool — dispatching as Passthrough; \
             check that populate_from_server_config ran for this server"
        );
    }
    format
}

#[derive(Default, Debug, Clone)]
pub struct FormatRegistry {
    formats: Arc<DashMap<QualifiedToolName, ResponseFormat>>,
}

impl FormatRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn lookup(&self, qualified: &QualifiedToolName) -> ResponseFormat {
        self.formats
            .get(qualified)
            .map(|r| *r.value())
            .unwrap_or(ResponseFormat::Passthrough)
    }

    pub fn lookup_by_names(&self, server_key: &str, tool_name: &str) -> ResponseFormat {
        self.lookup(&QualifiedToolName::new(server_key, tool_name))
    }

    /// True iff the registry has an explicit entry for `qualified`.
    pub fn contains(&self, qualified: &QualifiedToolName) -> bool {
        self.formats.contains_key(qualified)
    }

    fn insert(&self, qualified: QualifiedToolName, format: ResponseFormat) {
        self.formats.insert(qualified, format);
    }

    fn remove(&self, qualified: &QualifiedToolName) {
        self.formats.remove(qualified);
    }

    /// Session lookup of an aliased tool resolves through `("alias", alias_name)` and direct
    /// dispatch through `(server_key, tool_name)`, so both keys carry the same format.
    pub fn populate_from_server_config(&self, config: &McpServerConfig) {
        if let Some(tools) = &config.tools {
            for (tool_name, tool_config) in tools {
                let direct_key = QualifiedToolName::new(&config.name, tool_name);
                let alias_key = tool_config
                    .alias
                    .as_deref()
                    .map(|alias| QualifiedToolName::new(ALIAS_SERVER_KEY, alias));

                let Some(format_config) = tool_config.response_format else {
                    continue;
                };
                let format: ResponseFormat = format_config.into();
                if format == ResponseFormat::Passthrough {
                    self.remove(&direct_key);
                    if let Some(alias_key) = &alias_key {
                        self.remove(alias_key);
                    }
                    continue;
                }

                self.insert(direct_key, format);
                if let Some(alias_key) = alias_key {
                    self.insert(alias_key, format);
                }
            }
        }

        if let (Some(builtin_type), Some(tool_name)) =
            (&config.builtin_type, &config.builtin_tool_name)
        {
            let stanza = config.tools.as_ref().and_then(|tools| tools.get(tool_name));
            let has_explicit_format = stanza.is_some_and(|cfg| cfg.response_format.is_some());
            if !has_explicit_format {
                let format: ResponseFormat = builtin_type.response_format().into();
                self.insert(QualifiedToolName::new(&config.name, tool_name), format);
                if let Some(alias) = stanza.and_then(|cfg| cfg.alias.as_deref()) {
                    self.insert(QualifiedToolName::new(ALIAS_SERVER_KEY, alias), format);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/openai_bridge/format_registry/tests.rs"]
mod tests;
