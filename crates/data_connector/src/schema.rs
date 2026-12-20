use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::common::RESPONSE_COLUMNS;

/// Top-level schema configuration; drives SQL generation and key naming.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SchemaConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,

    /// Schema version the database is already at (`3` skips migrations 1–3); `None` starts from 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,

    /// When `false` and migrations are pending, startup fails and lists the SQL to apply by hand;
    /// an `auto_migrate` set in the YAML wins over env `DB_AUTO_MIGRATE`.
    #[serde(default = "default_auto_migrate")]
    pub auto_migrate: bool,

    pub conversations: TableConfig,
    pub responses: TableConfig,
    pub conversation_items: TableConfig,
    pub conversation_item_links: TableConfig,
}

/// Per-table schema configuration.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TableConfig {
    pub table: String,

    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub columns: HashMap<String, String>,

    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub extra_columns: HashMap<String, ColumnDef>,

    #[serde(default, skip_serializing_if = "HashSet::is_empty")]
    pub skip_columns: HashSet<String>,
}

/// Column definition for extra (user-defined) columns declared in schema config.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ColumnDef {
    pub sql_type: String,

    /// Value used on INSERT when no hook provides one; `None` means NULL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_value: Option<Value>,
}

fn default_auto_migrate() -> bool {
    std::env::var("DB_AUTO_MIGRATE")
        .ok()
        .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
        .unwrap_or(false)
}

impl Default for SchemaConfig {
    fn default() -> Self {
        Self {
            owner: None,
            version: None,
            auto_migrate: default_auto_migrate(),
            conversations: TableConfig::with_table("conversations"),
            responses: TableConfig::with_table("responses"),
            conversation_items: TableConfig::with_table("conversation_items"),
            conversation_item_links: TableConfig::with_table("conversation_item_links"),
        }
    }
}

impl TableConfig {
    pub fn with_table(name: &str) -> Self {
        Self {
            table: name.to_string(),
            ..Default::default()
        }
    }

    /// The override for `field`, or `field` itself.
    pub fn col<'a>(&'a self, field: &'a str) -> &'a str {
        self.columns.get(field).map(String::as_str).unwrap_or(field)
    }

    pub fn is_skipped(&self, field: &str) -> bool {
        self.skip_columns.contains(field)
    }

    /// `OWNER."table"` with an owner, the bare table name without. With an owner the name is
    /// quoted to preserve case, so for Oracle call `SchemaConfig::uppercase_for_oracle()` first.
    pub fn qualified_table(&self, owner: Option<&str>) -> String {
        match owner {
            Some(o) => format!("{o}.\"{}\"", self.table),
            None => self.table.clone(),
        }
    }
}

impl SchemaConfig {
    /// Uppercases table names, column override values and non-colliding `extra_columns` keys in
    /// place; keys that collide under ASCII uppercasing are left as written for [`Self::validate`].
    pub fn uppercase_for_oracle(&mut self) {
        for tc in [
            &mut self.conversations,
            &mut self.responses,
            &mut self.conversation_items,
            &mut self.conversation_item_links,
        ] {
            tc.table.make_ascii_uppercase();
            for val in tc.columns.values_mut() {
                val.make_ascii_uppercase();
            }
            if !tc.extra_columns.is_empty() {
                let mut upper_counts: HashMap<String, usize> =
                    HashMap::with_capacity(tc.extra_columns.len());
                for key in tc.extra_columns.keys() {
                    *upper_counts.entry(key.to_ascii_uppercase()).or_insert(0) += 1;
                }
                let mut rekeyed = HashMap::with_capacity(tc.extra_columns.len());
                for (key, def) in tc.extra_columns.drain() {
                    let upper = key.to_ascii_uppercase();
                    let next = if upper_counts.get(&upper) == Some(&1) {
                        upper
                    } else {
                        key
                    };
                    rekeyed.insert(next, def);
                }
                tc.extra_columns = rekeyed;
            }
            // `skip_columns` stay as they are: they are logical names looked up case-sensitively by
            // `is_skipped()`, and callers pass lowercase literals.
        }
    }

    /// Validates the owner and every table config at startup; returns the first violation.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(ref owner) = self.owner {
            validate_identifier(owner).map_err(|e| format!("owner: {e}"))?;
        }

        Self::validate_table("conversations", &self.conversations)?;
        Self::validate_table("responses", &self.responses)?;
        Self::validate_table("conversation_items", &self.conversation_items)?;
        Self::validate_table("conversation_item_links", &self.conversation_item_links)?;

        Ok(())
    }

    fn validate_table(label: &str, tc: &TableConfig) -> Result<(), String> {
        validate_identifier(&tc.table).map_err(|e| {
            if tc.table.is_empty() {
                format!("{label}.table: table name is required (got empty string — did you omit the 'table' key in your config?)")
            } else {
                format!("{label}.table: {e}")
            }
        })?;

        for (logical, physical) in &tc.columns {
            validate_identifier(logical)
                .map_err(|e| format!("{label}.columns key '{logical}': {e}"))?;
            validate_identifier(physical)
                .map_err(|e| format!("{label}.columns value '{physical}': {e}"))?;
        }

        for (name, def) in &tc.extra_columns {
            validate_identifier(name)
                .map_err(|e| format!("{label}.extra_columns key '{name}': {e}"))?;
            if def.sql_type.is_empty() {
                return Err(format!(
                    "{label}.extra_columns['{name}']: sql_type must not be empty"
                ));
            }
            validate_sql_type(&def.sql_type)
                .map_err(|e| format!("{label}.extra_columns['{name}'].sql_type: {e}"))?;
        }

        let core = core_columns_for(label);
        for name in tc.extra_columns.keys() {
            let upper = name.to_ascii_uppercase();
            if core.iter().any(|c| c.to_ascii_uppercase() == upper) {
                return Err(format!(
                    "{label}.extra_columns: '{name}' shadows a core column name"
                ));
            }
        }

        let mut folded: HashSet<String> = HashSet::new();
        for name in tc.extra_columns.keys() {
            let upper = name.to_ascii_uppercase();
            if !folded.insert(upper) {
                return Err(format!(
                    "{label}.extra_columns: case-insensitive collision on '{name}' \
                     (Oracle normalizes identifiers to uppercase)"
                ));
            }
        }

        for name in &tc.skip_columns {
            validate_identifier(name).map_err(|e| format!("{label}.skip_columns '{name}': {e}"))?;
            if primary_key_columns_for(label).contains(&name.as_str()) {
                return Err(format!(
                    "{label}.skip_columns: cannot skip '{name}' — it is part of the primary key"
                ));
            }
            if !core.contains(&name.as_str()) {
                return Err(format!(
                    "{label}.skip_columns: '{name}' is not a recognized column \
                     (known: {core:?})"
                ));
            }
            // The links table's statements name all three columns unconditionally, so a skip
            // there would pass validation and change nothing.
            if label == "conversation_item_links" {
                return Err(format!(
                    "{label}.skip_columns: cannot skip '{name}' — the links table \
                     keeps every column"
                ));
            }
        }

        Ok(())
    }
}

fn primary_key_columns_for(label: &str) -> &'static [&'static str] {
    match label {
        "conversations" | "responses" | "conversation_items" => &["id"],
        "conversation_item_links" => &["conversation_id", "item_id"],
        _ => &[],
    }
}

fn core_columns_for(label: &str) -> &'static [&'static str] {
    match label {
        "conversations" => &["id", "created_at", "metadata", "tenant"],
        "responses" => RESPONSE_COLUMNS,
        "conversation_items" => &[
            "id",
            "response_id",
            "item_type",
            "role",
            "content",
            "status",
            "created_at",
            "tenant",
        ],
        "conversation_item_links" => &["conversation_id", "item_id", "added_at"],
        _ => &[],
    }
}

/// Upper bound on identifier length; Oracle caps at 30 (before 12.2) or 128, Postgres at 63.
const MAX_IDENTIFIER_LEN: usize = 128;

fn validate_identifier(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("identifier must not be empty".to_string());
    }
    if name.len() > MAX_IDENTIFIER_LEN {
        return Err(format!(
            "identifier '{name}' exceeds maximum length of {MAX_IDENTIFIER_LEN} characters"
        ));
    }
    if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(format!(
            "invalid identifier '{name}' — only ASCII alphanumeric and underscores allowed"
        ));
    }
    Ok(())
}

const MAX_SQL_TYPE_LEN: usize = 64;

fn validate_sql_type(sql_type: &str) -> Result<(), String> {
    if sql_type.trim().is_empty() {
        return Err("sql_type must not be whitespace-only".to_string());
    }
    if sql_type.len() > MAX_SQL_TYPE_LEN {
        return Err(format!(
            "sql_type '{sql_type}' exceeds maximum length of {MAX_SQL_TYPE_LEN} characters"
        ));
    }
    if !sql_type
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ' ' | '(' | ')' | ',' | '.'))
    {
        return Err(format!(
            "invalid sql_type '{sql_type}' — only ASCII alphanumeric, underscore, space, \
             parentheses, comma, and period are allowed"
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "../tests/unit/schema/tests.rs"]
mod tests;
