use std::{
    borrow::Cow,
    cmp::Ordering,
    collections::{BinaryHeap, HashMap, HashSet},
    fmt::Write as _,
};

use serde::{
    de::value::{MapAccessDeserializer, MapDeserializer, SeqDeserializer},
    ser::SerializeMap,
    Deserialize, Serialize,
};
use serde_json::Value;
#[cfg(test)]
use validator::Validate;
use validator::ValidationError;

use super::{
    common::{
        default_true, deserialize_null_as_empty_vec, empty_tool_name, json_type_name,
        strict_schema_missing_additional_properties, validate_json_schema_shape, validate_stop,
        ChatLogProbs, ContextManagementEntry, ConversationRef, Detail, Function, FunctionChoice,
        GenerationRequest, PromptCacheRetention, PromptTokenUsageInfo, PromptVariable,
        PromptVariableTyped, ResponsePrompt, StreamOptions, StringOrArray,
        ToolChoice as ChatToolChoice, ToolChoiceValue as ChatToolChoiceValue, ToolReference, Usage,
        UsageInfo,
    },
    sampling_params::{validate_top_k_value, validate_top_p_value},
};
use crate::{
    builders::ResponsesResponseBuilder,
    common::{deserialize_null_as_empty_map, invalid},
    profile::is_openai_vendor_model,
    routing_marker::{
        fnv1a, fold_capped, fold_sampled, fold_value, FNV_OFFSET, PART_DIGEST_BYTES,
        PART_MARKERS_A_REQUEST, PART_MARKER_WIDTH,
    },
    strict_value::{strict_entries, strict_fields_with, StrictValue},
    validated::Normalizable,
};

/// Simple tool-choice option strings supported by the Responses API.
///
/// Spec: `tool_choice` may be the bare string `"none"`, `"auto"`, or `"required"`.
/// Shared chat/responses semantics but the Responses type owns its own enum so
/// chat-path validators cannot accept unknown Responses variants by accident.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, schemars::JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoiceOptions {
    None,
    Auto,
    Required,
}

/// Single-value tag used to force the `"type": "function"` discriminator on the
/// flat function-selection variant so the untagged outer enum can distinguish
/// `Function` from `AllowedTools` / `Mcp` / `Custom` / `Types`.
///
/// Responses spec: `{"type": "function", "name": "..."}` — note the **flat**
/// shape (no nested `function` object). This differs from Chat Completions
/// which wraps the name in `{"function": {"name": "..."}}`.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, schemars::JsonSchema, PartialEq, Eq)]
pub enum FunctionToolChoiceTag {
    #[serde(rename = "function")]
    Function,
}

/// Tag enum forcing the `"type": "allowed_tools"` discriminator.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, schemars::JsonSchema, PartialEq, Eq)]
pub enum AllowedToolsToolChoiceTag {
    #[serde(rename = "allowed_tools")]
    AllowedTools,
}

/// Tag enum forcing the `"type": "mcp"` discriminator.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, schemars::JsonSchema, PartialEq, Eq)]
pub enum McpToolChoiceTag {
    #[serde(rename = "mcp")]
    Mcp,
}

/// Tag enum forcing the `"type": "custom"` discriminator.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, schemars::JsonSchema, PartialEq, Eq)]
pub enum CustomToolChoiceTag {
    #[serde(rename = "custom")]
    Custom,
}

/// Tag enum forcing the `"type": "apply_patch"` discriminator.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, schemars::JsonSchema, PartialEq, Eq)]
pub enum ApplyPatchToolChoiceTag {
    #[serde(rename = "apply_patch")]
    ApplyPatch,
}

/// Tag enum forcing the `"type": "shell"` discriminator.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, schemars::JsonSchema, PartialEq, Eq)]
pub enum ShellToolChoiceTag {
    #[serde(rename = "shell")]
    Shell,
}

/// Built-in (hosted) tool types that can be referenced directly by
/// `tool_choice: {"type": "..."}` in the Responses API.
///
/// Each variant is a distinct string per the spec — we keep multiple
/// `web_search_preview*` forms because the spec enumerates them separately
/// and older clients may still send the versioned aliases.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, schemars::JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BuiltInToolChoiceType {
    FileSearch,
    WebSearch,
    WebSearchPreview,
    #[serde(rename = "web_search_preview_2025_03_11")]
    WebSearchPreview20250311,
    ImageGeneration,
    /// The GA computer tool; `computer_use` names it too, and
    /// `computer_use_preview` the preview tool.
    Computer,
    ComputerUsePreview,
    ComputerUse,
    CodeInterpreter,
    ProgrammaticToolCalling,
}

/// Canonical payload for the Responses API `Function` tool-choice variant.
///
/// Serializes as the spec-flat shape `{"type": "function", "name": "..."}`.
///
/// Deserialization accepts **both** wire shapes for backward compatibility
/// with smg clients written against the pre-split shared `ToolChoice` type
/// (which used the Chat-style nested `{"function": {"name": "..."}}` layout
/// on the Responses endpoint):
///
/// * Canonical flat: `{"type": "function", "name": "..."}`
/// * Legacy nested:  `{"type": "function", "function": {"name": "..."}}`
///
/// Either shape normalizes to `name: String` at deserialize time so the rest
/// of the gateway only ever sees the canonical form.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct ResponsesFunctionToolChoice {
    #[serde(rename = "type")]
    pub tool_type: FunctionToolChoiceTag,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
}

impl<'de> Deserialize<'de> for ResponsesFunctionToolChoice {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // Accepts either the spec-flat `{type, name}` or the legacy Chat-nested `{type, function:
        // {name}}` shape, and fails if neither provides a function name.
        #[derive(Deserialize)]
        struct Helper {
            #[serde(rename = "type")]
            tool_type: FunctionToolChoiceTag,
            #[serde(default)]
            name: Option<String>,
            #[serde(default)]
            function: Option<FunctionChoice>,
            #[serde(default)]
            namespace: Option<String>,
        }

        let helper = Helper::deserialize(deserializer)?;
        let name = helper
            .name
            .or_else(|| helper.function.map(|f| f.name))
            .ok_or_else(|| {
                serde::de::Error::custom(
                    "tool_choice function requires a `name` field or a `function.name` field",
                )
            })?;
        Ok(Self {
            tool_type: helper.tool_type,
            name,
            namespace: helper.namespace,
        })
    }
}

/// `tool_choice` accepted on the Responses API (`POST /v1/responses`).
///
/// The Responses spec enumerates eight concrete wire shapes, each with a
/// distinct discriminator — see `ResponsesToolChoice` variants below.
/// Deserialised via `#[serde(untagged)]` because the outermost JSON is
/// either a bare string (`Options`) or an object whose `"type"` picks
/// the variant.
///
/// Each object variant pins the discriminator through a single-value tag
/// enum (`FunctionToolChoiceTag`, etc.) so serde cannot match a payload
/// whose `type` does not belong to that variant. Without the tag pinning,
/// the `#[serde(untagged)]` enum would accept any object shape that
/// happened to fit the field set of an earlier variant.
///
/// This type deliberately does NOT live in `common.rs`: Chat Completions
/// has its own `ToolChoice` with a different `Function` wire shape
/// (nested `{"function": {"name": ...}}`) and does not accept the
/// `Types` / `Mcp` / `Custom` / `ApplyPatch` / `Shell` variants at all.
/// Sharing one enum across both APIs would silently accept spec-invalid
/// payloads on `/v1/chat/completions`.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ResponsesToolChoice {
    /// `"none"` | `"auto"` | `"required"`.
    Options(ToolChoiceOptions),

    /// `{"type": "<hosted tool>"}`, a type [`BuiltInToolChoiceType`] names:
    /// select a built-in hosted tool by type alone (no additional payload).
    Types {
        #[serde(rename = "type")]
        tool_type: BuiltInToolChoiceType,
    },

    /// `{"type": "function", "name": "..."}` — Responses spec flat shape.
    ///
    /// Accepts both the spec-canonical flat wire shape and the legacy
    /// Chat-style nested shape (`{"type": "function", "function": {"name": "..."}}`)
    /// on deserialize to preserve backward compatibility with smg clients
    /// written against the pre-split shared `ToolChoice` type. Always
    /// serializes as the canonical flat shape per the OpenAI Responses spec
    /// — Postel's law: liberal on input, conservative on output.
    ///
    /// The nested legacy shape is gated behind a custom `Deserialize` impl on
    /// `ResponsesFunctionToolChoice`; the untagged outer enum still pins the
    /// `"type": "function"` discriminator via `FunctionToolChoiceTag` so
    /// payloads without that tag cannot reach this variant.
    Function(ResponsesFunctionToolChoice),

    /// `{"type": "allowed_tools", "mode": "auto"|"required", "tools": [...]}`.
    ///
    /// `tools` is an array of `ToolReference` items — the same type reused
    /// from Chat's Allowed Tools payload because the Responses spec also
    /// allows function / mcp / file_search / web_search_preview /
    /// computer_use_preview / code_interpreter / image_generation entries.
    AllowedTools {
        #[serde(rename = "type")]
        tool_type: AllowedToolsToolChoiceTag,
        /// `"auto"` or `"required"`. Validated at request-normalisation time
        /// (see `validate_tool_choice_with_tools`).
        mode: String,
        tools: Vec<ToolReference>,
    },

    /// `{"type": "mcp", "server_label": "...", "name"?: "..."}` — force
    /// routing to a specific MCP server, optionally pinning a tool name.
    Mcp {
        #[serde(rename = "type")]
        tool_type: McpToolChoiceTag,
        server_label: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },

    /// `{"type": "custom", "name": "..."}` — pin a user-registered
    /// custom tool by name.
    Custom {
        #[serde(rename = "type")]
        tool_type: CustomToolChoiceTag,
        name: String,
    },

    /// `{"type": "apply_patch"}` — force the built-in `apply_patch` tool.
    ApplyPatch {
        #[serde(rename = "type")]
        tool_type: ApplyPatchToolChoiceTag,
    },

    /// `{"type": "shell"}` — force the built-in `shell` tool.
    Shell {
        #[serde(rename = "type")]
        tool_type: ShellToolChoiceTag,
    },
}

impl Default for ResponsesToolChoice {
    fn default() -> Self {
        Self::Options(ToolChoiceOptions::Auto)
    }
}

impl ResponsesToolChoice {
    /// Return the pinned function name for the `Function` variant, regardless
    /// of which wire shape (spec-flat `name` or legacy nested `function.name`)
    /// was used at deserialize time. `None` for any non-`Function` variant.
    ///
    /// Consumers that need to project / validate the function name should go
    /// through this accessor rather than pattern-matching so future wire
    /// shapes can be added without touching call sites.
    pub fn function_name(&self) -> Option<&str> {
        match self {
            Self::Function(payload) => Some(payload.name.as_str()),
            _ => None,
        }
    }

    /// Project the Responses-level tool_choice onto a Chat Completions
    /// tool_choice when a Responses request is being routed through the
    /// Chat Completions gRPC pipeline.
    ///
    /// Mapping rules:
    /// - `Options(None|Auto|Required)` → `ChatToolChoice::Value(...)` — shared
    ///   semantics.
    /// - `Function { name }` → `ChatToolChoice::Function { nested name }` —
    ///   shape translation (flat Responses → nested Chat wire form).
    /// - `AllowedTools { mode, tools }` → `ChatToolChoice::AllowedTools {...}`.
    /// - Hosted / custom / apply_patch / shell / mcp — Chat Completions has no
    ///   equivalent spec variant; fall back to `Auto` so the downstream chat
    ///   backend still runs with tool-calling enabled.
    pub fn to_chat_tool_choice(&self) -> ChatToolChoice {
        match self {
            Self::Options(ToolChoiceOptions::None) => {
                ChatToolChoice::Value(ChatToolChoiceValue::None)
            }
            Self::Options(ToolChoiceOptions::Auto) => {
                ChatToolChoice::Value(ChatToolChoiceValue::Auto)
            }
            Self::Options(ToolChoiceOptions::Required) => {
                ChatToolChoice::Value(ChatToolChoiceValue::Required)
            }
            Self::Function(payload) => ChatToolChoice::Function {
                tool_type: "function".to_string(),
                function: FunctionChoice {
                    name: match &payload.namespace {
                        Some(namespace) => format!("{namespace}.{}", payload.name),
                        None => payload.name.clone(),
                    },
                },
            },
            Self::AllowedTools { mode, tools, .. } => ChatToolChoice::AllowedTools {
                tool_type: "allowed_tools".to_string(),
                mode: mode.clone(),
                tools: tools.clone(),
            },
            // The regular router downgrades custom tools to function tools, so pinning the chat
            // tool_choice by name preserves the forcing semantics.
            Self::Custom { name, .. } => ChatToolChoice::Function {
                tool_type: "function".to_string(),
                function: FunctionChoice { name: name.clone() },
            },
            // No matching Chat spec variant — fall through to `auto` so
            // downstream Chat backends still see tool-calling enabled.
            Self::Types { .. }
            | Self::Mcp { .. }
            | Self::ApplyPatch { .. }
            | Self::Shell { .. } => ChatToolChoice::Value(ChatToolChoiceValue::Auto),
        }
    }
}

// `Serialize` is hand-written in `response_ser` (kept out of `///` for OpenAPI schema).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum ResponseTool {
    /// Function tool.
    #[serde(rename = "function")]
    Function(FunctionTool),

    /// Built-in preview web search tool. The public API also names it by its
    /// dated type, `web_search_preview_2025_03_11`, which reads as this tool
    /// and is written under the canonical `web_search_preview`.
    #[serde(rename = "web_search_preview", alias = "web_search_preview_2025_03_11")]
    WebSearchPreview(WebSearchPreviewTool),

    /// Built-in non-preview hosted web search tool.
    ///
    /// Spec: `{ type: "web_search" | "web_search_2025_08_26", filters? { allowed_domains? },
    /// search_context_size?: "low"|"medium"|"high", user_location? }`. Distinct from
    /// `web_search_preview` — non-preview adds `filters.allowed_domains` and constrains
    /// `search_context_size` to a typed enum.
    #[serde(rename = "web_search", alias = "web_search_2025_08_26")]
    WebSearch(WebSearchTool),

    /// Built-in tool.
    #[serde(rename = "code_interpreter")]
    CodeInterpreter(CodeInterpreterTool),

    /// MCP server tool.
    #[serde(rename = "mcp")]
    Mcp(McpTool),

    /// Built-in file search tool over vector stores.
    #[serde(rename = "file_search")]
    FileSearch(FileSearchTool),

    /// Built-in image generation tool. Spec:
    /// `{ type: "image_generation", action?, background?, input_fidelity?,
    ///    input_image_mask?, model?, moderation?, output_compression?,
    ///    output_format?, partial_images?, quality?, size? }`.
    #[serde(rename = "image_generation")]
    ImageGeneration(ImageGenerationTool),

    /// Generic computer tool — `{ type: "computer" }`.
    ///
    /// Spec (openai-responses-api-spec.md §tools): `Computer { type: "computer" }`.
    /// Carries no payload; the model is told that a computer-control surface is
    /// available without committing to display dimensions or environment.
    #[serde(rename = "computer")]
    Computer,

    /// Computer-use preview tool — `{ type: "computer_use_preview",
    /// display_height, display_width, environment }`.
    ///
    /// Spec (openai-responses-api-spec.md §tools): `ComputerUsePreview
    /// { display_height, display_width, environment: "browser"|"ubuntu"|
    /// "windows"|"mac", type: "computer_use_preview" }`.
    #[serde(rename = "computer_use_preview")]
    ComputerUsePreview(ComputerUsePreviewTool),

    /// User-defined custom tool with optional grammar-constrained input.
    ///
    /// Spec: `{ name, type: "custom", allowed_callers?, async?, defer_loading?, description?, format? }`.
    /// `format` constrains the model's free-form `input` payload — `Text` is
    /// unconstrained, `Grammar` enforces a Lark or regex production at decode
    /// time. The model returns a `custom_tool_call` output item carrying the
    /// raw `input` string back to the client; the client owns execution.
    #[serde(rename = "custom")]
    Custom(CustomTool),

    /// Grouping of `Function` / `Custom` tools under a shared namespace.
    ///
    /// Spec (openai-responses-api-spec.md §tools L475):
    /// `Namespace { description, name, tools: array of Function | Custom,
    /// type: "namespace" }` — inner elements share the top-level shape but
    /// are restricted to `Function` or `Custom`. Nested namespaces and
    /// hosted/built-in tools are explicitly not permitted as elements.
    #[serde(rename = "namespace")]
    Namespace(NamespaceToolDef),

    /// Containerized `shell` tool. Distinct from `local_shell` — the tool
    /// definition itself may carry an optional [`ShellEnvironment`]
    /// (container-auto, local, or existing container reference) that the
    /// platform resolves into a concrete execution target. Emitted
    /// `shell_call` items use the narrower call-side unions
    /// [`ShellCallEnvironment`] (input path) and
    /// [`ResponseShellCallEnvironment`] (response path), which drop the
    /// `container_auto` variant.
    ///
    /// Spec (openai-responses-api-spec.md §tools, L463-470):
    /// `Shell { type: "shell", environment? }`.
    #[serde(rename = "shell")]
    Shell(ShellTool),

    /// Built-in `apply_patch` tool — `{ type: "apply_patch", allowed_callers? }`.
    ///
    /// Spec (openai-responses-api-spec.md §tools, L478): `ApplyPatch
    /// { type: "apply_patch", allowed_callers? }`. The model is told the
    /// apply_patch surface is available and subsequently emits
    /// `apply_patch_call` items carrying file-edit operations (see
    /// [`ResponseInputOutputItem::ApplyPatchCall`]). Pairs with
    /// [`ResponsesToolChoice::ApplyPatch`] when callers want to force usage.
    #[serde(rename = "apply_patch")]
    ApplyPatch(ApplyPatchTool),

    /// Built-in host-execute shell tool — `{ type: "local_shell" }`.
    ///
    /// Spec (openai-responses-api-spec.md §tools L462): `LocalShell { type:
    /// "local_shell" }` — carries no payload. Distinct from `shell`,
    /// which carries a containerized `environment`. The model emits
    /// `local_shell_call` output items carrying a `LocalShellExec` action;
    /// the client executes the command on the host and replies with a
    /// matching `local_shell_call_output` item.
    #[serde(rename = "local_shell")]
    LocalShell,

    /// Tool-search tool — `{ type: "tool_search", execution?, description?, parameters? }`.
    ///
    /// Emitted by Codex and Responses clients using deferred tool loading.
    #[serde(rename = "tool_search")]
    ToolSearch(ToolSearchTool),

    /// Programmatic Tool Calling (`{ type: "programmatic_tool_calling" }`).
    #[serde(rename = "programmatic_tool_calling")]
    ProgrammaticToolCalling,
}

impl ResponseTool {
    /// Whether the tool itself permits direct calls. Check namespace members separately.
    pub fn allows_direct_calls(&self) -> bool {
        let callers = match self {
            Self::Function(tool) => return tool.allows_direct_calls(),
            Self::Custom(tool) => return tool.allows_direct_calls(),
            Self::Mcp(tool) => &tool.allowed_callers,
            Self::CodeInterpreter(tool) => &tool.allowed_callers,
            Self::Shell(tool) => &tool.allowed_callers,
            Self::ApplyPatch(tool) => &tool.allowed_callers,
            _ => return true,
        };
        callers
            .as_ref()
            .is_none_or(|callers| callers.iter().any(|caller| caller == "direct"))
    }

    /// Wire `type` tag for this variant — matches the variant's
    /// `#[serde(rename = ...)]` attribute. Stable across serde
    /// roundtrips and safe to use as a discriminator string.
    pub fn as_str(&self) -> &'static str {
        match self {
            ResponseTool::Function(_) => "function",
            ResponseTool::WebSearchPreview(_) => "web_search_preview",
            ResponseTool::WebSearch(_) => "web_search",
            ResponseTool::CodeInterpreter(_) => "code_interpreter",
            ResponseTool::Mcp(_) => "mcp",
            ResponseTool::FileSearch(_) => "file_search",
            ResponseTool::ImageGeneration(_) => "image_generation",
            ResponseTool::Computer => "computer",
            ResponseTool::ComputerUsePreview(_) => "computer_use_preview",
            ResponseTool::Custom(_) => "custom",
            ResponseTool::Namespace(_) => "namespace",
            ResponseTool::Shell(_) => "shell",
            ResponseTool::ApplyPatch(_) => "apply_patch",
            ResponseTool::LocalShell => "local_shell",
            ResponseTool::ToolSearch(_) => "tool_search",
            ResponseTool::ProgrammaticToolCalling => "programmatic_tool_calling",
        }
    }
}

/// Payload for [`ResponseTool::ApplyPatch`].
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ApplyPatchTool {
    /// Allowed invocation contexts (e.g. `["direct"]`, `["programmatic"]`).
    #[serde(default)]
    pub allowed_callers: Option<Vec<String>>,
}

/// Tool-search declaration (`type: "tool_search"`).
///
/// Spec / Codex: `{ type: "tool_search", execution?, description?, parameters? }`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ToolSearchTool {
    /// Execution target (`"client"` or `"server"`).
    pub execution: Option<String>,
    /// Optional description surfaced to the model.
    pub description: Option<String>,
    /// Optional JSON Schema parameters for client-executed tool search.
    pub parameters: Option<Value>,
}

/// Payload carried by [`ResponseTool::Namespace`].
///
/// Using a dedicated struct (rather than inline struct-variant fields) lets
/// us apply `#[serde(deny_unknown_fields)]`, matching sibling variants like
/// [`CustomTool`] and [`FunctionTool`] so unrecognized namespace-level keys
/// are rejected instead of silently swallowed.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NamespaceToolDef {
    /// Human-readable description surfaced to the model alongside the group.
    pub description: String,
    /// Stable identifier the model uses to address the namespace in
    /// `function_call` / `custom_tool_call` items (via the `namespace` field).
    pub name: String,
    /// Tools in this namespace. Spec restricts elements to `Function` or
    /// `Custom`; the dedicated [`NamespaceTool`] enum prevents nested
    /// namespaces and hosted-tool leakage that the parent `ResponseTool`
    /// enum would otherwise allow.
    pub tools: Vec<NamespaceTool>,
    /// Optional namespace-level deferred loading hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
}

/// Element type accepted inside a [`NamespaceToolDef`]'s `tools` array.
///
/// Spec (openai-responses-api-spec.md §tools L475): namespace elements must be
/// either a `Function` or a `Custom` tool. Using a dedicated enum rather than
/// `ResponseTool` prevents recursive nesting (`Namespace` inside `Namespace`)
/// and hosted/built-in tool leakage that the spec forbids.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum NamespaceTool {
    /// Function tool — same shape as [`ResponseTool::Function`].
    #[serde(rename = "function")]
    Function(FunctionTool),

    /// Custom tool — same shape as [`ResponseTool::Custom`].
    #[serde(rename = "custom")]
    Custom(CustomTool),
}

#[derive(Debug, Clone, schemars::JsonSchema)]
pub struct FunctionTool {
    /// Flat, as the Responses API tool JSON shape is; the schema follows the
    /// function object, the wire form is written below.
    #[serde(flatten)]
    pub function: Function,
}

impl FunctionTool {
    /// The public API's function-tool keys beyond the function object's own
    /// (`FunctionTool` in the spec): how the API calls the tool rather than
    /// what the model calls. They are kept in [`Function::extra`] and
    /// forwarded as given.
    pub const TOOL_KEYS: &'static [&'static str] =
        &["async", "defer_loading", "output_schema", "allowed_callers"];

    /// Every key a function tool takes, as its refusal of another key lists
    /// them: the function object's own, then [`Self::TOOL_KEYS`].
    const FIELDS: &'static [&'static str] = &[
        "name",
        "description",
        "parameters",
        "strict",
        "async",
        "defer_loading",
        "output_schema",
        "allowed_callers",
    ];

    /// The function object a chat template is handed: the tool's function
    /// without [`Self::TOOL_KEYS`], which describe the call, not the function.
    pub fn chat_function(&self) -> Function {
        let mut function = self.function.clone();
        function
            .extra
            .retain(|key, _| !Self::TOOL_KEYS.contains(&key.as_str()));
        function
    }

    /// Whether the model may call the tool itself: `allowed_callers` is absent,
    /// `null` or names `direct`. A tool only code may call (`["programmatic"]`)
    /// needs a router that runs programmatic tool calls.
    pub fn allows_direct_calls(&self) -> bool {
        match self.function.extra.get("allowed_callers") {
            Some(Value::Array(callers)) => callers.iter().any(|caller| caller == "direct"),
            _ => true,
        }
    }
}

/// A function tool rejects keys outside its schema, as the sibling tool
/// structs do with `deny_unknown_fields`. The function object collects such
/// keys in [`Function::extra`] (the chat API keeps them for the template), and
/// serde does not support `deny_unknown_fields` on a struct that flattens a
/// struct with a flattened map of its own, so the check is made here. The
/// public API's own tool keys ([`FunctionTool::TOOL_KEYS`]) stay in `extra`.
impl<'de> Deserialize<'de> for FunctionTool {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let function = Function::deserialize(deserializer)?;
        if let Some(key) = function
            .extra
            .keys()
            .find(|key| !FunctionTool::TOOL_KEYS.contains(&key.as_str()))
        {
            return Err(serde::de::Error::unknown_field(key, FunctionTool::FIELDS));
        }
        Ok(Self { function })
    }
}

/// A function tool writes `parameters` whether or not the client gave a
/// schema: the Responses API reference lists the field as required and
/// nullable (the chat API's reference, which [`Function`]'s own form follows,
/// as optional), so a tool declared without one is forwarded, and echoed back,
/// with `"parameters": null`, as the engine's own server writes it. The other
/// fields keep the function object's form and order.
impl Serialize for FunctionTool {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Function {
            name,
            description,
            parameters,
            strict,
            extra,
        } = &self.function;
        let mut tool = serializer.serialize_map(Some(
            2 + usize::from(description.is_some()) + usize::from(strict.is_some()) + extra.len(),
        ))?;
        tool.serialize_entry("name", name)?;
        if let Some(description) = description {
            tool.serialize_entry("description", description)?;
        }
        tool.serialize_entry("parameters", parameters)?;
        if let Some(strict) = strict {
            tool.serialize_entry("strict", strict)?;
        }
        for (key, value) in extra {
            tool.serialize_entry(key, value)?;
        }
        tool.end()
    }
}

/// File search tool configuration.
///
/// Spec: `{ type: "file_search", vector_store_ids, filters?, max_num_results?, ranking_options? }`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FileSearchTool {
    /// Vector store IDs to search over.
    pub vector_store_ids: Vec<String>,
    /// Optional filter applied to candidate documents.
    pub filters: Option<FileSearchFilter>,
    /// Maximum number of results to return.
    pub max_num_results: Option<u32>,
    /// Ranking options for the search.
    pub ranking_options: Option<FileSearchRankingOptions>,
}

/// Filter expression for file search.
///
/// Either a single comparison or a boolean compound (`and` / `or`) over nested filters.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
pub enum FileSearchFilter {
    #[serde(rename = "eq")]
    Eq(ComparisonFilter),
    #[serde(rename = "ne")]
    Ne(ComparisonFilter),
    #[serde(rename = "gt")]
    Gt(ComparisonFilter),
    #[serde(rename = "gte")]
    Gte(ComparisonFilter),
    #[serde(rename = "lt")]
    Lt(ComparisonFilter),
    #[serde(rename = "lte")]
    Lte(ComparisonFilter),
    #[serde(rename = "in")]
    In(ComparisonFilter),
    #[serde(rename = "nin")]
    Nin(ComparisonFilter),
    #[serde(rename = "and")]
    And(CompoundFilter),
    #[serde(rename = "or")]
    Or(CompoundFilter),
}

/// Key/value comparison used by the `eq`/`ne`/`gt`/`gte`/`lt`/`lte`/`in`/`nin` filter variants.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparisonFilter {
    pub key: String,
    /// Spec allows `string | number | boolean | array of string | number`.
    pub value: Value,
}

/// Boolean composition over nested filters (used by `and` / `or` variants).
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompoundFilter {
    pub filters: Vec<FileSearchFilter>,
}

/// Ranking options for file search results.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FileSearchRankingOptions {
    pub hybrid_search: Option<HybridSearchOptions>,
    pub ranker: Option<FileSearchRanker>,
    pub score_threshold: Option<f64>,
}

/// Weights combining embedding-based and text-based similarity.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HybridSearchOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_weight: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_weight: Option<f64>,
}

/// Ranker selection for file search.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
pub enum FileSearchRanker {
    #[serde(rename = "auto")]
    Auto,
    #[serde(rename = "default-2024-11-15")]
    Default20241115,
}

/// User-defined custom tool definition.
///
/// Spec: `{ name, type: "custom", allowed_callers?, async?, defer_loading?, description?, format? }`.
/// The discriminator (`type: "custom"`) is enforced by the parent
/// [`ResponseTool`] enum; this struct only carries the payload fields so the
/// `flatten`-style wire shape survives a round-trip.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CustomTool {
    /// Stable identifier the model uses to address this tool in
    /// `custom_tool_call` items.
    pub name: String,
    /// Optional human-readable description supplied to the model.
    pub description: Option<String>,
    /// When `true`, the tool definition is deferred to a later
    /// `tool_search`-style fetch instead of being loaded inline.
    pub defer_loading: Option<bool>,
    /// Optional input-format constraint — `text` (unconstrained) or
    /// `grammar` (Lark / regex production).
    pub format: Option<CustomToolInputFormat>,
    /// Whether the tool's response may come back asynchronously rather than
    /// on the next response creation.
    #[serde(rename = "async")]
    pub r#async: Option<bool>,
    /// The contexts the tool may be invoked from (`CallableToolAllowedCaller`:
    /// `direct`, `programmatic`), forwarded as given.
    pub allowed_callers: Option<Vec<String>>,
}

impl CustomTool {
    /// Whether the model may call the tool itself: `allowed_callers` is absent
    /// or names `direct` (see [`FunctionTool::allows_direct_calls`]).
    pub fn allows_direct_calls(&self) -> bool {
        self.allowed_callers
            .as_ref()
            .is_none_or(|callers| callers.iter().any(|caller| caller == "direct"))
    }
}

/// Input-format constraint applied to a [`CustomTool`].
///
/// Spec: `CustomToolInputFormat = Text { type: "text" } |
/// Grammar { definition, syntax: "lark" | "regex", type: "grammar" }`.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum CustomToolInputFormat {
    /// Unconstrained free-form text input.
    #[serde(rename = "text")]
    Text,
    /// Grammar-constrained input. The model's free-form output must match
    /// `definition` interpreted under `syntax`.
    #[serde(rename = "grammar")]
    Grammar(CustomToolGrammar),
}

/// Grammar payload carried by [`CustomToolInputFormat::Grammar`].
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CustomToolGrammar {
    /// Grammar source text. Interpretation depends on `syntax`.
    pub definition: String,
    /// `"lark"` or `"regex"` per spec.
    pub syntax: CustomToolGrammarSyntax,
}

/// Grammar dialect for [`CustomToolGrammar::syntax`].
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CustomToolGrammarSyntax {
    /// Lark grammar (<https://lark-parser.readthedocs.io/>).
    Lark,
    /// Regular expression.
    Regex,
}

/// Input-only content part accepted inside a `custom_tool_call_output` array.
///
/// Spec (openai-responses-api-spec.md L269): the array form of
/// `custom_tool_call_output.output` permits only `ResponseInputText |
/// ResponseInputImage | ResponseInputFile` — assistant-facing shapes such as
/// `output_text` and `refusal` are explicitly not allowed here. This enum
/// mirrors the three input variants of [`ResponseContentPart`] with identical
/// field shapes so spec-compliant payloads round-trip unchanged, while
/// deserialization of `output_text`/`refusal` fails loudly instead of being
/// silently coerced.
///
/// Other call sites that legitimately carry mixed input/output content parts
/// continue to use [`ResponseContentPart`] (Postel-of-liberality preserved for
/// cross-tool reuse).
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
#[expect(
    clippy::enum_variant_names,
    reason = "variant names mirror spec `input_*` tags by design"
)]
pub enum CustomToolInputContentPart {
    /// `type: "input_text"` — inline textual input.
    #[serde(rename = "input_text")]
    InputText { text: String },
    /// `type: "input_image"` — reference to an image supplied by the client.
    /// Exactly one of `file_id` / `image_url` is typically set; both may be
    /// absent when only `detail` is being conveyed.
    #[serde(rename = "input_image")]
    InputImage {
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<Detail>,
        #[serde(skip_serializing_if = "Option::is_none")]
        file_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        image_url: Option<String>,
    },
    /// `type: "input_file"` — reference to an attached file. `file_data` is a
    /// base64 blob; `file_url` / `file_id` reference external/uploaded files.
    #[serde(rename = "input_file")]
    InputFile {
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<FileDetail>,
        #[serde(skip_serializing_if = "Option::is_none")]
        file_data: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        file_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        file_url: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        filename: Option<String>,
    },
}

/// Output payload variant accepted by `custom_tool_call_output`.
///
/// Spec: `output: string or array of ResponseInputText | ResponseInputImage |
/// ResponseInputFile`. The array variant uses the restricted
/// [`CustomToolInputContentPart`] type so assistant-only shapes
/// (`output_text`, `refusal`) are rejected at the type boundary rather than
/// accepted and silently reinterpreted.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum CustomToolCallOutputContent {
    /// Plain string output.
    Text(String),
    /// Array of input-typed content parts (`input_text` / `input_image` /
    /// `input_file`) per the spec's `output` array shape.
    Parts(Vec<CustomToolInputContentPart>),
}

/// Containerized `shell` tool. Spec
/// (openai-responses-api-spec.md §tools, L463-470):
/// `Shell { type: "shell", environment? }`.
///
/// The discriminator (`type: "shell"`) is enforced by the parent
/// [`ResponseTool`] enum; this struct carries only the optional environment
/// payload so the flatten-style wire shape survives a round-trip.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShellTool {
    /// Optional environment scope for the shell tool. When omitted, the
    /// model runs commands inside the platform-default environment.
    pub environment: Option<ShellEnvironment>,
    /// Allowed invocation contexts (e.g. `["direct"]`, `["programmatic"]`).
    #[serde(default)]
    pub allowed_callers: Option<Vec<String>>,
}

/// Tool-side environment union carried on [`ShellTool::environment`].
///
/// Spec (openai-responses-api-spec.md §tools, L464-470):
/// `environment: ContainerAuto | LocalEnvironment | ContainerReference`.
///
/// Distinct from the call-side environment unions
/// [`ShellCallEnvironment`] (input-side call form, reuses
/// [`LocalShellEnvironment`]) and
/// [`ResponseShellCallEnvironment`] (response-side call form, carries the
/// narrower [`ResponseLocalShellEnvironment`]): the tool
/// form permits the `container_auto` variant, which asks the platform to
/// provision a new container; both call forms only carry the resolved
/// `local` / `container_reference` shape that the model echoes back.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
pub enum ShellEnvironment {
    /// `type: "container_auto"` — spec L465-468. Requests a
    /// platform-provisioned container with optional `file_ids`,
    /// `memory_limit`, and `network_policy`.
    #[serde(rename = "container_auto")]
    ContainerAuto(ContainerAutoEnvironment),
    /// `type: "local"` — spec L469. Runs in the caller-owned environment.
    #[serde(rename = "local")]
    Local(LocalShellEnvironment),
    /// `type: "container_reference"` — spec L470. Pins execution to an
    /// existing container by id.
    #[serde(rename = "container_reference")]
    ContainerReference(ContainerReferenceEnvironment),
}

/// Payload for [`ShellEnvironment::ContainerAuto`]. All fields are optional
/// per spec.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContainerAutoEnvironment {
    /// Files pre-mounted into the container by id.
    pub file_ids: Option<Vec<String>>,
    /// Memory budget. Spec (CodeInterpreter §447): `"1g"|"4g"|"16g"|"64g"`
    /// — kept `String`-typed here for forward compatibility with future tiers.
    pub memory_limit: Option<String>,
    /// Network isolation policy.
    pub network_policy: Option<ContainerNetworkPolicy>,
}

/// Payload for [`ShellEnvironment::Local`]. Carries no fields.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LocalShellEnvironment {}

/// Payload for [`ShellEnvironment::ContainerReference`]. Pins the tool to
/// an existing container id.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContainerReferenceEnvironment {
    /// Existing container id.
    pub container_id: String,
}

/// Network isolation policy for [`ContainerAutoEnvironment::network_policy`].
///
/// Spec (openai-responses-api-spec.md §tools, L448):
/// `ContainerNetworkPolicyDisabled { type: "disabled" } |
/// ContainerNetworkPolicyAllowlist { allowed_domains, type: "allowlist",
/// domain_secrets? }`.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
pub enum ContainerNetworkPolicy {
    /// `type: "disabled"` — no outbound network access.
    #[serde(rename = "disabled")]
    Disabled,
    /// `type: "allowlist"` — only the listed domains are reachable.
    #[serde(rename = "allowlist")]
    Allowlist(ContainerNetworkAllowlist),
}

/// Payload for [`ContainerNetworkPolicy::Allowlist`].
///
/// Spec (openai-responses-api-spec.md §tools, L448-449):
/// `{ allowed_domains, type: "allowlist", domain_secrets? }` where
/// `domain_secrets: array of { domain, name, value }`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContainerNetworkAllowlist {
    /// Outbound-reachable hostnames.
    pub allowed_domains: Vec<String>,
    /// Optional per-domain secret bindings.
    pub domain_secrets: Option<Vec<ContainerDomainSecret>>,
}

/// Per-domain secret binding carried by
/// [`ContainerNetworkAllowlist::domain_secrets`].
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContainerDomainSecret {
    /// Target domain the secret applies to.
    pub domain: String,
    /// Secret identifier / lookup name.
    pub name: String,
    /// Secret value.
    pub value: String,
}

/// Input-side environment union carried on
/// [`ResponseInputOutputItem::ShellCall`].
///
/// Spec (openai-responses-api-spec.md §ShellCall, L228-230): the input-side
/// call form carries `environment: optional LocalEnvironment { type: "local"
/// } | ContainerReference { container_id, type: "container_reference"
/// }`. `container_auto` is rejected here — it is a request-side *tool*
/// hint (§tools L465) that the platform resolves into `local` /
/// `container_reference` before a call is surfaced, not a call-form value.
///
/// The tool-side [`LocalShellEnvironment`] is intentionally reused so
/// spec-compliant replay flows that echo back input call items round-trip
/// losslessly. Response-side emissions use the narrower
/// [`ResponseShellCallEnvironment`] instead.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
pub enum ShellCallEnvironment {
    /// `type: "local"` — input-side local environment. Reuses the tool-form
    /// [`LocalShellEnvironment`] verbatim.
    #[serde(rename = "local")]
    Local(LocalShellEnvironment),
    /// `type: "container_reference"` — resolved container binding.
    #[serde(rename = "container_reference")]
    ContainerReference(ContainerReferenceEnvironment),
}

/// Response-side environment union carried on
/// [`ResponseOutputItem::ShellCall`].
///
/// Spec (openai-responses-api-spec.md §returns L512-513): the ShellCall
/// response form has `environment: ResponseLocalEnvironment { type: "local"
/// } | ResponseContainerReference { container_id, type: "container_reference"
/// }`. The response-side local arm is
/// `ResponseLocalEnvironment { type: "local" }`.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
pub enum ResponseShellCallEnvironment {
    /// `type: "local"` — resolved local environment on the response-side
    /// call form. Per spec L513 this is `ResponseLocalEnvironment { type:
    /// "local" }`.
    #[serde(rename = "local")]
    Local(ResponseLocalShellEnvironment),
    /// `type: "container_reference"` — resolved container binding.
    /// Structurally identical to the input-side variant; reused directly.
    #[serde(rename = "container_reference")]
    ContainerReference(ContainerReferenceEnvironment),
}

/// Payload for [`ResponseShellCallEnvironment::Local`].
///
/// Spec (openai-responses-api-spec.md §returns L513): response-side local
/// environment is `ResponseLocalEnvironment { type: "local" }` — the
/// discriminator is the only field the model echoes back.
#[derive(Debug, Clone, Default, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResponseLocalShellEnvironment {}

/// Action payload for [`ResponseInputOutputItem::ShellCall`] /
/// [`ResponseOutputItem::ShellCall`].
///
/// Spec (openai-responses-api-spec.md §ShellCall, L229):
/// `action: { commands, max_output_length?, timeout_ms? }`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShellCallAction {
    /// Command line to run inside the environment, as a positional-argv
    /// array (equivalent to `argv` of `execve`).
    pub commands: Vec<String>,
    /// Optional cap on captured stdout / stderr bytes.
    pub max_output_length: Option<u64>,
    /// Optional per-command timeout in milliseconds.
    pub timeout_ms: Option<u64>,
}

/// Status for [`ResponseInputOutputItem::ShellCall`] /
/// [`ResponseOutputItem::ShellCall`] and their `*_output` siblings.
///
/// Spec (openai-responses-api-spec.md §ShellCall, L221+L238):
/// `status: "in_progress" | "completed" | "incomplete"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShellCallStatus {
    /// `in_progress` — call is still executing.
    InProgress,
    /// `completed` — call finished and `output` chunks are final.
    Completed,
    /// `incomplete` — call aborted or never reached completion.
    Incomplete,
}

/// One entry of a `shell_call_output.output` array.
///
/// Spec (openai-responses-api-spec.md §ShellCallOutput, L234-238):
/// `{ outcome, stderr, stdout }` plus the optional `created_by` marker
/// mirroring the same tag on `FunctionCallOutput`/`ComputerCallOutput` for
/// provenance.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShellOutputChunk {
    /// Call outcome — timeout or numeric exit.
    pub outcome: ShellOutcome,
    /// Captured stderr bytes (UTF-8 where possible).
    pub stderr: String,
    /// Captured stdout bytes (UTF-8 where possible).
    pub stdout: String,
    /// Optional provenance marker — `"system"`, `"user"`, or similar per
    /// spec. Kept `Option<String>` for forward-compatibility with future
    /// `created_by` tags.
    pub created_by: Option<String>,
}

/// Outcome of a shell call. Spec (openai-responses-api-spec.md
/// §ShellCallOutput, L235):
/// `outcome: Timeout { type: "timeout" } | Exit { exit_code, type: "exit" }`.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
pub enum ShellOutcome {
    /// `type: "timeout"` — the call exceeded `action.timeout_ms` and was
    /// killed by the environment.
    #[serde(rename = "timeout")]
    Timeout,
    /// `type: "exit"` — the process exited, carrying the numeric exit code.
    #[serde(rename = "exit")]
    Exit(ShellExit),
}

/// Exit payload for [`ShellOutcome::Exit`]. Spec: `{ exit_code, type: "exit" }`.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShellExit {
    /// Process exit code. Signed to preserve negative error codes on
    /// platforms that report them.
    pub exit_code: i32,
}

/// File-edit operation payload carried by
/// [`ResponseInputOutputItem::ApplyPatchCall`] /
/// [`ResponseOutputItem::ApplyPatchCall`].
///
/// Spec (openai-responses-api-spec.md §ApplyPatchCall L240-L246): the
/// `operation` field is a `type`-tagged union of three shapes —
/// `CreateFile { diff, path, type: "create_file" }`,
/// `DeleteFile { path, type: "delete_file" }`, and
/// `UpdateFile { diff, path, type: "update_file" }`. `DeleteFile` carries no
/// diff because the whole file is removed; the other two carry a unified
/// diff payload describing the edit.
///
/// `deny_unknown_fields` is applied so variants fail fast on foreign keys —
/// e.g. `{"type":"delete_file","path":"x","diff":"..."}` is rejected rather
/// than silently dropping the stray `diff`, matching the P5 fail-fast
/// contract applied elsewhere on protocol-surface structs.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type", deny_unknown_fields)]
#[serde(rename_all = "snake_case")]
#[expect(
    clippy::enum_variant_names,
    reason = "variant names mirror spec `create_file` / `delete_file` / `update_file` tags by design"
)]
pub enum ApplyPatchOperation {
    /// `{ type: "create_file", diff, path }` — create a new file whose
    /// contents are described by `diff`.
    CreateFile { diff: String, path: String },
    /// `{ type: "delete_file", path }` — remove an existing file.
    DeleteFile { path: String },
    /// `{ type: "update_file", diff, path }` — apply a unified diff to an
    /// existing file at `path`.
    UpdateFile { diff: String, path: String },
}

/// Status for a [`ResponseInputOutputItem::ApplyPatchCall`] /
/// [`ResponseOutputItem::ApplyPatchCall`] item.
///
/// Spec (openai-responses-api-spec.md §ApplyPatchCall L245):
/// `status: "in_progress" | "completed"`. Distinct from
/// [`ApplyPatchCallOutputStatus`] which adds `"failed"` for the output item.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ApplyPatchCallStatus {
    InProgress,
    Completed,
}

/// Status for a [`ResponseInputOutputItem::ApplyPatchCallOutput`] /
/// [`ResponseOutputItem::ApplyPatchCallOutput`] item.
///
/// Spec (openai-responses-api-spec.md §ApplyPatchCallOutput L249):
/// `status: "completed" | "failed"`. The output-side status intentionally
/// drops `"in_progress"` because the output only materialises once the
/// apply_patch attempt has terminated — either the edit applied cleanly or
/// it failed — so an in-progress output would be spec-invalid.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ApplyPatchCallOutputStatus {
    Completed,
    Failed,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct McpTool {
    pub server_url: Option<String>,
    pub authorization: Option<String>,
    /// Custom headers to send to MCP server (from request payload, not HTTP headers)
    #[serde(serialize_with = "crate::common::serialize_with_sorted_keys")]
    pub headers: Option<HashMap<String, String>>,
    pub server_label: String,
    pub server_description: Option<String>,
    /// Approval requirement configuration for MCP tools.
    pub require_approval: Option<RequireApproval>,
    /// List of allowed tool names, or a filter object with `read_only` /
    /// `tool_names` fields. Spec (openai-responses-api-spec.md L442):
    /// `allowed_tools: McpAllowedTools = array of string | McpToolFilter`.
    /// Backward-compat: legacy `["a","b"]` wire shape still deserializes via
    /// the untagged `List` variant.
    pub allowed_tools: Option<McpAllowedTools>,
    /// Identifier for service connectors (e.g. Dropbox, Gmail). One of
    /// `server_url` or `connector_id` must be provided per spec
    /// (openai-responses-api-spec.md L441-445).
    pub connector_id: Option<McpConnectorId>,
    /// When `true`, the MCP server's tool list is fetched lazily on first
    /// use rather than eagerly at request time. Spec
    /// (openai-responses-api-spec.md L441): `defer_loading?: bool`.
    /// Not yet present in OpenAI Python SDK 2.8.1 `types/responses/tool.py`;
    /// included here to track the documented Responses API surface.
    pub defer_loading: Option<bool>,
    /// Allowed invocation contexts (e.g. `["direct"]`, `["programmatic"]`).
    #[serde(default)]
    pub allowed_callers: Option<Vec<String>>,
    /// Optional tunnel identifier for hosted MCP transport.
    #[serde(default)]
    pub tunnel_id: Option<String>,
}

/// Allowed-tools filter for an MCP tool.
///
/// Spec (openai-responses-api-spec.md L442): `array of string | McpToolFilter`.
///
/// Variant order matters for `#[serde(untagged)]`: serde tries `List` first
/// (JSON array) so a bare `["foo","bar"]` wire shape keeps deserializing into
/// `List(vec!["foo","bar"])`. A JSON object falls through to `Filter`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(untagged)]
pub enum McpAllowedTools {
    /// Flat allow-list of tool names.
    List(Vec<String>),
    /// Object filter selecting tools by read-only flag and/or explicit names.
    Filter(McpToolFilter),
}

/// Object filter selecting MCP tools by read-only flag and/or explicit names.
///
/// Spec (openai-responses-api-spec.md L442): `McpToolFilter { read_only?, tool_names? }`.
///
/// `deny_unknown_fields` is applied so typoed keys (e.g. `"tool_namse"`) fail
/// fast at deserialize time rather than silently collapsing to an empty filter
/// — an empty filter would be projected by the router to "no name constraint",
/// unexpectedly broadening MCP tool exposure for payloads that meant to scope
/// it down.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Default, PartialEq, Eq, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct McpToolFilter {
    /// Match tools flagged read-only via MCP `readOnlyHint` annotation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_only: Option<bool>,
    /// Explicit list of allowed tool names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_names: Option<Vec<String>>,
}

/// Service-connector identifier for hosted MCP tools.
///
/// Spec (openai-responses-api-spec.md L443): exactly one of `server_url` or
/// `connector_id` is required on `McpTool`. The wire values are literal
/// snake-case strings such as `"connector_dropbox"`.
///
/// Enum values mirror OpenAI Python SDK 2.8.1
/// `types/responses/tool.py::Mcp.connector_id`.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
pub enum McpConnectorId {
    #[serde(rename = "connector_dropbox")]
    Dropbox,
    #[serde(rename = "connector_gmail")]
    Gmail,
    #[serde(rename = "connector_googlecalendar")]
    GoogleCalendar,
    #[serde(rename = "connector_googledrive")]
    GoogleDrive,
    #[serde(rename = "connector_microsoftteams")]
    MicrosoftTeams,
    #[serde(rename = "connector_outlookcalendar")]
    OutlookCalendar,
    #[serde(rename = "connector_outlookemail")]
    OutlookEmail,
    #[serde(rename = "connector_sharepoint")]
    SharePoint,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Default, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebSearchPreviewTool {
    pub search_context_size: Option<String>,
    pub user_location: Option<Value>,
    /// The kinds of content the search returns, `text` and `image` in the
    /// public API (`SearchContentType`).
    pub search_content_types: Option<Vec<String>>,
}

/// Non-preview hosted web search tool configuration.
///
/// Spec: `{ type: "web_search" | "web_search_2025_08_26", filters? { allowed_domains? },
/// return_token_budget?: "default"|"unlimited", search_context_size?: "low"|"medium"|"high",
/// user_location? }`.
///
/// Distinct from `WebSearchPreviewTool`: adds `filters.allowed_domains` (domain
/// allowlist), `return_token_budget`, and pins `search_context_size` to the spec-listed enum.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Default, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebSearchTool {
    /// Whether the tool may fetch live external sources rather than cached results.
    pub external_web_access: Option<bool>,
    /// Whether the tool may fetch indexed web sources.
    pub indexed_web_access: Option<bool>,
    /// Optional domain allowlist applied to candidate sources.
    pub filters: Option<WebSearchFilters>,
    /// Search-result context token budget. Spec enum: `"default" | "unlimited"`.
    pub return_token_budget: Option<WebSearchReturnTokenBudget>,
    /// Search context budget. Spec enum: `"low" | "medium" | "high"`.
    pub search_context_size: Option<WebSearchContextSize>,
    /// Content kinds the search may return (e.g. `"text"`, `"image"`).
    pub search_content_types: Option<Vec<String>>,
    /// Approximate user location used to bias results.
    pub user_location: Option<WebSearchUserLocation>,
}

/// Filters for the non-preview `web_search` tool.
///
/// Spec: `filters? { allowed_domains? }`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Default, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebSearchFilters {
    /// Optional list of domains to restrict search results to.
    pub allowed_domains: Option<Vec<String>>,
}

/// Search context budget for the non-preview `web_search` tool.
///
/// Spec: `search_context_size?: "low" | "medium" | "high"`.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WebSearchContextSize {
    Low,
    Medium,
    High,
}

/// Search-result token budget for the non-preview `web_search` tool.
///
/// Spec: `return_token_budget?: "default" | "unlimited"`.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WebSearchReturnTokenBudget {
    Default,
    Unlimited,
}

/// Approximate user location for the non-preview `web_search` tool.
///
/// Spec: `user_location: { city?, country?: ISO2, region?, timezone?: IANA, type?: "approximate" }`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Default, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebSearchUserLocation {
    /// City name.
    pub city: Option<String>,
    /// ISO-3166-1 alpha-2 country code (e.g. `"US"`).
    pub country: Option<String>,
    /// Region / state / province name.
    pub region: Option<String>,
    /// IANA timezone identifier (e.g. `"America/Los_Angeles"`).
    pub timezone: Option<String>,
    /// Discriminator. Spec only enumerates `"approximate"`.
    #[serde(rename = "type")]
    pub location_type: Option<String>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Default, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CodeInterpreterTool {
    pub container: Option<Value>,
    pub environment: Option<ResponseToolEnvironment>,
    /// Allowed invocation contexts (e.g. `["direct"]`, `["programmatic"]`).
    #[serde(default)]
    pub allowed_callers: Option<Vec<String>>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Default, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResponseToolEnvironment {}

/// Configuration payload for the `image_generation` built-in tool.
///
/// Spec: `{ type: "image_generation", action?, background?, input_fidelity?,
/// input_image_mask?, model?, moderation?, output_compression?, output_format?,
/// partial_images?, quality?, size? }`. All inner fields are optional; the
/// model picks defaults documented in the spec.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Default, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageGenerationTool {
    /// `"generate" | "edit" | "auto"` (default `auto`). Free-form string here so
    /// future actions added by OpenAI deserialize without a wire break.
    pub action: Option<String>,
    /// `"transparent" | "opaque" | "auto"` (default `auto`).
    pub background: Option<String>,
    /// `"high" | "low"` — gpt-image-1 / gpt-image-1.5 only (not 1-mini).
    pub input_fidelity: Option<String>,
    /// Reference image used by `edit` action; mask either by uploaded file or URL.
    pub input_image_mask: Option<ImageInputMask>,
    /// `string | "gpt-image-1" | "gpt-image-1-mini" | "gpt-image-1.5"` — kept as
    /// `String` so unknown model identifiers passed through unchanged.
    pub model: Option<String>,
    /// `"auto" | "low"`.
    pub moderation: Option<String>,
    /// Output compression level. Spec default `100` when omitted; we keep
    /// `Option` so an unset field round-trips as absent (not `null`, via
    /// `#[serde_with::skip_serializing_none]`) rather than forcing 100.
    pub output_compression: Option<u32>,
    /// `"png" | "webp" | "jpeg"`.
    pub output_format: Option<String>,
    /// `0..3` — number of partial images to stream.
    pub partial_images: Option<u32>,
    /// `"low" | "medium" | "high" | "auto"`.
    pub quality: Option<String>,
    /// `"1024x1024" | "1024x1536" | "1536x1024" | "auto"`.
    pub size: Option<String>,
}

/// Mask reference for image-generation `edit` calls. Spec: `{ file_id?, image_url? }`.
/// Reuses the same upload conventions as P1 `InputImage`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Default, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageInputMask {
    pub file_id: Option<String>,
    pub image_url: Option<String>,
}

/// Status values for an `image_generation_call` output item.
///
/// Spec: `"in_progress" | "completed" | "generating" | "failed"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ImageGenerationCallStatus {
    InProgress,
    Completed,
    Generating,
    Failed,
}

/// `require_approval` values.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(untagged)]
pub enum RequireApproval {
    Mode(RequireApprovalMode),
    Rules(RequireApprovalRules),
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RequireApprovalMode {
    Always,
    Never,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RequireApprovalRules {
    pub always: Option<RequireApprovalFilter>,
    pub never: Option<RequireApprovalFilter>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RequireApprovalFilter {
    pub tool_names: Option<Vec<String>>,
    pub read_only: Option<bool>,
}

/// Computer-use preview tool payload.
///
/// Spec (openai-responses-api-spec.md §tools): `ComputerUsePreview
/// { display_height, display_width, environment, type: "computer_use_preview" }`.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComputerUsePreviewTool {
    /// Height of the simulated display in pixels.
    pub display_height: u32,
    /// Width of the simulated display in pixels.
    pub display_width: u32,
    /// Operating environment the model should target.
    pub environment: ComputerEnvironment,
}

/// Environment selector for [`ComputerUsePreviewTool`].
///
/// Spec (openai-responses-api-spec.md §tools): `environment:
/// "windows"|"mac"|"linux"|"ubuntu"|"browser"`.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ComputerEnvironment {
    Windows,
    Mac,
    Linux,
    Ubuntu,
    Browser,
}

/// Mouse button used by the `Click` action.
///
/// Spec (openai-responses-api-spec.md §ComputerAction): `button:
/// "left"|"right"|"wheel"|"back"|"forward"`. Only the `Click` action carries a
/// `button` field; `Scroll` uses `scroll_x`/`scroll_y` offsets.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    Left,
    Right,
    Wheel,
    Back,
    Forward,
}

/// `(x, y)` coordinate pair used in `Drag.path` and `Move/Click/Scroll` actions.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComputerCoordinate {
    pub x: i32,
    pub y: i32,
}

/// Discriminated union of computer-use actions the model may emit.
///
/// Spec (openai-responses-api-spec.md §ComputerAction):
/// `Click | DoubleClick | Drag | Keypress | Move | Screenshot | Scroll | Type | Wait`.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ComputerAction {
    /// `{ type: "click", button, x, y, keys? }`.
    Click {
        button: MouseButton,
        x: i32,
        y: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        keys: Option<Vec<String>>,
    },
    /// `{ type: "double_click", x, y, keys? }`.
    DoubleClick {
        x: i32,
        y: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        keys: Option<Vec<String>>,
    },
    /// `{ type: "drag", path, keys? }`.
    Drag {
        path: Vec<ComputerCoordinate>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        keys: Option<Vec<String>>,
    },
    /// `{ type: "keypress", keys }`.
    Keypress { keys: Vec<String> },
    /// `{ type: "move", x, y, keys? }`.
    Move {
        x: i32,
        y: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        keys: Option<Vec<String>>,
    },
    /// `{ type: "screenshot" }`.
    Screenshot,
    /// `{ type: "scroll", scroll_x, scroll_y, x, y, keys? }`.
    Scroll {
        scroll_x: i32,
        scroll_y: i32,
        x: i32,
        y: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        keys: Option<Vec<String>>,
    },
    /// `{ type: "type", text }`.
    Type { text: String },
    /// `{ type: "wait" }`.
    Wait,
}

/// Status for a [`ResponseInputOutputItem::ComputerCall`] /
/// [`ResponseOutputItem::ComputerCall`] item.
///
/// Spec (openai-responses-api-spec.md §ComputerCall): `status: "in_progress"
/// | "completed" | "incomplete"`.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ComputerCallStatus {
    InProgress,
    Completed,
    Incomplete,
}

/// One pending or acknowledged safety check attached to a computer-use call.
///
/// Spec (openai-responses-api-spec.md §ComputerCall): `pending_safety_checks:
/// array of { id, code, message }`. Per SDK v2.8.1
/// (`types/responses/response_computer_tool_call.py::PendingSafetyCheck`),
/// `code` and `message` are `Optional[str] = None`, so we mirror that here to
/// round-trip payloads that omit either field.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComputerSafetyCheck {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// Output payload of a [`ResponseInputOutputItem::ComputerCallOutput`] item.
///
/// Spec (openai-responses-api-spec.md §ComputerCallOutput.output):
/// `ResponseComputerToolCallOutputScreenshot { type: "computer_screenshot",
/// file_id?, image_url? }`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ComputerCallOutputContent {
    /// `{ type: "computer_screenshot", file_id?, image_url? }`.
    ComputerScreenshot {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        file_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        image_url: Option<String>,
    },
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct ResponseReasoningParam {
    #[serde(default = "default_reasoning_effort")]
    pub effort: Option<ReasoningEffort>,
    pub summary: Option<ReasoningSummary>,
    /// The reasoning execution mode (`ReasoningModeEnum`: `standard`, `pro`,
    /// or another string the upstream takes), forwarded as given.
    pub mode: Option<String>,
    /// Which reasoning items are rendered back to the model on later turns.
    pub context: Option<ReasoningContext>,
    /// The deprecated spelling of `summary`, forwarded as given. It is a field
    /// of its own rather than an alias, so a body that sends both spellings
    /// still parses.
    pub generate_summary: Option<ReasoningSummary>,
}

/// Which reasoning items are rendered back to the model on later turns
/// (`Reasoning.context` in the spec); `auto` lets the model decide.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningContext {
    Auto,
    CurrentTurn,
    AllTurns,
}

impl ReasoningContext {
    /// The wire value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::CurrentTurn => "current_turn",
            Self::AllTurns => "all_turns",
        }
    }
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default function must match field type Option<T>"
)]
fn default_reasoning_effort() -> Option<ReasoningEffort> {
    Some(ReasoningEffort::Medium)
}

/// OpenAI `reasoning.effort` tiers, lowest to highest. `none` turns reasoning
/// off; it is distinct from an absent field, which defaults to `medium`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ReasoningEffort {
    /// The wire value, which is also the Chat `reasoning_effort` string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// Parse a wire value; `None` for anything outside the OpenAI tiers.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "none" => Some(Self::None),
            "minimal" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::Xhigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningSummary {
    Auto,
    Concise,
    Detailed,
}

impl ReasoningSummary {
    /// The wire value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Concise => "concise",
            Self::Detailed => "detailed",
        }
    }
}

/// Content can be either a simple string or array of content parts (for SimpleInputMessage)
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum StringOrContentParts {
    String(String),
    #[serde(deserialize_with = "crate::kind_read::list")]
    Array(Vec<ResponseContentPart>),
}

impl StringOrContentParts {
    /// Project tool output into a text-only backend without silently losing
    /// media: a part without text is refused, and the refusal names the part.
    pub fn to_text_only(&self) -> Result<String, String> {
        match self {
            Self::String(text) => Ok(text.clone()),
            Self::Array(parts) => {
                let mut text = String::new();
                for part in parts {
                    let Some(part_text) = part.text() else {
                        let kind = part.type_name();
                        return Err(format!(
                            "Unsupported content part type {kind:?} in a function output for text-only backends: only text parts are carried as a tool result"
                        ));
                    };
                    text.push_str(part_text);
                }
                Ok(text)
            }
        }
    }
}

impl From<String> for StringOrContentParts {
    fn from(text: String) -> Self {
        Self::String(text)
    }
}

/// Phase label for assistant messages in the Responses API.
///
/// For gpt-5.3-codex+ multi-turn conversations, preserving and resending the
/// original `phase` value avoids quality / latency degradation — the model
/// relies on it to disambiguate commentary-style reasoning from the final
/// answer. Opaque to SMG otherwise; preserved verbatim through store+retrieve,
/// SSE output, and upstream passthrough.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MessagePhase {
    Commentary,
    FinalAnswer,
}

/// Content part carried inside a [`ResponseInputOutputItem::AgentMessage`].
///
/// Mirrors Codex's `AgentMessageInputContent` (`input_text` or
/// `encrypted_content`). Unknown part kinds fail deserialization fast so
/// callers get a clear error naming the offending part rather than silently
/// dropping sub-agent payload.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentMessageContentPart {
    InputText { text: String },
    EncryptedContent { encrypted_content: String },
}

impl AgentMessageContentPart {
    /// Plaintext carried by this part, or `None` for encrypted payloads.
    pub fn text(&self) -> Option<&str> {
        match self {
            Self::InputText { text } => Some(text),
            Self::EncryptedContent { .. } => None,
        }
    }

    /// The wire-format type name of this part.
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::InputText { .. } => "input_text",
            Self::EncryptedContent { .. } => "encrypted_content",
        }
    }
}

/// Execution context that produced a tool call or output (OpenAI Responses API
/// Programmatic Tool Calling).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolCallCaller {
    Direct,
    Program { caller_id: String },
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum ResponseInputOutputItem {
    #[serde(rename = "message")]
    Message {
        id: String,
        role: String,
        #[serde(deserialize_with = "crate::kind_read::list")]
        content: Vec<ResponseContentPart>,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<String>,
        /// Optional phase label, preserved from previous assistant output so
        /// gpt-5.3-codex+ multi-turn does not degrade (spec: ResponseOutputMessage.phase).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        phase: Option<MessagePhase>,
    },
    #[serde(rename = "reasoning")]
    #[non_exhaustive]
    Reasoning {
        /// Optional on input: Codex models `reasoning.id` as optional and
        /// strips non-conforming IDs before resending history.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, deserialize_with = "crate::kind_read::list_or_null")]
        summary: Vec<SummaryTextContent>,
        #[serde(
            default,
            deserialize_with = "crate::kind_read::list_or_null",
            skip_serializing_if = "Vec::is_empty"
        )]
        content: Vec<ResponseReasoningContent>,
        /// Encrypted reasoning payload for gpt-5 / o-series round-trip via
        /// `previous_response_id`. Opaque to SMG; preserved verbatim.
        #[serde(skip_serializing_if = "Option::is_none")]
        #[serde(default)]
        encrypted_content: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<String>,
    },
    #[serde(rename = "function_call")]
    FunctionToolCall {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caller: Option<ToolCallCaller>,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        namespace: Option<String>,
        arguments: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        output: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<String>,
    },
    #[serde(rename = "function_call_output")]
    FunctionCallOutput {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caller: Option<ToolCallCaller>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        namespace: Option<String>,
        output: StringOrContentParts,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<String>,
    },
    #[serde(rename = "mcp_approval_request")]
    McpApprovalRequest {
        id: String,
        server_label: String,
        name: String,
        arguments: String,
    },
    #[serde(rename = "mcp_approval_response")]
    McpApprovalResponse {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        approval_request_id: String,
        approve: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    /// `type: "image_generation_call"` — round-trip form for an image generated
    /// in a prior turn. Spec (OpenAI Responses API, multi-turn image-edit
    /// flow): clients may resubmit only `{ type, id }` to reference a prior
    /// generation by identifier, so `result` and `status` are accepted as
    /// absent on the input side. The full shape is
    /// `{ id, action?, background?, output_format?, quality?, result?: base64,
    /// revised_prompt?, size?, status?, type }`.
    ///
    /// This mirrors the OpenAI Python SDK 2.8.x
    /// `response_input_item_param.ImageGenerationCall` TypedDict: while the
    /// TypedDict types those fields as `Required[Optional[...]]`, the HTTP
    /// API itself documents the id-only multi-turn reference form (see the
    /// image-generation tool guide), and `skip_serializing_if` keeps the
    /// serialized form spec-compatible when a full item is round-tripped.
    /// The server-side `ResponseOutputItem::ImageGenerationCall` variant
    /// carries the same metadata so real OpenAI responses
    /// (`action`/`background`/`output_format`/`quality`/`size`) survive
    /// cloud-passthrough and persistence round-trips.
    ///
    /// The metadata fields (`action`, `background`, `output_format`,
    /// `quality`, `size`) are typed as `Option<String>` rather than
    /// narrow enums so unknown or future-added values pass through
    /// unchanged — this mirrors `ImageGenerationTool` on the input-tool
    /// side.
    #[serde(rename = "image_generation_call")]
    ImageGenerationCall {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// `"generate" | "edit" | "auto"` — which image-generation action the
        /// prior turn dispatched. Preserved free-form so future actions pass
        /// through without a wire break.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        action: Option<String>,
        /// `"transparent" | "opaque" | "auto"`. Matches the
        /// `image_generation` tool input knob of the same name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        background: Option<String>,
        /// Optional error payload carried on failed image-generation items.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<Value>,
        /// `"png" | "webp" | "jpeg"`. Matches the `image_generation` tool
        /// input knob of the same name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_format: Option<String>,
        /// `"auto" | "low" | "medium" | "high" | "standard" | "hd"`. Matches
        /// the `image_generation` tool input knob of the same name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        quality: Option<String>,
        /// Base64-encoded image bytes. Omitted on id-only references.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        result: Option<String>,
        /// Prompt text the mainline model rewrote before dispatching the
        /// image-generation call. Preserved so downstream turns/storage do
        /// not drop it on replay.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revised_prompt: Option<String>,
        /// `"auto" | "1024x1024" | "1024x1536" | "1536x1024"`. Matches the
        /// `image_generation` tool input knob of the same name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        size: Option<String>,
        /// Generation status. Omitted on id-only references.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<ImageGenerationCallStatus>,
        /// Optional SVG usage metadata.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        svg_usage: Option<Value>,
    },
    /// `type: "compaction"` — opaque compacted-history payload generated by
    /// the `/v1/responses/compact` API. Spec
    /// (openai-responses-api-spec.md §InputItemList L203-205):
    /// `Compaction { encrypted_content, type, id }`. `id` is optional on the
    /// input wire so newly-minted client-side compactions can omit it; it is
    /// always present on items round-tripped from a previous response.
    #[serde(rename = "compaction")]
    Compaction {
        encrypted_content: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    /// `{ type: "computer_call", id, call_id, action?, actions?, status,
    /// pending_safety_checks }`.
    ///
    /// Spec (openai-responses-api-spec.md §ComputerCall): single-action
    /// `action` is the legacy shape; `actions` carries the flattened batch
    /// for `computer_use`. Both fields are optional independently, so callers
    /// can roundtrip either form.
    #[serde(rename = "computer_call")]
    ComputerCall {
        id: String,
        call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        action: Option<ComputerAction>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        actions: Option<Vec<ComputerAction>>,
        status: ComputerCallStatus,
        /// Always serialized (including an empty `[]`). The official OpenAI
        /// Python SDK (`openai==2.8.1`,
        /// `types/responses/response_computer_tool_call.py`) declares this as a
        /// non-`Optional` `List[PendingSafetyCheck]`, so the field must always
        /// appear on the wire — an empty array is semantically distinct from
        /// omitting the field.
        #[serde(default)]
        pending_safety_checks: Vec<ComputerSafetyCheck>,
    },
    /// `{ type: "computer_call_output", id?, call_id, output,
    /// acknowledged_safety_checks?, status? }`.
    ///
    /// Spec (openai-responses-api-spec.md §ComputerCallOutput): `output` is the
    /// [`ComputerCallOutputContent::ComputerScreenshot`] payload;
    /// `acknowledged_safety_checks` and `status` are both optional per spec.
    #[serde(rename = "computer_call_output")]
    ComputerCallOutput {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        call_id: String,
        output: ComputerCallOutputContent,
        /// The safety checks the developer acknowledged. The public API's
        /// input item takes an array or `null`; `null` reads as none.
        #[serde(
            default,
            deserialize_with = "deserialize_null_as_empty_vec",
            skip_serializing_if = "Vec::is_empty"
        )]
        acknowledged_safety_checks: Vec<ComputerSafetyCheck>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<ComputerCallStatus>,
    },
    /// `type: "custom_tool_call"` — assistant's call into a registered
    /// custom tool. Spec: `{ call_id, input, name, type, id?, namespace? }`.
    /// `id` / `namespace` are modelled as `Option<String>` so newly-minted
    /// client-side calls can omit them; they are populated on items
    /// round-tripped from a previous response. `input` is the model's
    /// free-form payload (constrained by the tool's `format` if grammar is
    /// set); the client owns execution and replies with a matching
    /// [`Self::CustomToolCallOutput`].
    #[serde(rename = "custom_tool_call")]
    CustomToolCall {
        call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caller: Option<ToolCallCaller>,
        input: String,
        name: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        namespace: Option<String>,
    },
    /// `type: "custom_tool_call_output"` — client's response to a
    /// `custom_tool_call`. Spec: `{ call_id, output, type, id?, caller?, name? }`
    /// (no `status` field per spec). `id` is `Option<String>` for the same
    /// reason as `CustomToolCall.id` above. `output` is either a plain string
    /// or an array of input-typed content parts (`input_text` / `input_image`
    /// / `input_file`).
    #[serde(rename = "custom_tool_call_output")]
    CustomToolCallOutput {
        call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caller: Option<ToolCallCaller>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        output: CustomToolCallOutputContent,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    /// `type: "shell_call"` — assistant's call into the containerized
    /// [`ResponseTool::Shell`] tool.
    ///
    /// Spec (openai-responses-api-spec.md §ShellCall, L228-231) +
    /// OpenAI SDK v2.8.1 `ResponseFunctionShellToolCall`:
    /// `{ action, call_id, type, id, environment, status, created_by?, caller? }`.
    /// `id` is `Option<String>` so newly-minted client-side calls can omit
    /// it; the model populates it on items round-tripped from a previous
    /// response. `created_by` carries provenance metadata the SDK types
    /// as `Optional[str]` — present when the item was emitted by the
    /// platform, absent on client-authored calls.
    #[serde(rename = "shell_call")]
    ShellCall {
        action: ShellCallAction,
        call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caller: Option<ToolCallCaller>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Resolved execution environment. Spec constrains this to
        /// `local` or `container_reference` on the call form (see
        /// [`ShellCallEnvironment`] docs).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        environment: Option<ShellCallEnvironment>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<ShellCallStatus>,
        /// Provenance tag mirroring the SDK's `created_by: Optional[str]`
        /// on `ResponseFunctionShellToolCall`. Dropped at serialize time
        /// when absent so client-authored calls do not carry a null
        /// placeholder.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        created_by: Option<String>,
    },
    /// `type: "shell_call_output"` — client's reply to a `shell_call`.
    ///
    /// Spec (openai-responses-api-spec.md §ShellCallOutput, L233-238) +
    /// OpenAI SDK v2.8.1 `ResponseFunctionShellToolCallOutput`:
    /// `{ call_id, output, type, id, max_output_length?, status, created_by?, caller? }`.
    /// `id`, `max_output_length`, and `created_by` are modelled as
    /// `Option` per the SDK's `Optional[...]` typing; the server populates
    /// them on items round-tripped from a previous response.
    #[serde(rename = "shell_call_output")]
    ShellCallOutput {
        call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caller: Option<ToolCallCaller>,
        output: Vec<ShellOutputChunk>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_output_length: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<ShellCallStatus>,
        /// Provenance tag mirroring the SDK's `created_by: Optional[str]`
        /// on `ResponseFunctionShellToolCallOutput`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        created_by: Option<String>,
    },
    /// `type: "apply_patch_call"` — model-issued file-edit request. Spec
    /// (openai-responses-api-spec.md §ApplyPatchCall L240-L246):
    /// `{ call_id, operation, status, type, id, caller? }`. `id` is `Option<String>`
    /// so newly-minted client-side calls can omit it; it is always present on
    /// items round-tripped from a previous response. The `operation` union is
    /// `CreateFile | DeleteFile | UpdateFile` per
    /// [`ApplyPatchOperation`]; the client owns execution (apply the diff on
    /// disk) and replies with a matching [`Self::ApplyPatchCallOutput`].
    #[serde(rename = "apply_patch_call")]
    ApplyPatchCall {
        call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caller: Option<ToolCallCaller>,
        operation: ApplyPatchOperation,
        status: ApplyPatchCallStatus,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    /// `type: "apply_patch_call_output"` — client's response to an
    /// `apply_patch_call`. Spec (openai-responses-api-spec.md
    /// §ApplyPatchCallOutput L248-L251): `{ call_id, status, type, id,
    /// output, caller? }` where `output` is optional log text. `id` is
    /// `Option<String>` for the same reason as `ApplyPatchCall.id` above;
    /// `output` uses `skip_serializing_if` so a no-log success round-trips
    /// without emitting an explicit `null`.
    #[serde(rename = "apply_patch_call_output")]
    ApplyPatchCallOutput {
        call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caller: Option<ToolCallCaller>,
        status: ApplyPatchCallOutputStatus,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        output: Option<String>,
    },
    /// `type: "local_shell_call"` — assistant's call into the
    /// `local_shell` built-in tool. Spec
    /// (openai-responses-api-spec.md §LocalShellCall L219-222):
    /// `{ id?, action, call_id?, status, type }` where `action` is a
    /// [`LocalShellExec`] payload describing the command to run on the
    /// host. `id` and `call_id` are optional on input to match Codex's wire
    /// shape.
    #[serde(rename = "local_shell_call")]
    LocalShellCall {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_id: Option<String>,
        action: LocalShellExec,
        status: LocalShellCallStatus,
    },
    /// `type: "local_shell_call_output"` — client's response to a
    /// `local_shell_call`. Spec
    /// (openai-responses-api-spec.md §LocalShellCallOutput L224-226):
    /// `{ id, output, type, status }`. `output` is a single string
    /// carrying the command's serialized JSON output; `status` is
    /// optional per SDK v2.8.1 (`openai==2.8.1`,
    /// `types/responses/response_input_item_param.py`
    /// `LocalShellCallOutput` — `Optional` on `status`).
    #[serde(rename = "local_shell_call_output")]
    LocalShellCallOutput {
        id: String,
        output: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<LocalShellCallStatus>,
    },
    /// `type: "mcp_call"` — assistant-emitted hosted-MCP tool call replayed
    /// as an input item for stateless multi-turn (`store=false`) flows.
    ///
    /// Spec (openai-responses-api-spec.md §McpCall L264-266):
    /// `{ id, arguments, name, server_label, type, approval_request_id?, error?, output?, status? }`.
    /// Shape mirrors [`ResponseOutputItem::McpCall`] but `approval_request_id`,
    /// `error`, `output`, and `status` are optional on the input side so
    /// replay of an abridged or in-flight call (no output yet) stays
    /// lossless.
    #[serde(rename = "mcp_call")]
    McpCall {
        id: String,
        arguments: String,
        name: String,
        server_label: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        approval_request_id: Option<String>,
        #[serde(
            default,
            deserialize_with = "mcp_call_error_compat",
            skip_serializing_if = "Option::is_none"
        )]
        error: Option<McpToolCallError>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<String>,
    },
    /// `type: "mcp_list_tools"` — hosted-MCP server's tool listing replayed
    /// as an input item.
    ///
    /// Spec (openai-responses-api-spec.md §McpListTools L253-255):
    /// `{ id, server_label, tools, type, error? }` where each `tools` entry
    /// is `{ input_schema, name, annotations?, description? }`. Shape
    /// mirrors [`ResponseOutputItem::McpListTools`] with `error` optional
    /// per SDK v2.8.1
    /// `types/responses/response_input_item.py::McpListTools`.
    #[serde(rename = "mcp_list_tools")]
    McpListTools {
        id: String,
        server_label: String,
        tools: Vec<McpToolInfo>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    /// `type: "additional_tools"` — inline tool declarations injected at a
    /// specific point in the conversation `input` (OpenAI Responses API /
    /// Codex Responses Lite).
    #[serde(rename = "additional_tools")]
    AdditionalTools {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        role: Option<String>,
        tools: Vec<ResponseTool>,
    },
    /// `type: "agent_message"` — inter-agent message emitted by Codex native
    /// multi-agent (`spawn_agent` / `send_message`) to deliver a parent task
    /// or peer message to a sub-agent.
    #[serde(rename = "agent_message")]
    AgentMessage {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        author: String,
        recipient: String,
        content: Vec<AgentMessageContentPart>,
        /// Codex stamps agent mail with creation time and content attribution.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        internal_chat_message_metadata_passthrough: Option<serde_json::Map<String, Value>>,
    },
    /// `type: "tool_search_call"` — deferred tool discovery invocation.
    #[serde(rename = "tool_search_call")]
    ToolSearchCall {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_id: Option<String>,
        arguments: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        execution: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<String>,
    },
    /// `type: "tool_search_output"` — tool definitions returned for a
    /// `tool_search_call`.
    #[serde(rename = "tool_search_output")]
    ToolSearchOutput {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        execution: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<String>,
        tools: Vec<Value>,
    },
    /// `type: "web_search_call"` — hosted web-search call replayed in history
    /// (including cross-model session continuations).
    #[serde(rename = "web_search_call")]
    WebSearchCall {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        action: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        results: Option<Vec<WebSearchResult>>,
    },
    /// `type: "program"` — Programmatic Tool Calling program item.
    #[serde(rename = "program")]
    Program {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        call_id: String,
        code: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fingerprint: Option<String>,
    },
    /// `type: "program_output"` — output of a Programmatic Tool Calling item.
    #[serde(rename = "program_output")]
    ProgramOutput {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        call_id: String,
        result: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<String>,
    },
    #[serde(untagged)]
    SimpleInputMessage {
        content: StringOrContentParts,
        role: String,
        /// Spec: `EasyInputMessage.type` is `optional "message"`. Constrained
        /// to a single-value tag enum so payloads with an unknown `type`
        /// (e.g. `"input_file"`, `"totally_made_up"`) do not silently land
        /// in this untagged catch-all variant — P5 fail-fast contract.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[serde(rename = "type")]
        r#type: Option<SimpleInputMessageTypeTag>,
        /// Optional phase label (spec: EasyInputMessage.phase).
        ///
        /// Preserved through conversation storage so gpt-5.3-codex+ does not
        /// lose the commentary/final_answer distinction across turns.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        phase: Option<MessagePhase>,
    },
    /// `type: "item_reference"` — pointer to a previously-stored item in the
    /// active conversation. Spec (openai-responses-api-spec.md §InputItemList
    /// L275-276): `ItemReference { id, type }` where `type` is
    /// `optional "item_reference"`. The variant is declared as
    /// `#[serde(untagged)]` because the `type` discriminator is optional on
    /// the wire; `r#type` is pinned to [`ItemReferenceTypeTag`] so payloads
    /// whose `type` is not `"item_reference"` (e.g. `"totally_made_up"`) do
    /// not silently land in this catch-all variant — P5 fail-fast contract.
    ///
    /// Declared AFTER [`Self::SimpleInputMessage`] so a `{id, role, content}`
    /// payload (the id-carrying shape of `SimpleInputMessage`) still lands in
    /// `SimpleInputMessage` first; only `{id}` / `{id, type: "item_reference"}`
    /// payloads — which fail `SimpleInputMessage`'s required-field check —
    /// fall through to this arm.
    ///
    /// Backend resolution (router looks up `id` from conversation history and
    /// substitutes the referenced item inline) is deferred to a future R
    /// task; this variant only adds the schema surface.
    #[serde(untagged)]
    ItemReference {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[serde(rename = "type")]
        r#type: Option<ItemReferenceTypeTag>,
    },
}

/// One `input` item read by its shape. The derived reader of
/// [`ResponseInputOutputItem`] (the `type` tag, with the two shapes sent
/// without one as its fallbacks) reports a refusal inside a message sent
/// without a tag, the shape every client sends, as "data did not match any
/// variant of untagged enum ResponseInputOutputItem", naming no part and no
/// field, and the same for a `message` sent without an `id`, which fails
/// its tagged variant and lands in the same fallback. Both are read field
/// by field instead, so the refusal names the field (`content[1].detail:
/// unknown variant ...`); every other item is read in place when its `type` names
/// a tagged shape — first by [`try_push_hot_tagged_item`] for the four hot kinds
/// (`message`, `reasoning`, `function_call`, `function_call_output`) and directly
/// by [`TaggedItem`] for every other tagged kind (or when declined) — and by the
/// derived reader otherwise or on refusal (see [`typed_item_refusal`]).
#[inline(never)]
fn push_input_item<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
    out: &mut Vec<ResponseInputOutputItem>,
) -> Result<(), D::Error> {
    let mut fields = ItemFields::deserialize(deserializer)?;
    let (mut type_idx, mut id_idx, mut role_idx, mut content_idx, mut phase_idx) =
        (None, None, None, None, None);
    for (idx, (key, _)) in fields.0.iter().enumerate() {
        match key.as_ref() {
            "type" => type_idx = Some(idx),
            "id" => id_idx = Some(idx),
            "role" => role_idx = Some(idx),
            "content" => content_idx = Some(idx),
            "phase" => phase_idx = Some(idx),
            _ => {}
        }
    }
    let kind = type_idx.and_then(|idx| fields.0[idx].1.as_str());
    // A message without a `type` carries a role and a content, or one of them and no `id`; a
    // `message` with an `id` and string `content` is read field by field so its refusal names
    // the field.
    let by_field = if type_idx.is_some() {
        kind == Some("message")
            && (id_idx.is_none() || content_idx.is_some_and(|idx| fields.0[idx].1.is_string()))
    } else {
        (role_idx.is_some() && content_idx.is_some())
            || (id_idx.is_none() && (role_idx.is_some() || content_idx.is_some()))
    };
    if by_field {
        let tag = (kind == Some("message")).then_some(SimpleInputMessageTypeTag::Message);
        return push_simple_input_message(out, fields, role_idx, content_idx, phase_idx, tag)
            .map_err(serde::de::Error::custom);
    }
    if let Some(idx) = type_idx {
        if matches!(
            kind,
            Some("message" | "reasoning" | "function_call" | "function_call_output")
        ) && try_push_hot_tagged_item(out, idx, &mut fields).is_some()
        {
            return Ok(());
        }
    }
    push_cold_input_item(out, fields, type_idx).map_err(serde::de::Error::custom)
}

#[cold]
#[inline(never)]
fn push_cold_input_item(
    out: &mut Vec<ResponseInputOutputItem>,
    fields: ItemFields<'_>,
    type_idx: Option<usize>,
) -> Result<(), String> {
    let kind = type_idx.and_then(|idx| fields.0[idx].1.as_str());
    // An item reference carries a `type` and has no tagged shape.
    let in_place = type_idx
        .filter(|_| kind.is_some_and(|kind| kind != "item_reference"))
        .and_then(|idx| {
            let entries = fields.0.iter().map(|(k, v)| (BStr::new(k), v));
            tagged_item(
                &fields.0[idx].1,
                MapDeserializer::<_, serde_json::Error>::new(entries),
            )
            .ok()
        });
    let item = match in_place {
        Some(item) => item,
        None => {
            let obj = ItemVal::Object(fields.0);
            match ResponseInputOutputItem::deserialize(&obj) {
                Ok(item) => item,
                Err(e) if crate::kind_read::is_direct() => return Err(e.to_string()),
                Err(e) => return Err(typed_item_refusal(&obj.into_value(), e)),
            }
        }
    };
    out.push(item);
    Ok(())
}

/// An item's fields, read one entry at a time so a repeated key is refused
/// with serde's own words (`duplicate field `role``), as the derived readers
/// refuse it, instead of the last value winning; each value is read by the
/// crate's strict value reader, so a key repeated at any depth below the
/// item's own is refused the same way. That is the derived readers' answer
/// for a key a typed struct reads; a key it does not know, and a free-form
/// value or a map inside an item (a shell call's `env`, an MCP tool's
/// `input_schema`), is refused too, where a derived read passes over the
/// key or keeps the last value: one rule for the whole item, since the
/// buffer cannot tell these places apart. The place is the deserializer's
/// to name, as it is for the derived readers (the door's path tracker
/// records the nested read: `input[0].content[0]: duplicate field `text``).
/// The item's own fields stay in arrival order: an item has a handful of
/// keys, and a walk over them finds one for less than a hashed map spends
/// on it.
struct ItemFields<'de>(Vec<FlatEntry<'de>>);

impl<'de> Deserialize<'de> for ItemFields<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FieldsVisitor;

        impl<'de> serde::de::Visitor<'de> for FieldsVisitor {
            type Value = ItemFields<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("an input item")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut entries: A,
            ) -> Result<Self::Value, A::Error> {
                strict_fields_with(&mut entries, 6, |key, e| match key {
                    "content" | "summary" | "output" => e.next_value_seed(ItemValSeed::<3>),
                    "caller" => e.next_value_seed(ItemValSeed::<2>),
                    _ => e.next_value_seed(ItemValSeed::<0>),
                })
                .map(ItemFields)
            }
        }

        deserializer.deserialize_map(FieldsVisitor)
    }
}

use serde::de::value::BorrowedStrDeserializer as BStr;

macro_rules! item_val_leaves {
    ($($fn:ident($($a:ident: $t:ty),*) => $body:expr),* $(,)?) => {
        $(fn $fn<E>(self, $($a: $t),*) -> Result<Self::Value, E> { Ok($body) })*
    };
}

type FlatEntry<'de> = (Cow<'de, str>, ItemVal<'de>);

#[derive(Default)]
enum ItemVal<'de> {
    #[default]
    Null,
    String(Cow<'de, str>),
    Array(Vec<ItemVal<'de>>),
    Object(Vec<FlatEntry<'de>>),
    Other(Value),
}

impl<'de> ItemVal<'de> {
    fn as_str(&self) -> Option<&str> {
        let Self::String(s) = self else { return None };
        Some(s)
    }
    fn is_string(&self) -> bool {
        matches!(self, Self::String(_))
    }
    fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }
    fn as_object(&self) -> Option<&[FlatEntry<'de>]> {
        let Self::Object(v) = self else { return None };
        Some(v)
    }
    fn into_value(self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::String(s) => Value::String(s.into_owned()),
            Self::Object(e) => e
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v.into_value()))
                .collect(),
            Self::Array(v) => v.into_iter().map(Self::into_value).collect(),
            Self::Other(v) => v,
        }
    }
}

impl<'de, 'b> serde::de::IntoDeserializer<'de, serde_json::Error> for &'de ItemVal<'b> {
    type Deserializer = Self;
    fn into_deserializer(self) -> Self {
        self
    }
}

type JRes<T> = serde_json::Result<T>;

impl<'de, 'b> serde::Deserializer<'de> for &'de ItemVal<'b> {
    type Error = serde_json::Error;
    fn deserialize_any<V: serde::de::Visitor<'de>>(self, v: V) -> JRes<V::Value> {
        match self {
            ItemVal::Null => v.visit_unit(),
            ItemVal::String(s) => v.visit_borrowed_str(s),
            ItemVal::Object(e) => v.visit_map(MapDeserializer::new(
                e.iter().map(|(k, v)| (BStr::new(k), v)),
            )),
            ItemVal::Array(a) => v.visit_seq(SeqDeserializer::new(a.iter())),
            ItemVal::Other(val) => val.deserialize_any(v),
        }
    }
    fn deserialize_option<V: serde::de::Visitor<'de>>(self, v: V) -> JRes<V::Value> {
        match self {
            ItemVal::Null => v.visit_none(),
            _ => v.visit_some(self),
        }
    }
    fn deserialize_newtype_struct<V: serde::de::Visitor<'de>>(
        self,
        _: &'static str,
        v: V,
    ) -> JRes<V::Value> {
        v.visit_newtype_struct(self)
    }
    fn deserialize_ignored_any<V: serde::de::Visitor<'de>>(self, v: V) -> JRes<V::Value> {
        v.visit_unit()
    }
    fn deserialize_identifier<V: serde::de::Visitor<'de>>(self, v: V) -> JRes<V::Value> {
        match self {
            ItemVal::Other(val) => val.deserialize_identifier(v),
            _ => self.deserialize_any(v),
        }
    }
    fn deserialize_enum<V: serde::de::Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        v: V,
    ) -> JRes<V::Value> {
        use serde::de::{Error as _, Unexpected};
        match self {
            ItemVal::String(s) => v.visit_enum(BStr::<Self::Error>::new(s)),
            ItemVal::Object(e) => {
                let bad = || Self::Error::invalid_value(Unexpected::Map, &"map with a single key");
                let (k, x) = e.first().ok_or_else(bad)?;
                let m = MapDeserializer::new(std::iter::once((BStr::new(k), x)));
                let out = v.visit_enum(MapAccessDeserializer::new(m))?;
                (e.len() == 1).then_some(out).ok_or_else(bad)
            }
            ItemVal::Other(val) => val.deserialize_enum(name, variants, v),
            _ => self.deserialize_any(v),
        }
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct seq tuple tuple_struct map struct
    }
}

// MODE: 0 = item/part scalar, 2 = part entry object, 3 = item parts array.
struct ItemValSeed<const MODE: u8>;
impl<'de, const MODE: u8> serde::de::DeserializeSeed<'de> for ItemValSeed<MODE> {
    type Value = ItemVal<'de>;
    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de, const MODE: u8> serde::de::Visitor<'de> for ItemValSeed<MODE> {
    type Value = ItemVal<'de>;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("any valid JSON value")
    }
    item_val_leaves!(
        visit_borrowed_str(v: &'de str) => ItemVal::String(Cow::Borrowed(v)),
        visit_str(v: &str) => ItemVal::String(Cow::Owned(v.to_owned())),
        visit_string(v: String) => ItemVal::String(Cow::Owned(v)),
        visit_unit() => ItemVal::Null,
        visit_none() => ItemVal::Null,
        visit_bool(v: bool) => ItemVal::Other(Value::Bool(v)),
        visit_i64(v: i64) => ItemVal::Other(Value::Number(v.into())),
        visit_u64(v: u64) => ItemVal::Other(Value::Number(v.into())),
        visit_f64(v: f64) => serde_json::Number::from_f64(v).map_or(ItemVal::Null, |n| ItemVal::Other(n.into())),
    );
    fn visit_some<D: serde::Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(self)
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        if MODE == 3 {
            let iter = std::iter::from_fn(|| seq.next_element_seed(ItemValSeed::<2>).transpose());
            return iter.collect::<Result<_, _>>().map(ItemVal::Array);
        }
        StrictValue.visit_seq(seq).map(ItemVal::Other)
    }
    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        if MODE == 2 {
            return strict_fields_with(&mut map, 3, |_, m| m.next_value_seed(ItemValSeed::<0>))
                .map(ItemVal::Object);
        }
        strict_entries(&mut map).map(|m| ItemVal::Other(Value::Object(m)))
    }
}

/// A message read field by field (see [`push_input_item`]): the fields of
/// [`ResponseInputOutputItem::SimpleInputMessage`] one by one so a refusal
/// names its field, the content parts each from the buffered value so a
/// part's refusal names its field too (see [`content_part_refusal`]).
fn push_simple_input_message(
    out: &mut Vec<ResponseInputOutputItem>,
    mut fields: ItemFields<'_>,
    role_idx: Option<usize>,
    content_idx: Option<usize>,
    phase_idx: Option<usize>,
    r#type: Option<SimpleInputMessageTypeTag>,
) -> Result<(), String> {
    let role = match role_idx.map(|i| std::mem::take(&mut fields.0[i].1)) {
        Some(ItemVal::String(text)) => text.into_owned(),
        Some(other) => field_value_error("role", other.into_value())?,
        None => return Err("missing field `role`".to_string()),
    };
    let content = match content_idx.map(|i| std::mem::take(&mut fields.0[i].1)) {
        Some(ItemVal::String(text)) => StringOrContentParts::String(text.into_owned()),
        Some(ItemVal::Array(parts)) => StringOrContentParts::Array(if parts.is_empty() {
            Vec::new()
        } else if let Some(extras) = validate_parts(&parts) {
            take_parts(parts, extras)
        } else {
            content_parts_vals(parts)?
        }),
        Some(other) => {
            let other = other.into_value();
            let expected: &dyn serde::de::Expected = &"a string or an array of content parts";
            let error =
                <serde_json::Error as serde::de::Error>::invalid_type(unexpected(&other), expected);
            return Err(format!("content: {error}"));
        }
        None => return Err("missing field `content`".to_string()),
    };
    let phase = match phase_idx.map(|i| std::mem::take(&mut fields.0[i].1)) {
        None | Some(ItemVal::Null) => None,
        Some(ItemVal::String(s)) if parse_message_phase(&s).is_some() => parse_message_phase(&s),
        Some(other) => Some(field_value_error("phase", other.into_value())?),
    };
    out.push(ResponseInputOutputItem::SimpleInputMessage {
        content,
        role,
        r#type,
        phase,
    });
    Ok(())
}

#[cold]
fn content_parts_vals(ps: Vec<ItemVal<'_>>) -> Result<Vec<ResponseContentPart>, String> {
    if crate::kind_read::is_direct() {
        return crate::kind_read::slice(&ps).map_err(|e| e.to_string());
    }
    let one = |(i, p): (usize, ItemVal<'_>)| {
        ResponseContentPart::deserialize(&p)
            .map_err(|e| content_part_refusal("content", i, &p.into_value(), &e))
    };
    ps.into_iter().enumerate().map(one).collect()
}

/// The parts under `field`, each from its buffered value so a refusal names
/// the part and its field. Inside [`crate::kind_read::enter_direct`], reads through
/// `ByKind` directly; any refusal retries outside the guard to format the path.
fn content_parts(field: &str, parts: &[Value]) -> Result<Vec<ResponseContentPart>, String> {
    if crate::kind_read::is_direct() {
        return crate::kind_read::slice(parts).map_err(|error| error.to_string());
    }
    parts
        .iter()
        .enumerate()
        .map(|(index, part)| {
            ResponseContentPart::deserialize(part)
                .map_err(|error| content_part_refusal(field, index, part, &error))
        })
        .collect()
}

/// The parts under `field` of an `agent_message`, each from its buffered value
/// so a refusal names the part and its field.
fn agent_message_content_parts(
    field: &str,
    parts: &[Value],
) -> Result<Vec<AgentMessageContentPart>, String> {
    parts
        .iter()
        .enumerate()
        .map(|(index, part)| {
            AgentMessageContentPart::deserialize(part).map_err(|error| {
                let reason = error.to_string();
                let located = part.as_object().and_then(|fields| {
                    refused_field(fields, &reason, |entries| {
                        AgentMessageContentPart::deserialize(
                            MapDeserializer::<_, serde_json::Error>::new(entries.iter().copied()),
                        )
                        .err()
                        .map(|error| error.to_string())
                    })
                });
                match located {
                    Some(name) => format!("{field}[{index}].{name}: {reason}"),
                    None => format!("{field}[{index}]: {reason}"),
                }
            })
        })
        .collect()
}

/// A typed item's refusal from the derived reader, named. When the item
/// carries content parts (a `message`'s `content`, a `function_call_output`'s
/// `output`, an `agent_message`'s `content`) and serde refuses one on its own,
/// that part's refusal. An
/// `item_reference`, the untagged shape with a `type` of its own, is refused
/// for its `id` alone, named by the field reader. Otherwise the words of the
/// tagged shapes alone (see [`TaggedItem`]): the derived reader's fallback to
/// the untagged shapes drops them, so a `function_call` without its `call_id`
/// was "data did not match any variant of untagged enum
/// ResponseInputOutputItem" to it; they stand at the field they are about
/// (see [`refused_field`]). The derived reader's own words for an item
/// without a `type`, and for one the tagged shapes read.
fn typed_item_refusal(item: &Value, derived: serde_json::Error) -> String {
    let kind = item.get("type").and_then(Value::as_str);
    let refused_part = match kind {
        Some("message") => item
            .get("content")
            .and_then(Value::as_array)
            .and_then(|parts| content_parts("content", parts).err()),
        Some("function_call_output") => item
            .get("output")
            .and_then(Value::as_array)
            .and_then(|parts| content_parts("output", parts).err()),
        Some("agent_message") => item
            .get("content")
            .and_then(Value::as_array)
            .and_then(|parts| agent_message_content_parts("content", parts).err()),
        _ => None,
    };
    if let Some(refusal) = refused_part {
        return refusal;
    }
    let (Some(fields), Some(tag)) = (item.as_object(), item.get("type")) else {
        return derived.to_string();
    };
    if kind == Some("item_reference") {
        let err = match fields.get("id") {
            Some(Value::String(_)) => None,
            Some(other) => field_value_error::<String>("id", other.clone()).err(),
            None => Some("missing field `id`".to_string()),
        };
        return err.unwrap_or_else(|| derived.to_string());
    }
    let Err(error) = tagged_item(tag, item) else {
        return derived.to_string();
    };
    let reason = error.to_string();
    let field = refused_field(fields, &reason, |entries| {
        tagged_item(
            tag,
            MapDeserializer::<_, serde_json::Error>::new(entries.iter().copied()),
        )
        .err()
        .map(|error| error.to_string())
    });
    match field {
        Some(field) => format!("{field}: {reason}"),
        None => reason,
    }
}

/// A typed item read through [`TaggedItem`]: the variant from `tag`, the
/// item's `type`; the variant's fields from `fields`, the item's entries
/// where they stand, the `type` entry among them passed over like any key
/// the variant does not know. Nothing is buffered.
fn tagged_item<'de, T, F>(tag: T, fields: F) -> Result<ResponseInputOutputItem, serde_json::Error>
where
    T: serde::de::IntoDeserializer<'de, serde_json::Error>,
    F: serde::de::IntoDeserializer<'de, serde_json::Error>,
{
    TaggedItem::deserialize(MapAccessDeserializer::new(MapDeserializer::new(
        std::iter::once((tag, fields)),
    )))
}

/// The tagged shapes of [`ResponseInputOutputItem`] on their own, keyed by
/// variant name and read by [`tagged_item`], which is what the public
/// reader's tag reads, with no buffered copy of the item. The request
/// reader reads a typed item through it (see [`push_input_item`]). So does the
/// error path (see [`typed_item_refusal`]): the public reader falls back
/// to its two untagged shapes (a message sent without a tag, an item
/// reference) and reports their fallthrough text when a tagged variant
/// refuses an item, so a typed item it refused is read again here, where the
/// words name the reason (``missing field `call_id` ``). The derive
/// constructs the public type, so a field added to, removed from or retyped
/// in a tagged variant of the public enum fails the build until it is
/// mirrored here; a field's serde attribute (a default, a custom reader) is
/// repeated by hand, and the test feeding every variant's smallest payload
/// to both readers tells one that is not. Nothing constructs this enum.
#[derive(Deserialize)]
#[serde(remote = "ResponseInputOutputItem", rename_all = "snake_case")]
enum TaggedItem {
    #[serde(rename = "message")]
    Message {
        id: String,
        role: String,
        #[serde(deserialize_with = "crate::kind_read::list")]
        content: Vec<ResponseContentPart>,
        status: Option<String>,
        #[serde(default)]
        phase: Option<MessagePhase>,
    },
    #[serde(rename = "reasoning")]
    Reasoning {
        #[serde(default)]
        id: Option<String>,
        #[serde(default, deserialize_with = "crate::kind_read::list_or_null")]
        summary: Vec<SummaryTextContent>,
        #[serde(default, deserialize_with = "crate::kind_read::list_or_null")]
        content: Vec<ResponseReasoningContent>,
        #[serde(default)]
        encrypted_content: Option<String>,
        status: Option<String>,
    },
    #[serde(rename = "function_call")]
    FunctionToolCall {
        #[serde(default)]
        id: Option<String>,
        call_id: String,
        #[serde(default)]
        caller: Option<ToolCallCaller>,
        name: String,
        #[serde(default)]
        namespace: Option<String>,
        arguments: String,
        output: Option<String>,
        status: Option<String>,
    },
    #[serde(rename = "function_call_output")]
    FunctionCallOutput {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        call_id: Option<String>,
        #[serde(default)]
        caller: Option<ToolCallCaller>,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        namespace: Option<String>,
        output: StringOrContentParts,
        status: Option<String>,
    },
    #[serde(rename = "mcp_approval_request")]
    McpApprovalRequest {
        id: String,
        server_label: String,
        name: String,
        arguments: String,
    },
    #[serde(rename = "mcp_approval_response")]
    McpApprovalResponse {
        id: Option<String>,
        approval_request_id: String,
        approve: bool,
        reason: Option<String>,
    },
    #[serde(rename = "image_generation_call")]
    ImageGenerationCall {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        action: Option<String>,
        #[serde(default)]
        background: Option<String>,
        #[serde(default)]
        error: Option<Value>,
        #[serde(default)]
        output_format: Option<String>,
        #[serde(default)]
        quality: Option<String>,
        #[serde(default)]
        result: Option<String>,
        #[serde(default)]
        revised_prompt: Option<String>,
        #[serde(default)]
        size: Option<String>,
        #[serde(default)]
        status: Option<ImageGenerationCallStatus>,
        #[serde(default)]
        svg_usage: Option<Value>,
    },
    #[serde(rename = "compaction")]
    Compaction {
        encrypted_content: String,
        #[serde(default)]
        id: Option<String>,
    },
    #[serde(rename = "computer_call")]
    ComputerCall {
        id: String,
        call_id: String,
        #[serde(default)]
        action: Option<ComputerAction>,
        #[serde(default)]
        actions: Option<Vec<ComputerAction>>,
        status: ComputerCallStatus,
        #[serde(default)]
        pending_safety_checks: Vec<ComputerSafetyCheck>,
    },
    #[serde(rename = "computer_call_output")]
    ComputerCallOutput {
        #[serde(default)]
        id: Option<String>,
        call_id: String,
        output: ComputerCallOutputContent,
        #[serde(default, deserialize_with = "deserialize_null_as_empty_vec")]
        acknowledged_safety_checks: Vec<ComputerSafetyCheck>,
        #[serde(default)]
        status: Option<ComputerCallStatus>,
    },
    #[serde(rename = "custom_tool_call")]
    CustomToolCall {
        call_id: String,
        #[serde(default)]
        caller: Option<ToolCallCaller>,
        input: String,
        name: String,
        id: Option<String>,
        namespace: Option<String>,
    },
    #[serde(rename = "custom_tool_call_output")]
    CustomToolCallOutput {
        call_id: String,
        #[serde(default)]
        caller: Option<ToolCallCaller>,
        #[serde(default)]
        name: Option<String>,
        output: CustomToolCallOutputContent,
        id: Option<String>,
    },
    #[serde(rename = "shell_call")]
    ShellCall {
        action: ShellCallAction,
        call_id: String,
        #[serde(default)]
        caller: Option<ToolCallCaller>,
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        environment: Option<ShellCallEnvironment>,
        #[serde(default)]
        status: Option<ShellCallStatus>,
        #[serde(default)]
        created_by: Option<String>,
    },
    #[serde(rename = "shell_call_output")]
    ShellCallOutput {
        call_id: String,
        #[serde(default)]
        caller: Option<ToolCallCaller>,
        output: Vec<ShellOutputChunk>,
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        max_output_length: Option<u64>,
        #[serde(default)]
        status: Option<ShellCallStatus>,
        #[serde(default)]
        created_by: Option<String>,
    },
    #[serde(rename = "apply_patch_call")]
    ApplyPatchCall {
        call_id: String,
        #[serde(default)]
        caller: Option<ToolCallCaller>,
        operation: ApplyPatchOperation,
        status: ApplyPatchCallStatus,
        id: Option<String>,
    },
    #[serde(rename = "apply_patch_call_output")]
    ApplyPatchCallOutput {
        call_id: String,
        #[serde(default)]
        caller: Option<ToolCallCaller>,
        status: ApplyPatchCallOutputStatus,
        id: Option<String>,
        output: Option<String>,
    },
    #[serde(rename = "local_shell_call")]
    LocalShellCall {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        call_id: Option<String>,
        action: LocalShellExec,
        status: LocalShellCallStatus,
    },
    #[serde(rename = "local_shell_call_output")]
    LocalShellCallOutput {
        id: String,
        output: String,
        #[serde(default)]
        status: Option<LocalShellCallStatus>,
    },
    #[serde(rename = "mcp_call")]
    McpCall {
        id: String,
        arguments: String,
        name: String,
        server_label: String,
        #[serde(default)]
        approval_request_id: Option<String>,
        #[serde(default, deserialize_with = "mcp_call_error_compat")]
        error: Option<McpToolCallError>,
        #[serde(default)]
        output: Option<String>,
        #[serde(default)]
        status: Option<String>,
    },
    #[serde(rename = "mcp_list_tools")]
    McpListTools {
        id: String,
        server_label: String,
        tools: Vec<McpToolInfo>,
        #[serde(default)]
        error: Option<String>,
    },
    #[serde(rename = "additional_tools")]
    AdditionalTools {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        role: Option<String>,
        tools: Vec<ResponseTool>,
    },
    #[serde(rename = "agent_message")]
    AgentMessage {
        #[serde(default)]
        id: Option<String>,
        author: String,
        recipient: String,
        content: Vec<AgentMessageContentPart>,
        #[serde(default)]
        internal_chat_message_metadata_passthrough: Option<serde_json::Map<String, Value>>,
    },
    #[serde(rename = "tool_search_call")]
    ToolSearchCall {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        call_id: Option<String>,
        arguments: Value,
        #[serde(default)]
        execution: Option<String>,
        #[serde(default)]
        status: Option<String>,
    },
    #[serde(rename = "tool_search_output")]
    ToolSearchOutput {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        call_id: Option<String>,
        #[serde(default)]
        execution: Option<String>,
        #[serde(default)]
        status: Option<String>,
        tools: Vec<Value>,
    },
    #[serde(rename = "web_search_call")]
    WebSearchCall {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        status: Option<String>,
        #[serde(default)]
        action: Option<Value>,
        #[serde(default)]
        results: Option<Vec<WebSearchResult>>,
    },
    #[serde(rename = "program")]
    Program {
        #[serde(default)]
        id: Option<String>,
        call_id: String,
        code: String,
        #[serde(default)]
        fingerprint: Option<String>,
    },
    #[serde(rename = "program_output")]
    ProgramOutput {
        #[serde(default)]
        id: Option<String>,
        call_id: String,
        result: Value,
        #[serde(default)]
        status: Option<String>,
    },
}

/// A part's refusal, naming the part (`content[1]`) and, when one is, the
/// field it is about (see [`refused_field`]).
fn content_part_refusal(
    field: &str,
    index: usize,
    part: &Value,
    error: &serde_json::Error,
) -> String {
    let reason = error.to_string();
    let located = part.as_object().and_then(|fields| {
        refused_field(fields, &reason, |entries| {
            ResponseContentPart::deserialize(MapDeserializer::<_, serde_json::Error>::new(
                entries.iter().copied(),
            ))
            .err()
            .map(|error| error.to_string())
        })
    });
    match located {
        Some(name) => format!("{field}[{index}].{name}: {reason}"),
        None => format!("{field}[{index}]: {reason}"),
    }
}

/// The field of a tagged object (a content part, a typed item) a refusal is
/// about, `read` giving its reader's words for a probe, a list of entries
/// (none when it reads them): `type` when the kind itself is refused;
/// otherwise the first field whose value alone, beside the kind, draws the
/// same words (serde names the value and the rule, not the field, inside a
/// tagged object), and inside an array value the element that does
/// (`annotations[0]`), unless an empty array draws them too: the field
/// takes no array, and the refusal is its own whatever the array holds
/// (`arguments`); nothing for a field the object itself misses, which
/// serde's words name (the extractor appends it). A missed field is told own
/// from nested by one probe of the whole object with a trailing duplicate of
/// each of its keys: serde refuses a duplicate known field at the end of its
/// walk, before it checks the object's own fields, so the same words from
/// that probe came from inside a value, and other words mean the object's
/// own field. Every field probe carries the same duplicate, so no probe can
/// draw the object's own missing field; a key the reader does not know (the
/// key and its duplicate ignored alike) is told by probing it with an
/// object: a known field refuses it, or takes it (`logprobs`) and refuses
/// the duplicate, so only an unknown key draws the kind's words alone.
/// Every probe is one field or one element beside the kind, so the
/// search costs the object's size, not its square.
fn refused_field(
    fields: &serde_json::Map<String, Value>,
    reason: &str,
    read: impl Fn(&[(&str, &Value)]) -> Option<String>,
) -> Option<String> {
    fn with<'a>(
        kind: &[(&'a str, &'a Value)],
        name: &'a str,
        value: &'a Value,
        null: &'a Value,
    ) -> Vec<(&'a str, &'a Value)> {
        let mut probe = kind.to_vec();
        probe.push((name, value));
        probe.push((name, null));
        probe
    }
    let null = Value::Null;
    let empty = Value::Object(serde_json::Map::new());
    let no_elements = Value::Array(Vec::new());
    let refused = |entries: &[(&str, &Value)]| read(entries).as_deref() == Some(reason);
    let kind: Vec<(&str, &Value)> = fields
        .get("type")
        .map(|kind| ("type", kind))
        .into_iter()
        .collect();
    let others = || fields.iter().filter(|(name, _)| name.as_str() != "type");
    let missing = reason.starts_with("missing field `");
    if missing {
        let mut probe = kind.clone();
        probe.extend(others().map(|(name, value)| (name.as_str(), value)));
        probe.extend(others().map(|(name, _)| (name.as_str(), &null)));
        if !refused(&probe) {
            return None;
        }
    } else if !kind.is_empty() && refused(&kind) {
        return Some("type".to_string());
    }
    let kind_alone = read(&kind);
    for (name, value) in others() {
        let name = name.as_str();
        if missing && read(&with(&kind, name, &empty, &null)) == kind_alone {
            continue;
        }
        if !refused(&with(&kind, name, value, &null)) {
            continue;
        }
        let Some(elements) = value.as_array() else {
            return Some(name.to_string());
        };
        if refused(&with(&kind, name, &no_elements, &null)) {
            return Some(name.to_string());
        }
        let element = elements.iter().position(|element| {
            let one = Value::Array(vec![element.clone()]);
            refused(&with(&kind, name, &one, &null))
        });
        return Some(match element {
            Some(position) => format!("{name}[{position}]"),
            None => name.to_string(),
        });
    }
    None
}

#[cold]
#[inline(never)]
fn field_value_error<T: serde::de::DeserializeOwned>(
    name: &str,
    value: Value,
) -> Result<T, String> {
    serde_json::from_value(value).map_err(|error| format!("{name}: {error}"))
}

fn parse_message_phase(text: &str) -> Option<MessagePhase> {
    match text {
        "commentary" => Some(MessagePhase::Commentary),
        "final_answer" => Some(MessagePhase::FinalAnswer),
        _ => None,
    }
}

fn obj_type<'a>(m: &'a [FlatEntry<'_>]) -> Option<&'a str> {
    m.iter()
        .find(|(k, _)| &**k == "type")
        .and_then(|(_, v)| v.as_str())
}

fn has_str(m: &[FlatEntry<'_>], key: &str) -> bool {
    m.iter().any(|(k, v)| &**k == key && v.is_string())
}

fn parse_details(v: &ItemVal<'_>) -> Option<(Detail, Option<FileDetail>)> {
    let s = match v {
        ItemVal::String(s) => &**s,
        ItemVal::Other(Value::Object(m)) if m.len() == 1 => m
            .iter()
            .next()
            .filter(|(_, x)| x.is_null() || x.as_object().is_some_and(serde_json::Map::is_empty))?
            .0
            .as_str(),
        _ => return None,
    };
    Some(match s {
        "auto" => (Detail::Auto, Some(FileDetail::Auto)),
        "low" => (Detail::Low, Some(FileDetail::Low)),
        "high" => (Detail::High, Some(FileDetail::High)),
        "original" => (Detail::Original, None),
        _ => return None,
    })
}

type PartExtras = Vec<(usize, Vec<Annotation>, Option<ChatLogProbs>)>;

#[cold]
#[inline(never)]
fn parse_output_text_extras(
    idx: usize,
    ann: Option<&ItemVal<'_>>,
    lp: Option<&ItemVal<'_>>,
    extras: &mut PartExtras,
) -> Option<()> {
    let ann = match ann {
        Some(v) => Vec::deserialize(v).ok()?,
        None => Vec::new(),
    };
    let lp = match lp {
        Some(v) => Some(ChatLogProbs::deserialize(v).ok()?),
        None => None,
    };
    if extras.is_empty() {
        extras.reserve_exact(1);
    }
    extras.push((idx, ann, lp));
    Some(())
}

fn validate_parts(parts: &[ItemVal<'_>]) -> Option<PartExtras> {
    let mut extras = Vec::new();
    for (idx, value) in parts.iter().enumerate() {
        let m = value.as_object()?;
        if !match obj_type(m) {
            Some("input_text") => has_str(m, "text"),
            Some("refusal") => has_str(m, "refusal"),
            Some("output_text") => {
                let (mut has_text, mut ann, mut lp) = (false, None, None);
                for (k, v) in m {
                    match k.as_ref() {
                        "text" => has_text = v.is_string(),
                        "annotations" if matches!(v, ItemVal::Other(Value::Array(a)) if a.is_empty()) =>
                            {}
                        "annotations" if matches!(v, ItemVal::Other(Value::Array(_))) => {
                            ann = Some(v);
                        }
                        "annotations" => return None,
                        "logprobs" if !v.is_null() => lp = Some(v),
                        _ => {}
                    }
                }
                if has_text && (ann.is_some() || lp.is_some()) {
                    parse_output_text_extras(idx, ann, lp, &mut extras)?;
                }
                has_text
            }
            Some(k @ ("input_image" | "input_file")) => {
                let img = k == "input_image";
                m.iter().all(|(f, v)| match f.as_ref() {
                    "file_id" => v.is_null() || v.is_string(),
                    "image_url" if img => v.is_null() || v.is_string(),
                    "file_data" | "file_url" | "filename" if !img => v.is_null() || v.is_string(),
                    "detail" => {
                        v.is_null() || parse_details(v).is_some_and(|(_, fd)| img || fd.is_some())
                    }
                    _ => true,
                })
            }
            _ => false,
        } {
            return None;
        }
    }
    Some(extras)
}

fn take_parts(parts: Vec<ItemVal<'_>>, mut extras: PartExtras) -> Vec<ResponseContentPart> {
    use ResponseContentPart as P;
    let mut ex_idx = 0usize;
    let mut out = Vec::with_capacity(parts.len());
    for (i, value) in parts.into_iter().enumerate() {
        let ItemVal::Object(m) = value else { continue };
        let kind = match obj_type(&m) {
            Some("input_text") => 1u8,
            Some("refusal") => 2,
            Some("output_text") => 3,
            Some("input_image") => 4,
            _ => 5,
        };
        if kind == 1 {
            out.push(P::InputText {
                text: take_map_str(m, "text").unwrap_or_default(),
            });
            continue;
        }
        if kind == 3 {
            let (annotations, logprobs) = if ex_idx < extras.len() && extras[ex_idx].0 == i {
                let slot = &mut extras[ex_idx];
                ex_idx += 1;
                (std::mem::take(&mut slot.1), slot.2.take())
            } else {
                (Vec::new(), None)
            };
            out.push(P::OutputText {
                text: take_map_str(m, "text").unwrap_or_default(),
                annotations,
                logprobs,
            });
            continue;
        }
        let mut refusal = String::new();
        let (mut d, mut fd, mut data, mut id, mut url, mut name) =
            (None, None, None, None, None, None);
        for (k, v) in m {
            match (k.as_ref(), v) {
                ("refusal", ItemVal::String(s)) => refusal = s.into_owned(),
                ("detail", v) => {
                    (d, fd) = parse_details(&v).map_or((None, None), |(a, b)| (Some(a), b));
                }
                ("file_id", ItemVal::String(s)) => id = Some(s.into_owned()),
                ("image_url", ItemVal::String(s)) if kind == 4 => url = Some(s.into_owned()),
                ("file_data", ItemVal::String(s)) if kind == 5 => data = Some(s.into_owned()),
                ("file_url", ItemVal::String(s)) if kind == 5 => url = Some(s.into_owned()),
                ("filename", ItemVal::String(s)) if kind == 5 => name = Some(s.into_owned()),
                _ => {}
            }
        }
        out.push(match kind {
            2 => P::Refusal { refusal },
            4 => P::InputImage {
                detail: d,
                file_id: id,
                image_url: url,
            },
            _ => P::InputFile {
                detail: fd,
                file_data: data,
                file_id: id,
                file_url: url,
                filename: name,
            },
        });
    }
    out
}

fn take_map_str(m: Vec<FlatEntry<'_>>, key: &str) -> Option<String> {
    m.into_iter().find_map(|(k, v)| match v {
        ItemVal::String(s) if &*k == key => Some(s.into_owned()),
        _ => None,
    })
}

fn take_tagged_texts<T>(e: &mut [FlatEntry<'_>], i: Option<usize>, f: fn(String) -> T) -> Vec<T> {
    match i.map(|i| std::mem::take(&mut e[i].1)) {
        Some(ItemVal::Array(items)) => items
            .into_iter()
            .filter_map(|v| match v {
                ItemVal::Object(m) => take_map_str(m, "text").map(f),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn str_idx(idx: usize, value: &ItemVal<'_>, allow_null: bool) -> Option<Option<usize>> {
    match value {
        ItemVal::String(_) => Some(Some(idx)),
        ItemVal::Null if allow_null => Some(None),
        _ => None,
    }
}

fn take_opt_str(entries: &mut [FlatEntry<'_>], idx: Option<usize>) -> Option<String> {
    match std::mem::take(&mut entries[idx?].1) {
        ItemVal::String(text) => Some(text.into_owned()),
        _ => None,
    }
}

/// Moves the four hot kinds out of `f` directly into `out`; returning `None`
/// leaves `f` untouched because every check runs before the first `std::mem::take`.
#[inline(never)]
fn try_push_hot_tagged_item(
    out: &mut Vec<ResponseInputOutputItem>,
    i: usize,
    f: &mut ItemFields<'_>,
) -> Option<()> {
    match f.0[i].1.as_str()? {
        "message" => try_push_message(out, f),
        "reasoning" => try_push_reasoning(out, f),
        "function_call" => try_push_function_item(out, f, false),
        "function_call_output" => try_push_function_item(out, f, true),
        _ => None,
    }
}

fn try_push_message(
    out: &mut Vec<ResponseInputOutputItem>,
    fields: &mut ItemFields<'_>,
) -> Option<()> {
    let (mut id, mut role, mut content, mut status, mut phase) = (None, None, None, None, None);
    for (idx, (key, val)) in fields.0.iter().enumerate() {
        match key.as_ref() {
            "id" => id = str_idx(idx, val, false)?,
            "role" => role = str_idx(idx, val, false)?,
            "content" if matches!(val, ItemVal::Array(_)) => content = Some(idx),
            "content" => return None,
            "status" => status = str_idx(idx, val, true)?,
            "phase" => match val {
                ItemVal::Null => phase = None,
                ItemVal::String(s) => phase = Some(parse_message_phase(s)?),
                _ => return None,
            },
            _ => {}
        }
    }
    let (id, role, content) = (id?, role?, content?);
    let ItemVal::Array(parts) = &fields.0[content].1 else {
        return None;
    };
    let extras = validate_parts(parts)?;
    let e = &mut fields.0;
    let content = match std::mem::take(&mut e[content].1) {
        ItemVal::Array(p) => take_parts(p, extras),
        _ => Vec::new(),
    };
    out.push(ResponseInputOutputItem::Message {
        id: take_opt_str(e, Some(id)).unwrap_or_default(),
        role: take_opt_str(e, Some(role)).unwrap_or_default(),
        content,
        status: take_opt_str(e, status),
        phase,
    });
    Some(())
}

fn try_push_reasoning(
    out: &mut Vec<ResponseInputOutputItem>,
    fields: &mut ItemFields<'_>,
) -> Option<()> {
    let (mut id, mut summary, mut content, mut enc, mut status) = (None, None, None, None, None);
    let tagged = |idx, val: &ItemVal<'_>, tag| match val {
        ItemVal::Null => Some(None),
        ItemVal::Array(a) => a
            .iter()
            .all(|v| {
                v.as_object()
                    .is_some_and(|m| obj_type(m) == Some(tag) && has_str(m, "text"))
            })
            .then_some(Some(idx)),
        _ => None,
    };
    for (idx, (key, val)) in fields.0.iter().enumerate() {
        match key.as_ref() {
            "id" => id = str_idx(idx, val, true)?,
            "summary" => summary = tagged(idx, val, "summary_text")?,
            "content" => content = tagged(idx, val, "reasoning_text")?,
            "encrypted_content" => enc = str_idx(idx, val, true)?,
            "status" => status = str_idx(idx, val, true)?,
            _ => {}
        }
    }
    let e = &mut fields.0;
    out.push(ResponseInputOutputItem::Reasoning {
        id: take_opt_str(e, id),
        summary: take_tagged_texts(e, summary, |text| SummaryTextContent::SummaryText { text }),
        content: take_tagged_texts(e, content, |text| ResponseReasoningContent::ReasoningText {
            text,
        }),
        encrypted_content: take_opt_str(e, enc),
        status: take_opt_str(e, status),
    });
    Some(())
}

fn take_caller(e: &mut [FlatEntry<'_>], caller: Option<(usize, bool)>) -> Option<ToolCallCaller> {
    match caller? {
        (_, false) => Some(ToolCallCaller::Direct),
        (i, true) => match std::mem::take(&mut e[i].1) {
            ItemVal::Object(m) => {
                take_map_str(m, "caller_id").map(|caller_id| ToolCallCaller::Program { caller_id })
            }
            _ => None,
        },
    }
}

fn try_push_function_item(
    dst: &mut Vec<ResponseInputOutputItem>,
    f: &mut ItemFields<'_>,
    is_output: bool,
) -> Option<()> {
    use ResponseInputOutputItem as I;
    let (mut id, mut call_id, mut caller, mut name, mut ns) = (None, None, None, None, None);
    let (mut args, mut out, mut status) = (None, None, None);
    for (idx, (key, val)) in f.0.iter().enumerate() {
        match key.as_ref() {
            "id" => id = str_idx(idx, val, true)?,
            "call_id" => call_id = str_idx(idx, val, is_output)?,
            "caller" => match val {
                ItemVal::Null => caller = None,
                ItemVal::Object(m) => match obj_type(m) {
                    Some("direct") => caller = Some((idx, false)),
                    Some("program") if has_str(m, "caller_id") => caller = Some((idx, true)),
                    _ => return None,
                },
                _ => return None,
            },
            "name" => name = str_idx(idx, val, is_output)?,
            "namespace" => ns = str_idx(idx, val, true)?,
            "arguments" if !is_output => args = str_idx(idx, val, false)?,
            "output" if !is_output => out = str_idx(idx, val, true)?,
            "output" if matches!(val, ItemVal::String(_) | ItemVal::Array(_)) => out = Some(idx),
            "output" => return None,
            "status" => status = str_idx(idx, val, true)?,
            _ => {}
        }
    }
    if is_output {
        let oi = out?;
        let ex = match &f.0[oi].1 {
            ItemVal::Array(p) => Some(validate_parts(p)?),
            _ => None,
        };
        let e = &mut f.0;
        let output = match (std::mem::take(&mut e[oi].1), ex) {
            (ItemVal::String(s), _) => StringOrContentParts::String(s.into_owned()),
            (ItemVal::Array(p), Some(ex)) => StringOrContentParts::Array(take_parts(p, ex)),
            _ => StringOrContentParts::Array(Vec::new()),
        };
        dst.push(I::FunctionCallOutput {
            id: take_opt_str(e, id),
            call_id: take_opt_str(e, call_id),
            caller: take_caller(e, caller),
            name: take_opt_str(e, name),
            namespace: take_opt_str(e, ns),
            output,
            status: take_opt_str(e, status),
        });
        return Some(());
    }
    let (ci, ni, ai) = (call_id?, name?, args?);
    let e = &mut f.0;
    dst.push(I::FunctionToolCall {
        id: take_opt_str(e, id),
        call_id: take_opt_str(e, Some(ci)).unwrap_or_default(),
        caller: take_caller(e, caller),
        name: take_opt_str(e, Some(ni)).unwrap_or_default(),
        namespace: take_opt_str(e, ns),
        arguments: take_opt_str(e, Some(ai)).unwrap_or_default(),
        output: take_opt_str(e, out),
        status: take_opt_str(e, status),
    });
    Some(())
}

/// The value as serde describes a refused one (`integer `7``, `map`, ...).
fn unexpected(value: &Value) -> serde::de::Unexpected<'_> {
    match value {
        Value::Null => serde::de::Unexpected::Unit,
        Value::Bool(flag) => serde::de::Unexpected::Bool(*flag),
        Value::Number(number) => number
            .as_u64()
            .map(serde::de::Unexpected::Unsigned)
            .or_else(|| number.as_i64().map(serde::de::Unexpected::Signed))
            .or_else(|| number.as_f64().map(serde::de::Unexpected::Float))
            .unwrap_or(serde::de::Unexpected::Other("a number")),
        Value::String(text) => serde::de::Unexpected::Str(text),
        Value::Array(_) => serde::de::Unexpected::Seq,
        Value::Object(_) => serde::de::Unexpected::Map,
    }
}

/// Single-value tag enum pinning [`ResponseInputOutputItem::ItemReference`]'s
/// optional `type` discriminator to the spec's only permitted value,
/// `"item_reference"`. Used because the outer enum is `type`-tagged and the
/// `ItemReference` variant is declared `#[serde(untagged)]` to accept payloads
/// that omit `type` entirely — without this pin the catch-all would silently
/// swallow payloads whose `type` discriminator is an unknown string.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ItemReferenceTypeTag {
    ItemReference,
}

/// Single-value tag enum pinning `EasyInputMessage.type` to the spec's only
/// permitted value, `"message"`. Used to keep [`ResponseInputOutputItem::SimpleInputMessage`]
/// — which is the `#[serde(untagged)]` fallback in the outer `type`-tagged enum
/// — from silently swallowing payloads whose `type` discriminator is unknown
/// (P5 fail-fast contract).
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SimpleInputMessageTypeTag {
    Message,
}

/// Detail level for [`ResponseContentPart::InputFile`] (`FileInputDetail`
/// in the spec): `auto`, the public API's default, lets the system choose;
/// `low` and `high` pick a level. It is narrower than [`Detail`], used for
/// images, which also admits `original`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FileDetail {
    #[default]
    Auto,
    Low,
    High,
}

/// Typed annotation attached to [`ResponseContentPart::OutputText`]. Matches
/// the OpenAI Responses API `Annotation` union; a `type` discriminator selects
/// the variant on the wire.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Annotation {
    /// `type: "file_citation"` — points at a file previously uploaded.
    FileCitation {
        file_id: String,
        filename: String,
        index: u32,
    },
    /// `type: "url_citation"` — citation back to a URL in a web-search result.
    UrlCitation {
        url: String,
        title: String,
        start_index: u32,
        end_index: u32,
    },
    /// `type: "container_file_citation"` — citation to a file inside a
    /// code-interpreter / computer-use container.
    ContainerFileCitation {
        container_id: String,
        file_id: String,
        filename: String,
        start_index: u32,
        end_index: u32,
    },
    /// `type: "file_path"` — reference to a generated file path.
    FilePath { file_id: String, index: u32 },
}

crate::kind_read::by_kind! {
#[derive(Debug, Clone, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum ResponseContentPart {
    #[serde(rename = "output_text")]
    OutputText {
        text: String,
        #[serde(default)]
        annotations: Vec<Annotation>,
        #[serde(skip_serializing_if = "Option::is_none")]
        logprobs: Option<ChatLogProbs>,
    },
    #[serde(rename = "input_text")]
    InputText { text: String, },
    /// `type: "input_image"` — reference to an image supplied by the client.
    /// Exactly one of `file_id` / `image_url` is typically set; both may be
    /// absent when only `detail` is being conveyed.
    #[serde(rename = "input_image")]
    InputImage {
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<Detail>,
        #[serde(skip_serializing_if = "Option::is_none")]
        file_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        image_url: Option<String>,
    },
    /// `type: "input_file"` — reference to an attached file. `file_data` is a
    /// base64 blob; `file_url` / `file_id` reference external/uploaded files.
    #[serde(rename = "input_file")]
    InputFile {
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<FileDetail>,
        #[serde(skip_serializing_if = "Option::is_none")]
        file_data: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        file_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        file_url: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        filename: Option<String>,
    },
    /// `type: "refusal"` — model refusal surfaced as a content part (spec's
    /// `ResponseOutputRefusal`).
    #[serde(rename = "refusal")]
    Refusal { refusal: String, },
}
}

impl ResponseContentPart {
    /// The text a part carries toward the prompt: an input or output text
    /// part's text; none for an image, a file or a refusal.
    pub fn text(&self) -> Option<&str> {
        match self {
            Self::OutputText { text, .. } | Self::InputText { text } => Some(text),
            Self::InputImage { .. } | Self::InputFile { .. } | Self::Refusal { .. } => None,
        }
    }

    /// The wire-format type name (e.g. `"input_image"`), for a refusal that
    /// names the part.
    const fn type_name(&self) -> &'static str {
        match self {
            Self::OutputText { .. } => "output_text",
            Self::InputText { .. } => "input_text",
            Self::InputImage { .. } => "input_image",
            Self::InputFile { .. } => "input_file",
            Self::Refusal { .. } => "refusal",
        }
    }
}

crate::kind_read::by_kind! {
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum ResponseReasoningContent {
    #[serde(rename = "reasoning_text")]
    ReasoningText { text: String, },
}
}

crate::kind_read::by_kind! {
/// Tagged content element carried in `Reasoning.summary`.
///
/// OpenAI spec: `summary: array of SummaryTextContent { text, type: "summary_text" }`.
/// Replaces the prior `Vec<String>` wire-type that broke bidirectional
/// interoperability with spec-compliant clients.
#[derive(Debug, Clone, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum SummaryTextContent {
    #[serde(rename = "summary_text")]
    SummaryText { text: String, },
}
}

/// MCP Tool information for the mcp_list_tools output item
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct McpToolInfo {
    pub name: String,
    pub description: Option<String>,
    pub input_schema: Value,
    pub annotations: Option<Value>,
}

/// Structured `mcp_call.error`: a `type`-tagged union of protocol,
/// tool-execution, and HTTP failures. OpenAI removed the legacy plain-string
/// shape from the wire; stored/replayed string errors still deserialize via
/// `mcp_call_error_compat`.
#[expect(
    clippy::enum_variant_names,
    reason = "variant names mirror the spec's `*_error` tag set"
)]
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
pub enum McpToolCallError {
    #[serde(rename = "mcp_protocol_error")]
    ProtocolError { code: i64, message: String },
    #[serde(rename = "mcp_tool_execution_error")]
    ToolExecutionError { content: Value },
    #[serde(rename = "http_error")]
    HttpError { code: i64, message: String },
}

impl McpToolCallError {
    /// Wrap a bare failure message in the tool-execution variant.
    pub fn execution(message: impl Into<String>) -> Self {
        Self::ToolExecutionError {
            content: Value::String(message.into()),
        }
    }
}

/// Accept both the structured union and the legacy plain-string error shape.
fn mcp_call_error_compat<'de, D>(deserializer: D) -> Result<Option<McpToolCallError>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Compat {
        Structured(McpToolCallError),
        Legacy(String),
    }
    Ok(
        Option::<Compat>::deserialize(deserializer)?.map(|error| match error {
            Compat::Structured(error) => error,
            Compat::Legacy(message) => McpToolCallError::execution(message),
        }),
    )
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum ResponseOutputItem {
    #[serde(rename = "message")]
    Message {
        id: String,
        role: String,
        content: Vec<ResponseContentPart>,
        status: String,
        /// Optional phase label (spec: ResponseOutputMessage.phase).
        ///
        /// Labels assistant messages; for gpt-5.3-codex+ we must preserve and
        /// resend this on subsequent turns to avoid perf degradation.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        phase: Option<MessagePhase>,
    },
    #[serde(rename = "reasoning")]
    #[non_exhaustive]
    Reasoning {
        id: String,
        #[serde(default, deserialize_with = "deserialize_null_as_empty_vec")]
        summary: Vec<SummaryTextContent>,
        /// The reasoning text. The public API does not require the key and
        /// often leaves it out (or writes `null`), so an item written without
        /// it reads as having none.
        #[serde(default, deserialize_with = "deserialize_null_as_empty_vec")]
        content: Vec<ResponseReasoningContent>,
        /// Encrypted reasoning payload for gpt-5 / o-series round-trip.
        /// Opaque to SMG; preserved verbatim.
        #[serde(skip_serializing_if = "Option::is_none")]
        #[serde(default)]
        encrypted_content: Option<String>,
        status: Option<String>,
    },
    #[serde(rename = "function_call")]
    FunctionToolCall {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        call_id: String,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        namespace: Option<String>,
        arguments: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output: Option<String>,
        status: String,
    },
    /// `type: "custom_tool_call"` — the model's invocation of a user-declared
    /// custom tool. Same wire shape as the [`ResponseInputOutputItem`] variant
    /// so emitted items replay losslessly.
    #[serde(rename = "custom_tool_call")]
    CustomToolCall {
        call_id: String,
        input: String,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        namespace: Option<String>,
    },
    #[serde(rename = "mcp_list_tools")]
    McpListTools {
        id: String,
        server_label: String,
        tools: Vec<McpToolInfo>,
        /// Spec (openai-responses-api-spec.md §McpListTools L253-255):
        /// `error?: string`. Preserves the failure message when the MCP
        /// server could not list tools; symmetric with the matching field
        /// on `ResponseInputOutputItem::McpListTools` so emit↔replay is
        /// lossless.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    #[serde(rename = "mcp_call")]
    McpCall {
        id: String,
        status: String,
        approval_request_id: Option<String>,
        arguments: String,
        #[serde(default, deserialize_with = "mcp_call_error_compat")]
        error: Option<McpToolCallError>,
        name: String,
        output: String,
        server_label: String,
    },
    #[serde(rename = "mcp_approval_request")]
    McpApprovalRequest {
        id: String,
        server_label: String,
        name: String,
        arguments: String,
    },
    #[serde(rename = "web_search_call")]
    WebSearchCall {
        id: String,
        status: WebSearchCallStatus,
        action: WebSearchAction,
        /// Search hits surfaced when callers request `web_search_call.results`
        /// via the top-level `include[]` array. Mirrors the `file_search_call.results`
        /// shape — array of typed entries when populated, omitted otherwise so the
        /// default wire shape (`{id, action, status, type}`) stays spec-byte-identical.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        results: Option<Vec<WebSearchResult>>,
    },
    #[serde(rename = "code_interpreter_call")]
    CodeInterpreterCall {
        id: String,
        status: CodeInterpreterCallStatus,
        container_id: String,
        code: Option<String>,
        outputs: Option<Vec<CodeInterpreterOutput>>,
    },
    #[serde(rename = "file_search_call")]
    FileSearchCall {
        id: String,
        status: FileSearchCallStatus,
        queries: Vec<String>,
        results: Option<Vec<FileSearchResult>>,
    },
    /// `type: "image_generation_call"` — output item carrying a base64 image
    /// produced by the `image_generation` built-in tool. Spec:
    /// `{ id, action?, background?, output_format?, quality?, result: base64,
    /// revised_prompt?, size?, status, type }`.
    ///
    /// Real OpenAI production responses include the five metadata fields
    /// (`action`, `background`, `output_format`, `quality`, `size`) even
    /// though the OpenAI Rust SDK v2.8.1 omits them. We carry them as
    /// `Option<String>` so cloud passthrough and persistence round-trips
    /// preserve them verbatim — and so downstream consumers can read them
    /// without a second round-trip to the provider.
    ///
    /// The metadata fields are typed as `Option<String>` rather than narrow
    /// enums so unknown or future-added values pass through unchanged;
    /// this mirrors `ImageGenerationTool` on the input-tool side.
    #[serde(rename = "image_generation_call")]
    ImageGenerationCall {
        id: String,
        /// `"generate" | "edit" | "auto"` — which image-generation action
        /// this call dispatched. Preserved free-form so future actions pass
        /// through without a wire break.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        action: Option<String>,
        /// `"transparent" | "opaque" | "auto"`. Mirrors the
        /// `image_generation` tool input knob of the same name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        background: Option<String>,
        /// `"png" | "webp" | "jpeg"`. Mirrors the `image_generation` tool
        /// input knob of the same name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_format: Option<String>,
        /// `"auto" | "low" | "medium" | "high" | "standard" | "hd"`. Mirrors
        /// the `image_generation` tool input knob of the same name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        quality: Option<String>,
        /// Base64-encoded image bytes.
        result: String,
        /// Prompt text the mainline model rewrote before dispatching the
        /// image-generation call. Preserved so downstream turns/storage do
        /// not drop it on replay.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revised_prompt: Option<String>,
        /// `"auto" | "1024x1024" | "1024x1536" | "1536x1024"`. Mirrors the
        /// `image_generation` tool input knob of the same name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        size: Option<String>,
        status: ImageGenerationCallStatus,
    },
    /// `type: "compaction"` — server-emitted item carrying an opaque
    /// compacted-history payload. Spec
    /// (openai-responses-api-spec.md §InputItemList L203-205,
    /// §`output: array of ResponseOutputItem`): `{ encrypted_content, type, id }`.
    /// `id` is required on the output wire because the server always assigns
    /// one when emitting the compaction item.
    #[serde(rename = "compaction")]
    Compaction {
        id: String,
        encrypted_content: String,
    },
    /// `{ type: "computer_call", id, call_id, action?, actions?, status,
    /// pending_safety_checks }`.
    ///
    /// Spec (openai-responses-api-spec.md §ComputerCall): output-side mirror of
    /// the input variant — emitted when the model issues a computer-use action.
    /// See [`ComputerAction`].
    #[serde(rename = "computer_call")]
    ComputerCall {
        id: String,
        call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        action: Option<ComputerAction>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        actions: Option<Vec<ComputerAction>>,
        status: ComputerCallStatus,
        /// Always serialized (including an empty `[]`). The official OpenAI
        /// Python SDK (`openai==2.8.1`,
        /// `types/responses/response_computer_tool_call.py`) declares this as a
        /// non-`Optional` `List[PendingSafetyCheck]`, so the field must always
        /// appear on the wire — an empty array is semantically distinct from
        /// omitting the field.
        #[serde(default)]
        pending_safety_checks: Vec<ComputerSafetyCheck>,
    },
    /// `{ type: "computer_call_output", id?, call_id, output,
    /// acknowledged_safety_checks?, status? }`.
    ///
    /// Spec (openai-responses-api-spec.md §ComputerCallOutput).
    #[serde(rename = "computer_call_output")]
    ComputerCallOutput {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        call_id: String,
        output: ComputerCallOutputContent,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        acknowledged_safety_checks: Vec<ComputerSafetyCheck>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<ComputerCallStatus>,
    },
    /// `type: "shell_call"` — output-side mirror of the input variant.
    ///
    /// Spec (openai-responses-api-spec.md §ShellCall, L228-231 and §returns
    /// L512-513) + OpenAI SDK v2.8.1 `ResponseFunctionShellToolCall`:
    /// emitted when the model issues a containerized shell action. The
    /// environment echoed back is restricted to `local` /
    /// `container_reference` via [`ResponseShellCallEnvironment`] — per spec
    /// L513 the response form uses `ResponseLocalEnvironment { type: "local" }`
    /// only.
    ///
    /// `id` and `status` are required on the output wire — the SDK types
    /// them as non-`Optional` on `ResponseFunctionShellToolCall`, mirroring
    /// the `ComputerCall` treatment above. `created_by` is the SDK's
    /// `Optional[str]` provenance tag, populated when the platform stamps
    /// the item.
    #[serde(rename = "shell_call")]
    ShellCall {
        id: String,
        call_id: String,
        action: ShellCallAction,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        environment: Option<ResponseShellCallEnvironment>,
        status: ShellCallStatus,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        created_by: Option<String>,
    },
    /// `type: "shell_call_output"` — output-side mirror of the input
    /// variant.
    ///
    /// Spec (openai-responses-api-spec.md §ShellCallOutput, L233-238) +
    /// OpenAI SDK v2.8.1 `ResponseFunctionShellToolCallOutput`:
    /// `{ call_id, output, type, id, max_output_length?, status, created_by? }`.
    /// Emitted when the platform surfaces captured stdout/stderr plus an
    /// [`ShellOutcome`] for a prior shell call.
    ///
    /// `id` and `status` are required per the SDK's non-`Optional` typing.
    /// `max_output_length` is `Optional[int]` in the SDK (the platform may
    /// emit shell outputs when the originating `shell_call.action` did not
    /// specify a cap) and `created_by` is `Optional[str]` — both dropped at
    /// serialize time when absent so downstream consumers do not see null
    /// placeholders.
    #[serde(rename = "shell_call_output")]
    ShellCallOutput {
        id: String,
        call_id: String,
        output: Vec<ShellOutputChunk>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_output_length: Option<u64>,
        status: ShellCallStatus,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        created_by: Option<String>,
    },
    /// `type: "apply_patch_call"` — server-emitted mirror of the input
    /// variant. Spec (openai-responses-api-spec.md §ApplyPatchCall L240-L246):
    /// `{ call_id, operation, status, type, id }`. `id` is required on the
    /// output wire because the server always assigns one when emitting the
    /// apply_patch call item.
    #[serde(rename = "apply_patch_call")]
    ApplyPatchCall {
        id: String,
        call_id: String,
        operation: ApplyPatchOperation,
        status: ApplyPatchCallStatus,
    },
    /// `type: "apply_patch_call_output"` — server-emitted mirror of the
    /// input variant. Spec (openai-responses-api-spec.md
    /// §ApplyPatchCallOutput L248-L251): `{ call_id, status, type, id,
    /// output }`. `id` is required on the output wire; `output` is optional
    /// log text surfaced by the upstream apply_patch executor.
    #[serde(rename = "apply_patch_call_output")]
    ApplyPatchCallOutput {
        id: String,
        call_id: String,
        status: ApplyPatchCallOutputStatus,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output: Option<String>,
    },
    /// `type: "local_shell_call"` — output-side mirror of the input
    /// variant — emitted when the model issues a `local_shell` tool call.
    /// Spec (openai-responses-api-spec.md §LocalShellCall L219-222):
    /// `{ id, action, call_id, status, type }` with `action` as a
    /// [`LocalShellExec`] payload. See [`ResponseInputOutputItem::LocalShellCall`].
    #[serde(rename = "local_shell_call")]
    LocalShellCall {
        id: String,
        call_id: String,
        action: LocalShellExec,
        status: LocalShellCallStatus,
    },
    /// `type: "local_shell_call_output"` — output-side mirror of the
    /// input variant. Spec
    /// (openai-responses-api-spec.md §LocalShellCallOutput L224-226):
    /// `{ id, output, type, status }` with `status` optional per SDK
    /// v2.8.1. See [`ResponseInputOutputItem::LocalShellCallOutput`].
    #[serde(rename = "local_shell_call_output")]
    LocalShellCallOutput {
        id: String,
        output: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<LocalShellCallStatus>,
    },
}

/// Status for web search tool calls (`WebSearchCallStatus` in the spec).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WebSearchCallStatus {
    InProgress,
    Searching,
    Completed,
    Failed,
    Incomplete,
}

/// Action performed during a web search.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WebSearchAction {
    Search {
        #[serde(skip_serializing_if = "Option::is_none")]
        query: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        queries: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        sources: Vec<WebSearchSource>,
    },
    /// The page the model opened. The public API does not require the URL,
    /// and may write it as `null`.
    OpenPage {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        url: Option<String>,
    },
    /// A search for a pattern in a page. The public API names the action
    /// `find_in_page`; `find`, the name this crate wrote before, still reads.
    #[serde(rename = "find_in_page", alias = "find")]
    Find { url: String, pattern: String },
}

/// A source returned from web search.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct WebSearchSource {
    #[serde(rename = "type")]
    pub source_type: String,
    pub url: String,
}

/// A single search result attached to a `WebSearchCall` when the caller
/// requested `web_search_call.results` via the top-level `include[]` array.
///
/// Optional fields mirror the `FileSearchResult` shape — only `url` is
/// guaranteed; titles, snippets, and scores ride along when the upstream
/// search backend supplies them.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct WebSearchResult {
    /// Canonical URL of the result.
    pub url: String,
    /// Page or document title, when surfaced by the search backend.
    pub title: Option<String>,
    /// Short text snippet excerpted from the result.
    pub snippet: Option<String>,
    /// Relevance score in `[0, 1]`, when the backend supplies one.
    pub score: Option<f32>,
}

/// Status for code interpreter tool calls.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CodeInterpreterCallStatus {
    InProgress,
    Completed,
    Incomplete,
    Interpreting,
    Failed,
}

/// Output from code interpreter execution.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CodeInterpreterOutput {
    Logs { logs: String },
    Image { url: String },
}

/// Status for file search tool calls.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FileSearchCallStatus {
    InProgress,
    Searching,
    Completed,
    Incomplete,
    Failed,
}

/// A result from file search.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct FileSearchResult {
    pub file_id: String,
    pub filename: String,
    pub text: Option<String>,
    pub score: Option<f32>,
    pub attributes: Option<Value>,
}

/// Status for `local_shell` tool calls.
///
/// Spec (openai-responses-api-spec.md §LocalShellCall L221): `"in_progress"
/// | "completed" | "incomplete"`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LocalShellCallStatus {
    InProgress,
    Completed,
    Incomplete,
}

/// `action` payload carried by a [`ResponseInputOutputItem::LocalShellCall`] /
/// [`ResponseOutputItem::LocalShellCall`] item.
///
/// Spec (openai-responses-api-spec.md §LocalShellCall L220):
/// `{ command: array of string, env: map[string], type: "exec",
///   timeout_ms?, user?, working_directory? }`. `env` is always present
/// (an empty object is semantically distinct from omitting the field),
/// matching the OpenAI Python SDK (`openai==2.8.1`,
/// `types/responses/response_input_item_param.py` `LocalShellCallAction`
/// — non-`Optional` `Dict[str, str]`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LocalShellExec {
    /// `type: "exec"` — the only action kind defined by the spec today.
    #[serde(rename = "exec")]
    Exec {
        /// Argv of the command to run on the host.
        command: Vec<String>,
        /// Environment variables overlaid on the host process env.
        /// Always serialized (possibly empty) to match SDK shape.
        env: std::collections::BTreeMap<String, String>,
        /// Hard timeout in milliseconds.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeout_ms: Option<u64>,
        /// User to run the command as.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        user: Option<String>,
        /// Working directory for the command.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        working_directory: Option<String>,
    },
}

// ============================================================================
// Configuration Enums
// ============================================================================

#[derive(Debug, Clone, Deserialize, Serialize, Default, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(rename = "ResponsesServiceTier")]
pub enum ServiceTier {
    #[default]
    Auto,
    Default,
    Flex,
    Scale,
    Priority,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, Default, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Truncation {
    Auto,
    #[default]
    Disabled,
}

impl Truncation {
    /// The wire value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Disabled => "disabled",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ResponseStatus {
    Queued,
    InProgress,
    Completed,
    Incomplete,
    Failed,
    Cancelled,
}

/// Why a response stopped before producing complete output: the public API's
/// `incomplete_details.reason`.
///
/// The gateway's own Responses report `max_output_tokens` alone: any other stop
/// condition of its own (wall-clock timeout, `max_tool_calls` exhaustion,
/// provider errors) is surfaced as a `failed` status with an `error` payload
/// instead. The other reasons are an upstream's, which a typed reader of its
/// Response parses.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum IncompleteReason {
    /// Output was truncated because it hit `max_output_tokens`.
    MaxOutputTokens,
    /// An upstream's `max_messages`, which the public API lists without
    /// describing it.
    MaxMessages,
    /// Output was truncated by the content filter.
    ContentFilter,
    /// The response stopped at a safe output boundary after a WebSocket
    /// `response.steer` event; the server may then create a successor response
    /// with the queued input.
    Steered,
}

/// Structured detail attached to a response whose status is `incomplete`.
///
/// Wire shape: `{ "reason": "max_output_tokens" | "max_messages" | "content_filter" | "steered" }`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, schemars::JsonSchema)]
pub struct IncompleteDetails {
    /// The reason the response is incomplete.
    pub reason: IncompleteReason,
}

/// The `reasoning` block of a Response object. The public API returns it on
/// every response with `effort` and `summary` present (`null` when the request
/// set none), so neither is skipped here. `mode`, `context` and
/// `generate_summary` echo the request's when it set them, and are left out
/// otherwise.
#[derive(Debug, Clone, Default, Deserialize, schemars::JsonSchema)]
pub struct ReasoningInfo {
    pub effort: Option<String>,
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generate_summary: Option<String>,
}

impl From<&ResponseReasoningParam> for ReasoningInfo {
    fn from(param: &ResponseReasoningParam) -> Self {
        Self {
            effort: param.effort.map(|effort| effort.as_str().to_string()),
            summary: param.summary.map(|summary| summary.as_str().to_string()),
            mode: param.mode.clone(),
            context: param.context.map(|context| context.as_str().to_string()),
            generate_summary: param
                .generate_summary
                .map(|summary| summary.as_str().to_string()),
        }
    }
}

/// Text configuration for structured output requests
#[derive(Debug, Clone, Default, Deserialize, schemars::JsonSchema)]
pub struct TextConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<TextFormat>,

    /// Spec: `text.verbosity` (`"low"` | `"medium"` | `"high"`). Accepted on
    /// the request and echoed on the response, where the public API reports
    /// `"medium"` when the request set none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verbosity: Option<Verbosity>,
}

impl TextConfig {
    /// The shape the public API reports on a Response object: `format`
    /// defaults to `{"type": "text"}` and `verbosity` to `"medium"`.
    pub fn with_response_defaults(self) -> Self {
        Self {
            format: self.format.or(Some(TextFormat::Text)),
            verbosity: self.verbosity.or(Some(Verbosity::Medium)),
        }
    }
}

/// `text.verbosity` tiers of the Responses API.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Verbosity {
    Low,
    #[default]
    Medium,
    High,
}

/// Text format: text (default), json_object (legacy), or json_schema (recommended)
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type")]
pub enum TextFormat {
    #[serde(rename = "text")]
    Text,

    #[serde(rename = "json_object")]
    JsonObject,

    #[serde(rename = "json_schema")]
    JsonSchema {
        name: String,
        schema: Value,
        description: Option<String>,
        strict: Option<bool>,
    },
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IncludeField {
    #[serde(rename = "code_interpreter_call.outputs")]
    CodeInterpreterCallOutputs,
    #[serde(rename = "computer_call_output.output.image_url")]
    ComputerCallOutputImageUrl,
    #[serde(rename = "file_search_call.results")]
    FileSearchCallResults,
    #[serde(rename = "message.input_image.image_url")]
    MessageInputImageUrl,
    #[serde(rename = "message.output_text.logprobs")]
    MessageOutputTextLogprobs,
    #[serde(rename = "reasoning.encrypted_content")]
    ReasoningEncryptedContent,
    #[serde(rename = "web_search_call.action.sources")]
    WebSearchCallActionSources,
    #[serde(rename = "web_search_call.results")]
    WebSearchCallResults,
}

/// OpenAI Responses API usage format (different from standard UsageInfo).
///
/// The public schema marks `input_tokens_details` and `output_tokens_details`
/// required, so both blocks are always on the wire (zeros when nothing was
/// cached or no reasoning tokens were counted).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct ResponseUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub total_tokens: u32,
    #[serde(default)]
    pub input_tokens_details: InputTokensDetails,
    #[serde(default)]
    pub output_tokens_details: OutputTokensDetails,
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ResponsesUsage {
    Classic(UsageInfo),
    Modern(ResponseUsage),
}

#[derive(Debug, Clone, Default, Deserialize, schemars::JsonSchema)]
pub struct InputTokensDetails {
    pub cached_tokens: u32,
}

impl From<&PromptTokenUsageInfo> for InputTokensDetails {
    fn from(d: &PromptTokenUsageInfo) -> Self {
        Self {
            cached_tokens: d.cached_tokens,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, schemars::JsonSchema)]
pub struct OutputTokensDetails {
    pub reasoning_tokens: u32,
}

impl UsageInfo {
    /// Convert to OpenAI Responses API format
    pub fn to_response_usage(&self) -> ResponseUsage {
        ResponseUsage {
            input_tokens: self.prompt_tokens,
            output_tokens: self.completion_tokens,
            total_tokens: self.total_tokens,
            input_tokens_details: self
                .prompt_tokens_details
                .as_ref()
                .map(InputTokensDetails::from)
                .unwrap_or_default(),
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: self.reasoning_tokens.unwrap_or(0),
            },
        }
    }
}

impl From<UsageInfo> for ResponseUsage {
    fn from(usage: UsageInfo) -> Self {
        usage.to_response_usage()
    }
}

/// The usage of an answer as the Responses API reports it, from the usage of
/// a chat-style answer: the three counts with both detail objects present,
/// zero included, the cached and reasoning counts read from the details the
/// usage carries. A response's final object and its `response.completed`
/// event build their usage here, so the two are the same.
impl From<&Usage> for ResponseUsage {
    fn from(usage: &Usage) -> Self {
        Self {
            input_tokens: usage.prompt_tokens,
            output_tokens: usage.completion_tokens,
            total_tokens: usage.total_tokens,
            input_tokens_details: usage
                .prompt_tokens_details
                .as_ref()
                .map(InputTokensDetails::from)
                .unwrap_or_default(),
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: usage
                    .completion_tokens_details
                    .as_ref()
                    .and_then(|details| details.reasoning_tokens)
                    .unwrap_or(0),
            },
        }
    }
}

impl ResponseUsage {
    /// Convert back to standard UsageInfo format
    pub fn to_usage_info(&self) -> UsageInfo {
        UsageInfo {
            prompt_tokens: self.input_tokens,
            completion_tokens: self.output_tokens,
            total_tokens: self.total_tokens,
            reasoning_tokens: Some(self.output_tokens_details.reasoning_tokens),
            prompt_tokens_details: Some(PromptTokenUsageInfo {
                cached_tokens: self.input_tokens_details.cached_tokens,
                audio_tokens: None,
                text_tokens: None,
                image_tokens: None,
                cache_write_tokens: None,
            }),
        }
    }
}

impl ResponsesUsage {
    pub fn to_response_usage(&self) -> ResponseUsage {
        match self {
            ResponsesUsage::Classic(usage) => usage.to_response_usage(),
            ResponsesUsage::Modern(usage) => usage.clone(),
        }
    }

    pub fn to_usage_info(&self) -> UsageInfo {
        match self {
            ResponsesUsage::Classic(usage) => usage.clone(),
            ResponsesUsage::Modern(usage) => usage.to_usage_info(),
        }
    }
}

fn default_top_k() -> i32 {
    -1
}

fn default_repetition_penalty() -> f32 {
    1.0
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default function must match field type Option<T>"
)]
fn default_temperature() -> Option<f32> {
    Some(1.0)
}

/// The body of `POST /v1/responses`.
///
/// Unknown top-level parameters are rejected (`deny_unknown_fields`), as the
/// public API rejects them with `unknown_parameter`; a parameter the gateway
/// accepts must be declared here, including the sampling extensions below.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResponsesRequest {
    /// Fields to include in the response
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include: Option<Vec<IncludeField>>,

    /// Run the response in the background. Spec: body param `background`.
    /// The request answers at once with a `queued` Response object that is
    /// polled with `GET /v1/responses/{id}` and cancelled with
    /// `POST /v1/responses/{id}/cancel`; it needs the response stored
    /// (`store` true or omitted), as an unstored response could not be polled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<bool>,

    /// Input content - can be string or structured items
    pub input: ResponseInput,

    /// System instructions for the model
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,

    /// Maximum number of output tokens. At least 1, as `max_tokens` on the
    /// chat endpoint: the vendors' Responses contracts accept small values
    /// (a one-word answer under 8), so the public API's own floor of 16 is
    /// not imposed on the models served here.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub max_output_tokens: Option<u32>,

    /// Maximum number of tool calls
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub max_tool_calls: Option<u32>,

    /// Additional metadata: at most 16 pairs, keys up to 64 characters,
    /// string values up to 512 characters (the public API's limits)
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "crate::common::serialize_with_sorted_keys")]
    pub metadata: Option<HashMap<String, Value>>,

    /// Model to use
    pub model: String,

    /// Optional conversation reference to persist input/output as items.
    ///
    /// Spec: `conversation` accepts either a bare ID string or
    /// `ResponseConversationParam { id }`. Both wire shapes deserialize into
    /// [`ConversationRef`]; downstream code reads the id via
    /// [`ConversationRef::as_id`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conversation: Option<ConversationRef>,

    /// Whether to enable parallel tool calls
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,

    /// ID of previous response to continue from
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,

    /// Reasoning configuration
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ResponseReasoningParam>,

    /// Service tier
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<ServiceTier>,

    /// Whether to store the response
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,

    /// Whether to stream the response
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,

    /// Temperature for sampling
    #[serde(
        default = "default_temperature",
        skip_serializing_if = "Option::is_none"
    )]
    #[schemars(range(min = 0.0, max = 2.0))]
    pub temperature: Option<f32>,

    /// Tool choice behavior (Responses-spec enum — see `ResponsesToolChoice`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ResponsesToolChoice>,

    /// Available tools
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ResponseTool>>,

    /// Number of top logprobs to return
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0, max = 20))]
    pub top_logprobs: Option<u32>,

    /// Top-p sampling parameter
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// Truncation behavior
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncation: Option<Truncation>,

    /// Text format for structured outputs (text, json_object, json_schema)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<TextConfig>,

    /// User identifier
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,

    /// Request ID
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,

    /// Request priority
    #[serde(default)]
    pub priority: i32,

    /// Frequency penalty
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = -2.0, max = 2.0))]
    pub frequency_penalty: Option<f32>,

    /// Presence penalty
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = -2.0, max = 2.0))]
    pub presence_penalty: Option<f32>,

    /// Stop sequences
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<StringOrArray>,

    /// Reference to a prompt template and its variables.
    /// Spec: body param `prompt` (ResponsePrompt).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<ResponsePrompt>,

    /// Stable cache key used by upstream to share prompt-prefix caches across
    /// requests. Spec: body param `prompt_cache_key` (replaces `user`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,

    /// Retention policy for prompt-cache entries.
    /// Spec: body param `prompt_cache_retention` (`"in_memory"` | `"24h"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_retention: Option<PromptCacheRetention>,

    /// Stable user identifier for policy/abuse detection (max 64 chars on the
    /// spec, but we do not enforce length here — routers may pass through).
    /// Spec: body param `safety_identifier` (replaces `user` on request side).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safety_identifier: Option<String>,

    /// Streaming-only options. Spec: body param `stream_options`.
    /// On the Responses API the only documented field is `include_obfuscation`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,

    /// Per-request context-management configuration.
    /// Spec: body param `context_management` — array of entries describing how
    /// the upstream should compact context for this request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_management: Option<Vec<ContextManagementEntry>>,

    /// Prompt cache options (`{ comparison_response_id?, mode?, prewarm?, ttl? }`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_options: Option<Value>,

    /// Background execution options (`{ completion_window?, continuation_id? }`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background_options: Option<Value>,

    /// Per-request moderation configuration (`{ model, policy? }`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moderation: Option<Value>,

    /// Per-request image processing options (`{ context_compression? }`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<Value>,

    /// Optional access-program flags (`{ cyber? }`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access_programs: Option<Value>,

    /// Client-side tracing metadata (Codex sends installation / session /
    /// thread / turn ids and a W3C traceparent here on every request).
    /// Accepted so such clients are not rejected with `unknown_parameter`;
    /// never serialized, so it does not reach the workers.
    #[serde(default, skip_serializing)]
    pub client_metadata: Option<HashMap<String, Value>>,

    /// Top-k sampling parameter (an engine extension)
    #[serde(default = "default_top_k")]
    pub top_k: i32,

    /// Min-p sampling parameter (an engine extension)
    #[serde(default)]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub min_p: f32,

    /// Repetition penalty (an engine extension)
    #[serde(default = "default_repetition_penalty")]
    #[schemars(range(min = 0.0, max = 2.0))]
    pub repetition_penalty: f32,
}

crate::common::impl_lazy_validate! {
    ResponsesRequest,
    schema = validate_responses_cross_parameters,
    fields = [
        (custom input, "input", validate_response_input),
        (opt_range max_output_tokens, "max_output_tokens", Some(1_u32), None),
        (opt_range max_tool_calls, "max_tool_calls", Some(1_u32), None),
        (opt_custom metadata, "metadata", validate_metadata),
        (opt_custom conversation, "conversation", validate_conversation_id),
        (opt_range temperature, "temperature", Some(0.0_f32), Some(2.0_f32)),
        (opt_custom tools, "tools", validate_response_tools),
        (opt_range top_logprobs, "top_logprobs", Some(0_u32), Some(20_u32)),
        (opt_custom_copy top_p, "top_p", validate_top_p_value),
        (opt_custom text, "text", validate_text_format),
        (opt_range frequency_penalty, "frequency_penalty", Some(-2.0_f32), Some(2.0_f32)),
        (opt_range presence_penalty, "presence_penalty", Some(-2.0_f32), Some(2.0_f32)),
        (opt_custom stop, "stop", validate_stop),
        (custom_copy top_k, "top_k", validate_top_k_value),
        (range min_p, "min_p", Some(0.0_f32), Some(1.0_f32)),
        (range repetition_penalty, "repetition_penalty", Some(0.0_f32), Some(2.0_f32)),
    ]
}

#[inline(always)]
fn write_fresh_responses_field<T>(slot: &mut T, value: T) {
    std::mem::forget(std::mem::replace(slot, value));
}

#[inline(always)]
fn wire_default_responses_request_with(
    model: String,
    input: ResponseInput,
    store: Option<bool>,
) -> ResponsesRequest {
    ResponsesRequest {
        include: None,
        background: None,
        input,
        instructions: None,
        max_output_tokens: None,
        max_tool_calls: None,
        metadata: None,
        model,
        conversation: None,
        parallel_tool_calls: None,
        previous_response_id: None,
        reasoning: None,
        service_tier: None,
        store,
        stream: None,
        temperature: default_temperature(),
        tool_choice: None,
        tools: None,
        top_logprobs: None,
        top_p: None,
        truncation: None,
        text: None,
        user: None,
        request_id: None,
        priority: 0,
        frequency_penalty: None,
        presence_penalty: None,
        stop: None,
        prompt: None,
        prompt_cache_key: None,
        prompt_cache_retention: None,
        safety_identifier: None,
        stream_options: None,
        context_management: None,
        prompt_cache_options: None,
        background_options: None,
        moderation: None,
        image: None,
        access_programs: None,
        client_metadata: None,
        top_k: default_top_k(),
        min_p: 0.0,
        repetition_penalty: default_repetition_penalty(),
    }
}

// Every slot must stay heap-free: `write_fresh_responses_field` forgets the default it replaces.
#[inline(always)]
fn wire_default_responses_request() -> ResponsesRequest {
    wire_default_responses_request_with(String::new(), ResponseInput::Text(String::new()), None)
}

macro_rules! responses_seq_field {
    (def, $seq:expr, $slot:expr, $idx:expr) => {
        if let Some(value) = $seq.next_element()? {
            write_fresh_responses_field($slot, value);
        }
    };
    ($other:ident, $seq:expr, $slot:expr, $idx:expr) => {
        let value = $seq.next_element()?.ok_or_else(|| {
            serde::de::Error::invalid_length($idx, &"struct ResponsesRequest with 43 elements")
        })?;
        write_fresh_responses_field($slot, value);
    };
}

macro_rules! responses_request_fields {
    ($( $variant:ident => $field:ident : $seq_kind:ident ),* $(,)?) => {
        #[derive(Clone, Copy)]
        #[repr(u8)]
        enum ResponsesRequestField {
            $( $variant, )*
        }

        const RESPONSES_REQUEST_FIELDS: &[&str] = &[$( stringify!($field), )*];

        impl ResponsesRequestField {
            #[inline(always)]
            const fn bit(self) -> u64 {
                1u64 << (self as u8)
            }

            #[cold]
            const fn name(self) -> &'static str {
                match self {
                    $( Self::$variant => stringify!($field), )*
                }
            }

            #[inline]
            fn from_str(key: &str) -> Option<Self> {
                match key {
                    $( stringify!($field) => Some(Self::$variant), )*
                    _ => None,
                }
            }

            #[cold]
            fn from_index(index: u64) -> Option<Self> {
                const ALL: &[ResponsesRequestField] = &[$( ResponsesRequestField::$variant, )*];
                usize::try_from(index).ok().and_then(|i| ALL.get(i).copied())
            }
        }

        const _: () = assert!(RESPONSES_REQUEST_FIELDS.len() <= u64::BITS as usize);
        const _: () = assert!(RESPONSES_REQUEST_FIELDS.len() == 43);

        #[inline(never)]
        fn finish_responses_request_with_optional_fields<'de, A: serde::de::MapAccess<'de>>(
            req: &mut ResponsesRequest,
            mut seen: u64,
            mut field: ResponsesRequestField,
            mut map: A,
        ) -> Result<u64, A::Error> {
            loop {
                match field {
                    $(
                        ResponsesRequestField::$variant => {
                            write_fresh_responses_field(&mut req.$field, map.next_value()?);
                        }
                    )*
                }
                let Some(next) = map.next_key_seed(ResponsesRequestKeySeed::<false>)? else {
                    return Ok(seen);
                };
                let bit = next.bit();
                if seen & bit != 0 {
                    return Err(serde::de::Error::duplicate_field(next.name()));
                }
                seen |= bit;
                field = next;
            }
        }

        #[cfg(feature = "axum")]
        #[inline(never)]
        fn read_responses_serde_field<const TAG: u8>(
            req: &mut ResponsesRequest,
            field: ResponsesRequestField,
            cursor: &mut fast_json::Cursor<'_>,
        ) -> Option<()> {
            match field {
                $(
                    ResponsesRequestField::$variant => {
                        write_fresh_responses_field(&mut req.$field, cursor.resume_value()?);
                    }
                )*
            }
            Some(())
        }

        #[cold]
        #[inline(never)]
        fn read_responses_request_seq<'de, A: serde::de::SeqAccess<'de>>(
            mut seq: A,
            req: &mut ResponsesRequest,
        ) -> Result<(), A::Error> {
            let mut idx: usize = 0;
            $(
                responses_seq_field!($seq_kind, seq, &mut req.$field, idx);
                idx += 1;
            )*
            let _ = idx;
            Ok(())
        }

        const _: fn(&ResponsesRequest) = |req| {
            let ResponsesRequest { $( $field: _, )* } = req;
        };
    };
}

responses_request_fields! {
    Include => include : opt,
    Background => background : def,
    Input => input : req,
    Instructions => instructions : opt,
    MaxOutputTokens => max_output_tokens : opt,
    MaxToolCalls => max_tool_calls : opt,
    Metadata => metadata : opt,
    Model => model : req,
    Conversation => conversation : opt,
    ParallelToolCalls => parallel_tool_calls : opt,
    PreviousResponseId => previous_response_id : opt,
    Reasoning => reasoning : opt,
    ServiceTier => service_tier : opt,
    Store => store : opt,
    Stream => stream : def,
    Temperature => temperature : def,
    ToolChoice => tool_choice : opt,
    Tools => tools : opt,
    TopLogprobs => top_logprobs : opt,
    TopP => top_p : opt,
    Truncation => truncation : opt,
    Text => text : opt,
    User => user : opt,
    RequestId => request_id : opt,
    Priority => priority : def,
    FrequencyPenalty => frequency_penalty : opt,
    PresencePenalty => presence_penalty : opt,
    Stop => stop : opt,
    Prompt => prompt : opt,
    PromptCacheKey => prompt_cache_key : opt,
    PromptCacheRetention => prompt_cache_retention : opt,
    SafetyIdentifier => safety_identifier : opt,
    StreamOptions => stream_options : opt,
    ContextManagement => context_management : opt,
    PromptCacheOptions => prompt_cache_options : def,
    BackgroundOptions => background_options : def,
    Moderation => moderation : def,
    Image => image : def,
    AccessPrograms => access_programs : def,
    ClientMetadata => client_metadata : def,
    TopK => top_k : def,
    MinP => min_p : def,
    RepetitionPenalty => repetition_penalty : def,
}

#[inline(never)]
fn lookup_optional_responses_key<E: serde::de::Error>(
    key: &str,
) -> Result<ResponsesRequestField, E> {
    ResponsesRequestField::from_str(key)
        .ok_or_else(|| serde::de::Error::unknown_field(key, RESPONSES_REQUEST_FIELDS))
}

struct ResponsesRequestKeySeed<const FAST: bool>;

impl<'de, const FAST: bool> serde::de::DeserializeSeed<'de> for ResponsesRequestKeySeed<FAST> {
    type Value = ResponsesRequestField;

    #[inline(always)]
    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_identifier(self)
    }
}

impl<'de, const FAST: bool> serde::de::Visitor<'de> for ResponsesRequestKeySeed<FAST> {
    type Value = ResponsesRequestField;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline(always)]
    fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
        if FAST {
            match value {
                "model" => Ok(ResponsesRequestField::Model),
                "input" => Ok(ResponsesRequestField::Input),
                _ => lookup_optional_responses_key(value),
            }
        } else {
            ResponsesRequestField::from_str(value)
                .ok_or_else(|| serde::de::Error::unknown_field(value, RESPONSES_REQUEST_FIELDS))
        }
    }

    #[inline(always)]
    fn visit_borrowed_str<E: serde::de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        self.visit_str(value)
    }

    fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Self::Value, E> {
        ResponsesRequestField::from_index(value).ok_or_else(|| {
            serde::de::Error::invalid_value(
                serde::de::Unexpected::Unsigned(value),
                &"field index 0 <= i < 43",
            )
        })
    }

    fn visit_bytes<E: serde::de::Error>(self, value: &[u8]) -> Result<Self::Value, E> {
        match std::str::from_utf8(value) {
            Ok(text) => self.visit_str(text),
            Err(_) => {
                let text = String::from_utf8_lossy(value);
                Err(serde::de::Error::unknown_field(
                    &text,
                    RESPONSES_REQUEST_FIELDS,
                ))
            }
        }
    }
}

#[cold]
#[inline(never)]
fn missing_required_responses_field<E: serde::de::Error>(seen: u64) -> E {
    if seen & ResponsesRequestField::Input.bit() == 0 {
        serde::de::Error::missing_field(ResponsesRequestField::Input.name())
    } else {
        serde::de::Error::missing_field(ResponsesRequestField::Model.name())
    }
}

impl ResponsesRequest {
    #[inline(always)]
    fn deserialize_into<'de, D: serde::Deserializer<'de>>(
        &mut self,
        deserializer: D,
    ) -> Result<(), D::Error> {
        struct ResponsesRequestVisitor<'a>(&'a mut ResponsesRequest);

        impl<'de> serde::de::Visitor<'de> for ResponsesRequestVisitor<'_> {
            type Value = ();

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("struct ResponsesRequest")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, seq: A) -> Result<(), A::Error> {
                read_responses_request_seq(seq, self.0)
            }

            // Keep the map loop out of `deserialize`'s inlined wrapper so callers stay small.
            #[inline(never)]
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
                const REQUIRED_MASK: u64 =
                    ResponsesRequestField::Input.bit() | ResponsesRequestField::Model.bit();

                let mut seen: u64 = 0;
                while let Some(field) = map.next_key_seed(ResponsesRequestKeySeed::<true>)? {
                    let bit = field.bit();
                    if seen & bit != 0 {
                        return Err(serde::de::Error::duplicate_field(field.name()));
                    }
                    seen |= bit;
                    match field {
                        ResponsesRequestField::Model => {
                            write_fresh_responses_field(&mut self.0.model, map.next_value()?);
                        }
                        ResponsesRequestField::Input => {
                            write_fresh_responses_field(&mut self.0.input, map.next_value()?);
                        }
                        optional => {
                            seen = finish_responses_request_with_optional_fields(
                                self.0, seen, optional, map,
                            )?;
                            break;
                        }
                    }
                }
                if seen & REQUIRED_MASK != REQUIRED_MASK {
                    return Err(missing_required_responses_field(seen));
                }
                Ok(())
            }
        }

        deserializer.deserialize_struct(
            "ResponsesRequest",
            RESPONSES_REQUEST_FIELDS,
            ResponsesRequestVisitor(self),
        )
    }
}

impl<'de> Deserialize<'de> for ResponsesRequest {
    #[inline(always)]
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut req = wire_default_responses_request();
        req.deserialize_into(deserializer)?;
        Ok(req)
    }
}

#[cfg(feature = "axum")]
mod fast_json {
    use std::borrow::Cow;

    use serde::Deserialize;

    use super::{
        is_valid_input_item, push_input_item, read_responses_serde_field,
        wire_default_responses_request, wire_default_responses_request_with,
        write_fresh_responses_field, Detail, FileDetail, MessagePhase, ResponseContentPart,
        ResponseInput, ResponseInputOutputItem, ResponsesRequest, ResponsesRequestField,
        SimpleInputMessageTypeTag, StringOrContentParts, SummaryTextContent,
    };
    use crate::rerank::fast_json::trim_spare;

    pub(crate) type ResponsesPoll = std::task::Poll<
        Result<crate::validated::ValidatedJson<ResponsesRequest>, axum::response::Response>,
    >;

    struct PollSlot<'a> {
        model: Cow<'a, str>,
        input: Cow<'a, str>,
        cold: ResponsesPoll,
    }

    pub(super) struct Cursor<'a> {
        text: &'a str,
        pos: usize,
        depth_safe: bool,
    }

    impl<'a> Cursor<'a> {
        #[inline(always)]
        fn skip_ws(&mut self) -> Option<u8> {
            let b = *self.text.as_bytes().get(self.pos)?;
            if b > b' ' {
                Some(b)
            } else {
                self.skip_ws_slow()
            }
        }

        #[cold]
        #[inline(never)]
        fn skip_ws_slow(&mut self) -> Option<u8> {
            let rest = self.text.as_bytes().get(self.pos..)?;
            let n = rest
                .iter()
                .position(|&b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'))?;
            self.pos += n;
            Some(rest[n])
        }

        #[cold]
        #[inline(never)]
        fn read_escaped(&mut self, quote_pos: usize) -> Option<String> {
            let (text, rest) = unescape_str(self.text.get(quote_pos..)?)?;
            self.pos = self.text.len() - rest.len();
            Some(text)
        }

        #[inline(always)]
        fn read_key(&mut self) -> Option<Cow<'a, str>> {
            (self.skip_ws()? == b'"').then_some(())?;
            let key = self.read_str()?;
            (self.skip_ws()? == b':').then(|| {
                self.pos += 1;
                key
            })
        }

        #[inline(always)]
        fn read_str(&mut self) -> Option<Cow<'a, str>> {
            self.pos += 1;
            let start = self.pos;
            let rest = self.text.as_bytes().get(start..)?;
            let mut i = 0;
            for c in rest.as_chunks::<16>().0 {
                if c.iter()
                    .fold(false, |h, &b| h | (b < 0x20) | (b == b'"') | (b == b'\\'))
                {
                    break;
                }
                i += 16;
            }
            while let Some(&b) = rest.get(i) {
                match b {
                    b'"' => {
                        self.pos = start + i + 1;
                        return Some(Cow::Borrowed(self.text.get(start..start + i)?));
                    }
                    b'\\' => return Some(Cow::Owned(self.read_escaped(start - 1)?)),
                    0..0x20 => return None,
                    _ => i += 1,
                }
            }
            None
        }

        #[inline(always)]
        fn eat(&mut self, b: u8) -> Option<()> {
            (self.skip_ws()? == b).then(|| self.pos += 1)
        }

        #[cold]
        #[inline(never)]
        fn read_str_slow(&mut self) -> Option<Cow<'a, str>> {
            self.read_str()
        }

        #[inline(always)]
        fn swar_str(&mut self) -> Option<Cow<'a, str>> {
            let start = self.pos + 1;
            let bytes = self.text.as_bytes().get(start..)?;
            let mut off = 0usize;
            #[cfg(target_endian = "little")]
            for &chunk in bytes.get(..64).unwrap_or(bytes).as_chunks::<8>().0 {
                let mask = swar_str_mask(chunk);
                if mask != 0 {
                    off += (mask.trailing_zeros() >> 3) as usize;
                    if bytes[off] == b'"' {
                        self.pos = start + off + 1;
                        return Some(Cow::Borrowed(self.text.get(start..start + off)?));
                    }
                    return (bytes[off] == b'\\')
                        .then(|| self.read_escaped(self.pos).map(Cow::Owned))?;
                }
                off += 8;
            }
            if off < 64 {
                while let Some(&b) = bytes.get(off) {
                    if b == b'"' {
                        self.pos = start + off + 1;
                        return Some(Cow::Borrowed(self.text.get(start..start + off)?));
                    }
                    if b == b'\\' {
                        return self.read_escaped(self.pos).map(Cow::Owned);
                    }
                    if b < 0x20 {
                        return None;
                    }
                    off += 1;
                }
                return None;
            }
            self.read_str_slow()
        }

        #[inline(always)]
        fn swar_key(&mut self) -> Option<Cow<'a, str>> {
            if self.skip_ws()? != b'"' {
                return None;
            }
            let t = &self.text.as_bytes()[self.pos..];
            let (k, n): (&'static str, usize) = match *t.get(1)? {
                b't' if t.starts_with(b"\"type\":") => ("type", 7),
                b't' if t.starts_with(b"\"text\":") => ("text", 7),
                b'r' if t.starts_with(b"\"role\":") => ("role", 7),
                b'c' if t.starts_with(b"\"content\":") => ("content", 10),
                b'c' if t.starts_with(b"\"call_id\":") => ("call_id", 10),
                b'i' if t.starts_with(b"\"id\":") => ("id", 5),
                b'i' if t.starts_with(b"\"image_url\":") => ("image_url", 12),
                b'd' if t.starts_with(b"\"detail\":") => ("detail", 9),
                b's' if t.starts_with(b"\"status\":") => ("status", 9),
                b's' if t.starts_with(b"\"summary\":") => ("summary", 10),
                b'n' if t.starts_with(b"\"name\":") => ("name", 7),
                b'a' if t.starts_with(b"\"arguments\":") => ("arguments", 12),
                b'a' if t.starts_with(b"\"annotations\":") => ("annotations", 14),
                b'o' if t.starts_with(b"\"output\":") => ("output", 9),
                b'p' if t.starts_with(b"\"phase\":") => ("phase", 8),
                _ => return self.swar_key_slow(),
            };
            self.pos += n;
            Some(Cow::Borrowed(k))
        }

        #[cold]
        #[inline(never)]
        fn swar_key_slow(&mut self) -> Option<Cow<'a, str>> {
            let k = self.swar_str()?;
            self.eat(b':').map(|()| k)
        }

        #[inline(always)]
        fn opt_str(&mut self) -> Option<Option<Cow<'a, str>>> {
            match self.skip_ws()? {
                b'"' => self.swar_str().map(Some),
                b'n' if self.text[self.pos..].starts_with("null") => Some((self.pos += 4, None).1),
                _ => None,
            }
        }

        #[inline]
        fn read_opt_bool(&mut self) -> Option<Option<bool>> {
            let _ = self.skip_ws()?;
            let (v, n) = match self.text.as_bytes().get(self.pos..)? {
                [b't', b'r', b'u', b'e', ..] => (Some(true), 4),
                [b'f', b'a', b'l', b's', b'e', ..] => (Some(false), 5),
                [b'n', b'u', b'l', b'l', ..] => (None, 4),
                _ => return None,
            };
            self.pos += n;
            Some(v)
        }

        #[inline(always)]
        fn more(&mut self, close: u8) -> Option<bool> {
            let b = self.skip_ws()?;
            (b == b',' || b == close).then(|| (self.pos += 1, b == b',').1)
        }

        #[inline(always)]
        fn next_delim(&mut self) -> Option<bool> {
            let b = self.skip_ws()?;
            self.pos += 1;
            if b == b',' {
                Some(true)
            } else {
                (b == b'}' && self.skip_ws().is_none()).then_some(false)
            }
        }

        #[inline(never)]
        pub(super) fn resume_value<T: for<'de> Deserialize<'de>>(&mut self) -> Option<T> {
            if !self.depth_safe && (self.skip_ws()? | 0x20) == b'{' {
                let rest = &self.text.as_bytes()[self.pos..];
                if rest.len() >= 254 && exceeds_depth(rest, 126) {
                    return None;
                }
                self.depth_safe = true;
            }
            let mut stream =
                serde_json::Deserializer::from_str(self.text.get(self.pos..)?).into_iter::<T>();
            let val = stream.next()?.ok()?;
            self.pos += stream.byte_offset();
            Some(val)
        }
    }

    #[cold]
    #[inline(never)]
    fn exceeds_depth(bytes: &[u8], max_depth: usize) -> bool {
        let opens = |s: &[u8]| s.iter().map(|&b| u8::from((b | 0x20) == b'{')).sum::<u8>() as usize;
        let (chunks, rem) = bytes.as_chunks::<224>();
        if chunks.iter().map(|c| opens(c)).sum::<usize>() + opens(rem) <= max_depth {
            return false;
        }
        let (mut depth, mut i) = (0usize, 0usize);
        while let Some(&b) = bytes.get(i) {
            i += 1;
            if b == b'"' {
                for c in bytes[i..].as_chunks::<16>().0 {
                    if c.iter().fold(false, |h, &x| h | (x == b'"') | (x == b'\\')) {
                        break;
                    }
                    i += 16;
                }
                while let Some(&c) = bytes.get(i) {
                    i += 1 + usize::from(c == b'\\');
                    if c == b'"' {
                        break;
                    }
                }
            } else if (b | 0x20) == b'{' {
                depth += 1;
                if depth > max_depth {
                    return true;
                }
            } else if (b | 0x20) == b'}' {
                depth = depth.saturating_sub(1);
            }
        }
        false
    }

    #[cfg(target_endian = "little")]
    #[inline(always)]
    fn swar_str_mask(chunk: [u8; 8]) -> u64 {
        let w = u64::from_le_bytes(chunk);
        let z = |v: u64| v.wrapping_sub(0x0101_0101_0101_0101) & !v & 0x8080_8080_8080_8080;
        let ctrl = w.wrapping_sub(0x2020_2020_2020_2020) & !w & 0x8080_8080_8080_8080;
        ctrl | z(w ^ 0x2222_2222_2222_2222) | z(w ^ 0x5C5C_5C5C_5C5C_5C5C)
    }

    #[cold]
    #[inline(never)]
    fn decode_u_escape(bytes: &[u8]) -> Option<(char, usize)> {
        fn hex4(b: &[u8]) -> Option<u16> {
            b.iter().try_fold(0u16, |a, &c| {
                let d = match c {
                    b'0'..=b'9' => c - b'0',
                    b'a'..=b'f' => c - b'a' + 10,
                    b'A'..=b'F' => c - b'A' + 10,
                    _ => return None,
                };
                Some((a << 4) | u16::from(d))
            })
        }
        let c = hex4(bytes.get(2..6)?)?;
        if (0xD800..=0xDBFF).contains(&c) {
            (bytes.get(6..8) == Some(b"\\u")).then_some(())?;
            let lo = hex4(bytes.get(8..12)?).filter(|v| (0xDC00..=0xDFFF).contains(v))?;
            let cp = 0x1_0000 + (((u32::from(c) - 0xD800) << 10) | (u32::from(lo) - 0xDC00));
            Some((char::from_u32(cp)?, 12))
        } else {
            Some((char::from_u32(u32::from(c))?, 6))
        }
    }

    #[cold]
    #[inline(never)]
    fn unescape_str(start: &str) -> Option<(String, &str)> {
        let body = start.strip_prefix('"')?;
        let bytes = body.as_bytes();
        let (mut buf, mut len, mut i) = ([0u8; 64], 0usize, 0usize);
        while len < 64 {
            let b = *bytes.get(i)?;
            match b {
                b'"' => {
                    return Some((
                        std::str::from_utf8(&buf[..len]).ok()?.to_owned(),
                        body.get(i + 1..)?,
                    ));
                }
                b'\\' => {
                    let asc = match *bytes.get(i + 1)? {
                        e @ (b'"' | b'\\' | b'/') => e,
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        b'b' => 0x08,
                        b'f' => 0x0C,
                        _ => break,
                    };
                    buf[len] = asc;
                    len += 1;
                    i += 2;
                }
                0x20..=0x7F => {
                    buf[len] = b;
                    len += 1;
                    i += 1;
                }
                _ => break,
            }
        }
        let mut out = String::with_capacity(len.max(64));
        out.push_str(std::str::from_utf8(&buf[..len]).ok()?);
        while i < bytes.len() {
            let seg = i;
            #[cfg(target_endian = "little")]
            for &chunk in bytes[i..].as_chunks::<8>().0 {
                let mask = swar_str_mask(chunk);
                if mask != 0 {
                    i += (mask.trailing_zeros() >> 3) as usize;
                    break;
                }
                i += 8;
            }
            while i < bytes.len() && bytes[i] >= 0x20 && bytes[i] != b'"' && bytes[i] != b'\\' {
                i += 1;
            }
            if i > seg {
                out.push_str(body.get(seg..i)?);
            }
            match *bytes.get(i)? {
                b'"' => {
                    trim_spare(&mut out);
                    return Some((out, body.get(i + 1..)?));
                }
                b'\\' => {
                    let asc = match *bytes.get(i + 1)? {
                        e @ (b'"' | b'\\' | b'/') => e,
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        b'b' => 0x08,
                        b'f' => 0x0C,
                        b'u' => {
                            let (ch, step) = decode_u_escape(&bytes[i..])?;
                            out.push(ch);
                            i += step;
                            continue;
                        }
                        _ => return None,
                    };
                    out.push(asc as char);
                    i += 2;
                }
                _ => return None,
            }
        }
        None
    }

    macro_rules! field {
        ($seen:expr, $b:expr, $e:expr) => {{
            ($seen & (1u16 << $b) == 0).then(|| $seen |= 1u16 << $b)?;
            $e
        }};
    }

    fn parse_detail(cur: &mut Cursor<'_>) -> Option<(Option<Detail>, Option<FileDetail>)> {
        let t = cur.text.as_bytes().get(cur.pos..)?;
        if t.starts_with(b"\"auto\"") {
            cur.pos += 6;
            return Some((Some(Detail::Auto), Some(FileDetail::Auto)));
        }
        if t.starts_with(b"\"low\"") {
            cur.pos += 5;
            return Some((Some(Detail::Low), Some(FileDetail::Low)));
        }
        if t.starts_with(b"\"high\"") {
            cur.pos += 6;
            return Some((Some(Detail::High), Some(FileDetail::High)));
        }
        if t.starts_with(b"\"original\"") {
            cur.pos += 10;
            return Some((Some(Detail::Original), None));
        }
        let tag = if cur.eat(b'{').is_some() {
            let k = cur.swar_key()?;
            if cur.eat(b'{').is_some() {
                cur.eat(b'}')?;
            } else if cur.opt_str()?.is_some() {
                return None;
            }
            (cur.eat(b'}')?, Some(k)).1
        } else {
            cur.opt_str()?
        };
        Some(match tag.as_deref() {
            None => (None, None),
            Some("auto") => (Some(Detail::Auto), Some(FileDetail::Auto)),
            Some("low") => (Some(Detail::Low), Some(FileDetail::Low)),
            Some("high") => (Some(Detail::High), Some(FileDetail::High)),
            Some("original") => (Some(Detail::Original), None),
            _ => return None,
        })
    }

    fn parse_arr<T>(c: &mut Cursor<'_>, f: fn(&mut Cursor<'_>) -> Option<T>) -> Option<Vec<T>> {
        if c.eat(b'[').is_none() {
            return c.opt_str()?.is_none().then(Vec::new);
        }
        if c.eat(b']').is_some() {
            return Some(Vec::new());
        }
        let v0 = f(c)?;
        if !c.more(b']')? {
            return Some(vec![v0]);
        }
        let mut out = vec![v0, f(c)?];
        while c.more(b']')? {
            out.push(f(c)?);
        }
        Some(out)
    }

    fn parse_part(cur: &mut Cursor<'_>) -> Option<ResponseContentPart> {
        use ResponseContentPart as P;
        cur.eat(b'{')?;
        let (mut seen, mut kind, mut det) = (0u16, 0u8, (None, None));
        let mut s = [const { None }; 5];
        while {
            match cur.swar_key()?.as_ref() {
                "type" => field!(seen, 0, {
                    let t = &cur.text.as_bytes()[cur.pos..];
                    kind = if t.starts_with(b"\"input_text\"") {
                        (cur.pos += 12, 1).1
                    } else if t.starts_with(b"\"output_text\"") {
                        (cur.pos += 13, 2).1
                    } else if t.starts_with(b"\"input_image\"") {
                        (cur.pos += 13, 3).1
                    } else if t.starts_with(b"\"input_file\"") {
                        (cur.pos += 12, 4).1
                    } else if t.starts_with(b"\"refusal\"") {
                        (cur.pos += 9, 5).1
                    } else {
                        match cur.opt_str()?.as_deref()? {
                            "input_text" => 1,
                            "output_text" => 2,
                            "input_image" => 3,
                            "input_file" => 4,
                            "refusal" => 5,
                            _ => return None,
                        }
                    };
                }),
                "annotations" => field!(seen, 3, {
                    if cur.text.as_bytes()[cur.pos..].starts_with(b"[]") {
                        cur.pos += 2;
                    } else {
                        cur.eat(b'[').and_then(|()| cur.eat(b']'))?;
                    }
                }),
                "detail" => field!(seen, 4, det = parse_detail(cur)?),
                k @ ("text" | "refusal" | "file_id" | "image_url" | "file_url" | "file_data"
                | "filename") => {
                    let (b, idx) = match k {
                        "text" => (1, 0),
                        "refusal" => (2, 0),
                        "file_id" => (5, 1),
                        "image_url" => (6, 2),
                        "file_url" => (7, 2),
                        "file_data" => (8, 3),
                        _ => (9, 4),
                    };
                    field!(seen, b, s[idx] = cur.opt_str()?);
                }
                _ => return None,
            }
            cur.more(b'}')?
        } {}
        let [t, file_id, file_url, file_data, filename] = s.map(|c| c.map(Cow::into_owned));
        Some(match kind {
            1 if seen == 3 => P::InputText { text: t? },
            2 if (seen & 3) == 3 && (seen & !11) == 0 => P::OutputText {
                text: t?,
                annotations: Vec::new(),
                logprobs: None,
            },
            3 if (seen & !113) == 0 => P::InputImage {
                detail: det.0,
                file_id,
                image_url: file_url,
            },
            4 if (seen & !945) == 0 && (det.0.is_none() || det.1.is_some()) => P::InputFile {
                detail: det.1,
                file_data,
                file_id,
                file_url,
                filename,
            },
            5 if seen == 5 => P::Refusal { refusal: t? },
            _ => return None,
        })
    }

    fn parse_summary_item(c: &mut Cursor<'_>) -> Option<SummaryTextContent> {
        if c.text
            .as_bytes()
            .get(c.pos..)
            .is_some_and(|t| t.starts_with(b"{\"type\":\"summary_text\",\"text\":\""))
        {
            c.pos += 30;
            let text = c.swar_str()?.into_owned();
            c.eat(b'}')?;
            return Some(SummaryTextContent::SummaryText { text });
        }
        let ((), k0, v0) = (c.eat(b'{')?, c.swar_key()?, c.opt_str()??);
        let ((), k1, v1, ()) = (c.eat(b',')?, c.swar_key()?, c.opt_str()??, c.eat(b'}')?);
        let text = match (k0.as_ref(), k1.as_ref()) {
            ("type", "text") if v0 == "summary_text" => v1.into_owned(),
            ("text", "type") if v1 == "summary_text" => v0.into_owned(),
            _ => return None,
        };
        Some(SummaryTextContent::SummaryText { text })
    }

    fn push_hot_item(cur: &mut Cursor<'_>, out: &mut Vec<ResponseInputOutputItem>) -> Option<bool> {
        use ResponseInputOutputItem as I;
        use StringOrContentParts as S;
        cur.eat(b'{')?;
        let (mut seen, mut kind, mut phase) = (0u16, 0u8, None);
        let (mut s, mut tp, mut summary) = ([const { None }; 6], [const { None }; 2], Vec::new());
        while {
            match cur.swar_key()?.as_ref() {
                "type" => field!(seen, 0, {
                    let t = &cur.text.as_bytes()[cur.pos..];
                    kind = if t.starts_with(b"\"message\"") {
                        (cur.pos += 9, 1).1
                    } else if t.starts_with(b"\"reasoning\"") {
                        (cur.pos += 11, 2).1
                    } else if t.starts_with(b"\"function_call\"") {
                        (cur.pos += 15, 3).1
                    } else if t.starts_with(b"\"function_call_output\"") {
                        (cur.pos += 22, 4).1
                    } else {
                        match cur.opt_str()?.as_deref()? {
                            "message" => 1,
                            "reasoning" => 2,
                            "function_call" => 3,
                            "function_call_output" => 4,
                            _ => return None,
                        }
                    };
                }),
                k @ ("content" | "output") => field!(seen, if k == "content" { 3 } else { 10 }, {
                    tp[usize::from(k != "content")] = match cur.skip_ws()? {
                        b'"' => Some(S::String(cur.swar_str()?.into_owned())),
                        b'n' => cur.opt_str()?.is_none().then_some(None)?,
                        b'[' => Some(S::Array(parse_arr(cur, parse_part)?)),
                        _ => return None,
                    };
                }),
                "summary" => field!(seen, 6, summary = parse_arr(cur, parse_summary_item)?),
                "phase" => field!(seen, 4, {
                    phase = match cur.opt_str()?.as_deref() {
                        None => None,
                        Some("commentary") => Some(MessagePhase::Commentary),
                        Some("final_answer") => Some(MessagePhase::FinalAnswer),
                        _ => return None,
                    };
                }),
                k @ ("id" | "role" | "status" | "call_id" | "name" | "arguments") => {
                    let (b, idx) = match k {
                        "id" => (1, 0),
                        "role" => (2, 1),
                        "status" => (5, 2),
                        "call_id" => (7, 3),
                        "name" => (8, 4),
                        _ => (9, 5),
                    };
                    field!(seen, b, s[idx] = cur.opt_str()?);
                }
                _ => return None,
            }
            cur.more(b'}')?
        } {}
        let ([c, output], caller, namespace, encrypted_content) = (tp, None, None, None);
        let no_c = c.is_none() || matches!(&c, Some(S::Array(p)) if p.is_empty());
        let ok_shape = match kind {
            0 | 1 => {
                (seen & 12) == 12
                    && ((seen & !29) == 0
                        || ((seen & 15) == 15
                            && (seen & !63) == 0
                            && matches!(c, Some(S::Array(_)))))
            }
            2 => (seen & !107) == 0 && no_c,
            3 => (seen & 897) == 897 && (seen & !1955) == 0 && !matches!(output, Some(S::Array(_))),
            4 => (seen & 1025) == 1025 && (seen & !1443) == 0,
            _ => false,
        };
        if !ok_shape {
            return None;
        }
        let [id, role, status, call_id, name, args] = s.map(|c| c.map(Cow::into_owned));
        if out.is_empty() {
            let next = cur.skip_ws()?;
            if next != b',' && next != b']' {
                return None;
            }
            let cap = if next == b']' {
                1
            } else {
                ((cur.text.len() - cur.pos) / 160 + 2).clamp(4, 16)
            };
            out.reserve_exact(cap);
        }
        out.push(match kind {
            0 | 1 if (seen & 12) == 12 && (seen & !29) == 0 => I::SimpleInputMessage {
                content: c?,
                role: role?,
                r#type: (kind == 1).then_some(SimpleInputMessageTypeTag::Message),
                phase,
            },
            1 if (seen & 15) == 15 && (seen & !63) == 0 => match c? {
                S::Array(content) => I::Message {
                    id: id?,
                    role: role?,
                    status,
                    phase,
                    content,
                },
                S::String(_) => return None,
            },
            2 if (seen & !107) == 0 && no_c => I::Reasoning {
                id,
                summary,
                content: Vec::new(),
                encrypted_content,
                status,
            },
            3 if (seen & 897) == 897 && (seen & !1955) == 0 => I::FunctionToolCall {
                id,
                call_id: call_id?,
                caller,
                name: name?,
                namespace,
                arguments: args?,
                status,
                output: match output {
                    None => None,
                    Some(S::String(v)) => Some(v),
                    Some(S::Array(_)) => return None,
                },
            },
            4 if (seen & 1025) == 1025 && (seen & !1443) == 0 => I::FunctionCallOutput {
                id,
                call_id,
                caller,
                name,
                namespace,
                status,
                output: output?,
            },
            _ => return None,
        });
        Some(kind >= 2 || out.last().is_some_and(is_valid_input_item))
    }

    #[cold]
    fn resume_one_item(cur: &mut Cursor<'_>, item_start: usize) -> Option<ResponseInputOutputItem> {
        struct One(ResponseInputOutputItem);
        impl<'de> Deserialize<'de> for One {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let mut v = Vec::with_capacity(1);
                push_input_item(d, &mut v)?;
                v.pop()
                    .map(Self)
                    .ok_or_else(|| serde::de::Error::custom(""))
            }
        }
        cur.pos = item_start;
        let r = &cur.text.as_bytes()[item_start..];
        (cur.depth_safe || r.len() < 252 || !exceeds_depth(r, 125))
            .then(|| cur.depth_safe = true)?;
        let _guard = crate::kind_read::enter_direct::<ResponsesRequest>();
        cur.resume_value::<One>().map(|v| v.0)
    }

    #[inline(never)]
    fn parse_input_items(
        cur: &mut Cursor<'_>,
    ) -> Option<(Option<Vec<ResponseInputOutputItem>>, bool)> {
        cur.eat(b'[')?;
        let mut items = Vec::new();
        if cur.eat(b']').is_some() {
            return Some((Some(items), false));
        }
        let mut valid = true;
        while {
            let start = cur.pos;
            match push_hot_item(cur, &mut items) {
                Some(ok) => valid &= ok,
                None => {
                    if items.is_empty() {
                        return Some((None, false));
                    }
                    valid = false;
                    items.push(resume_one_item(cur, start)?);
                }
            }
            cur.more(b']')?
        } {}
        Some((Some(items), valid))
    }

    #[inline(never)]
    fn check_poll(out: &mut ResponsesPoll) {
        if let std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(req))) = out {
            if let Err(err) = crate::validated::check(req) {
                *out = std::task::Poll::Ready(Err(err));
            }
        }
    }

    #[inline(never)]
    fn poll_serde_direct<const TAG: u8>(text: &str) -> ResponsesPoll {
        let mut out = std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(
            wire_default_responses_request(),
        )));
        let mut ok = false;
        if let std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(req))) = &mut out {
            let mut de = serde_json::Deserializer::from_str(text);
            let guard = crate::kind_read::enter_direct::<ResponsesRequest>();
            ok = req.deserialize_into(&mut de).is_ok() && de.end().is_ok();
            drop(guard);
        }
        if ok {
            check_poll(&mut out);
            return out;
        }
        std::task::Poll::Pending
    }

    #[inline(never)]
    fn finish_cold<const TAG: u8>(
        cursor: &mut Cursor<'_>,
        slot: &mut PollSlot<'_>,
        mut seen: u64,
        field: Option<ResponsesRequestField>,
        pre_items: Option<Vec<ResponseInputOutputItem>>,
    ) -> Option<u8> {
        const REQUIRED_MASK: u64 =
            ResponsesRequestField::Input.bit() | ResponsesRequestField::Model.bit();

        if field.is_some()
            && cursor.text.len() >= (cursor.pos + 254).max(cursor.pos * 5)
            && (cursor.skip_ws()? | 0x20) == b'{'
        {
            return Some(2);
        }
        slot.cold = std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(
            wire_default_responses_request_with(
                std::mem::take(&mut slot.model).into_owned(),
                ResponseInput::Text(std::mem::take(&mut slot.input).into_owned()),
                None,
            ),
        )));
        let std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(req))) = &mut slot.cold
        else {
            return None;
        };
        if let Some(v) = pre_items {
            req.input = ResponseInput::Items(v);
        }
        let Some(mut field) = field else {
            return Some(0);
        };
        let guard = crate::kind_read::enter_direct::<ResponsesRequest>();
        let parsed = (|| -> Option<()> {
            loop {
                match field {
                    ResponsesRequestField::Instructions if cursor.skip_ws()? == b'"' => {
                        let s = cursor.read_str()?.into_owned();
                        write_fresh_responses_field(&mut req.instructions, Some(s));
                    }
                    ResponsesRequestField::Store
                    | ResponsesRequestField::Stream
                    | ResponsesRequestField::Background => {
                        let dst = match field {
                            ResponsesRequestField::Store => &mut req.store,
                            ResponsesRequestField::Stream => &mut req.stream,
                            _ => &mut req.background,
                        };
                        write_fresh_responses_field(dst, cursor.read_opt_bool()?);
                    }
                    other => read_responses_serde_field::<TAG>(req, other, cursor)?,
                }
                if !cursor.next_delim()? {
                    return (seen & REQUIRED_MASK == REQUIRED_MASK).then_some(());
                }
                let next = ResponsesRequestField::from_str(&cursor.read_key()?)?;
                (seen & next.bit() == 0).then_some(())?;
                seen |= next.bit();
                field = next;
            }
        })();
        drop(guard);
        parsed.map(|()| 0)
    }

    #[inline(never)]
    fn scan_poll<'a, const TAG: u8>(text: &'a str, slot: &mut PollSlot<'a>) -> Option<u8> {
        const MODEL_BIT: u64 = ResponsesRequestField::Model.bit();
        const INPUT_BIT: u64 = ResponsesRequestField::Input.bit();
        const REQUIRED_MASK: u64 = MODEL_BIT | INPUT_BIT;

        let mut cursor = Cursor {
            text,
            pos: 0,
            depth_safe: false,
        };
        (cursor.skip_ws()? == b'{').then_some(())?;
        cursor.pos += 1;
        let mut seen = 0u64;
        loop {
            let tail = cursor.text.as_bytes().get(cursor.pos..)?;
            let key = if tail.starts_with(b"\"model\":") {
                cursor.pos += 8;
                Cow::Borrowed("model")
            } else if tail.starts_with(b"\"input\":") {
                cursor.pos += 8;
                Cow::Borrowed("input")
            } else {
                cursor.read_key()?
            };
            match key.as_ref() {
                "model" if seen & MODEL_BIT == 0 && cursor.skip_ws()? == b'"' => {
                    seen |= MODEL_BIT;
                    slot.model = cursor.read_str()?;
                }
                "input" if seen & INPUT_BIT == 0 && cursor.skip_ws()? == b'"' => {
                    seen |= INPUT_BIT;
                    slot.input = cursor.read_str()?;
                }
                "input" if seen & INPUT_BIT == 0 && cursor.skip_ws()? == b'[' => {
                    seen |= INPUT_BIT;
                    let arr_start = cursor.pos;
                    let (f, items) = match parse_input_items(&mut cursor)? {
                        (None, _) => {
                            (
                                cursor.pos = arr_start,
                                (Some(ResponsesRequestField::Input), None),
                            )
                                .1
                        }
                        (Some(v), _) if cursor.next_delim()? => {
                            let n = ResponsesRequestField::from_str(&cursor.read_key()?)?;
                            (seen & n.bit() == 0).then(|| seen |= n.bit())?;
                            (Some(n), Some(v))
                        }
                        (Some(v), true) if seen == REQUIRED_MASK => {
                            let req = wire_default_responses_request_with(
                                std::mem::take(&mut slot.model).into_owned(),
                                ResponseInput::Items(v),
                                Some(true),
                            );
                            debug_assert!(validator::Validate::validate(&req).is_ok());
                            slot.cold =
                                std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(req)));
                            return Some(1);
                        }
                        (Some(v), _) => ((seen == REQUIRED_MASK).then_some(())?, (None, Some(v))).1,
                    };
                    return finish_cold::<TAG>(&mut cursor, slot, seen, f, items);
                }
                other => {
                    let field = match other {
                        "input" if seen & INPUT_BIT == 0 => ResponsesRequestField::Input,
                        "model" | "input" => return None,
                        _ => ResponsesRequestField::from_str(other)?,
                    };
                    return finish_cold::<TAG>(
                        &mut cursor,
                        slot,
                        seen | field.bit(),
                        Some(field),
                        None,
                    );
                }
            }
            if !cursor.next_delim()? {
                return (seen == REQUIRED_MASK).then_some(3);
            }
        }
    }

    #[inline(always)]
    pub(crate) fn typed_poll_responses<B: Into<bytes::Bytes>>(bytes: B) -> ResponsesPoll {
        let bytes = bytes.into();
        if let Ok(text) = std::str::from_utf8(&bytes) {
            let mut slot = PollSlot {
                model: Cow::Borrowed(""),
                input: Cow::Borrowed(""),
                cold: std::task::Poll::Pending,
            };
            if let Some(mode) = scan_poll::<0>(text, &mut slot) {
                if mode == 2 {
                    let out = poll_serde_direct::<0>(text);
                    if out.is_ready() {
                        return (drop(bytes), out).1;
                    }
                } else if mode < 2 {
                    let mut cold = slot.cold;
                    drop(bytes);
                    if mode == 0 {
                        check_poll(&mut cold);
                    }
                    return cold;
                } else if !slot.input.is_empty() {
                    let (m, i) = (slot.model.into_owned(), slot.input.into_owned());
                    drop(bytes);
                    #[cfg(debug_assertions)]
                    {
                        let req = wire_default_responses_request_with(
                            m,
                            ResponseInput::Text(i),
                            Some(true),
                        );
                        debug_assert!(validator::Validate::validate(&req).is_ok());
                        return std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(req)));
                    }
                    #[cfg(not(debug_assertions))]
                    return std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(
                        wire_default_responses_request_with(m, ResponseInput::Text(i), Some(true)),
                    )));
                }
            }
        }
        crate::validated::poll_stock_ready(bytes)
    }
}

#[cfg(feature = "axum")]
pub(crate) use fast_json::typed_poll_responses;

/// The request's `input`: the conversation as an array of input items, or
/// one text.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ResponseInput {
    Items(Vec<ResponseInputOutputItem>),
    Text(String),
}

/// `input` read by its JSON type. The derived untagged reader buffered the
/// whole value, tried the items and then the text, and reported a refusal
/// inside one item as "data did not match any variant of untagged enum
/// ResponseInput" at `input`, naming no item; this one keeps the item's own
/// refusal under its index, each item read by its shape (see `push_input_item`).
impl<'de> Deserialize<'de> for ResponseInput {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PushInputItem<'a>(&'a mut Vec<ResponseInputOutputItem>);

        impl<'de> serde::de::DeserializeSeed<'de> for PushInputItem<'_> {
            type Value = ();

            #[inline(always)]
            fn deserialize<D: serde::Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> Result<(), D::Error> {
                push_input_item(deserializer, self.0)
            }
        }

        struct InputVisitor;

        impl<'de> serde::de::Visitor<'de> for InputVisitor {
            type Value = ResponseInput;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a string or an array of input items")
            }

            #[inline(always)]
            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                text: &'de str,
            ) -> Result<Self::Value, E> {
                Ok(ResponseInput::Text(text.to_owned()))
            }

            #[inline(always)]
            fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<Self::Value, E> {
                Ok(ResponseInput::Text(text.to_owned()))
            }

            #[inline(always)]
            fn visit_string<E: serde::de::Error>(self, text: String) -> Result<Self::Value, E> {
                Ok(ResponseInput::Text(text))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut items: A,
            ) -> Result<Self::Value, A::Error> {
                let mut read = Vec::new();
                while items.next_element_seed(PushInputItem(&mut read))?.is_some() {}
                Ok(ResponseInput::Items(read))
            }
        }

        deserializer.deserialize_any(InputVisitor)
    }
}

impl ResponsesRequest {
    /// `top_k` when the request set it: the field is a plain value whose
    /// serde default (`-1`) stands for unset, so a reader whose own `top_k`
    /// is an `Option` (the chat request, where `None` lets the model's own
    /// defaults fill the knob) does not take the default for a choice. A
    /// request that writes `-1` by hand reads as unset too; keeping the two
    /// apart would take an `Option` field.
    pub fn top_k_if_set(&self) -> Option<i32> {
        (self.top_k != default_top_k()).then_some(self.top_k)
    }

    /// `min_p` when the request set it; the serde default (`0.0`) stands for
    /// unset, as for [`Self::top_k_if_set`].
    pub fn min_p_if_set(&self) -> Option<f32> {
        (self.min_p != 0.0).then_some(self.min_p)
    }

    /// `repetition_penalty` when the request set it; the serde default
    /// (`1.0`) stands for unset, as for [`Self::top_k_if_set`].
    pub fn repetition_penalty_if_set(&self) -> Option<f32> {
        (self.repetition_penalty != default_repetition_penalty()).then_some(self.repetition_penalty)
    }
}

impl Default for ResponsesRequest {
    fn default() -> Self {
        Self {
            include: None,
            background: None,
            input: ResponseInput::Text(String::new()),
            instructions: None,
            max_output_tokens: None,
            max_tool_calls: None,
            metadata: None,
            model: String::new(),
            conversation: None,
            parallel_tool_calls: None,
            previous_response_id: None,
            reasoning: None,
            service_tier: None,
            store: None,
            stream: None,
            temperature: None,
            tool_choice: None,
            tools: None,
            top_logprobs: None,
            top_p: None,
            truncation: None,
            text: None,
            user: None,
            request_id: None,
            priority: 0,
            frequency_penalty: None,
            presence_penalty: None,
            stop: None,
            prompt: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            prompt_cache_options: None,
            background_options: None,
            moderation: None,
            image: None,
            access_programs: None,
            safety_identifier: None,
            stream_options: None,
            context_management: None,
            client_metadata: None,
            top_k: default_top_k(),
            min_p: 0.0,
            repetition_penalty: default_repetition_penalty(),
        }
    }
}

impl Normalizable for ResponsesRequest {
    /// Normalize the request by applying defaults:
    /// 1. Apply tool_choice defaults based on top-level, inline, and discovered tools
    /// 2. Apply parallel_tool_calls defaults
    /// 3. Apply store field defaults
    fn normalize(&mut self) {
        if self.tool_choice.is_none() || self.parallel_tool_calls.is_none() {
            let has_declared_tools = has_declared_tools(self);

            if self.tool_choice.is_none() {
                if has_declared_tools {
                    self.tool_choice = Some(ResponsesToolChoice::Options(ToolChoiceOptions::Auto));
                } else if self.tools.is_some()
                    && self.previous_response_id.is_none()
                    && self.conversation.is_none()
                {
                    // A continuation can inherit inline tools. Leave its choice
                    // open until the backend has loaded the preceding turn.
                    self.tool_choice = Some(ResponsesToolChoice::Options(ToolChoiceOptions::None));
                }
            }

            if self.parallel_tool_calls.is_none() && (self.tools.is_some() || has_declared_tools) {
                self.parallel_tool_calls = Some(true);
            }
        }

        if self.store.is_none() {
            self.store = Some(true);
        }
    }
}

impl GenerationRequest for ResponsesRequest {
    fn is_stream(&self) -> bool {
        self.stream.unwrap_or(false)
    }

    fn max_output_tokens(&self) -> Option<u32> {
        self.max_output_tokens
    }

    fn get_model(&self) -> Option<&str> {
        Some(self.model.as_str())
    }

    /// The worker renders `instructions` as the system message ahead of
    /// `input`, so the text starts with them, as a chat request's starts with
    /// its system message: two requests that share instructions share a prefix.
    fn extract_text_for_routing(&self) -> String {
        self.joined_text::<false>()
    }

    fn routing_text(&self) -> String {
        self.joined_text::<true>()
    }
}

/// Non-text media or file payload in a Responses request that receives a marker
/// in [`GenerationRequest::routing_text`].
enum MarkedPart<'a> {
    InputImage {
        detail: Option<&'a Detail>,
        file_id: Option<&'a str>,
        image_url: Option<&'a str>,
    },
    InputFile {
        detail: Option<&'a FileDetail>,
        file_data: Option<&'a str>,
        file_id: Option<&'a str>,
        file_url: Option<&'a str>,
        filename: Option<&'a str>,
    },
    PromptImage {
        variable: &'a str,
        detail: Option<&'a Detail>,
        file_id: Option<&'a str>,
        image_url: Option<&'a str>,
    },
    PromptFile {
        variable: &'a str,
        detail: Option<&'a FileDetail>,
        file_data: Option<&'a str>,
        file_id: Option<&'a str>,
        file_url: Option<&'a str>,
        filename: Option<&'a str>,
    },
    ComputerScreenshot {
        file_id: Option<&'a str>,
        image_url: Option<&'a str>,
    },
    ImageGenerationCall {
        id: Option<&'a str>,
        action: Option<&'a str>,
        background: Option<&'a str>,
        error: Option<&'a Value>,
        output_format: Option<&'a str>,
        quality: Option<&'a str>,
        result: Option<&'a str>,
        revised_prompt: Option<&'a str>,
        size: Option<&'a str>,
        status: Option<ImageGenerationCallStatus>,
    },
}

impl ResponsesRequest {
    /// Walks `self.instructions`, prompt media variables (when
    /// `INCLUDE_NON_TEXT` is set), and `self.input` in order. Using a const
    /// generic keeps the pure-text `extract_text_for_routing` path free of
    /// marker branches while sharing one traversal so text extraction cannot
    /// drift.
    fn joined_text<const INCLUDE_NON_TEXT: bool>(&self) -> String {
        fn append_text(result: &mut String, has_parts: &mut bool, text: &str) {
            if *has_parts {
                result.push(' ');
            }
            *has_parts = true;
            result.push_str(text);
        }

        fn emit_part(
            result: &mut String,
            has_parts: &mut bool,
            markers: &mut usize,
            part: MarkedPart<'_>,
        ) {
            if *markers < PART_MARKERS_A_REQUEST {
                *markers += 1;
                push_part_marker(result, part, *has_parts);
                *has_parts = true;
            }
        }

        fn walk_content_parts<const INCLUDE_NON_TEXT: bool>(
            parts: &[ResponseContentPart],
            include_text: bool,
            result: &mut String,
            has_parts: &mut bool,
            markers: &mut usize,
        ) {
            if !include_text && *markers >= PART_MARKERS_A_REQUEST {
                return;
            }
            for part in parts {
                if !include_text && *markers >= PART_MARKERS_A_REQUEST {
                    break;
                }
                match part {
                    ResponseContentPart::OutputText { text, .. }
                    | ResponseContentPart::InputText { text } => {
                        if include_text {
                            append_text(result, has_parts, text);
                        }
                    }
                    ResponseContentPart::InputImage {
                        detail,
                        file_id,
                        image_url,
                    } if INCLUDE_NON_TEXT => emit_part(
                        result,
                        has_parts,
                        markers,
                        MarkedPart::InputImage {
                            detail: detail.as_ref(),
                            file_id: file_id.as_deref(),
                            image_url: image_url.as_deref(),
                        },
                    ),
                    ResponseContentPart::InputFile {
                        detail,
                        file_data,
                        file_id,
                        file_url,
                        filename,
                    } if INCLUDE_NON_TEXT => emit_part(
                        result,
                        has_parts,
                        markers,
                        MarkedPart::InputFile {
                            detail: detail.as_ref(),
                            file_data: file_data.as_deref(),
                            file_id: file_id.as_deref(),
                            file_url: file_url.as_deref(),
                            filename: filename.as_deref(),
                        },
                    ),
                    ResponseContentPart::InputImage { .. }
                    | ResponseContentPart::InputFile { .. }
                    | ResponseContentPart::Refusal { .. } => {}
                }
            }
        }

        let instructions = self.instructions.as_deref().filter(|s| !s.is_empty());
        let has_prompt_media = INCLUDE_NON_TEXT
            && self
                .prompt
                .as_ref()
                .and_then(|prompt| prompt.variables.as_ref())
                .is_some_and(|vars| {
                    vars.values().any(|value| {
                        matches!(
                            value,
                            PromptVariable::Typed(
                                PromptVariableTyped::ResponseInputImage { .. }
                                    | PromptVariableTyped::ResponseInputFile { .. }
                            )
                        )
                    })
                });

        if instructions.is_none() && !has_prompt_media {
            if let ResponseInput::Text(text) = &self.input {
                return text.clone();
            }
        }

        let mut result = String::with_capacity(256);
        let mut has_parts = false;
        let mut markers = 0usize;

        if let Some(instructions) = instructions {
            append_text(&mut result, &mut has_parts, instructions);
        }

        // Prompt template variables stay constant across turns while `input`
        // grows, so placing their markers ahead of `input` preserves multi-turn
        // prefix affinity.
        if has_prompt_media {
            if let Some(prompt) = &self.prompt {
                push_prompt_markers(prompt, &mut result, &mut has_parts, &mut markers);
            }
        }

        match &self.input {
            ResponseInput::Text(text) => {
                if !INCLUDE_NON_TEXT || instructions.is_some() || !text.is_empty() {
                    append_text(&mut result, &mut has_parts, text);
                }
            }
            ResponseInput::Items(items) => {
                for item in items {
                    match item {
                        ResponseInputOutputItem::Message { content, .. } => {
                            walk_content_parts::<INCLUDE_NON_TEXT>(
                                content,
                                true,
                                &mut result,
                                &mut has_parts,
                                &mut markers,
                            );
                        }
                        ResponseInputOutputItem::SimpleInputMessage { content, .. } => {
                            match content {
                                StringOrContentParts::String(s) => {
                                    append_text(&mut result, &mut has_parts, s.as_str());
                                }
                                StringOrContentParts::Array(parts) => {
                                    walk_content_parts::<INCLUDE_NON_TEXT>(
                                        parts,
                                        true,
                                        &mut result,
                                        &mut has_parts,
                                        &mut markers,
                                    );
                                }
                            }
                        }
                        ResponseInputOutputItem::Reasoning { content, .. } => {
                            for part in content {
                                match part {
                                    ResponseReasoningContent::ReasoningText { text } => {
                                        append_text(&mut result, &mut has_parts, text.as_str());
                                    }
                                }
                            }
                        }
                        ResponseInputOutputItem::AgentMessage { content, .. } => {
                            for text in content.iter().filter_map(AgentMessageContentPart::text) {
                                append_text(&mut result, &mut has_parts, text);
                            }
                        }
                        ResponseInputOutputItem::FunctionCallOutput {
                            output: StringOrContentParts::Array(parts),
                            ..
                        } if INCLUDE_NON_TEXT => {
                            walk_content_parts::<INCLUDE_NON_TEXT>(
                                parts,
                                false,
                                &mut result,
                                &mut has_parts,
                                &mut markers,
                            );
                        }
                        ResponseInputOutputItem::CustomToolCallOutput {
                            output: CustomToolCallOutputContent::Parts(parts),
                            ..
                        } if INCLUDE_NON_TEXT => {
                            if markers >= PART_MARKERS_A_REQUEST {
                                continue;
                            }
                            for part in parts {
                                if markers >= PART_MARKERS_A_REQUEST {
                                    break;
                                }
                                match part {
                                    CustomToolInputContentPart::InputImage {
                                        detail,
                                        file_id,
                                        image_url,
                                    } => emit_part(
                                        &mut result,
                                        &mut has_parts,
                                        &mut markers,
                                        MarkedPart::InputImage {
                                            detail: detail.as_ref(),
                                            file_id: file_id.as_deref(),
                                            image_url: image_url.as_deref(),
                                        },
                                    ),
                                    CustomToolInputContentPart::InputFile {
                                        detail,
                                        file_data,
                                        file_id,
                                        file_url,
                                        filename,
                                    } => emit_part(
                                        &mut result,
                                        &mut has_parts,
                                        &mut markers,
                                        MarkedPart::InputFile {
                                            detail: detail.as_ref(),
                                            file_data: file_data.as_deref(),
                                            file_id: file_id.as_deref(),
                                            file_url: file_url.as_deref(),
                                            filename: filename.as_deref(),
                                        },
                                    ),
                                    CustomToolInputContentPart::InputText { .. } => {}
                                }
                            }
                        }
                        ResponseInputOutputItem::ComputerCallOutput {
                            output:
                                ComputerCallOutputContent::ComputerScreenshot { file_id, image_url },
                            ..
                        } if INCLUDE_NON_TEXT => {
                            emit_part(
                                &mut result,
                                &mut has_parts,
                                &mut markers,
                                MarkedPart::ComputerScreenshot {
                                    file_id: file_id.as_deref(),
                                    image_url: image_url.as_deref(),
                                },
                            );
                        }
                        ResponseInputOutputItem::ImageGenerationCall {
                            id,
                            action,
                            background,
                            error,
                            output_format,
                            quality,
                            result: image_result,
                            revised_prompt,
                            size,
                            status,
                            ..
                        } if INCLUDE_NON_TEXT => {
                            emit_part(
                                &mut result,
                                &mut has_parts,
                                &mut markers,
                                MarkedPart::ImageGenerationCall {
                                    id: id.as_deref(),
                                    action: action.as_deref(),
                                    background: background.as_deref(),
                                    error: error.as_ref(),
                                    output_format: output_format.as_deref(),
                                    quality: quality.as_deref(),
                                    result: image_result.as_deref(),
                                    revised_prompt: revised_prompt.as_deref(),
                                    size: size.as_deref(),
                                    status: *status,
                                },
                            );
                        }
                        ResponseInputOutputItem::AdditionalTools { .. }
                        | ResponseInputOutputItem::FunctionToolCall { .. }
                        | ResponseInputOutputItem::FunctionCallOutput { .. }
                        | ResponseInputOutputItem::McpApprovalRequest { .. }
                        | ResponseInputOutputItem::McpApprovalResponse { .. }
                        | ResponseInputOutputItem::ImageGenerationCall { .. }
                        | ResponseInputOutputItem::Compaction { .. }
                        | ResponseInputOutputItem::ComputerCall { .. }
                        | ResponseInputOutputItem::ComputerCallOutput { .. }
                        | ResponseInputOutputItem::CustomToolCall { .. }
                        | ResponseInputOutputItem::CustomToolCallOutput { .. }
                        | ResponseInputOutputItem::ShellCall { .. }
                        | ResponseInputOutputItem::ShellCallOutput { .. }
                        | ResponseInputOutputItem::ItemReference { .. }
                        | ResponseInputOutputItem::ApplyPatchCall { .. }
                        | ResponseInputOutputItem::ApplyPatchCallOutput { .. }
                        | ResponseInputOutputItem::LocalShellCall { .. }
                        | ResponseInputOutputItem::LocalShellCallOutput { .. }
                        | ResponseInputOutputItem::McpCall { .. }
                        | ResponseInputOutputItem::McpListTools { .. }
                        | ResponseInputOutputItem::ToolSearchCall { .. }
                        | ResponseInputOutputItem::ToolSearchOutput { .. }
                        | ResponseInputOutputItem::WebSearchCall { .. }
                        | ResponseInputOutputItem::Program { .. }
                        | ResponseInputOutputItem::ProgramOutput { .. } => {}
                    }
                }
            }
        }

        result
    }
}

/// Emits markers for up to [`PART_MARKERS_A_REQUEST`] lexicographically smallest
/// image and file prompt variables so `HashMap` randomization cannot perturb
/// routing keys across processes while keeping temporary memory `O(PART_MARKERS_A_REQUEST)`.
#[cold]
fn push_prompt_markers(
    prompt: &ResponsePrompt,
    result: &mut String,
    has_parts: &mut bool,
    markers: &mut usize,
) {
    struct MediaVar<'a>(&'a str, &'a PromptVariableTyped);

    impl PartialEq for MediaVar<'_> {
        fn eq(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }

    impl Eq for MediaVar<'_> {}

    impl PartialOrd for MediaVar<'_> {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    impl Ord for MediaVar<'_> {
        fn cmp(&self, other: &Self) -> Ordering {
            self.0.cmp(other.0)
        }
    }

    let cap = PART_MARKERS_A_REQUEST.saturating_sub(*markers);
    let Some(variables) = &prompt.variables else {
        return;
    };
    if cap == 0 {
        return;
    }
    let mut smallest: BinaryHeap<MediaVar<'_>> =
        BinaryHeap::with_capacity(cap.min(variables.len()));
    for (name, value) in variables {
        let PromptVariable::Typed(
            typed @ (PromptVariableTyped::ResponseInputImage { .. }
            | PromptVariableTyped::ResponseInputFile { .. }),
        ) = value
        else {
            continue;
        };
        if smallest.len() < cap {
            smallest.push(MediaVar(name.as_str(), typed));
        } else if let Some(mut top) = smallest.peek_mut() {
            if name.as_str() < top.0 {
                *top = MediaVar(name.as_str(), typed);
            }
        }
    }
    for MediaVar(variable, typed) in smallest.into_sorted_vec() {
        let part = match typed {
            PromptVariableTyped::ResponseInputImage {
                detail,
                file_id,
                image_url,
            } => MarkedPart::PromptImage {
                variable,
                detail: detail.as_ref(),
                file_id: file_id.as_deref(),
                image_url: image_url.as_deref(),
            },
            PromptVariableTyped::ResponseInputFile {
                detail,
                file_data,
                file_id,
                file_url,
                filename,
            } => MarkedPart::PromptFile {
                variable,
                detail: detail.as_ref(),
                file_data: file_data.as_deref(),
                file_id: file_id.as_deref(),
                file_url: file_url.as_deref(),
                filename: filename.as_deref(),
            },
            PromptVariableTyped::ResponseInputText { .. } => continue,
        };
        *markers += 1;
        push_part_marker(result, part, *has_parts);
        *has_parts = true;
    }
}

#[cold]
fn push_part_marker(buffer: &mut String, part: MarkedPart<'_>, sep: bool) {
    let mut budget = PART_DIGEST_BYTES;
    let digest = match part {
        MarkedPart::InputImage {
            detail,
            file_id,
            image_url,
        } => fold_input_image(
            fnv1a(FNV_OFFSET, b"input_image"),
            detail,
            file_id,
            image_url,
            &mut budget,
        ),
        MarkedPart::InputFile {
            detail,
            file_data,
            file_id,
            file_url,
            filename,
        } => fold_input_file(
            fnv1a(FNV_OFFSET, b"input_file"),
            detail,
            file_data,
            file_id,
            file_url,
            filename,
            &mut budget,
        ),
        MarkedPart::PromptImage {
            variable,
            detail,
            file_id,
            image_url,
        } => {
            let cap = (budget / 8).min(64);
            let state = fold_capped(
                fnv1a(FNV_OFFSET, b"prompt_image"),
                variable,
                &mut budget,
                cap,
            );
            fold_input_image(state, detail, file_id, image_url, &mut budget)
        }
        MarkedPart::PromptFile {
            variable,
            detail,
            file_data,
            file_id,
            file_url,
            filename,
        } => {
            let cap = (budget / 8).min(64);
            let state = fold_capped(
                fnv1a(FNV_OFFSET, b"prompt_file"),
                variable,
                &mut budget,
                cap,
            );
            fold_input_file(
                state,
                detail,
                file_data,
                file_id,
                file_url,
                filename,
                &mut budget,
            )
        }
        MarkedPart::ComputerScreenshot { file_id, image_url } => {
            let mut state = fnv1a(FNV_OFFSET, b"computer_screenshot");
            if let Some(file_id) = file_id {
                let tagged = fnv1a(state, b"file_id");
                state = if image_url.is_some() {
                    let cap = (budget / 8).min(64);
                    fold_capped(tagged, file_id, &mut budget, cap)
                } else {
                    fold_sampled(tagged, file_id, &mut budget)
                };
            }
            if let Some(image_url) = image_url {
                state = fold_sampled(fnv1a(state, b"image_url"), image_url, &mut budget);
            }
            state
        }
        MarkedPart::ImageGenerationCall {
            id,
            action,
            background,
            error,
            output_format,
            quality,
            result,
            revised_prompt,
            size,
            status,
        } => fold_image_generation_call(
            fnv1a(FNV_OFFSET, b"image_generation_call"),
            id,
            action,
            background,
            error,
            output_format,
            quality,
            result,
            revised_prompt,
            size,
            status,
            &mut budget,
        ),
    };
    buffer.reserve(usize::from(sep) + PART_MARKER_WIDTH);
    if sep {
        buffer.push(' ');
    }
    let start = buffer.len();
    let _ = write!(buffer, "{digest:016x}");
    for _ in 1..PART_MARKER_WIDTH / 16 {
        buffer.extend_from_within(start..start + 16);
    }
}

fn detail_byte(detail: &Detail) -> u8 {
    match detail {
        Detail::Low => 0,
        Detail::High => 1,
        Detail::Auto => 2,
        Detail::Original => 3,
    }
}

fn file_detail_byte(detail: &FileDetail) -> u8 {
    match detail {
        FileDetail::Auto => 0,
        FileDetail::Low => 1,
        FileDetail::High => 2,
    }
}

fn image_generation_status_byte(status: ImageGenerationCallStatus) -> u8 {
    match status {
        ImageGenerationCallStatus::InProgress => 0,
        ImageGenerationCallStatus::Completed => 1,
        ImageGenerationCallStatus::Generating => 2,
        ImageGenerationCallStatus::Failed => 3,
    }
}

fn fold_input_image(
    mut state: u64,
    detail: Option<&Detail>,
    file_id: Option<&str>,
    image_url: Option<&str>,
    budget: &mut usize,
) -> u64 {
    if let Some(detail) = detail {
        state = fnv1a(state, &[b'd', detail_byte(detail)]);
    }
    if let Some(file_id) = file_id {
        let tagged = fnv1a(state, b"file_id");
        state = if image_url.is_some() {
            let cap = (*budget / 8).min(64);
            fold_capped(tagged, file_id, budget, cap)
        } else {
            fold_sampled(tagged, file_id, budget)
        };
    }
    if let Some(image_url) = image_url {
        state = fold_sampled(fnv1a(state, b"image_url"), image_url, budget);
    }
    state
}

fn fold_input_file(
    mut state: u64,
    detail: Option<&FileDetail>,
    file_data: Option<&str>,
    file_id: Option<&str>,
    file_url: Option<&str>,
    filename: Option<&str>,
    budget: &mut usize,
) -> u64 {
    if let Some(detail) = detail {
        state = fnv1a(state, &[b'd', file_detail_byte(detail)]);
    }
    let has_payload = file_data.is_some() || file_id.is_some() || file_url.is_some();
    if let Some(filename) = filename {
        let tagged = fnv1a(state, b"filename");
        state = if has_payload {
            let cap = (*budget / 8).min(64);
            fold_capped(tagged, filename, budget, cap)
        } else {
            fold_sampled(tagged, filename, budget)
        };
    }
    if let Some(file_id) = file_id {
        let tagged = fnv1a(state, b"file_id");
        state = if file_url.is_some() || file_data.is_some() {
            let cap = (*budget / 8).min(64);
            fold_capped(tagged, file_id, budget, cap)
        } else {
            fold_sampled(tagged, file_id, budget)
        };
    }
    if let Some(file_url) = file_url {
        let tagged = fnv1a(state, b"file_url");
        state = if file_data.is_some() {
            let cap = (*budget / 8).min(64);
            fold_capped(tagged, file_url, budget, cap)
        } else {
            fold_sampled(tagged, file_url, budget)
        };
    }
    if let Some(file_data) = file_data {
        state = fold_sampled(fnv1a(state, b"file_data"), file_data, budget);
    }
    state
}

#[expect(
    clippy::too_many_arguments,
    reason = "borrows all ImageGenerationCall fields directly without an intermediate struct"
)]
fn fold_image_generation_call(
    mut state: u64,
    id: Option<&str>,
    action: Option<&str>,
    background: Option<&str>,
    error: Option<&Value>,
    output_format: Option<&str>,
    quality: Option<&str>,
    result: Option<&str>,
    revised_prompt: Option<&str>,
    size: Option<&str>,
    status: Option<ImageGenerationCallStatus>,
    budget: &mut usize,
) -> u64 {
    if let Some(status) = status {
        state = fnv1a(state, &[b's', image_generation_status_byte(status)]);
    }
    let has_later_fields = action.is_some()
        || background.is_some()
        || output_format.is_some()
        || quality.is_some()
        || size.is_some()
        || revised_prompt.is_some()
        || error.is_some()
        || result.is_some();
    if let Some(id) = id {
        let tagged = fnv1a(state, b"id");
        state = if has_later_fields {
            let cap = (*budget / 16).min(64);
            fold_capped(tagged, id, budget, cap)
        } else {
            fold_sampled(tagged, id, budget)
        };
    }
    for (tag, field, cap) in [
        (b"action".as_slice(), action, 32usize),
        (b"background".as_slice(), background, 32),
        (b"output_format".as_slice(), output_format, 32),
        (b"quality".as_slice(), quality, 32),
        (b"size".as_slice(), size, 32),
        (b"revised_prompt".as_slice(), revised_prompt, 64),
    ] {
        if let Some(value) = field {
            let allowance = (*budget / 16).min(cap);
            state = fold_capped(fnv1a(state, tag), value, budget, allowance);
        }
    }
    if let Some(err) = error {
        let tagged = fnv1a(state, b"error");
        if result.is_some() {
            let allowance = (*budget / 8).min(128);
            let mut own = allowance;
            state = fold_value(tagged, err, &mut own);
            *budget -= allowance - own;
        } else {
            state = fold_value(tagged, err, budget);
        }
    }
    if let Some(result) = result {
        state = fold_sampled(fnv1a(state, b"result"), result, budget);
    }
    state
}

/// Validate the conversation reference's ID format.
///
/// `ResponsesRequest`'s `opt_custom` rule unwraps `Option<ConversationRef>`,
/// so this function only runs when `conversation` is present.
/// Both wire shapes (bare string or `{ id }` object)
/// are validated against the same rule by extracting the underlying id via
/// [`ConversationRef::as_id`].
pub fn validate_conversation_id(conv: &ConversationRef) -> Result<(), ValidationError> {
    let conv_id = conv.as_id();
    if !conv_id.starts_with("conv_") {
        return Err(invalid(
            "invalid_conversation_id",
            format!(
                "Invalid 'conversation': '{conv_id}'. Expected an ID that begins with 'conv_'."
            ),
        ));
    }

    let is_valid = conv_id
        .chars()
        .all(|c| c.is_alphanumeric() || c == '_' || c == '-');

    if !is_valid {
        return Err(invalid(
            "invalid_conversation_id",
            format!(
                "Invalid 'conversation': '{conv_id}'. Expected an ID that contains letters, numbers, underscores, or dashes, but this value contained additional characters."
            ),
        ));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn any_valid_discovered_tool(tools: &[Value]) -> bool {
    tools
        .iter()
        .any(|value| ResponseTool::deserialize(value).is_ok())
}

#[inline(never)]
fn items_have_declared_tools(items: &[ResponseInputOutputItem]) -> bool {
    items.iter().any(|item| match item {
        ResponseInputOutputItem::AdditionalTools { tools, .. } => !tools.is_empty(),
        ResponseInputOutputItem::ToolSearchOutput { tools, .. } => {
            !tools.is_empty() && any_valid_discovered_tool(tools)
        }
        _ => false,
    })
}

#[inline(never)]
fn items_have_tool_source(items: &[ResponseInputOutputItem]) -> bool {
    items.iter().any(|item| match item {
        ResponseInputOutputItem::AdditionalTools { tools, .. } => !tools.is_empty(),
        ResponseInputOutputItem::ToolSearchOutput { tools, .. } => !tools.is_empty(),
        _ => false,
    })
}

/// Whether `request` declares any top-level, inline, or valid discovered tool.
fn has_declared_tools(request: &ResponsesRequest) -> bool {
    if request.tools.as_deref().is_some_and(|t| !t.is_empty()) {
        return true;
    }
    match &request.input {
        ResponseInput::Items(items) => items_have_declared_tools(items),
        ResponseInput::Text(_) => false,
    }
}

/// Whether `request` carries any non-empty tool declaration source without
/// deserializing discovered tool payloads.
fn has_any_tool_source(request: &ResponsesRequest) -> bool {
    if request.tools.as_deref().is_some_and(|t| !t.is_empty()) {
        return true;
    }
    match &request.input {
        ResponseInput::Items(items) => items_have_tool_source(items),
        ResponseInput::Text(_) => false,
    }
}

/// Iterate over top-level, inline, and discovered tool declarations.
fn all_declared_tools(
    request: &ResponsesRequest,
) -> impl Iterator<Item = (Cow<'_, ResponseTool>, bool)> {
    let top_level = request
        .tools
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|tool| (Cow::Borrowed(tool), false));
    let inline = match &request.input {
        ResponseInput::Items(items) => items.as_slice(),
        ResponseInput::Text(_) => &[],
    }
    .iter()
    .flat_map(|item| {
        let (tools, discovered) = match item {
            ResponseInputOutputItem::AdditionalTools { tools, .. } => (tools.as_slice(), &[][..]),
            ResponseInputOutputItem::ToolSearchOutput { tools, .. } => (&[][..], tools.as_slice()),
            _ => (&[][..], &[][..]),
        };
        tools.iter().map(Cow::Borrowed).chain(
            // The wire item is kept raw for upstream passthrough. Local lowering
            // reports malformed declarations using their input and tool indices.
            discovered
                .iter()
                .filter_map(|value| ResponseTool::deserialize(value).ok().map(Cow::Owned)),
        )
    })
    .map(|tool| (tool, true));
    top_level.chain(inline)
}

/// An allowed list of more than this many entries reads the declared names
/// once for all its function references. A shorter list searches the
/// declarations for each reference, and the one read compares its last
/// references the same way: a few names are cheaper to compare than to look
/// up in a set.
const SEARCHED_ALLOWED_REFERENCES: usize = 16;

/// The first function reference of `allowed` that none of `declared` names.
/// One walk reads each declared name once, against the references still
/// looked for: through a set while more than [`SEARCHED_ALLOWED_REFERENCES`]
/// are left, one by one for the last of them, as a search for each reference
/// would compare them. The walk ends with the last reference found, so a
/// list with no function reference reads no declared name.
pub(crate) fn first_undeclared_function<'a>(
    allowed: &'a [ToolReference],
    mut declared: impl Iterator<Item = &'a str>,
) -> Option<&'a str> {
    let references = || {
        allowed.iter().filter_map(|tool_ref| match tool_ref {
            ToolReference::Function { name } => Some(name.as_str()),
            _ => None,
        })
    };
    let mut wanted = HashSet::with_capacity(allowed.len());
    wanted.extend(references());
    while wanted.len() > SEARCHED_ALLOWED_REFERENCES {
        let Some(name) = declared.next() else {
            return references().find(|name| wanted.contains(name));
        };
        wanted.remove(name);
    }
    let mut last: Vec<&str> = wanted.into_iter().collect();
    while !last.is_empty() {
        let Some(name) = declared.next() else {
            return references().find(|name| last.contains(name));
        };
        if let Some(at) = last.iter().position(|reference| *reference == name) {
            last.swap_remove(at);
        }
    }
    None
}

/// The names a bare function reference of an allowed list can name: every
/// declared function and every function member of an inline `functions`
/// namespace.
fn bare_function_names<'a>(
    tools: impl Iterator<Item = (&'a ResponseTool, bool)>,
) -> impl Iterator<Item = &'a str> {
    tools
        .flat_map(|(tool, from_inline)| {
            let (function, members) = match tool {
                ResponseTool::Function(function) => {
                    (Some(function.function.name.as_str()), &[][..])
                }
                ResponseTool::Namespace(namespace)
                    if from_inline && namespace.name == "functions" =>
                {
                    (None, namespace.tools.as_slice())
                }
                _ => (None, &[][..]),
            };
            function
                .into_iter()
                .chain(members.iter().filter_map(|member| match member {
                    NamespaceTool::Function(function) => Some(function.function.name.as_str()),
                    NamespaceTool::Custom(_) => None,
                }))
        })
        .inspect(|_| {
            #[cfg(test)]
            count_declared_name_read();
        })
}

#[cfg(test)]
thread_local! {
    /// The declared names this thread read to check a tool choice, in this
    /// file and in `chat.rs`: the work a unit test counts, with the harness
    /// running each test on a thread of its own.
    static DECLARED_NAMES_READ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Counts one declared name read on this thread.
#[cfg(test)]
pub(crate) fn count_declared_name_read() {
    DECLARED_NAMES_READ.with(|count| count.set(count.get() + 1));
}

/// The declared names this thread read so far.
#[cfg(test)]
pub(crate) fn declared_names_read() -> u64 {
    DECLARED_NAMES_READ.with(std::cell::Cell::get)
}

/// Validates tool_choice requires tools and references exist
fn validate_tool_choice_with_tools(request: &ResponsesRequest) -> Result<(), ValidationError> {
    let Some(tool_choice) = &request.tool_choice else {
        return Ok(());
    };

    // `none` and `auto` name no tool, so they stand without tools; Codex sends `tools: []` with
    // `tool_choice: "auto"` when it compacts a conversation.
    if matches!(
        tool_choice,
        ResponsesToolChoice::Options(ToolChoiceOptions::None | ToolChoiceOptions::Auto)
    ) {
        return Ok(());
    }

    let declared_tools: Vec<_> = all_declared_tools(request).collect();
    if declared_tools.is_empty() {
        return Err(invalid(
            "tool_choice_requires_tools",
            "Invalid value for 'tool_choice': 'tool_choice' is only allowed when 'tools' are specified.",
        ));
    }
    let tools = || {
        declared_tools
            .iter()
            .map(|(tool, inline)| (tool.as_ref(), *inline))
    };

    match tool_choice {
        ResponsesToolChoice::Function(choice) => {
            if let Some(name) = tool_choice.function_name() {
                let found = tools().any(|(tool, from_inline)| {
                    match (tool, choice.namespace.as_deref()) {
                        (ResponseTool::Function(function), None) => function.function.name == name,
                        (ResponseTool::Namespace(namespace), None)
                            if from_inline && namespace.name == "functions" =>
                        {
                            namespace.tools.iter().any(|member| {
                                matches!(member, NamespaceTool::Function(function) if function.function.name == name)
                            })
                        }
                        (ResponseTool::Namespace(namespace), Some(selected_namespace)) => {
                            namespace.name == selected_namespace && namespace.tools.iter().any(|member| {
                                matches!(member, NamespaceTool::Function(function) if function.function.name == name)
                            })
                        }
                        _ => false,
                    }
                });
                if !found {
                    return Err(invalid(
                        "tool_choice_function_not_found",
                        format!(
                            "Invalid value for 'tool_choice': function '{name}' not found in 'tools'."
                        ),
                    ));
                }
            }
        }
        ResponsesToolChoice::AllowedTools {
            mode,
            tools: allowed_tools,
            ..
        } => {
            if mode != "auto" && mode != "required" {
                return Err(invalid(
                    "tool_choice_invalid_mode",
                    format!(
                        "Invalid value for 'tool_choice.mode': must be 'auto' or 'required', got '{mode}'."
                    ),
                ));
            }

            let undeclared = if allowed_tools.len() > SEARCHED_ALLOWED_REFERENCES {
                first_undeclared_function(allowed_tools, bare_function_names(tools()))
            } else {
                allowed_tools.iter().find_map(|tool_ref| {
                    let ToolReference::Function { name } = tool_ref else {
                        return None;
                    };
                    let found = tools().any(|(tool, from_inline)| match tool {
                        ResponseTool::Function(function) => {
                            #[cfg(test)]
                            count_declared_name_read();
                            function.function.name == *name
                        }
                        ResponseTool::Namespace(namespace) if from_inline && namespace.name == "functions" => {
                            namespace.tools.iter().any(|member| {
                                #[cfg(test)]
                                count_declared_name_read();
                                matches!(member, NamespaceTool::Function(function) if function.function.name == *name)
                            })
                        }
                        _ => false,
                    });
                    (!found).then_some(name.as_str())
                })
            };
            if let Some(name) = undeclared {
                return Err(invalid(
                    "tool_choice_tool_not_found",
                    format!(
                        "Invalid value for 'tool_choice.tools': tool '{name}' not found in 'tools'."
                    ),
                ));
            }
        }
        // Hosted, MCP, custom, `apply_patch` and `shell` choices are resolved at routing time.
        ResponsesToolChoice::Options(_)
        | ResponsesToolChoice::Types { .. }
        | ResponsesToolChoice::Mcp { .. }
        | ResponsesToolChoice::Custom { .. }
        | ResponsesToolChoice::ApplyPatch { .. }
        | ResponsesToolChoice::Shell { .. } => {}
    }

    Ok(())
}

/// Schema-level validation for cross-field dependencies
fn validate_responses_cross_parameters(request: &ResponsesRequest) -> Result<(), ValidationError> {
    validate_tool_choice_with_tools(request)?;

    // `top_logprobs` without `include: ["message.output_text.logprobs"]` is accepted as the public
    // API accepts it; the logprobs are simply not attached.

    if request.conversation.is_some() && request.previous_response_id.is_some() {
        return Err(invalid(
            "mutually_exclusive_parameters",
            "Mutually exclusive parameters. Ensure you are only providing one of: 'previous_response_id' or 'conversation'.",
        ));
    }

    // The public API's content rules hold for OpenAI's own models only; a self-hosted model passes
    // these shapes to the engine, whose grammar compiler decides.
    if needs_openai_structured_output_rules(request) && is_openai_vendor_model(&request.model) {
        validate_openai_structured_output_rules(request)?;
    }

    // `background: true` with `store: false` is valid, as in the public API: the response is kept
    // for its polling window, then nothing is retained.

    Ok(())
}

/// Whether `request` has a declared tool or a structured text format that
/// `validate_openai_structured_output_rules` inspects.
fn needs_openai_structured_output_rules(request: &ResponsesRequest) -> bool {
    matches!(
        request.text.as_ref().and_then(|t| t.format.as_ref()),
        Some(
            TextFormat::JsonSchema {
                strict: Some(true),
                ..
            } | TextFormat::JsonObject
        )
    ) || has_any_tool_source(request)
}

/// The public OpenAI API's structured-output rules: a strict function schema
/// (a top-level function's or a namespace member's) or a strict `json_schema`
/// text format pins `additionalProperties: false` on every object node, and a
/// `json_object` format needs the word "json" somewhere in the prompt
/// (instructions or input text).
#[inline(never)]
fn validate_openai_structured_output_rules(
    request: &ResponsesRequest,
) -> Result<(), ValidationError> {
    if has_any_tool_source(request) {
        for (tool, _) in all_declared_tools(request) {
            match tool.as_ref() {
                ResponseTool::Function(function_tool) => {
                    validate_strict_function_schema(&function_tool.function)?;
                }
                ResponseTool::Namespace(namespace) => {
                    for member in &namespace.tools {
                        if let NamespaceTool::Function(function_tool) = member {
                            validate_strict_function_schema(&function_tool.function)?;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    match request.text.as_ref().and_then(|t| t.format.as_ref()) {
        Some(TextFormat::JsonSchema {
            name,
            schema,
            strict: Some(true),
            ..
        }) => {
            if let Some(path) = strict_schema_missing_additional_properties(schema) {
                return Err(invalid(
                    "invalid_json_schema",
                    format!(
                        "Invalid schema for response_format '{name}': In context={path}, 'additionalProperties' is required to be supplied and to be false."
                    ),
                ));
            }
        }
        Some(TextFormat::JsonObject) if !request_mentions_json(request) => {
            return Err(invalid(
                "json_object_requires_json_in_input",
                "Response input messages must contain the word 'json' in some form to use 'text.format' of type 'json_object'.",
            ));
        }
        _ => {}
    }
    Ok(())
}

/// A strict function's schema pins `additionalProperties: false` on every
/// object node; a function that is not strict is not judged.
fn validate_strict_function_schema(function: &Function) -> Result<(), ValidationError> {
    if function.strict != Some(true) {
        return Ok(());
    }
    let Some(path) = strict_schema_missing_additional_properties(function.parameters_schema())
    else {
        return Ok(());
    };
    Err(invalid(
        "invalid_function_parameters",
        format!(
            "Invalid schema for function '{}': In context={path}, 'additionalProperties' is required to be supplied and to be false.",
            function.name
        ),
    ))
}

/// Whether the instructions or any input text mention "json" (case-insensitive).
fn request_mentions_json(request: &ResponsesRequest) -> bool {
    let mentions = |text: &str| text.to_ascii_lowercase().contains("json");
    if request.instructions.as_deref().is_some_and(mentions) {
        return true;
    }
    match &request.input {
        ResponseInput::Text(text) => mentions(text),
        ResponseInput::Items(items) => items.iter().any(|item| {
            match item {
            ResponseInputOutputItem::Message { content, .. } => content.iter().any(|part| {
                matches!(part, ResponseContentPart::InputText { text } if mentions(text))
            }),
            ResponseInputOutputItem::SimpleInputMessage { content, .. } => match content {
                StringOrContentParts::String(text) => mentions(text),
                StringOrContentParts::Array(parts) => parts.iter().any(|part| {
                    matches!(part, ResponseContentPart::InputText { text } if mentions(text))
                }),
            },
            ResponseInputOutputItem::AgentMessage { content, .. } => content.iter().any(|part| {
                matches!(part, AgentMessageContentPart::InputText { text } if mentions(text))
            }),
            _ => false,
        }
        }),
    }
}

/// The public API's metadata limits: 16 pairs, 64-character keys, 512-character string values.
const MAX_METADATA_PAIRS: usize = 16;
const MAX_METADATA_KEY_CHARS: usize = 64;
const MAX_METADATA_VALUE_CHARS: usize = 512;

/// The request's `metadata` under the public API's bounds (the field's custom
/// rule; see [`validate_metadata_pairs`]).
fn validate_metadata(metadata: &HashMap<String, Value>) -> Result<(), ValidationError> {
    validate_metadata_pairs(metadata.iter())
}

/// The public API's bound on the number of `metadata` pairs (16) for a count
/// read on its own (a stored object once a patch is merged into it):
/// `object_above_max_properties` above it.
pub fn validate_metadata_pair_count(count: usize) -> Result<(), ValidationError> {
    if count > MAX_METADATA_PAIRS {
        return Err(invalid(
            "object_above_max_properties",
            format!(
                "Invalid 'metadata': too many properties. The object has {count} properties, but the maximum is {MAX_METADATA_PAIRS}."
            ),
        ));
    }
    Ok(())
}

/// The public API's bounds on a `metadata` object, for any map of its pairs:
/// at most 16 pairs (`object_above_max_properties`), keys of at most 64
/// characters and string values of at most 512 (`string_above_max_length`),
/// and every value a string (`invalid_type`). The Responses request validates
/// its `metadata` with this rule; a route that reads a metadata object of its
/// own (the gateway's Conversations routes) validates it the same way.
pub fn validate_metadata_pairs<'a>(
    pairs: impl ExactSizeIterator<Item = (&'a String, &'a Value)>,
) -> Result<(), ValidationError> {
    validate_metadata_pair_count(pairs.len())?;
    for (key, value) in pairs {
        if key.chars().count() > MAX_METADATA_KEY_CHARS {
            return Err(invalid(
                "string_above_max_length",
                format!(
                    "Invalid 'metadata': a key is too long. Expected a key with a maximum length of {MAX_METADATA_KEY_CHARS}, but got one of {} characters instead.",
                    key.chars().count()
                ),
            ));
        }
        let Value::String(text) = value else {
            return Err(invalid(
                "invalid_type",
                format!(
                    "Invalid type for 'metadata.{key}': expected a string, but got {} instead.",
                    json_type_name(value)
                ),
            ));
        };
        if text.chars().count() > MAX_METADATA_VALUE_CHARS {
            return Err(invalid(
                "string_above_max_length",
                format!(
                    "Invalid 'metadata.{key}': string too long. Expected a string with maximum length {MAX_METADATA_VALUE_CHARS}, but got a string with length {} instead.",
                    text.chars().count()
                ),
            ));
        }
    }
    Ok(())
}

#[inline]
fn is_valid_input_message_role(role: &str) -> bool {
    let bytes = role.as_bytes();
    match bytes.len() {
        4 => bytes == b"user",
        9 => bytes == b"assistant" || bytes == b"developer",
        6 => bytes == b"system",
        _ => false,
    }
}

#[cold]
#[inline(never)]
fn invalid_input_message_role(role: &str) -> ValidationError {
    invalid(
        "invalid_value",
        format!(
            "Invalid value: '{role}'. Supported values are: 'assistant', 'system', 'developer', and 'user'."
        ),
    )
}

/// An input message's `role` under the public API's set (`assistant`,
/// `system`, `developer`, `user`; `invalid_value` otherwise). The Responses
/// request validates its message items with this rule; a route that stores
/// message items of its own (the gateway's Conversations routes) validates
/// them the same way.
#[inline]
pub fn validate_input_message_role(role: &str) -> Result<(), ValidationError> {
    if is_valid_input_message_role(role) {
        return Ok(());
    }
    Err(invalid_input_message_role(role))
}

#[cold]
#[inline(never)]
fn empty_input_text_error() -> ValidationError {
    invalid("input_text_empty", "Input text cannot be empty")
}

#[cold]
#[inline(never)]
fn empty_input_items_error() -> ValidationError {
    invalid("input_items_empty", "Input items cannot be empty")
}

fn validate_response_input_items(items: &[ResponseInputOutputItem]) -> Result<(), ValidationError> {
    if items.is_empty() {
        return Err(empty_input_items_error());
    }
    let mut iter = items.iter();
    while let Some(item) = iter.next() {
        if !is_valid_input_item(item) {
            let start_idx = items.len() - iter.len() - 1;
            return validate_input_items_slow(items, start_idx);
        }
    }
    Ok(())
}

/// Validates response input is not empty and has valid content
#[inline]
fn validate_response_input(input: &ResponseInput) -> Result<(), ValidationError> {
    match input {
        ResponseInput::Text(text) => {
            if text.is_empty() {
                return Err(empty_input_text_error());
            }
            Ok(())
        }
        ResponseInput::Items(items) => validate_response_input_items(items),
    }
}

#[inline]
fn is_valid_input_item(item: &ResponseInputOutputItem) -> bool {
    match item {
        ResponseInputOutputItem::SimpleInputMessage { content, role, .. } => {
            is_valid_input_message_role(role)
                && match content {
                    StringOrContentParts::String(s) => !s.is_empty(),
                    StringOrContentParts::Array(parts) => !parts.is_empty(),
                }
        }
        ResponseInputOutputItem::Message { content, role, .. } => {
            is_valid_input_message_role(role) && !content.is_empty()
        }
        ResponseInputOutputItem::AgentMessage { content, .. } => !content.is_empty(),
        ResponseInputOutputItem::CustomToolCallOutput { output, .. } => match output {
            CustomToolCallOutputContent::Text(s) => !s.is_empty(),
            CustomToolCallOutputContent::Parts(parts) => !parts.is_empty(),
        },
        ResponseInputOutputItem::AdditionalTools { .. } => false,
        ResponseInputOutputItem::Reasoning { .. }
        | ResponseInputOutputItem::FunctionCallOutput { .. }
        | ResponseInputOutputItem::FunctionToolCall { .. }
        | ResponseInputOutputItem::McpApprovalRequest { .. }
        | ResponseInputOutputItem::McpApprovalResponse { .. }
        | ResponseInputOutputItem::ImageGenerationCall { .. }
        | ResponseInputOutputItem::Compaction { .. }
        | ResponseInputOutputItem::ComputerCall { .. }
        | ResponseInputOutputItem::ComputerCallOutput { .. }
        | ResponseInputOutputItem::CustomToolCall { .. }
        | ResponseInputOutputItem::ShellCall { .. }
        | ResponseInputOutputItem::ShellCallOutput { .. }
        | ResponseInputOutputItem::ItemReference { .. }
        | ResponseInputOutputItem::ApplyPatchCall { .. }
        | ResponseInputOutputItem::ApplyPatchCallOutput { .. }
        | ResponseInputOutputItem::LocalShellCall { .. }
        | ResponseInputOutputItem::LocalShellCallOutput { .. }
        | ResponseInputOutputItem::McpCall { .. }
        | ResponseInputOutputItem::McpListTools { .. }
        | ResponseInputOutputItem::ToolSearchCall { .. }
        | ResponseInputOutputItem::ToolSearchOutput { .. }
        | ResponseInputOutputItem::WebSearchCall { .. }
        | ResponseInputOutputItem::Program { .. }
        | ResponseInputOutputItem::ProgramOutput { .. } => true,
    }
}

/// Validates input items on the slow path (`AdditionalTools` and refusals)
#[inline(never)]
fn validate_input_items_slow(
    items: &[ResponseInputOutputItem],
    start_idx: usize,
) -> Result<(), ValidationError> {
    for (offset, item) in items
        .get(start_idx..)
        .unwrap_or_default()
        .iter()
        .enumerate()
    {
        let item_idx = start_idx + offset;
        match item {
            ResponseInputOutputItem::AdditionalTools { role, tools, .. } => {
                if let Some(role) = role {
                    validate_input_message_role(role)?;
                }
                validate_response_tools_with_prefix(tools, ToolsPrefix::InputItem(item_idx))?;
            }
            ResponseInputOutputItem::AgentMessage { content, .. } => {
                if content.is_empty() {
                    return Err(invalid(
                        "message_content_empty",
                        "Agent message content cannot be empty",
                    ));
                }
            }
            ResponseInputOutputItem::Message { content, role, .. } => {
                validate_input_message_role(role)?;
                if content.is_empty() {
                    return Err(invalid(
                        "message_content_empty",
                        "Message content cannot be empty",
                    ));
                }
            }
            ResponseInputOutputItem::SimpleInputMessage { content, role, .. } => {
                validate_input_message_role(role)?;
                match content {
                    StringOrContentParts::String(s) if s.is_empty() => {
                        return Err(invalid(
                            "message_content_empty",
                            "Message content cannot be empty",
                        ));
                    }
                    StringOrContentParts::Array(parts) if parts.is_empty() => {
                        return Err(invalid(
                            "message_content_empty",
                            "Message content parts cannot be empty",
                        ));
                    }
                    _ => {}
                }
            }
            ResponseInputOutputItem::CustomToolCallOutput { output, .. } => match output {
                CustomToolCallOutputContent::Text(s) if s.is_empty() => {
                    return Err(invalid(
                        "custom_tool_call_output_empty",
                        "Custom tool call output cannot be empty",
                    ));
                }
                CustomToolCallOutputContent::Parts(parts) if parts.is_empty() => {
                    return Err(invalid(
                        "custom_tool_call_output_empty",
                        "Custom tool call output parts cannot be empty",
                    ));
                }
                _ => {}
            },
            _ => {}
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum ToolsPrefix<'a> {
    Str(&'a str),
    InputItem(usize),
}

impl std::fmt::Display for ToolsPrefix<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        match *self {
            Self::Str(prefix) => formatter.write_str(prefix),
            Self::InputItem(item_idx) => write!(formatter, "input[{item_idx}].tools"),
        }
    }
}

/// A function's place in a tool array (`tools` or `input[i].tools`) as a
/// refusal names it: a direct function's index, or its namespace's index and
/// its own inside the namespace. It is written only into a refusal, so a
/// function that passes formats no place.
#[derive(Clone, Copy)]
enum FunctionPlace<'a> {
    Tool(ToolsPrefix<'a>, usize),
    Member(ToolsPrefix<'a>, usize, usize),
}

impl std::fmt::Display for FunctionPlace<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        match *self {
            Self::Tool(prefix, tool) => write!(formatter, "{prefix}[{tool}]"),
            Self::Member(prefix, namespace, member) => {
                write!(formatter, "{prefix}[{namespace}].tools[{member}]")
            }
        }
    }
}

/// The public API's function-tool keys ([`FunctionTool::TOOL_KEYS`]) are kept
/// untyped in the function's `extra`, so their shapes are checked here, as the
/// custom tool's typed fields check theirs: `async` and `defer_loading` a
/// boolean, `allowed_callers` an array of strings, `output_schema` an object,
/// each of them also `null`.
#[inline]
fn validate_function_tool_keys(
    function: &Function,
    at: FunctionPlace<'_>,
) -> Result<(), ValidationError> {
    if function.extra.is_empty() {
        return Ok(());
    }
    validate_function_tool_keys_non_empty(function, at)
}

#[inline(never)]
fn validate_function_tool_keys_non_empty(
    function: &Function,
    at: FunctionPlace<'_>,
) -> Result<(), ValidationError> {
    for key in FunctionTool::TOOL_KEYS {
        let Some(value) = function.extra.get(*key) else {
            continue;
        };
        let (expected, got) = match *key {
            "async" | "defer_loading" if !(value.is_boolean() || value.is_null()) => {
                ("a boolean", json_type_name(value))
            }
            "allowed_callers" => match value {
                Value::Null => continue,
                Value::Array(callers) => match callers.iter().find(|caller| !caller.is_string()) {
                    Some(caller) => ("an array of strings", json_type_name(caller)),
                    None => continue,
                },
                _ => ("an array of strings", json_type_name(value)),
            },
            "output_schema" if !(value.is_object() || value.is_null()) => {
                ("an object", json_type_name(value))
            }
            _ => continue,
        };
        return Err(invalid(
            "invalid_type",
            format!("Invalid type for '{at}.{key}': expected {expected}, but got {got} instead."),
        ));
    }
    Ok(())
}

/// A function's `parameters` are a JSON Schema object, a top-level function's
/// and a namespace member's alike: the model is handed either as a function of
/// its own.
#[inline]
fn validate_function_parameters(
    function: &Function,
    at: FunctionPlace<'_>,
) -> Result<(), ValidationError> {
    let schema = function.parameters_schema();
    if schema.is_object() {
        return Ok(());
    }
    Err(invalid_function_parameters_error(at, schema))
}

#[cold]
#[inline(never)]
fn invalid_function_parameters_error(at: FunctionPlace<'_>, schema: &Value) -> ValidationError {
    invalid(
        "invalid_type",
        format!(
            "Invalid type for '{at}.parameters': expected an object, but got {} instead.",
            json_type_name(schema)
        ),
    )
}

/// Validates ResponseTool structure based on tool type
fn validate_response_tools(tools: &[ResponseTool]) -> Result<(), ValidationError> {
    validate_response_tools_with_prefix(tools, ToolsPrefix::Str("tools"))
}

/// Validates a ResponseTool array, naming any refusal under `prefix`
/// (`"tools"` for top-level declarations or `"input[i].tools"` for inline
/// and discovered tools).
pub fn validate_response_tools_at(
    tools: &[ResponseTool],
    prefix: &str,
) -> Result<(), ValidationError> {
    validate_response_tools_with_prefix(tools, ToolsPrefix::Str(prefix))
}

fn validate_response_tools_with_prefix(
    tools: &[ResponseTool],
    prefix: ToolsPrefix<'_>,
) -> Result<(), ValidationError> {
    let mut seen_mcp_labels: HashSet<String> = HashSet::new();

    for (idx, tool) in tools.iter().enumerate() {
        match tool {
            ResponseTool::Function(function_tool) => {
                let function = &function_tool.function;
                if function.name.is_empty() {
                    return Err(empty_tool_name(&format!("{prefix}[{idx}].name")));
                }
                let at = FunctionPlace::Tool(prefix, idx);
                validate_function_parameters(function, at)?;
                validate_function_tool_keys(function, at)?;
            }
            ResponseTool::Custom(custom) => {
                if custom.name.is_empty() {
                    return Err(empty_tool_name(&format!("{prefix}[{idx}].name")));
                }
            }
            ResponseTool::Namespace(namespace) => {
                if namespace.name.is_empty() {
                    return Err(empty_tool_name(&format!("{prefix}[{idx}].name")));
                }
                for (member_idx, member) in namespace.tools.iter().enumerate() {
                    let name = match member {
                        NamespaceTool::Function(function_tool) => &function_tool.function.name,
                        NamespaceTool::Custom(custom) => &custom.name,
                    };
                    if name.is_empty() {
                        return Err(empty_tool_name(&format!(
                            "{prefix}[{idx}].tools[{member_idx}].name"
                        )));
                    }
                    if let NamespaceTool::Function(function_tool) = member {
                        let at = FunctionPlace::Member(prefix, idx, member_idx);
                        validate_function_parameters(&function_tool.function, at)?;
                        validate_function_tool_keys(&function_tool.function, at)?;
                    }
                }
            }
            // The hosted local_shell tool is not served by the gateway, and the
            // public API no longer accepts it either.
            ResponseTool::LocalShell => {
                return Err(invalid(
                    "tool_not_supported",
                    format!("Invalid '{prefix}[{idx}]': the local_shell tool is not supported."),
                ));
            }
            _ => {}
        }
        if let ResponseTool::Mcp(mcp) = tool {
            let raw_label = mcp.server_label.as_str();
            if raw_label.is_empty() {
                return Err(invalid(
                    "missing_required_parameter",
                    format!("Missing required parameter: '{prefix}[{idx}].server_label'."),
                ));
            }

            let valid = raw_label.starts_with(|c: char| c.is_ascii_alphabetic())
                && raw_label
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
            if !valid {
                return Err(invalid(
                    "invalid_server_label",
                    format!(
                        "Invalid input {raw_label}: 'server_label' must start with a letter and consist of only letters, digits, '-' and '_'"
                    ),
                ));
            }

            let normalized = raw_label.to_lowercase();
            if !seen_mcp_labels.insert(normalized) {
                return Err(invalid(
                    "mcp_tool_duplicate_server_label",
                    format!(
                        "Duplicate MCP server_label '{raw_label}' found in '{prefix}' parameter."
                    ),
                ));
            }

            if mcp.server_url.is_some() && mcp.connector_id.is_some() {
                return Err(invalid(
                    "mcp_tool_conflicting_targets",
                    format!(
                        "MCP tool with server_label '{raw_label}' sets both 'server_url' and 'connector_id'; exactly one is required."
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Validates text format configuration (JSON schema name non-empty, schema an object)
fn validate_text_format(text: &TextConfig) -> Result<(), ValidationError> {
    if let Some(TextFormat::JsonSchema { name, schema, .. }) = &text.format {
        validate_json_schema_shape(name, schema)?;
    }
    Ok(())
}

/// Normalize a SimpleInputMessage to a proper Message item
///
/// This helper converts SimpleInputMessage (which can have flexible content)
/// into a fully-structured Message item with a generated ID, role, and content array.
///
/// SimpleInputMessage items are converted to Message items with IDs generated using
/// the centralized ID generation pattern with "msg_" prefix for consistency.
///
/// # Arguments
/// * `item` - The input item to normalize, taken by value: a SimpleInputMessage
///   gives its content and role to the Message built from it, every other item
///   comes back as it came, moved and not copied
///
/// # Returns
/// A normalized ResponseInputOutputItem (either Message if converted, or original if not SimpleInputMessage)
pub fn normalize_input_item(item: ResponseInputOutputItem) -> ResponseInputOutputItem {
    match item {
        ResponseInputOutputItem::SimpleInputMessage {
            content,
            role,
            phase,
            ..
        } => {
            let content_vec = match content {
                StringOrContentParts::String(s) => {
                    vec![ResponseContentPart::InputText { text: s }]
                }
                StringOrContentParts::Array(parts) => parts,
            };

            ResponseInputOutputItem::Message {
                id: generate_id("msg"),
                role,
                content: content_vec,
                status: Some("completed".to_string()),
                phase,
            }
        }
        other => other,
    }
}

/// `items` without the tool outputs whose call is not among them. The newest
/// items of a long conversation can begin between a call and its output, and
/// an output of a call the model never made is no history an engine-side
/// builder renders (one refuses it, a chat template sees a tool result nothing
/// asked for). Every other item keeps its place.
///
/// The test borrows the call ids, and a history with nothing to remove comes
/// back as the vector it came in: no id is copied, and the mask of what stays
/// is built only where an output goes.
pub fn without_outputs_of_missing_calls(
    items: Vec<ResponseInputOutputItem>,
) -> Vec<ResponseInputOutputItem> {
    if !items.iter().any(|item| tool_output_call_id(item).is_some()) {
        return items;
    }
    let calls: HashSet<&str> = items.iter().filter_map(tool_call_id).collect();
    let stays = |item: &ResponseInputOutputItem| {
        tool_output_call_id(item).is_none_or(|call_id| calls.contains(call_id))
    };
    if items.iter().all(&stays) {
        return items;
    }
    let mask: Vec<bool> = items.iter().map(stays).collect();
    items
        .into_iter()
        .zip(mask)
        .filter_map(|(item, stays)| stays.then_some(item))
        .collect()
}

/// `items` without the tool calls that only an output among `skipped`
/// answers, items of the same history that are not replayed: a call replays
/// only with its output, as an output only with its call. A call with its
/// output among `items` stays, whatever `skipped` holds for it, and so does
/// a call that no output answers: the request may bring its output.
pub fn without_calls_answered_by(
    items: Vec<ResponseInputOutputItem>,
    skipped: &[ResponseInputOutputItem],
) -> Vec<ResponseInputOutputItem> {
    let unreplayed: HashSet<&str> = skipped.iter().filter_map(tool_output_call_id).collect();
    if unreplayed.is_empty() {
        return items;
    }
    let answered: HashSet<&str> = items.iter().filter_map(tool_output_call_id).collect();
    let stays: Vec<bool> = items
        .iter()
        .map(|item| {
            is_answered_call(item, &answered)
                || tool_call_id(item).is_none_or(|call_id| !unreplayed.contains(call_id))
        })
        .collect();
    items
        .into_iter()
        .zip(stays)
        .filter_map(|(item, stays)| stays.then_some(item))
        .collect()
}

/// `items` from their first turn boundary on: the first message the client
/// sent (a user, developer or system message), or, when no client message is
/// among them (one long turn of the model's calls), the first tool call with
/// its output (one an output among them answers, one that carries its
/// output, a hosted call with its output or its failure), with the reasoning
/// right before that call. The newest items of a long conversation can begin
/// inside a turn, with the tail of a turn whose request is not among them:
/// the answer to a question the model does not see, the output of a call it
/// did not make. What is before the first boundary is left out, a call with
/// its output before the client's first message included (it is the tail of
/// the turn the cut split, and a strict chat template reads a conversation
/// that opens with the client); items with no boundary come back as they are.
pub fn from_turn_boundary(items: Vec<ResponseInputOutputItem>) -> Vec<ResponseInputOutputItem> {
    let boundary = items.iter().position(is_client_message).or_else(|| {
        let answered: HashSet<&str> = items.iter().filter_map(tool_output_call_id).collect();
        items
            .iter()
            .position(|item| is_answered_call(item, &answered))
    });
    let Some(boundary) = boundary else {
        return items;
    };
    let mut start = boundary;
    if !is_client_message(&items[boundary]) {
        // the reasoning that led to the call is the call's
        while start > 0 && matches!(items[start - 1], ResponseInputOutputItem::Reasoning { .. }) {
            start -= 1;
        }
    }
    if start == 0 {
        return items;
    }
    let mut prefix = items;
    let tail = prefix.split_off(start);
    let mut kept: Vec<_> = prefix
        .into_iter()
        .filter(|item| matches!(item, ResponseInputOutputItem::AdditionalTools { .. }))
        .collect();
    if kept.is_empty() {
        return tail;
    }
    kept.extend(tail);
    kept
}

/// Whether `item` is a message the client sent (a user, developer or system
/// message): the start of a turn.
fn is_client_message(item: &ResponseInputOutputItem) -> bool {
    match item {
        ResponseInputOutputItem::Message { role, .. }
        | ResponseInputOutputItem::SimpleInputMessage { role, .. } => role.as_str() != "assistant",
        ResponseInputOutputItem::AgentMessage { .. } => true,
        _ => false,
    }
}

/// Whether `item` is a tool call with its output: a call an output among the
/// items answers (`answered` holds their call ids), a call that carries its
/// output, or a hosted call whose output, or whose failure, is in the item
/// (one still in progress is a call without its output).
fn is_answered_call(item: &ResponseInputOutputItem, answered: &HashSet<&str>) -> bool {
    match item {
        ResponseInputOutputItem::FunctionToolCall {
            output: Some(_), ..
        } => true,
        ResponseInputOutputItem::McpCall {
            output,
            error,
            status,
            ..
        } => output.is_some() || error.is_some() || status.as_deref() == Some("failed"),
        _ => tool_call_id(item).is_some_and(|call_id| answered.contains(call_id)),
    }
}

/// The call id of a tool call the model made that a separate output item
/// answers.
fn tool_call_id(item: &ResponseInputOutputItem) -> Option<&str> {
    match item {
        ResponseInputOutputItem::FunctionToolCall { call_id, .. }
        | ResponseInputOutputItem::CustomToolCall { call_id, .. }
        | ResponseInputOutputItem::ComputerCall { call_id, .. }
        | ResponseInputOutputItem::ShellCall { call_id, .. }
        | ResponseInputOutputItem::ApplyPatchCall { call_id, .. }
        | ResponseInputOutputItem::Program { call_id, .. } => Some(call_id),
        ResponseInputOutputItem::LocalShellCall { id, call_id, .. } => {
            call_id.as_deref().or(id.as_deref())
        }
        ResponseInputOutputItem::ToolSearchCall { call_id, .. } => call_id.as_deref(),
        _ => None,
    }
}

/// The call id a tool output item answers (a local shell output names its
/// call's id as `id`).
fn tool_output_call_id(item: &ResponseInputOutputItem) -> Option<&str> {
    match item {
        ResponseInputOutputItem::FunctionCallOutput { call_id, .. }
        | ResponseInputOutputItem::ToolSearchOutput { call_id, .. } => call_id.as_deref(),
        ResponseInputOutputItem::CustomToolCallOutput { call_id, .. }
        | ResponseInputOutputItem::ComputerCallOutput { call_id, .. }
        | ResponseInputOutputItem::ShellCallOutput { call_id, .. }
        | ResponseInputOutputItem::ApplyPatchCallOutput { call_id, .. }
        | ResponseInputOutputItem::ProgramOutput { call_id, .. } => Some(call_id),
        ResponseInputOutputItem::LocalShellCallOutput { id, .. } => Some(id),
        _ => None,
    }
}

/// A fresh id: `prefix`, an underscore and 50 lowercase hex digits (25 random
/// bytes), written into one string sized for the whole id.
pub fn generate_id(prefix: &str) -> String {
    use rand::Rng;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut rng = rand::rng();
    let mut bytes = [0u8; 25];
    rng.fill_bytes(&mut bytes);
    let mut id = String::with_capacity(prefix.len() + 1 + 2 * bytes.len());
    id.push_str(prefix);
    id.push('_');
    for byte in bytes {
        id.push(char::from(HEX[usize::from(byte >> 4)]));
        id.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    id
}

/// `Response.conversation` on the wire. The public API writes the linked
/// conversation as an object, `{"id": "conv_..."}` (`ResponseConversation`);
/// the field keeps the id alone. This module writes that object and reads it,
/// or a bare id, the shape the crate wrote before, which stored responses
/// keep.
mod response_conversation {
    use serde::{Deserialize, Deserializer, Serialize};

    use crate::common::ConversationRef;

    /// The object the public API writes.
    #[derive(Serialize)]
    pub(super) struct ResponseConversation<'a> {
        /// The id of the conversation the response is linked to.
        pub(super) id: &'a str,
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<String>, D::Error> {
        Ok(
            Option::<ConversationRef>::deserialize(deserializer)?.map(
                |reference| match reference {
                    ConversationRef::Id(id) | ConversationRef::Object { id } => id,
                },
            ),
        )
    }
}

/// The Response object of `POST /v1/responses`.
///
/// The public API returns every field of this object on every response
/// (`null` when a request parameter was not set), and the public schema marks
/// `error`, `instructions`, `top_p`, `incomplete_details`, `temperature`,
/// `tool_choice` and `tools` required; the `serialize_always` fields below
/// therefore stay on the wire as `null` instead of being skipped. Only
/// `conversation` is omitted when the response is not linked to one, as the
/// public API does.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[non_exhaustive]
pub struct ResponsesResponse {
    /// Response ID
    pub id: String,

    /// Object type
    #[serde(default = "default_object_type")]
    pub object: String,

    /// Creation timestamp (unix seconds)
    pub created_at: i64,

    /// Completion timestamp (unix seconds). `None` until the response reaches
    /// a terminal state (`completed`, `incomplete`, `failed`, `cancelled`).
    #[serde(default)]
    #[serialize_always]
    pub completed_at: Option<i64>,

    /// Whether the response was created in background mode.
    #[serde(default)]
    #[serialize_always]
    pub background: Option<bool>,

    /// Conversation this response is linked to, if any, by its id. Written
    /// as the public API writes it, `{"id": ...}`; a bare id, as the crate
    /// wrote it before, still reads. The schema takes both shapes, as the
    /// reader does: a response stored before the object was written is
    /// served back with the bare id, and a client generated from the schema
    /// reads it too.
    #[serde(default, deserialize_with = "response_conversation::deserialize")]
    #[schemars(with = "Option<ConversationRef>")]
    pub conversation: Option<String>,

    /// Response status
    pub status: ResponseStatus,

    /// Error information if status is failed
    #[serialize_always]
    pub error: Option<Value>,

    /// Incomplete details if the response was truncated (`incomplete` status).
    #[serialize_always]
    pub incomplete_details: Option<IncompleteDetails>,

    /// System instructions used
    #[serialize_always]
    pub instructions: Option<String>,

    /// Max output tokens setting
    #[serialize_always]
    pub max_output_tokens: Option<u32>,

    /// Maximum number of built-in tool calls allowed for the response.
    #[serde(default)]
    #[serialize_always]
    pub max_tool_calls: Option<u32>,

    /// Model name
    pub model: String,

    /// Output items
    #[serde(default)]
    pub output: Vec<ResponseOutputItem>,

    /// Whether parallel tool calls are enabled
    #[serde(default = "default_true")]
    pub parallel_tool_calls: bool,

    /// Previous response ID if this is a continuation
    #[serialize_always]
    pub previous_response_id: Option<String>,

    /// Prompt cache key the request carried.
    #[serde(default)]
    #[serialize_always]
    pub prompt_cache_key: Option<String>,

    /// Prompt cache retention the request carried.
    #[serde(default)]
    #[serialize_always]
    pub prompt_cache_retention: Option<PromptCacheRetention>,

    /// Reasoning information
    #[serialize_always]
    pub reasoning: Option<ReasoningInfo>,

    /// Service tier the response was processed with.
    #[serde(default)]
    #[serialize_always]
    pub service_tier: Option<ServiceTier>,

    /// Whether the response is stored
    #[serde(default = "default_true")]
    pub store: bool,

    /// Temperature setting used
    #[serialize_always]
    pub temperature: Option<f32>,

    /// Text format settings
    #[serialize_always]
    pub text: Option<TextConfig>,

    /// Tool choice setting, echoed as the request sent it: a bare string
    /// (`"auto"`, `"none"`, `"required"`) or the object form (`{"type":
    /// "function", "name": ...}`, `{"type": "allowed_tools", ...}`, a hosted
    /// tool type), as the public API returns it.
    #[serde(default)]
    pub tool_choice: ResponsesToolChoice,

    /// Available tools
    #[serde(default)]
    pub tools: Vec<ResponseTool>,

    /// Number of top logprobs requested (0 when none).
    #[serde(default)]
    #[serialize_always]
    pub top_logprobs: Option<u32>,

    /// Top-p setting used
    #[serialize_always]
    pub top_p: Option<f32>,

    /// Truncation strategy used
    #[serialize_always]
    pub truncation: Option<String>,

    /// Usage information
    #[serialize_always]
    pub usage: Option<ResponsesUsage>,

    /// User identifier
    #[serialize_always]
    pub user: Option<String>,

    /// Safety identifier for content moderation
    #[serialize_always]
    pub safety_identifier: Option<String>,

    /// Frequency penalty used (0.0 when the request set none).
    #[serde(default)]
    #[serialize_always]
    pub frequency_penalty: Option<f32>,

    /// Presence penalty used (0.0 when the request set none).
    #[serde(default)]
    #[serialize_always]
    pub presence_penalty: Option<f32>,

    /// Additional metadata. An upstream may write `null`, as the public API's
    /// `Metadata` allows, which reads as the empty map.
    #[serde(default, deserialize_with = "deserialize_null_as_empty_map")]
    pub metadata: HashMap<String, Value>,
}

fn default_object_type() -> String {
    "response".to_string()
}

impl ResponsesResponse {
    /// Create a builder for constructing a ResponsesResponse
    pub fn builder(id: impl Into<String>, model: impl Into<String>) -> ResponsesResponseBuilder {
        ResponsesResponseBuilder::new(id, model)
    }

    /// Check if the response is complete
    pub fn is_complete(&self) -> bool {
        matches!(self.status, ResponseStatus::Completed)
    }

    /// Check if the response is in progress
    pub fn is_in_progress(&self) -> bool {
        matches!(self.status, ResponseStatus::InProgress)
    }

    /// Check if the response failed
    pub fn is_failed(&self) -> bool {
        matches!(self.status, ResponseStatus::Failed)
    }

    /// Check if the response terminated as incomplete (max_output_tokens / content_filter)
    pub fn is_incomplete(&self) -> bool {
        matches!(self.status, ResponseStatus::Incomplete)
    }
}

// Direct `Serialize` impls for Responses wire types: per-slot wrappers inline hot
// fields without changing wire JSON, empty containers skip iterator setup, and
// cold variants stay out-of-line.
mod response_ser {
    use serde::{
        ser::{SerializeMap, SerializeSeq, SerializeStruct},
        Serialize, Serializer,
    };

    use super::*;

    #[cold]
    #[inline(never)]
    fn ser_cold<T: Serialize, S: Serializer>(v: &T, s: S) -> Result<S::Ok, S::Error> {
        v.serialize(s)
    }

    #[cold]
    #[inline(never)]
    fn ser_cold_some<T: Serialize, S: Serializer>(v: &T, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_some(v)
    }

    #[inline(never)]
    fn ser_oob<T: Serialize + ?Sized, S: Serializer>(v: &T, s: S) -> Result<S::Ok, S::Error> {
        v.serialize(s)
    }

    struct FSlot<const S: u8, T>(T);
    impl<const S: u8, T: Serialize> Serialize for FSlot<S, T> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            self.0.serialize(s)
        }
    }

    struct FOptRef<'a, const S: u8, T>(&'a Option<T>);
    impl<const S: u8, T: Serialize> Serialize for FOptRef<'_, S, T> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            match self.0 {
                Some(v) => s.serialize_some(v),
                None => s.serialize_none(),
            }
        }
    }

    struct FOptVal<const S: u8, T>(Option<T>);
    impl<const S: u8, T: Serialize> Serialize for FOptVal<S, T> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            match &self.0 {
                Some(v) => s.serialize_some(v),
                None => s.serialize_none(),
            }
        }
    }

    struct FOptCold<'a, const S: u8, T>(&'a Option<T>);
    impl<const S: u8, T: Serialize> Serialize for FOptCold<'_, S, T> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            match self.0 {
                Some(v) => ser_cold_some(v, s),
                None => s.serialize_none(),
            }
        }
    }

    struct Slot<const S: u8, const COLD: bool, T>(T);
    impl<const S: u8, const COLD: bool, T: Serialize> Serialize for Slot<S, COLD, T> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            if COLD {
                ser_cold(&self.0, s)
            } else {
                self.0.serialize(s)
            }
        }
    }

    struct Slice<'a, const S: u8, const OOB: bool, T>(&'a [T]);
    impl<const S: u8, const OOB: bool, T: Serialize> Serialize for Slice<'_, S, OOB, T> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            if self.0.is_empty() {
                s.serialize_seq(Some(0))?.end()
            } else if OOB {
                ser_oob(self.0, s)
            } else {
                let mut seq = s.serialize_seq(Some(self.0.len()))?;
                for item in self.0 {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
        }
    }

    struct EmptySeq<const S: u8>;
    impl<const S: u8> Serialize for EmptySeq<S> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            s.serialize_seq(Some(0))?.end()
        }
    }

    struct MapSlice<'a, const S: u8, T, W>(&'a [T], fn(&'a T) -> W);
    impl<'a, const S: u8, T, W: Serialize> Serialize for MapSlice<'a, S, T, W> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            if self.0.is_empty() {
                s.serialize_seq(Some(0))?.end()
            } else {
                let mut seq = s.serialize_seq(Some(self.0.len()))?;
                for item in self.0 {
                    seq.serialize_element(&(self.1)(item))?;
                }
                seq.end()
            }
        }
    }

    struct SingleSeq<const S: u8, T>(T);
    impl<const S: u8, T: Serialize> Serialize for SingleSeq<S, T> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            let mut seq = s.serialize_seq(Some(1))?;
            seq.serialize_element(&self.0)?;
            seq.end()
        }
    }

    struct Meta<'a>(&'a HashMap<String, Value>);
    impl Serialize for Meta<'_> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            if self.0.is_empty() {
                s.serialize_map(Some(0))?.end()
            } else {
                ser_oob(self.0, s)
            }
        }
    }

    struct SerToolChoice<'a>(&'a ResponsesToolChoice);
    impl Serialize for SerToolChoice<'_> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            match self.0 {
                ResponsesToolChoice::Options(o) => o.serialize(s),
                other => ser_cold(other, s),
            }
        }
    }

    macro_rules! ser_struct {
        (@cnt req $e:expr) => { 1usize };
        (@cnt nonempty $e:expr) => { usize::from(!$e.is_empty()) };
        (@cnt $opt:ident $e:expr) => { usize::from($e.is_some()) };
        (@emit $s:ident, req $k:expr, $e:expr) => { $s.serialize_field($k, &$e)?; };
        (@emit $s:ident, opt $k:expr, $e:expr) => {
            if let Some(v) = $e { $s.serialize_field($k, &Some(v))?; } else { $s.skip_field($k)?; }
        };
        (@emit $s:ident, optbare $k:expr, $e:expr) => {
            if let Some(v) = $e { $s.serialize_field($k, &v)?; } else { $s.skip_field($k)?; }
        };
        (@emit $s:ident, optref $k:expr, $e:expr) => {
            if $e.is_some() { $s.serialize_field($k, $e)?; } else { $s.skip_field($k)?; }
        };
        (@emit $s:ident, nonempty $k:expr, $e:expr) => {
            if $e.is_empty() { $s.skip_field($k)?; } else { $s.serialize_field($k, &$e)?; }
        };
        (@me $m:ident, req $k:expr, $e:expr) => { $m.serialize_entry($k, &$e)?; };
        (@me $m:ident, optbare $k:expr, $e:expr) => { if let Some(v) = $e { $m.serialize_entry($k, &v)?; } };
        (map $ser:expr, { $( $kind:ident $k:expr => $e:expr );* $(;)? }) => {{
            let mut m = $ser.serialize_map(Some(0usize $( + ser_struct!(@cnt $kind $e) )*))?;
            $( ser_struct!(@me m, $kind $k, $e); )*
            m.end()
        }};
        ($ser:expr, $name:expr, { $( $kind:ident $k:expr => $e:expr );* $(;)? }) => {{
            let mut s = $ser.serialize_struct($name, 0usize $( + ser_struct!(@cnt $kind $e) )*)?;
            $( ser_struct!(@emit s, $kind $k, $e); )*
            s.end()
        }};
    }

    macro_rules! emit_fields {
        ($st:ident, { $( $kind:ident $k:literal => $e:expr );* $(;)? }) => {{
            $( ser_struct!(@emit $st, $kind $k, $e); )*
        }};
    }

    macro_rules! impl_ser_structs {
        (@fn #[$attr:meta] $fn_name:ident($ty:ident) { $( $kind:ident $f:ident => $e:expr );* $(;)? }) => {
            #[$attr]
            fn $fn_name<Ser: Serializer>(val: &$ty, s: Ser) -> Result<Ser::Ok, Ser::Error> {
                let $ty { $( $f, )* } = val;
                ser_struct! { s, stringify!($ty), { $( $kind stringify!($f) => $e );* } }
            }
        };
        ($( #[$attr:meta] $ty:ident { $( $kind:ident $f:ident => $e:expr );* $(;)? } )*) => {
            $(
                impl Serialize for $ty {
                    #[$attr]
                    fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
                        let Self { $( $f, )* } = self;
                        ser_struct! { s, stringify!($ty), { $( $kind stringify!($f) => $e );* } }
                    }
                }
            )*
        };
    }

    macro_rules! impl_tagged_enum {
        (@cold $ty:ident { $( $cvar:ident => $ctag:literal [ $( $ckind:ident $cf:ident ),* ]; )+ }) => {
            #[cold]
            #[inline(never)]
            fn cold<Ser: Serializer>(val: &$ty, s: Ser) -> Result<Ser::Ok, Ser::Error> {
                match val {
                    $(
                        $ty::$cvar { $( $cf, )* } => ser_struct! { s, stringify!($ty), {
                            req "type" => $ctag;
                            $( $ckind stringify!($cf) => $cf );*
                        }},
                    )+
                    other => {
                        let _ = other;
                        s.serialize_unit()
                    }
                }
            }
        };
        (@cold $ty:ident {}) => {};
        (
            #[$attr:meta] $ty:ident {
                hot { $( $hvar:ident $( { $( $hf:ident ),* } )? => $htag:literal slot $hslot:literal [ $( $hkind:ident $hk:ident => $he:expr );* $(;)? ]; )* }
                cold { $( $cvar:ident => $ctag:literal [ $( $ckind:ident $cf:ident ),* ]; )* }
            }
        ) => {
            impl Serialize for $ty {
                #[$attr]
                fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
                    impl_tagged_enum!(@cold $ty { $( $cvar => $ctag [ $( $ckind $cf ),* ]; )* });
                    match self {
                        $(
                            Self::$hvar $( { $( $hf, )* } )? => ser_struct! { s, stringify!($ty), {
                                req "type" => Slot::<$hslot, false, _>($htag);
                                $( $hkind stringify!($hk) => $he );*
                            }},
                        )*
                        $( other @ Self::$cvar { .. } => cold(other, s), )*
                    }
                }
            }
        };
    }

    macro_rules! cold_tools {
        (newtypes { $($nv:ident($nt:ty) => $tag:literal),* $(,)? } units { $($uv:ident => $utag:literal),* $(,)? }) => {
            #[cold]
            #[inline(never)]
            fn ser_cold_tool<Ser: Serializer>(tool: &ResponseTool, s: Ser) -> Result<Ser::Ok, Ser::Error> {
                match tool {
                    ResponseTool::Function(t) => {
                        let Function { name, description, parameters, strict, extra } = &t.function;
                        let mut m = s.serialize_map(Some(
                            3 + usize::from(description.is_some())
                                + usize::from(strict.is_some())
                                + extra.len(),
                        ))?;
                        m.serialize_entry("type", &Slot::<111, false, _>("function"))?;
                        m.serialize_entry("name", &Slot::<112, false, _>(name))?;
                        if let Some(d) = description {
                            m.serialize_entry("description", &Slot::<113, false, _>(d))?;
                        }
                        m.serialize_entry("parameters", &FOptRef::<114, _>(parameters))?;
                        if let Some(v) = strict {
                            m.serialize_entry("strict", &Slot::<115, false, _>(*v))?;
                        }
                        for (k, v) in extra {
                            m.serialize_entry(k, v)?;
                        }
                        m.end()
                    }
                    $(ResponseTool::$nv(t) => {
                        #[derive(Serialize)]
                        #[serde(tag = "type")]
                        enum Tagged<'a> { #[serde(rename = $tag)] V(&'a $nt) }
                        Tagged::V(t).serialize(s)
                    })*
                    $(ResponseTool::$uv => ser_struct! { s, "ResponseTool", { req "type" => $utag; } },)*
                }
            }
        };
    }

    cold_tools! {
        newtypes {
            WebSearchPreview(WebSearchPreviewTool) => "web_search_preview", WebSearch(WebSearchTool) => "web_search",
            CodeInterpreter(CodeInterpreterTool) => "code_interpreter", Mcp(McpTool) => "mcp", FileSearch(FileSearchTool) => "file_search",
            ImageGeneration(ImageGenerationTool) => "image_generation", ComputerUsePreview(ComputerUsePreviewTool) => "computer_use_preview",
            Custom(CustomTool) => "custom", Namespace(NamespaceToolDef) => "namespace", Shell(ShellTool) => "shell",
            ApplyPatch(ApplyPatchTool) => "apply_patch", ToolSearch(ToolSearchTool) => "tool_search",
        }
        units { Computer => "computer", LocalShell => "local_shell", ProgrammaticToolCalling => "programmatic_tool_calling" }
    }

    #[inline(always)]
    fn ser_fn_tool<Ser: Serializer>(f: &Function, s: Ser) -> Result<Ser::Ok, Ser::Error> {
        let Function {
            name,
            description,
            parameters,
            strict,
            extra: _,
        } = f;
        ser_struct! { map s, {
            req "type" => Slot::<64, false, _>("function");
            req "name" => Slot::<65, false, _>(name);
            optbare "description" => description.as_ref().map(Slot::<66, false, _>);
            req "parameters" => FOptRef::<67, _>(parameters);
            optbare "strict" => strict.as_ref().map(Slot::<68, false, _>);
        }}
    }

    impl Serialize for ResponseTool {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            match self {
                Self::Function(t) if t.function.extra.is_empty() => ser_fn_tool(&t.function, s),
                other => ser_cold_tool(other, s),
            }
        }
    }

    impl_tagged_enum! {
        #[inline(always)] SummaryTextContent {
            hot { SummaryText { text } => "summary_text" slot 46 [req text => Slot::<47, false, _>(text)]; }
            cold {}
        }
    }

    impl_tagged_enum! {
        #[inline(always)] TextFormat {
            hot {
                Text => "text" slot 34 [];
                JsonObject => "json_object" slot 35 [];
            }
            cold { JsonSchema => "json_schema" [req name, req schema, opt description, opt strict]; }
        }
    }

    impl_tagged_enum! {
        #[inline(always)] ResponseContentPart {
            hot {
                OutputText { text, annotations, logprobs } => "output_text" slot 43 [
                    req text => Slot::<44, false, _>(text);
                    req annotations => Slice::<45, false, _>(annotations.as_slice());
                    opt logprobs => logprobs.as_ref().map(Slot::<75, false, _>);
                ];
            }
            cold {
                InputText => "input_text" [req text];
                InputImage => "input_image" [optref detail, opt file_id, opt image_url];
                InputFile => "input_file" [optref detail, opt file_data, opt file_id, opt file_url, opt filename];
                Refusal => "refusal" [req refusal];
            }
        }
    }

    #[inline(always)]
    fn is_fast_part(p: &ResponseContentPart) -> bool {
        matches!(
            p,
            ResponseContentPart::OutputText {
                annotations,
                logprobs: None,
                ..
            } if annotations.is_empty()
        )
    }

    struct FastSummary<'a>(&'a SummaryTextContent);
    impl Serialize for FastSummary<'_> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            let SummaryTextContent::SummaryText { text } = self.0;
            ser_struct! { s, "SummaryTextContent", {
                req "type" => Slot::<82, false, _>("summary_text");
                req "text" => Slot::<83, false, _>(text);
            }}
        }
    }

    struct FastPart<'a>(&'a ResponseContentPart);
    impl Serialize for FastPart<'_> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            ser_struct! { s, "ResponseContentPart", {
                req "type" => Slot::<84, false, _>("output_text");
                req "text" => Slot::<85, false, _>(match self.0 {
                    ResponseContentPart::OutputText { text, .. } => text.as_str(),
                    _ => "",
                });
                req "annotations" => EmptySeq::<80>;
                opt "logprobs" => Option::<()>::None;
            }}
        }
    }

    struct FastSinglePart<'a>(&'a String);
    impl Serialize for FastSinglePart<'_> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            ser_struct! { s, "ResponseContentPart", {
                req "type" => Slot::<88, false, _>("output_text");
                req "text" => Slot::<89, false, _>(self.0);
                req "annotations" => EmptySeq::<90>;
                opt "logprobs" => Option::<()>::None;
            }}
        }
    }

    struct FastSingleSummary<'a>(&'a String);
    impl Serialize for FastSingleSummary<'_> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            ser_struct! { s, "SummaryTextContent", {
                req "type" => Slot::<97, false, _>("summary_text");
                req "text" => Slot::<98, false, _>(self.0);
            }}
        }
    }

    #[inline(never)]
    fn ser_fast_message_1<Ser: Serializer>(
        item: &ResponseOutputItem,
        part: FastSinglePart<'_>,
        s: Ser,
    ) -> Result<Ser::Ok, Ser::Error> {
        let ResponseOutputItem::Message {
            id,
            role,
            status,
            phase,
            ..
        } = item
        else {
            return s.serialize_unit();
        };
        ser_struct! { s, "ResponseOutputItem", {
            req "type" => Slot::<91, false, _>("message");
            req "id" => Slot::<92, false, _>(id);
            req "role" => Slot::<93, false, _>(role);
            req "content" => SingleSeq::<94, _>(part);
            req "status" => Slot::<95, false, _>(status);
            opt "phase" => phase.as_ref().map(Slot::<96, false, _>);
        }}
    }

    #[inline(never)]
    fn ser_fast_message<Ser: Serializer>(
        item: &ResponseOutputItem,
        s: Ser,
    ) -> Result<Ser::Ok, Ser::Error> {
        let ResponseOutputItem::Message {
            id,
            role,
            content,
            status,
            phase,
        } = item
        else {
            return s.serialize_unit();
        };
        ser_struct! { s, "ResponseOutputItem", {
            req "type" => Slot::<48, false, _>("message");
            req "id" => Slot::<49, false, _>(id);
            req "role" => Slot::<50, false, _>(role);
            req "content" => MapSlice::<51, _, _>(content.as_slice(), FastPart);
            req "status" => Slot::<52, false, _>(status);
            opt "phase" => phase.as_ref().map(Slot::<74, false, _>);
        }}
    }

    #[inline(never)]
    fn ser_fast_reasoning_1<Ser: Serializer>(
        item: &ResponseOutputItem,
        summary: FastSingleSummary<'_>,
        s: Ser,
    ) -> Result<Ser::Ok, Ser::Error> {
        let ResponseOutputItem::Reasoning {
            id,
            encrypted_content,
            status,
            ..
        } = item
        else {
            return s.serialize_unit();
        };
        ser_struct! { s, "ResponseOutputItem", {
            req "type" => Slot::<99, false, _>("reasoning");
            req "id" => Slot::<100, false, _>(id);
            req "summary" => SingleSeq::<101, _>(summary);
            req "content" => EmptySeq::<102>;
            opt "encrypted_content" => encrypted_content.as_ref().map(Slot::<103, false, _>);
            opt "status" => status.as_ref().map(Slot::<104, false, _>);
        }}
    }

    #[inline(never)]
    fn ser_fast_reasoning<Ser: Serializer>(
        item: &ResponseOutputItem,
        s: Ser,
    ) -> Result<Ser::Ok, Ser::Error> {
        let ResponseOutputItem::Reasoning {
            id,
            summary,
            encrypted_content,
            status,
            ..
        } = item
        else {
            return s.serialize_unit();
        };
        ser_struct! { s, "ResponseOutputItem", {
            req "type" => Slot::<53, false, _>("reasoning");
            req "id" => Slot::<54, false, _>(id);
            req "summary" => MapSlice::<55, _, _>(summary.as_slice(), FastSummary);
            req "content" => EmptySeq::<81>;
            opt "encrypted_content" => encrypted_content.as_ref().map(Slot::<73, false, _>);
            opt "status" => status.as_ref().map(Slot::<57, false, _>);
        }}
    }

    #[inline(never)]
    fn ser_fast_fn_call<Ser: Serializer>(
        item: &ResponseOutputItem,
        s: Ser,
    ) -> Result<Ser::Ok, Ser::Error> {
        let ResponseOutputItem::FunctionToolCall {
            id,
            call_id,
            name,
            namespace,
            arguments,
            output,
            status,
        } = item
        else {
            return s.serialize_unit();
        };
        ser_struct! { s, "ResponseOutputItem", {
            req "type" => Slot::<58, false, _>("function_call");
            opt "id" => id.as_ref().map(Slot::<59, false, _>);
            req "call_id" => Slot::<60, false, _>(call_id);
            req "name" => Slot::<61, false, _>(name);
            opt "namespace" => namespace.as_ref().map(Slot::<71, false, _>);
            req "arguments" => Slot::<62, false, _>(arguments);
            opt "output" => output.as_ref().map(Slot::<72, false, _>);
            req "status" => Slot::<63, false, _>(status);
        }}
    }

    #[cold]
    #[inline(never)]
    fn ser_slow_message<Ser: Serializer>(
        item: &ResponseOutputItem,
        s: Ser,
    ) -> Result<Ser::Ok, Ser::Error> {
        let ResponseOutputItem::Message {
            id,
            role,
            content,
            status,
            phase,
        } = item
        else {
            return s.serialize_unit();
        };
        ser_struct! { s, "ResponseOutputItem", {
            req "type" => Slot::<105, false, _>("message");
            req "id" => Slot::<106, false, _>(id);
            req "role" => Slot::<107, false, _>(role);
            req "content" => Slice::<86, false, _>(content.as_slice());
            req "status" => Slot::<108, false, _>(status);
            opt "phase" => phase.as_ref().map(Slot::<109, false, _>);
        }}
    }

    #[cold]
    #[inline(never)]
    fn ser_slow_item<Ser: Serializer>(
        item: &ResponseOutputItem,
        s: Ser,
    ) -> Result<Ser::Ok, Ser::Error> {
        macro_rules! slow_items {
            (
                hot { $( $hvar:ident { $( $hf:ident ),* } => $htag:literal [ $( $hkind:ident $hk:ident => $he:expr );* $(;)? ]; )* }
                cold { $( $cvar:ident => $ctag:literal [ $( $ckind:ident $cf:ident ),* ]; )* }
            ) => {
                match item {
                    ResponseOutputItem::Message { .. }
                    | ResponseOutputItem::FunctionToolCall { .. } => s.serialize_unit(),
                    $(
                        ResponseOutputItem::$hvar { $( $hf, )* } => ser_struct! { s, "ResponseOutputItem", {
                            req "type" => $htag;
                            $( $hkind stringify!($hk) => $he );*
                        }},
                    )*
                    $(
                        ResponseOutputItem::$cvar { $( $cf, )* } => ser_struct! { s, "ResponseOutputItem", {
                            req "type" => $ctag;
                            $( $ckind stringify!($cf) => $cf );*
                        }},
                    )*
                }
            };
        }
        slow_items! {
            hot {
                Reasoning { id, summary, content, encrypted_content, status } => "reasoning" [
                    req id => id;
                    req summary => Slice::<87, false, _>(summary.as_slice());
                    req content => Slice::<56, true, _>(content.as_slice());
                    opt encrypted_content => encrypted_content.as_ref();
                    opt status => status.as_ref();
                ];
            }
            cold {
                CustomToolCall => "custom_tool_call" [req call_id, req input, req name, opt id, opt namespace];
                McpListTools => "mcp_list_tools" [req id, req server_label, req tools, opt error];
                McpCall => "mcp_call" [req id, req status, opt approval_request_id, req arguments, opt error, req name, req output, req server_label];
                McpApprovalRequest => "mcp_approval_request" [req id, req server_label, req name, req arguments];
                WebSearchCall => "web_search_call" [req id, req status, req action, opt results];
                CodeInterpreterCall => "code_interpreter_call" [req id, req status, req container_id, opt code, opt outputs];
                FileSearchCall => "file_search_call" [req id, req status, req queries, opt results];
                ImageGenerationCall => "image_generation_call" [req id, opt action, opt background, opt output_format, opt quality, req result, opt revised_prompt, opt size, req status];
                Compaction => "compaction" [req id, req encrypted_content];
                ComputerCall => "computer_call" [req id, req call_id, opt action, opt actions, req status, req pending_safety_checks];
                ComputerCallOutput => "computer_call_output" [opt id, req call_id, req output, nonempty acknowledged_safety_checks, opt status];
                ShellCall => "shell_call" [req id, req call_id, req action, opt environment, req status, opt created_by];
                ShellCallOutput => "shell_call_output" [req id, req call_id, req output, opt max_output_length, req status, opt created_by];
                ApplyPatchCall => "apply_patch_call" [req id, req call_id, req operation, req status];
                ApplyPatchCallOutput => "apply_patch_call_output" [req id, req call_id, req status, opt output];
                LocalShellCall => "local_shell_call" [req id, req call_id, req action, req status];
                LocalShellCallOutput => "local_shell_call_output" [req id, req output, opt status];
            }
        }
    }

    impl Serialize for ResponseOutputItem {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            match self {
                Self::Message { content, .. } => match content.as_slice() {
                    [ResponseContentPart::OutputText {
                        text,
                        annotations,
                        logprobs: None,
                    }] if annotations.is_empty() => {
                        ser_fast_message_1(self, FastSinglePart(text), s)
                    }
                    [_] => ser_slow_message(self, s),
                    slice if slice.iter().all(is_fast_part) => ser_fast_message(self, s),
                    _ => ser_slow_message(self, s),
                },
                Self::Reasoning {
                    summary, content, ..
                } if content.is_empty() => match summary.as_slice() {
                    [SummaryTextContent::SummaryText { text }] => {
                        ser_fast_reasoning_1(self, FastSingleSummary(text), s)
                    }
                    _ => ser_fast_reasoning(self, s),
                },
                Self::FunctionToolCall { .. } => ser_fast_fn_call(self, s),
                other => ser_slow_item(other, s),
            }
        }
    }

    impl_ser_structs! {
        #[inline(always)]
        IncompleteDetails { req reason => Slot::<110, false, _>(reason); }
        #[inline(always)]
        ReasoningInfo {
            req effort => FOptRef::<32, _>(effort);
            req summary => FOptRef::<33, _>(summary);
            opt mode => mode.as_ref().map(Slot::<76, false, _>);
            opt context => context.as_ref().map(Slot::<77, false, _>);
            opt generate_summary => generate_summary.as_ref().map(Slot::<78, false, _>);
        }
        #[inline(always)]
        TextConfig {
            opt format => format.as_ref().map(Slot::<69, false, _>);
            opt verbosity => verbosity.as_ref().map(Slot::<70, false, _>);
        }
        #[inline(always)]
        InputTokensDetails { req cached_tokens => Slot::<41, false, _>(*cached_tokens); }
        #[inline(always)]
        OutputTokensDetails { req reasoning_tokens => Slot::<42, false, _>(*reasoning_tokens); }
        #[inline(always)]
        ResponseUsage {
            req input_tokens => Slot::<36, false, _>(*input_tokens);
            req output_tokens => Slot::<37, false, _>(*output_tokens);
            req total_tokens => Slot::<38, false, _>(*total_tokens);
            req input_tokens_details => Slot::<39, false, _>(input_tokens_details);
            req output_tokens_details => Slot::<40, false, _>(output_tokens_details);
        }
    }

    impl_ser_structs! {
        @fn #[inline] ser_zst_response(ResponsesResponse) {
            req id => FSlot::<0, _>(id);
            req object => FSlot::<1, _>(object);
            req created_at => FSlot::<2, _>(*created_at);
            req completed_at => FOptRef::<3, _>(completed_at);
            req background => FOptRef::<4, _>(background);
            optbare conversation => conversation.as_deref().map(|id| Slot::<79, false, _>(response_conversation::ResponseConversation { id }));
            req status => FSlot::<5, _>(status);
            req error => FOptCold::<6, _>(error);
            req incomplete_details => FOptCold::<7, _>(incomplete_details);
            req instructions => FOptRef::<8, _>(instructions);
            req max_output_tokens => FOptRef::<9, _>(max_output_tokens);
            req max_tool_calls => FOptRef::<10, _>(max_tool_calls);
            req model => FSlot::<11, _>(model);
            req output => Slice::<12, false, _>(output.as_slice());
            req parallel_tool_calls => FSlot::<13, _>(*parallel_tool_calls);
            req previous_response_id => FOptRef::<14, _>(previous_response_id);
            req prompt_cache_key => FOptRef::<15, _>(prompt_cache_key);
            req prompt_cache_retention => FOptCold::<16, _>(prompt_cache_retention);
            req reasoning => FOptRef::<17, _>(reasoning);
            req service_tier => FOptRef::<18, _>(service_tier);
            req store => FSlot::<19, _>(*store);
            req temperature => FOptRef::<20, _>(temperature);
            req text => FOptRef::<21, _>(text);
            req tool_choice => SerToolChoice(tool_choice);
            req tools => Slice::<23, false, _>(tools.as_slice());
            req top_logprobs => FOptRef::<24, _>(top_logprobs);
            req top_p => FOptRef::<25, _>(top_p);
            req truncation => FOptRef::<26, _>(truncation);
            req usage => FOptRef::<27, _>(usage);
            req user => FOptRef::<28, _>(user);
            req safety_identifier => FOptRef::<29, _>(safety_identifier);
            req frequency_penalty => FOptRef::<30, _>(frequency_penalty);
            req presence_penalty => FOptRef::<31, _>(presence_penalty);
            req metadata => Meta(metadata);
        }
    }

    // Split `top_logprobs..metadata` into a nocapture by-value `SerializeStruct` tail
    // stage so it stays below LLVM's CaptureTracking cutoff and keeps `&mut Vec<u8>` in
    // a register across the tail fields without an O(N) pre-scan over `output`/`tools`.
    struct FastClassicUsage<'a>(&'a UsageInfo);
    impl Serialize for FastClassicUsage<'_> {
        #[inline(never)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            crate::common::UsageInfoSlot::<15>(self.0).serialize(s)
        }
    }

    struct FastUsage<'a>(&'a ResponsesUsage);
    impl Serialize for FastUsage<'_> {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            match self.0 {
                ResponsesUsage::Classic(u) => FastClassicUsage(u).serialize(s),
                ResponsesUsage::Modern(u) => u.serialize(s),
            }
        }
    }

    #[inline(never)]
    fn ser_tail<S: SerializeStruct>(
        resp: &ResponsesResponse,
        mut st: S,
    ) -> Result<S::Ok, S::Error> {
        emit_fields!(st, {
            req "top_logprobs" => FOptRef::<24, _>(&resp.top_logprobs);
            req "top_p" => FOptRef::<25, _>(&resp.top_p);
            req "truncation" => FOptRef::<26, _>(&resp.truncation);
            req "usage" => FOptVal::<27, _>(resp.usage.as_ref().map(FastUsage));
            req "user" => FOptRef::<28, _>(&resp.user);
            req "safety_identifier" => FOptRef::<29, _>(&resp.safety_identifier);
            req "frequency_penalty" => FOptRef::<30, _>(&resp.frequency_penalty);
            req "presence_penalty" => FOptRef::<31, _>(&resp.presence_penalty);
            req "metadata" => Meta(&resp.metadata);
        });
        st.end()
    }

    impl Serialize for ResponsesResponse {
        #[inline(always)]
        fn serialize<Ser: Serializer>(&self, s: Ser) -> Result<Ser::Ok, Ser::Error> {
            // Zero-sized value-tree serializers (e.g. `serde_json::to_value`) keep the
            // stock single-function encoder so `to_value` stays compact and unregressed.
            if size_of::<Ser>() == 0 {
                return ser_zst_response(self, s);
            }
            let mut st = s.serialize_struct(
                "ResponsesResponse",
                33 + usize::from(self.conversation.is_some()),
            )?;
            emit_fields!(st, {
                req "id" => FSlot::<0, _>(&self.id);
                req "object" => FSlot::<1, _>(&self.object);
                req "created_at" => FSlot::<2, _>(self.created_at);
                req "completed_at" => FOptRef::<3, _>(&self.completed_at);
                req "background" => FOptRef::<4, _>(&self.background);
                optbare "conversation" => self.conversation.as_deref().map(|id| Slot::<79, false, _>(response_conversation::ResponseConversation { id }));
                req "status" => FSlot::<5, _>(&self.status);
                req "error" => FOptCold::<6, _>(&self.error);
                req "incomplete_details" => FOptCold::<7, _>(&self.incomplete_details);
                req "instructions" => FOptRef::<8, _>(&self.instructions);
                req "max_output_tokens" => FOptRef::<9, _>(&self.max_output_tokens);
                req "max_tool_calls" => FOptRef::<10, _>(&self.max_tool_calls);
                req "model" => FSlot::<11, _>(&self.model);
                req "output" => Slice::<12, false, _>(self.output.as_slice());
                req "parallel_tool_calls" => FSlot::<13, _>(self.parallel_tool_calls);
                req "previous_response_id" => FOptRef::<14, _>(&self.previous_response_id);
                req "prompt_cache_key" => FOptRef::<15, _>(&self.prompt_cache_key);
                req "prompt_cache_retention" => FOptCold::<16, _>(&self.prompt_cache_retention);
                req "reasoning" => FOptRef::<17, _>(&self.reasoning);
                req "service_tier" => FOptRef::<18, _>(&self.service_tier);
                req "store" => FSlot::<19, _>(self.store);
                req "temperature" => FOptRef::<20, _>(&self.temperature);
                req "text" => FOptRef::<21, _>(&self.text);
                req "tool_choice" => SerToolChoice(&self.tool_choice);
                req "tools" => Slice::<23, true, _>(self.tools.as_slice());
            });
            ser_tail(self, st)
        }
    }
}

impl ResponseInputOutputItem {
    /// Create a new reasoning input/output item.
    ///
    /// `encrypted_content` defaults to `None`; use
    /// [`Self::new_reasoning_encrypted`] when round-tripping gpt-5 /
    /// o-series encrypted reasoning.
    pub fn new_reasoning(
        id: String,
        summary: Vec<SummaryTextContent>,
        content: Vec<ResponseReasoningContent>,
        status: Option<String>,
    ) -> Self {
        Self::Reasoning {
            id: Some(id),
            summary,
            content,
            encrypted_content: None,
            status,
        }
    }

    /// Create a new reasoning input/output item carrying an encrypted
    /// reasoning payload. The `encrypted_content` must be the opaque
    /// ciphertext.
    pub fn new_reasoning_encrypted(
        id: String,
        summary: Vec<SummaryTextContent>,
        content: Vec<ResponseReasoningContent>,
        encrypted_content: String,
        status: Option<String>,
    ) -> Self {
        Self::Reasoning {
            id: Some(id),
            summary,
            content,
            encrypted_content: Some(encrypted_content),
            status,
        }
    }
}

impl ResponseOutputItem {
    /// Create a new message output item (no phase).
    pub fn new_message(
        id: String,
        role: String,
        content: Vec<ResponseContentPart>,
        status: String,
    ) -> Self {
        Self::Message {
            id,
            role,
            content,
            status,
            phase: None,
        }
    }

    /// Create a new reasoning output item.
    ///
    /// `encrypted_content` defaults to `None`; use
    /// [`Self::new_reasoning_encrypted`] when carrying gpt-5 / o-series
    /// encrypted reasoning.
    pub fn new_reasoning(
        id: String,
        summary: Vec<SummaryTextContent>,
        content: Vec<ResponseReasoningContent>,
        status: Option<String>,
    ) -> Self {
        Self::Reasoning {
            id,
            summary,
            content,
            encrypted_content: None,
            status,
        }
    }

    /// Create a new reasoning output item carrying an encrypted reasoning payload.
    ///
    /// The `encrypted_content` must be the opaque ciphertext; a `None` value
    /// would defeat the purpose of the `_encrypted` constructor — callers
    /// without ciphertext should use [`Self::new_reasoning`] instead.
    pub fn new_reasoning_encrypted(
        id: String,
        summary: Vec<SummaryTextContent>,
        content: Vec<ResponseReasoningContent>,
        encrypted_content: String,
        status: Option<String>,
    ) -> Self {
        Self::Reasoning {
            id,
            summary,
            content,
            encrypted_content: Some(encrypted_content),
            status,
        }
    }

    /// Create a new function tool call output item
    pub fn new_function_tool_call(
        id: String,
        call_id: String,
        name: String,
        arguments: String,
        output: Option<String>,
        status: String,
    ) -> Self {
        Self::FunctionToolCall {
            id: Some(id),
            call_id,
            name,
            namespace: None,
            arguments,
            output,
            status,
        }
    }
}

impl ResponseContentPart {
    /// Create a new `output_text` content part.
    pub fn new_text(
        text: String,
        annotations: Vec<Annotation>,
        logprobs: Option<ChatLogProbs>,
    ) -> Self {
        Self::OutputText {
            text,
            annotations,
            logprobs,
        }
    }
}

impl ResponseReasoningContent {
    /// Create a new reasoning text content
    pub fn new_reasoning_text(text: String) -> Self {
        Self::ReasoningText { text }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A function tool's refusal of an unknown key lists the public API's tool
    /// keys among those it takes.
    #[test]
    fn a_function_tools_fields_end_with_its_tool_keys() {
        assert!(FunctionTool::FIELDS.ends_with(FunctionTool::TOOL_KEYS));
    }

    /// A twelve-turn conversation input (text turns and part turns, an
    /// image, a function call and its output), read two hundred times: the
    /// readers' cost on a representative request, for the measurement of a
    /// change to them. Nothing is asserted beyond the read.
    #[test]
    #[ignore = "a read-cost measurement for perf stat, not a check"]
    fn a_conversation_input_reads_two_hundred_times() {
        let text = "the previous turn's text, long enough to carry some weight ".repeat(4);
        let mut items = Vec::new();
        for _ in 0..5 {
            items.push(serde_json::json!({"role": "user", "content": [
                {"type": "input_text", "text": text},
                {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "detail": "low"},
            ]}));
            items.push(serde_json::json!({"role": "assistant", "content": text}));
        }
        items.push(serde_json::json!({"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup", "arguments": "{\"q\":\"x\"}", "status": "completed"}));
        items.push(serde_json::json!({"type": "function_call_output", "call_id": "call_1", "output": text}));
        let body =
            serde_json::json!({"model": "m", "input": items, "max_output_tokens": 8}).to_string();
        for _ in 0..200 {
            let request: ResponsesRequest = serde_json::from_str(&body).expect("the body reads");
            let ResponseInput::Items(items) = &request.input else {
                panic!("the input is the items")
            };
            assert_eq!(items.len(), 12);
        }
    }

    /// A long part is read in its own size: a missing field inside the last
    /// of many annotations is located at its element, and a part with many
    /// array-valued keys is refused at the part; a long item too: a missing
    /// field inside the last of many safety checks beside a long own `id` of
    /// the same name is located at its element. All within one generous
    /// wall-clock bound (the quadratic shapes took tens of seconds here).
    #[test]
    fn a_long_part_is_located_in_linear_time() {
        let started = std::time::Instant::now();
        let mut annotations: Vec<Value> = (0..20_000)
            .map(|index| {
                serde_json::json!({"type": "file_citation", "file_id": "f", "filename": "n", "index": index})
            })
            .collect();
        annotations.push(serde_json::json!({"type": "file_citation", "index": 20_000}));
        let part =
            serde_json::json!({"type": "output_text", "text": "hi", "annotations": annotations});
        let error = ResponseContentPart::deserialize(&part)
            .expect_err("the last annotation lacks its file_id");
        assert_eq!(
            content_part_refusal("content", 0, &part, &error),
            "content[0].annotations[20000]: missing field `file_id`"
        );
        let mut fields = serde_json::Map::new();
        fields.insert("type".to_string(), Value::String("input_text".to_string()));
        for index in 0..20_000 {
            fields.insert(format!("k{index}"), serde_json::json!([{}]));
        }
        let part = Value::Object(fields);
        let error = ResponseContentPart::deserialize(&part).expect_err("the part lacks its text");
        assert_eq!(
            content_part_refusal("content", 0, &part, &error),
            "content[0]: missing field `text`"
        );
        let mut checks: Vec<Value> = (0..20_000)
            .map(|index| serde_json::json!({"id": format!("sc_{index}")}))
            .collect();
        checks.push(serde_json::json!({}));
        let item = serde_json::json!({
            "type": "computer_call",
            "id": "x".repeat(1 << 20),
            "call_id": "call_1",
            "status": "completed",
            "pending_safety_checks": checks,
        });
        let error = ResponseInputOutputItem::deserialize(&item)
            .expect_err("the last safety check lacks its id");
        assert_eq!(
            typed_item_refusal(&item, error),
            "pending_safety_checks[20000]: missing field `id`"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "located in {:?}",
            started.elapsed()
        );
    }

    /// An input item with a repeated key is refused with serde's words, as
    /// the derived readers refuse it, instead of the last value winning: at
    /// the item's own keys (one a shape reads, one no shape knows, one past
    /// the keys the reader walks) and at any depth below them (the place is
    /// the deserializer's to name, as for the derived readers; the door's
    /// test reads it). The last row is a free-form value inside an item: a
    /// derived read keeps its last value, the item's one rule refuses it.
    #[test]
    fn an_input_item_with_a_repeated_key_is_refused() {
        for (body, refusal) in [
            (
                r#"{"model":"m","input":[{"role":"user","content":"hi","role":"system"}]}"#,
                "duplicate field `role`",
            ),
            (
                r#"{"model":"m","input":[{"type":"function_call","type":"message","role":"user","content":"hi"}]}"#,
                "duplicate field `type`",
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":"hi","x":1,"x":2}]}"#,
                "duplicate field `x`",
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":"hi","k0":0,"k1":0,"k2":0,"k3":0,"k4":0,"k5":0,"k6":0,"k7":0,"k8":0,"k9":0,"k10":0,"k11":0,"k12":0,"k13":0,"k14":0,"k15":0,"k16":0,"k16":1}]}"#,
                "duplicate field `k16`",
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"a","text":"b"}]}]}"#,
                "duplicate field `text`",
            ),
            (
                r#"{"model":"m","input":[{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"t","annotations":[{"type":"file_citation","file_id":"f","filename":"n","index":0,"index":1}]}]}]}"#,
                "duplicate field `index`",
            ),
            (
                r#"{"model":"m","input":[{"type":"function_call_output","call_id":"c","output":[{"type":"input_text","text":"a"},{"type":"input_image","detail":"low","detail":"high"}]}]}"#,
                "duplicate field `detail`",
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":[{"type":"input_text","type":"input_image","text":"a"}]}]}"#,
                "duplicate field `type`",
            ),
            (
                r#"{"model":"m","input":[{"type":"computer_call","id":"cu_1","call_id":"c","action":{"type":"screenshot"},"pending_safety_checks":[{"id":"s1","code":"k","message":"m","id":"s2"}],"status":"completed"}]}"#,
                "duplicate field `id`",
            ),
            (
                r#"{"model":"m","input":[{"type":"apply_patch_call","id":"ap_1","call_id":"c","operation":{"type":"create_file","path":"a","diff":"d","path":"b"},"status":"completed"}]}"#,
                "duplicate field `path`",
            ),
            (
                r#"{"model":"m","input":[{"type":"local_shell_call","id":"ls_1","call_id":"c","action":{"type":"exec","command":["ls"],"env":{"A":"1","A":"2"}},"status":"completed"}]}"#,
                "duplicate field `A`",
            ),
        ] {
            let error = serde_json::from_str::<ResponsesRequest>(body)
                .expect_err("the repeated key is refused");
            assert!(error.to_string().starts_with(refusal), "{error}");
        }
    }

    /// A typed item refused at its own field says which: serde's words for a
    /// missing one (the extractor appends the field), the field before the
    /// reason for an invalid one, `type` for a kind with no variant, the
    /// element of one of the item's arrays for a field missing inside it or
    /// an element refused on its own, the field itself when it takes no
    /// array and is sent one.
    #[test]
    fn a_typed_item_refused_at_its_own_field_names_it() {
        for (body, words) in [
            (
                r#"{"model":"m","input":[{"type":"function_call","id":"fc_1","name":"lookup","arguments":"{}"}]}"#,
                "missing field `call_id`",
            ),
            (
                r#"{"model":"m","input":[{"type":"function_call","call_id":"call_1","name":"lookup","arguments":7}]}"#,
                "arguments: invalid type: integer `7`, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"type":"function_call","call_id":"call_1","name":"lookup","arguments":["{}"]}]}"#,
                "arguments: invalid type: sequence, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"type":"mcp_list_tools","id":"mcpl_1","server_label":"docs","tools":[{"name":"search","input_schema":{}},{"name":7,"input_schema":{}}]}]}"#,
                "tools[1]: invalid type: integer `7`, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"type":"message","id":"msg_1","role":7,"content":[{"type":"input_text","text":"hi"}]}]}"#,
                "role: invalid type: integer `7`, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"type":"web_search_results","id":"ws_1"}]}"#,
                "type: unknown variant `web_search_results`, expected one of `message`, `reasoning`, `function_call`",
            ),
            (
                r#"{"model":"m","input":[{"type":"mcp_list_tools","id":"mcpl_1","server_label":"docs","tools":[{"name":"search"}]}]}"#,
                "tools[0]: missing field `input_schema`",
            ),
            (
                r#"{"model":"m","input":[{"type":"computer_call_output","call_id":"call_1","output":{"type":"computer_screenshot"},"acknowledged_safety_checks":[{}]}]}"#,
                "acknowledged_safety_checks[0]: missing field `id`",
            ),
            (
                r#"{"model":"m","input":[{"type":"item_reference"}]}"#,
                "missing field `id`",
            ),
            (
                r#"{"model":"m","input":[{"type":"item_reference","id":7}]}"#,
                "id: invalid type: integer `7`, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"type":"message","id":"msg_1","content":"hi","role":7}]}"#,
                "role: invalid type: integer `7`, expected a string",
            ),
        ] {
            let error = serde_json::from_str::<ResponsesRequest>(body)
                .expect_err("the typed item is refused");
            assert!(error.to_string().starts_with(words), "{body}: {error}");
        }
    }

    /// Every tagged variant's smallest payload.
    const SMALLEST_TAGGED_ITEMS: [&str; 27] = [
        r#"{"type":"additional_tools","tools":[]}"#,
        r#"{"type":"agent_message","author":"root","recipient":"worker","content":[]}"#,
        r#"{"type":"message","id":"msg_1","role":"user","content":[]}"#,
        r#"{"type":"reasoning","content":null}"#,
        r#"{"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"}"#,
        r#"{"type":"function_call_output","output":"found"}"#,
        r#"{"type":"mcp_approval_request","id":"mcpr_1","server_label":"docs","name":"search","arguments":"{}"}"#,
        r#"{"type":"mcp_approval_response","approval_request_id":"mcpr_1","approve":true}"#,
        r#"{"type":"image_generation_call"}"#,
        r#"{"type":"compaction","encrypted_content":"opaque"}"#,
        r#"{"type":"computer_call","id":"cu_1","call_id":"call_1","status":"completed"}"#,
        r#"{"type":"computer_call_output","call_id":"call_1","output":{"type":"computer_screenshot"},"acknowledged_safety_checks":null}"#,
        r#"{"type":"custom_tool_call","call_id":"call_1","input":"x","name":"grep"}"#,
        r#"{"type":"custom_tool_call_output","call_id":"call_1","output":"y"}"#,
        r#"{"type":"shell_call","call_id":"call_1","action":{"commands":["ls"]}}"#,
        r#"{"type":"shell_call_output","call_id":"call_1","output":[]}"#,
        r#"{"type":"apply_patch_call","call_id":"call_1","operation":{"type":"delete_file","path":"old.txt"},"status":"completed"}"#,
        r#"{"type":"apply_patch_call_output","call_id":"call_1","status":"completed"}"#,
        r#"{"type":"local_shell_call","action":{"type":"exec","command":["ls"],"env":{}},"status":"completed"}"#,
        r#"{"type":"local_shell_call_output","id":"lsh_1","output":"ok"}"#,
        r#"{"type":"mcp_call","id":"mcp_1","arguments":"{}","name":"search","server_label":"docs","error":"boom"}"#,
        r#"{"type":"mcp_list_tools","id":"mcpl_1","server_label":"docs","tools":[]}"#,
        r#"{"type":"tool_search_call","arguments":{"query":"weather"}}"#,
        r#"{"type":"tool_search_output","tools":[]}"#,
        r#"{"type":"web_search_call"}"#,
        r#"{"type":"program","call_id":"prog_1","code":"return 1;"}"#,
        r#"{"type":"program_output","call_id":"prog_1","result":"1"}"#,
    ];

    /// Every tagged variant's smallest payload reads the same through the
    /// public reader and the tagged-only mirror, and the payloads' kinds are
    /// the kinds the public schema lists: a serde attribute a mirrored field
    /// does not repeat (a default, a custom reader), or a variant the mirror
    /// lacks, shows here, where the compiler cannot see it.
    #[test]
    fn the_tagged_mirror_reads_every_variant_as_the_public_reader_does() {
        fn pinned_kinds(schema: &Value, kinds: &mut std::collections::BTreeSet<String>) {
            match schema {
                Value::Object(fields) => {
                    let pinned = fields
                        .get("properties")
                        .and_then(|properties| properties.get("type"))
                        .and_then(|tag| {
                            tag.get("const")
                                .or_else(|| tag.get("enum")?.as_array()?.first())
                        })
                        .and_then(Value::as_str);
                    if let Some(kind) = pinned {
                        kinds.insert(kind.to_string());
                    }
                    for (key, value) in fields {
                        if key != "$defs" && key != "definitions" {
                            pinned_kinds(value, kinds);
                        }
                    }
                }
                Value::Array(items) => {
                    for item in items {
                        pinned_kinds(item, kinds);
                    }
                }
                _ => {}
            }
        }
        let mut covered = std::collections::BTreeSet::new();
        for payload in SMALLEST_TAGGED_ITEMS {
            let value: Value = serde_json::from_str(payload).expect("a JSON object");
            covered.insert(value["type"].as_str().expect("a tag").to_string());
            let public = ResponseInputOutputItem::deserialize(&value).expect(payload);
            let mirror = tagged_item(&value["type"], &value).expect(payload);
            assert_eq!(format!("{public:?}"), format!("{mirror:?}"), "{payload}");
        }
        let mut listed = std::collections::BTreeSet::new();
        pinned_kinds(
            &schemars::schema_for!(ResponseInputOutputItem).to_value(),
            &mut listed,
        );
        for untagged in ["simple_input_message", "item_reference"] {
            listed.remove(untagged);
        }
        assert_eq!(listed, covered, "the payloads cover the schema's kinds");
    }

    /// The request reader takes an input item as the derived reader does,
    /// class by class. The tagged forms: every tagged variant's smallest
    /// payload and fuller items of the common kinds. Each as it stands, with
    /// one key absent, with one value null (null against absent), with one
    /// value swapped for another JSON value, with a key no shape knows, with
    /// its `type` renamed and with a `phase`. The untagged forms: a message
    /// and an item reference sent without a `type`, and the items neither
    /// takes. The same item from both readers, or a refusal from both. A
    /// repeated key is the reader's own rule, stricter than a derived read:
    /// `an_input_item_with_a_repeated_key_is_refused` pins it.
    #[test]
    fn the_request_reader_takes_every_item_shape_as_the_derived_reader_does() {
        let fuller = [
            r#"{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"done","annotations":[]}]}"#,
            r#"{"id":"msg_2","type":"message","role":"user","status":"completed","content":[{"type":"input_text","text":"hi"}]}"#,
            r#"{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]}"#,
            r#"{"type":"message","role":"user","content":"hi"}"#,
            r#"{"role":"user","content":"hi"}"#,
            r#"{"role":"user","content":[{"type":"input_text","text":"hi"}]}"#,
            r#"{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{\"q\":1}","status":"completed"}"#,
            r#"{"type":"function_call_output","call_id":"call_1","output":"{\"found\":true}"}"#,
            r#"{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"think"}],"content":[{"type":"reasoning_text","text":"step"}],"status":"completed"}"#,
        ];
        let untagged = [
            serde_json::json!({"id": "msg_1"}),
            serde_json::json!({"id": "msg_1", "type": "item_reference"}),
            serde_json::json!({"type": "item_reference"}),
            serde_json::json!({"id": "msg_1", "role": "user"}),
            serde_json::json!({"id": "msg_1", "content": "hi"}),
            serde_json::json!({"id": "msg_1", "role": "user", "content": "hi"}),
            serde_json::json!({"type": "message", "id": "msg_1", "role": "user", "content": "hi"}),
            serde_json::json!({"role": "user"}),
            serde_json::json!({"content": "hi"}),
            serde_json::json!({"role": 7, "content": "hi"}),
            serde_json::json!({"role": "user", "content": 7}),
            serde_json::json!({"role": "user", "content": [{"type": "input_text"}]}),
            serde_json::json!({"type": 0, "id": "msg_1", "role": "user", "content": []}),
            serde_json::json!({}),
            serde_json::json!(7),
            serde_json::json!("x"),
            Value::Null,
            serde_json::json!([]),
        ];
        let through_request = |item: &Value| {
            let body = serde_json::json!({"model": "m", "input": [item]});
            serde_json::from_value::<ResponsesRequest>(body)
                .ok()
                .map(|request| format!("{:?}", request.input))
        };
        let through_derive = |item: &Value| {
            ResponseInputOutputItem::deserialize(item)
                .ok()
                .map(|item| format!("{:?}", ResponseInput::Items(vec![item])))
        };
        let mut probes: Vec<(&str, Value)> = untagged
            .into_iter()
            .map(|item| ("an untagged form", item))
            .collect();
        for text in SMALLEST_TAGGED_ITEMS.iter().chain(&fuller) {
            let item: Value = serde_json::from_str(text).expect("a JSON object");
            probes.push(("as it stands", item.clone()));
            for key in item.as_object().expect("an object").keys() {
                let mut absent = item.clone();
                absent.as_object_mut().expect("an object").remove(key);
                probes.push(("a key absent", absent));
                for (class, other) in [
                    ("a value null", Value::Null),
                    ("a value swapped", serde_json::json!(7)),
                    ("a value swapped", serde_json::json!("x")),
                    ("a value swapped", serde_json::json!([])),
                    ("a value swapped", serde_json::json!({})),
                    ("a value swapped", serde_json::json!(true)),
                ] {
                    let mut swapped = item.clone();
                    swapped[key.as_str()] = other;
                    probes.push((class, swapped));
                }
            }
            let mut unknown = item.clone();
            unknown["a_key_no_shape_knows"] = serde_json::json!(1);
            probes.push(("an unknown key", unknown));
            for kind in [
                "totally_made_up",
                "item_reference",
                "simple_input_message",
                "message",
            ] {
                let mut renamed = item.clone();
                renamed["type"] = serde_json::json!(kind);
                probes.push(("the type renamed", renamed));
            }
            for phase in [serde_json::json!("commentary"), serde_json::json!(7)] {
                let mut phased = item.clone();
                phased["phase"] = phase;
                probes.push(("a phase", phased));
            }
        }
        let mut taken = 0;
        for (class, probe) in &probes {
            let expected = through_derive(probe);
            assert_eq!(through_request(probe), expected, "{class}: {probe}");
            taken += usize::from(expected.is_some());
        }
        assert!(
            taken > SMALLEST_TAGGED_ITEMS.len() + fuller.len(),
            "{taken} of {} probes taken",
            probes.len()
        );
    }

    /// The three sampling knobs the request keeps as plain values read as set
    /// only off their serde defaults: absent is unset, a value is set, and a
    /// knob written as the default's own value reads as unset (the limit of a
    /// plain field).
    #[test]
    fn the_plain_valued_sampling_knobs_read_as_set_only_off_their_defaults() {
        let parse = |body: Value| -> ResponsesRequest {
            serde_json::from_value(body).expect("the request deserializes")
        };

        let unset = parse(serde_json::json!({"model": "m", "input": "hi"}));
        assert_eq!(unset.top_k_if_set(), None, "an absent top_k is unset");
        assert_eq!(unset.min_p_if_set(), None, "an absent min_p is unset");
        assert_eq!(
            unset.repetition_penalty_if_set(),
            None,
            "an absent repetition_penalty is unset"
        );

        let set = parse(serde_json::json!({
            "model": "m", "input": "hi", "top_k": 40, "min_p": 0.05, "repetition_penalty": 1.1
        }));
        assert_eq!(
            set.top_k_if_set(),
            Some(40),
            "a top_k the request wrote is set"
        );
        assert_eq!(
            set.min_p_if_set(),
            Some(0.05),
            "a min_p the request wrote is set"
        );
        assert_eq!(
            set.repetition_penalty_if_set(),
            Some(1.1),
            "a repetition_penalty the request wrote is set"
        );

        let at_default = parse(serde_json::json!({
            "model": "m", "input": "hi", "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0
        }));
        assert_eq!(
            at_default.top_k_if_set(),
            None,
            "a top_k written as -1 reads as unset"
        );
        assert_eq!(
            at_default.min_p_if_set(),
            None,
            "a min_p written as 0 reads as unset"
        );
        assert_eq!(
            at_default.repetition_penalty_if_set(),
            None,
            "a repetition_penalty written as 1 reads as unset"
        );
    }

    /// The outputs of calls not among the items go; every other item keeps
    /// its place.
    #[test]
    fn without_outputs_of_missing_calls_keeps_the_outputs_of_the_calls_present() {
        let items: Vec<ResponseInputOutputItem> = serde_json::from_value(serde_json::json!([
            {"type": "function_call_output", "call_id": "call_gone", "output": "1"},
            {"type": "message", "id": "msg_1", "role": "user",
             "content": [{"type": "input_text", "text": "hi"}]},
            {"type": "function_call", "call_id": "call_kept", "name": "calc",
             "arguments": "{}", "status": "completed"},
            {"type": "function_call_output", "call_id": "call_kept", "output": "2"},
            {"type": "custom_tool_call_output", "call_id": "call_gone_too", "output": "3"},
            {"type": "local_shell_call_output", "id": "call_gone_shell", "output": "4"},
            {"type": "local_shell_call", "id": "ls_1",
             "action": {"type": "exec", "command": ["pwd"], "env": {}}, "status": "completed"},
            {"type": "local_shell_call_output", "id": "ls_1", "output": "5"},
            {"type": "message", "id": "msg_2", "role": "assistant",
             "content": [{"type": "output_text", "text": "ok", "annotations": []}]},
        ]))
        .expect("the items deserialize");

        let kept = without_outputs_of_missing_calls(items);

        let kinds: Vec<String> = kept
            .iter()
            .map(|item| {
                serde_json::to_value(item).expect("an item serializes")["type"]
                    .as_str()
                    .unwrap_or("?")
                    .to_string()
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "message",
                "function_call",
                "function_call_output",
                "local_shell_call",
                "local_shell_call_output",
                "message"
            ]
        );
        assert!(matches!(
            &kept[2],
            ResponseInputOutputItem::FunctionCallOutput { call_id, .. }
                if call_id.as_deref() == Some("call_kept")
        ));
    }

    fn items(value: Value) -> Vec<ResponseInputOutputItem> {
        serde_json::from_value(value).expect("the items deserialize")
    }

    /// The kind of each item, with the role of a message.
    fn kinds(items: &[ResponseInputOutputItem]) -> Vec<String> {
        items
            .iter()
            .map(|item| match item {
                ResponseInputOutputItem::Message { role, .. }
                | ResponseInputOutputItem::SimpleInputMessage { role, .. } => {
                    format!("message:{role}")
                }
                other => serde_json::to_value(other).expect("an item serializes")["type"]
                    .as_str()
                    .unwrap_or("?")
                    .to_string(),
            })
            .collect()
    }

    /// A window that begins with the tail of a turn (the output of a call
    /// before it, the assistant's answer) begins at the client's next
    /// message, whichever role the client wrote it as; everything from there
    /// on keeps its place.
    #[test]
    fn from_turn_boundary_begins_at_the_first_client_message() {
        let items = items(serde_json::json!([
            {"type": "function_call_output", "call_id": "call_gone", "output": "1"},
            {"type": "message", "id": "msg_1", "role": "assistant",
             "content": [{"type": "output_text", "text": "the tail of a turn", "annotations": []}]},
            {"role": "developer", "content": "a note"},
            {"type": "message", "id": "msg_2", "role": "user",
             "content": [{"type": "input_text", "text": "hi"}]},
            {"type": "function_call", "call_id": "call_kept", "name": "calc",
             "arguments": "{}", "status": "completed"},
            {"type": "function_call_output", "call_id": "call_kept", "output": "2"},
        ]));

        let kept = from_turn_boundary(items);

        assert_eq!(
            kinds(&kept),
            [
                "message:developer",
                "message:user",
                "function_call",
                "function_call_output"
            ]
        );
    }

    /// A window with no client message (one long turn of the model's calls)
    /// begins at its first call with its output, with the reasoning that led
    /// to it: the output of the call before them and the model's aside go,
    /// the rest keeps its place, an open call at the end included.
    #[test]
    fn from_turn_boundary_begins_at_a_call_with_its_output_and_its_reasoning() {
        let items = items(serde_json::json!([
            {"type": "function_call_output", "call_id": "call_gone", "output": "1"},
            {"type": "message", "id": "msg_1", "role": "assistant",
             "content": [{"type": "output_text", "text": "let me check", "annotations": []}]},
            {"type": "reasoning", "id": "rs_1", "summary": [],
             "content": [{"type": "reasoning_text", "text": "thinking"}]},
            {"type": "function_call", "call_id": "call_kept", "name": "calc",
             "arguments": "{}", "status": "completed"},
            {"type": "function_call_output", "call_id": "call_kept", "output": "2"},
            {"type": "function_call", "call_id": "call_open", "name": "calc",
             "arguments": "{}", "status": "in_progress"},
        ]));

        let kept = from_turn_boundary(items);

        assert_eq!(
            kinds(&kept),
            [
                "reasoning",
                "function_call",
                "function_call_output",
                "function_call"
            ]
        );
    }

    /// A call with its output before the client's first message is the tail
    /// of the turn the cut split: the window begins at that message, not at
    /// the call, whichever row the cut landed on.
    #[test]
    fn from_turn_boundary_passes_a_call_with_its_output_before_the_first_client_message() {
        let items = items(serde_json::json!([
            {"type": "function_call", "call_id": "call_13", "name": "calc",
             "arguments": "{}", "status": "completed"},
            {"type": "function_call_output", "call_id": "call_13", "output": "1"},
            {"type": "message", "id": "msg_1", "role": "assistant",
             "content": [{"type": "output_text", "text": "the answer of turn 13", "annotations": []}]},
            {"type": "message", "id": "msg_2", "role": "user",
             "content": [{"type": "input_text", "text": "turn 14"}]},
            {"type": "function_call", "call_id": "call_14", "name": "calc",
             "arguments": "{}", "status": "completed"},
            {"type": "function_call_output", "call_id": "call_14", "output": "2"},
        ]));

        let kept = from_turn_boundary(items);

        assert_eq!(
            kinds(&kept),
            ["message:user", "function_call", "function_call_output"]
        );
    }

    /// A hosted call with its output, or with its failure, is a boundary; one
    /// still in progress is a call without its output and is none. A window
    /// with no boundary, and one already at a boundary, come back as they are.
    #[test]
    fn from_turn_boundary_takes_a_hosted_call_and_keeps_a_window_without_one() {
        let answer = |text: &str| {
            serde_json::json!({"type": "message", "id": "msg", "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}]})
        };
        let hosted = items(serde_json::json!([
            answer("the tail of a turn"),
            {"type": "mcp_call", "id": "mcp_1", "name": "search", "server_label": "docs",
             "arguments": "{}", "output": "found", "status": "completed"},
            answer("found it"),
        ]));
        assert_eq!(
            kinds(&from_turn_boundary(hosted)),
            ["mcp_call", "message:assistant"]
        );

        let failed = items(serde_json::json!([
            answer("the tail of a turn"),
            {"type": "mcp_call", "id": "mcp_1", "name": "search", "server_label": "docs",
             "arguments": "{}", "status": "failed"},
            answer("it failed"),
        ]));
        assert_eq!(
            kinds(&from_turn_boundary(failed)),
            ["mcp_call", "message:assistant"]
        );

        let in_progress = items(serde_json::json!([
            answer("the tail of a turn"),
            {"type": "mcp_call", "id": "mcp_1", "name": "search", "server_label": "docs",
             "arguments": "{}", "status": "in_progress"},
            answer("still looking"),
        ]));
        assert_eq!(
            kinds(&from_turn_boundary(in_progress)),
            ["message:assistant", "mcp_call", "message:assistant"]
        );

        let tail_only = items(serde_json::json!([
            answer("the tail of a turn"),
            {"type": "reasoning", "id": "rs_1", "summary": [],
             "content": [{"type": "reasoning_text", "text": "thinking"}]},
        ]));
        assert_eq!(
            kinds(&from_turn_boundary(tail_only)),
            ["message:assistant", "reasoning"]
        );

        let whole = items(serde_json::json!([
            {"type": "message", "id": "msg_1", "role": "user",
             "content": [{"type": "input_text", "text": "hi"}]},
            answer("hello"),
        ]));
        assert_eq!(
            kinds(&from_turn_boundary(whole)),
            ["message:user", "message:assistant"]
        );
    }

    #[test]
    fn from_turn_boundary_retains_additional_tools_from_trimmed_prefix() {
        let window = items(serde_json::json!([
            {"type": "function_call_output", "call_id": "call_gone", "output": "1"},
            {"type": "additional_tools", "id": "at_1", "role": "developer",
             "tools": [{"type": "function", "name": "exec_command", "parameters": {"type": "object"}}]},
            {"type": "message", "id": "msg_1", "role": "assistant",
             "content": [{"type": "output_text", "text": "tail", "annotations": []}]},
            {"type": "agent_message", "id": "am_1", "author": "/root", "recipient": "/root/worker",
             "content": [{"type": "input_text", "text": "run check"}]}
        ]));
        let kept = from_turn_boundary(window);
        assert_eq!(kinds(&kept), ["additional_tools", "agent_message"]);
    }

    /// The Responses API usage of a chat-style usage: both detail objects
    /// present, zero included, the cached and reasoning counts from the
    /// details the usage carries.
    #[test]
    fn response_usage_from_a_usage_carries_both_detail_objects() {
        let usage = serde_json::to_value(ResponseUsage::from(
            &Usage::from_counts(71, 16)
                .with_cached_tokens(5)
                .with_reasoning_tokens(3),
        ))
        .expect("a JSON usage");
        assert_eq!(
            usage,
            serde_json::json!({
                "input_tokens": 71,
                "output_tokens": 16,
                "total_tokens": 87,
                "input_tokens_details": {"cached_tokens": 5},
                "output_tokens_details": {"reasoning_tokens": 3},
            })
        );
        let plain = serde_json::to_value(ResponseUsage::from(&Usage::from_counts(71, 16)))
            .expect("a JSON usage");
        assert_eq!(
            plain["input_tokens_details"],
            serde_json::json!({"cached_tokens": 0})
        );
        assert_eq!(
            plain["output_tokens_details"],
            serde_json::json!({"reasoning_tokens": 0})
        );
    }

    /// `validate_metadata_pairs` holds the public API's bounds for any map of
    /// pairs: the pair count, the key and value lengths, and strings only,
    /// each under the public code; a map at the bounds passes.
    #[test]
    fn metadata_pairs_are_bounded_as_the_public_api_bounds_them() {
        let code = |pairs: Vec<(String, Value)>| {
            let map: serde_json::Map<String, Value> = pairs.into_iter().collect();
            validate_metadata_pairs(map.iter()).map_err(|error| error.code.to_string())
        };
        assert_eq!(
            code(
                (0..16)
                    .map(|i| (format!("{i:0>64}"), serde_json::json!("v".repeat(512))))
                    .collect()
            ),
            Ok(())
        );
        assert_eq!(
            code(
                (0..17)
                    .map(|i| (format!("k{i}"), serde_json::json!("v")))
                    .collect()
            ),
            Err("object_above_max_properties".to_string())
        );
        assert_eq!(
            code(vec![("k".repeat(65), serde_json::json!("v"))]),
            Err("string_above_max_length".to_string())
        );
        assert_eq!(
            code(vec![("k".to_string(), serde_json::json!("v".repeat(513)))]),
            Err("string_above_max_length".to_string())
        );
        for (value, named) in [
            (serde_json::json!({"nested": 1}), "an object"),
            (serde_json::json!(5), "a number"),
            (serde_json::json!(true), "a boolean"),
            (serde_json::json!(null), "null"),
            (serde_json::json!(["v"]), "an array"),
        ] {
            let map: serde_json::Map<String, Value> =
                [("k".to_string(), value)].into_iter().collect();
            let error = validate_metadata_pairs(map.iter())
                .expect_err("a value that is not a string is refused");
            assert_eq!(error.code, "invalid_type");
            let message = error.message.as_deref().unwrap_or_default();
            assert!(
                message.contains("'metadata.k'") && message.contains(named),
                "{message}"
            );
        }
    }

    /// Codex puts `client_metadata` on every request: it must parse, and it
    /// must not be forwarded to the workers.
    #[test]
    fn client_metadata_is_accepted_and_not_forwarded() {
        let request: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "input": "hi",
            "client_metadata": {"session_id": "s", "x-codex-window-id": "s:0"},
        }))
        .expect("client_metadata parses");
        assert_eq!(
            request
                .client_metadata
                .as_ref()
                .and_then(|m| m.get("session_id")),
            Some(&Value::from("s"))
        );
        let forwarded = serde_json::to_value(&request).expect("a JSON request");
        assert!(forwarded.get("client_metadata").is_none());
    }

    /// Lock `as_str()` to the canonical serde tag for the unit variants
    /// — drift between the two would produce inconsistent wire labels
    /// across dispatch paths and serializers.
    #[test]
    fn response_tool_as_str_matches_serde_tag_for_unit_variants() {
        for tool in [
            ResponseTool::Computer,
            ResponseTool::ApplyPatch(ApplyPatchTool::default()),
            ResponseTool::LocalShell,
        ] {
            let serialized = serde_json::to_value(&tool).unwrap();
            let serde_tag = serialized.get("type").and_then(|v| v.as_str()).unwrap();
            assert_eq!(tool.as_str(), serde_tag);
        }
    }

    const REASONING_EFFORT_TIERS: [ReasoningEffort; 7] = [
        ReasoningEffort::None,
        ReasoningEffort::Minimal,
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::Xhigh,
        ReasoningEffort::Max,
    ];

    /// `as_str`/`parse` must agree with the serde tag: the Chat pipeline
    /// receives the string form, and drift would change a tier in transit.
    #[test]
    fn reasoning_effort_str_forms_match_serde_tag() {
        for effort in REASONING_EFFORT_TIERS {
            let tag = serde_json::to_value(effort).unwrap();
            assert_eq!(tag, Value::String(effort.as_str().to_string()));
            assert_eq!(ReasoningEffort::parse(effort.as_str()), Some(effort));
            assert_eq!(
                serde_json::from_value::<ReasoningEffort>(tag).unwrap(),
                effort
            );
        }
        assert_eq!(ReasoningEffort::parse("bogus"), None);
    }

    /// Every OpenAI tier deserializes inside `reasoning`; an absent effort
    /// still defaults to medium.
    #[test]
    fn reasoning_param_accepts_every_openai_tier() {
        for tier in ["none", "minimal", "low", "medium", "high", "xhigh", "max"] {
            let param: ResponseReasoningParam =
                serde_json::from_value(serde_json::json!({ "effort": tier })).unwrap();
            assert_eq!(param.effort.map(ReasoningEffort::as_str), Some(tier));
        }
        let param: ResponseReasoningParam = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(param.effort, Some(ReasoningEffort::Medium));
    }

    /// The routing text of a Responses request: a text input as is; the
    /// items' text parts in order, joined by one space, images, files and
    /// refusals skipped; a simple message's string or its parts; a reasoning
    /// item's text.
    #[test]
    fn the_routing_text_reads_every_text_part_once_in_order() {
        let request = ResponsesRequest {
            input: ResponseInput::Items(vec![
                ResponseInputOutputItem::Message {
                    id: "m1".to_string(),
                    role: "user".to_string(),
                    content: vec![
                        ResponseContentPart::InputText {
                            text: "one".to_string(),
                        },
                        ResponseContentPart::InputImage {
                            detail: None,
                            file_id: None,
                            image_url: Some("https://a/1.png".to_string()),
                        },
                        ResponseContentPart::OutputText {
                            text: "two".to_string(),
                            annotations: vec![],
                            logprobs: None,
                        },
                        ResponseContentPart::Refusal {
                            refusal: "no".to_string(),
                        },
                    ],
                    status: None,
                    phase: None,
                },
                ResponseInputOutputItem::SimpleInputMessage {
                    content: StringOrContentParts::String("three".to_string()),
                    role: "user".to_string(),
                    r#type: None,
                    phase: None,
                },
                ResponseInputOutputItem::SimpleInputMessage {
                    content: StringOrContentParts::Array(vec![
                        ResponseContentPart::InputFile {
                            detail: None,
                            file_data: None,
                            file_id: Some("f".to_string()),
                            file_url: None,
                            filename: None,
                        },
                        ResponseContentPart::InputText {
                            text: "four".to_string(),
                        },
                    ]),
                    role: "user".to_string(),
                    r#type: None,
                    phase: None,
                },
                ResponseInputOutputItem::Reasoning {
                    id: Some("r1".to_string()),
                    summary: vec![],
                    content: vec![ResponseReasoningContent::ReasoningText {
                        text: "five".to_string(),
                    }],
                    encrypted_content: None,
                    status: None,
                },
            ]),
            ..Default::default()
        };
        assert_eq!(
            request.extract_text_for_routing(),
            "one two three four five"
        );

        let text = ResponsesRequest {
            input: ResponseInput::Text("plain".to_string()),
            ..Default::default()
        };
        assert_eq!(text.extract_text_for_routing(), "plain");
    }

    /// The instructions lead the routing text, as the worker renders them
    /// ahead of the input; empty instructions add nothing.
    #[test]
    fn routing_text_starts_with_the_instructions() {
        let text = ResponsesRequest {
            instructions: Some("You are terse.".to_string()),
            input: ResponseInput::Text("hi".to_string()),
            ..Default::default()
        };
        assert_eq!(text.extract_text_for_routing(), "You are terse. hi");
        assert_eq!(text.routing_text(), "You are terse. hi");

        let items = ResponsesRequest {
            instructions: Some("You are terse.".to_string()),
            input: ResponseInput::Items(vec![ResponseInputOutputItem::SimpleInputMessage {
                content: StringOrContentParts::String("hi".to_string()),
                role: "user".to_string(),
                r#type: None,
                phase: None,
            }]),
            ..Default::default()
        };
        assert_eq!(items.extract_text_for_routing(), "You are terse. hi");

        let empty = ResponsesRequest {
            instructions: Some(String::new()),
            input: ResponseInput::Text("hi".to_string()),
            ..Default::default()
        };
        assert_eq!(empty.extract_text_for_routing(), "hi");
    }

    /// Text-only content takes the text parts and refuses any other part,
    /// naming the first part it cannot carry.
    #[test]
    fn text_only_content_refuses_a_part_without_text() {
        let with_image = StringOrContentParts::Array(vec![
            ResponseContentPart::InputText {
                text: "a".to_string(),
            },
            ResponseContentPart::InputImage {
                detail: None,
                file_id: None,
                image_url: Some("https://a/1.png".to_string()),
            },
        ]);
        assert_eq!(
            with_image.to_text_only().unwrap_err(),
            "Unsupported content part type \"input_image\" in a function output for text-only backends: only text parts are carried as a tool result"
        );
        let with_file = StringOrContentParts::Array(vec![ResponseContentPart::InputFile {
            detail: None,
            file_data: None,
            file_id: Some("file_1".to_string()),
            file_url: None,
            filename: None,
        }]);
        assert_eq!(
            with_file.to_text_only().unwrap_err(),
            "Unsupported content part type \"input_file\" in a function output for text-only backends: only text parts are carried as a tool result"
        );

        let text = StringOrContentParts::Array(vec![
            ResponseContentPart::InputText {
                text: "a".to_string(),
            },
            ResponseContentPart::OutputText {
                text: "b".to_string(),
                annotations: vec![],
                logprobs: None,
            },
        ]);
        assert_eq!(text.to_text_only().unwrap(), "ab");
    }

    /// The normaliser takes an item by value: a bare `{role, content}` message
    /// becomes a message item carrying that content and role, and every other
    /// item comes back as it came.
    #[test]
    fn normalize_input_item_reshapes_a_bare_message_and_keeps_every_other_item() {
        let item = |body: Value| -> ResponseInputOutputItem {
            serde_json::from_value(body).expect("the input item deserializes")
        };
        let wire = |item: &ResponseInputOutputItem| serde_json::to_value(item).unwrap();

        let bare = normalize_input_item(item(
            serde_json::json!({"role": "user", "content": "continue", "phase": "commentary"}),
        ));
        let ResponseInputOutputItem::Message {
            id,
            role,
            content,
            status,
            phase,
        } = &bare
        else {
            panic!("a bare message becomes a message item, got {bare:?}");
        };
        assert!(id.starts_with("msg_"), "a generated message id, got {id}");
        assert_eq!(role, "user");
        assert_eq!(
            serde_json::to_value(content).unwrap(),
            serde_json::json!([{"type": "input_text", "text": "continue"}])
        );
        assert_eq!(status.as_deref(), Some("completed"));
        assert_eq!(*phase, Some(MessagePhase::Commentary));

        let parts = normalize_input_item(item(serde_json::json!({
            "role": "user",
            "content": [{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}]
        })));
        assert_eq!(
            wire(&parts)["content"],
            serde_json::json!([{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}]),
            "the parts move over in order"
        );

        let call = item(serde_json::json!({
            "type": "function_call", "id": "fc_1", "call_id": "call_1",
            "name": "lookup", "arguments": "{\"key\": \"k\"}"
        }));
        let before = wire(&call);
        assert_eq!(
            wire(&normalize_input_item(call)),
            before,
            "an item that is not a bare message is returned as it came"
        );
    }

    fn function_tool(name: &str) -> Value {
        serde_json::json!({"type": "function", "name": name, "parameters": {"type": "object"}})
    }

    fn namespace_tool(name: &str, members: &[String]) -> Value {
        let members: Vec<Value> = members.iter().map(|member| function_tool(member)).collect();
        serde_json::json!({"type": "namespace", "name": name, "description": "", "tools": members})
    }

    /// A request with top-level `tools`, the `inline` declarations of one
    /// input item and an allowed list of the function names `asked`.
    fn allowed_list_request(
        tools: Vec<Value>,
        inline: Vec<Value>,
        asked: &[String],
    ) -> ResponsesRequest {
        let allowed: Vec<Value> = asked
            .iter()
            .map(|name| serde_json::json!({"type": "function", "name": name}))
            .collect();
        serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "tools": tools,
            "tool_choice": {"type": "allowed_tools", "mode": "required", "tools": allowed},
            "input": [
                {"type": "additional_tools", "role": "developer", "tools": inline},
                {
                    "type": "message",
                    "id": "msg_user",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hi"}]
                }
            ]
        }))
        .expect("the request deserializes")
    }

    /// What the validation of a request answers about its tool choice: the
    /// code and the message of the refusal, or `None` where it has none.
    fn tool_choice_refusal(request: &ResponsesRequest) -> Option<(String, String)> {
        request.validate().err().and_then(|errors| {
            errors
                .field_errors()
                .values()
                .flat_map(|errors| errors.iter())
                .find(|error| error.code.starts_with("tool_choice"))
                .map(|error| {
                    (
                        error.code.to_string(),
                        error.message.as_deref().unwrap_or_default().to_owned(),
                    )
                })
        })
    }

    /// Validating a request whose allowed list names many functions reads the
    /// declared names a number of times that grows with the request, not with
    /// the list times the declarations: each declared name once.
    #[test]
    fn an_allowed_list_reads_the_declared_names_once() {
        const COUNT: usize = 1_024;
        // The 1,024 functions and the 1,024 inline members, each once.
        const READS: u64 = 2 * 1_024;
        let top: Vec<String> = (0..COUNT).map(|index| format!("top_{index:04}")).collect();
        let members: Vec<String> = (0..COUNT)
            .map(|index| format!("member_{index:04}"))
            .collect();
        let request = allowed_list_request(
            top.iter().map(|name| function_tool(name)).collect(),
            vec![namespace_tool("functions", &members)],
            &members,
        );

        let before = declared_names_read();
        let refusal = tool_choice_refusal(&request);
        let read = declared_names_read() - before;

        assert_eq!(refusal, None);
        assert!(
            read <= READS,
            "{read} declared names read for {COUNT} functions, {COUNT} inline members and \
             {COUNT} references"
        );
    }

    /// The declared names the validation reads to check an allowed list of the
    /// first `names` of 64 inline members, declared behind 8 functions.
    fn declared_names_read_for_a_list_of(names: usize) -> u64 {
        let top: Vec<String> = (0..8).map(|index| format!("top_{index}")).collect();
        let members: Vec<String> = (0..64).map(|index| format!("member_{index:02}")).collect();
        let request = allowed_list_request(
            top.iter().map(|name| function_tool(name)).collect(),
            vec![namespace_tool("functions", &members)],
            &members[..names],
        );

        let before = declared_names_read();
        let refusal = tool_choice_refusal(&request);
        let read = declared_names_read() - before;

        assert_eq!(refusal, None);
        read
    }

    /// An allowed list of 16 names searches the declarations for each
    /// reference: the n-th of 16 reads the 8 functions and n members.
    #[test]
    fn an_allowed_list_of_sixteen_names_searches_the_declarations() {
        assert_eq!(declared_names_read_for_a_list_of(16), 16 * 8 + 136);
    }

    /// An allowed list of more than 16 names reads each declared name once,
    /// up to the last one a reference names: the 8 functions and as many
    /// members as the list names.
    #[test]
    fn an_allowed_list_of_seventeen_names_reads_each_declared_name_once() {
        assert_eq!(declared_names_read_for_a_list_of(17), 8 + 17);
        assert_eq!(declared_names_read_for_a_list_of(40), 8 + 40);
        assert_eq!(declared_names_read_for_a_list_of(64), 8 + 64);
    }

    /// A long allowed list is refused for the first of its references that is
    /// not declared, alike where the declared names run out while a set holds
    /// the references and where the last references are compared one by one.
    #[test]
    fn a_long_allowed_list_is_refused_for_its_first_reference_that_is_not_declared() {
        let top: Vec<String> = (0..8).map(|index| format!("top_{index}")).collect();
        let members: Vec<String> = (0..64).map(|index| format!("member_{index:02}")).collect();
        let refusal = |asked: &[String]| {
            tool_choice_refusal(&allowed_list_request(
                top.iter().map(|name| function_tool(name)).collect(),
                vec![namespace_tool("functions", &members)],
                asked,
            ))
        };
        let not_found = |name: &str| {
            Some((
                "tool_choice_tool_not_found".to_owned(),
                format!(
                    "Invalid value for 'tool_choice.tools': tool '{name}' not found in 'tools'."
                ),
            ))
        };

        let declared = members[..40].to_vec();
        assert_eq!(refusal(&declared), None);
        let reversed: Vec<String> = declared.iter().rev().cloned().collect();
        assert_eq!(refusal(&reversed), None);

        for at in [0, 20, 39] {
            let mut asked = declared.clone();
            asked[at] = "undeclared".to_owned();
            assert_eq!(
                refusal(&asked),
                not_found("undeclared"),
                "a list of 40 with one undeclared name at {at}"
            );
        }

        let mut asked = declared.clone();
        asked[3] = "first_missing".to_owned();
        asked[39] = "later_missing".to_owned();
        assert_eq!(refusal(&asked), not_found("first_missing"));

        let mut asked = declared.clone();
        for (at, name) in asked.iter_mut().enumerate() {
            if at % 2 == 1 {
                *name = format!("undeclared_{at:02}");
            }
        }
        assert_eq!(refusal(&asked), not_found("undeclared_01"));
    }

    /// An allowed list of 17 references of which none is a function reference
    /// reads no declared name.
    #[test]
    fn an_allowed_list_with_no_function_reference_reads_no_declared_name() {
        let members: Vec<String> = (0..64).map(|index| format!("member_{index:02}")).collect();
        let mut request = allowed_list_request(
            vec![function_tool("top")],
            vec![namespace_tool("functions", &members)],
            &[],
        );
        let hosted =
            vec![serde_json::json!({"type": "file_search"}); SEARCHED_ALLOWED_REFERENCES + 1];
        request.tool_choice = Some(
            serde_json::from_value(serde_json::json!({
                "type": "allowed_tools",
                "mode": "required",
                "tools": hosted
            }))
            .expect("the tool choice deserializes"),
        );

        let before = declared_names_read();
        let refusal = tool_choice_refusal(&request);
        let read = declared_names_read() - before;

        assert_eq!(refusal, None);
        assert_eq!(read, 0);
    }

    /// An allowed list is accepted where every reference names a declared
    /// function or a function member of an inline `functions` namespace, and
    /// refused for the first reference that names neither, alike where the
    /// declarations are searched and where their names are read once.
    #[test]
    fn an_allowed_list_is_refused_for_its_first_reference_that_is_not_declared() {
        let names = |names: &[&str]| -> Vec<String> {
            names.iter().map(|name| (*name).to_owned()).collect()
        };
        let mut inline_functions = namespace_tool("functions", &names(&["inline_member"]));
        inline_functions["tools"]
            .as_array_mut()
            .expect("the members of the namespace")
            .push(serde_json::json!({"type": "custom", "name": "inline_custom"}));
        let request = |asked: &[String]| {
            allowed_list_request(
                vec![
                    function_tool("top"),
                    namespace_tool("functions", &names(&["top_member"])),
                ],
                vec![
                    function_tool("inline"),
                    inline_functions.clone(),
                    namespace_tool("other", &names(&["elsewhere"])),
                ],
                asked,
            )
        };
        let not_found = |name: &str| {
            Some((
                "tool_choice_tool_not_found".to_owned(),
                format!(
                    "Invalid value for 'tool_choice.tools': tool '{name}' not found in 'tools'."
                ),
            ))
        };
        for length in [SEARCHED_ALLOWED_REFERENCES, SEARCHED_ALLOWED_REFERENCES + 1] {
            let declared: Vec<String> = ["top", "inline", "inline_member"]
                .iter()
                .cycle()
                .take(length)
                .map(|name| (*name).to_owned())
                .collect();
            assert_eq!(
                tool_choice_refusal(&request(&declared)),
                None,
                "a list of {length} declared names"
            );

            for missing in ["top_member", "elsewhere", "inline_custom", "undeclared"] {
                for at in [0, length - 1] {
                    let mut asked = declared.clone();
                    asked[at] = missing.to_owned();
                    assert_eq!(
                        tool_choice_refusal(&request(&asked)),
                        not_found(missing),
                        "a list of {length} with {missing} at {at}"
                    );
                }
            }

            let mut asked = declared.clone();
            asked[1] = "first_missing".to_owned();
            asked[length - 1] = "later_missing".to_owned();
            assert_eq!(
                tool_choice_refusal(&request(&asked)),
                not_found("first_missing"),
                "a list of {length} with two names nothing declares"
            );
        }
    }

    #[test]
    fn direct_move_hot_tagged_items_and_simple_messages_match_derived_reader() {
        let cases = [
            r#"{"type":"message","id":"m1","role":"assistant","status":"completed","phase":"final_answer","content":[{"type":"output_text","text":"ok","annotations":[],"logprobs":null},{"type":"refusal","refusal":"no","text":"ignored"}]}"#,
            r#"{"content":[{"type":"input_text","text":"hi","file_id":"ignored"},{"type":"input_image","image_url":"https://e/a.png","detail":"original"}],"role":"user","id":"m2","type":"message"}"#,
            r#"{"role":"user","content":[{"type":"input_text","text":"a"},{"type":"input_file","filename":"f.pdf","detail":"high"}],"phase":"commentary"}"#,
            r#"{"type":"message","id":null,"role":"user","content":[{"type":"input_text","text":"hi"}]}"#,
            r#"{"type":"message","id":"m3","role":"assistant","phase":{"commentary":null},"content":[{"type":"output_text","text":"hi","annotations":[{"type":"url_citation","url":"https://e","title":"t","start_index":0,"end_index":1}]}]}"#,
            r#"{"type":"reasoning","id":null,"summary":null,"content":null,"encrypted_content":"enc","status":"completed"}"#,
            r#"{"summary":[{"text":"s","type":"summary_text"}],"content":[{"type":"reasoning_text","text":"r"}],"type":"reasoning"}"#,
            r#"{"arguments":"{}","call_id":"c1","name":"f","type":"function_call","id":"fc1","namespace":"ns","output":null,"status":"completed","caller":null}"#,
            r#"{"type":"function_call","call_id":"c2","name":"f","arguments":"{}","caller":{"type":"direct"}}"#,
            r#"{"type":"function_call","call_id":"c2b","name":"f","arguments":"{}","caller":{"type":"direct","caller_id":"ignored"}}"#,
            r#"{"type":"function_call","call_id":"c3","name":"f","arguments":"{}","caller":{"type":"program","caller_id":"p1"}}"#,
            r#"{"type":"function_call_output","call_id":"c1","output":"ok","status":"completed","arguments":123}"#,
            r#"{"output":[{"type":"input_text","text":"ok"},{"type":"input_image","file_id":"f1","detail":"auto"}],"type":"function_call_output","caller":{"type":"direct"}}"#,
            r#"{"type":"item_reference","id":"item_1"}"#,
            r#"{"type":"item_reference"}"#,
            r#"{"role":"user","content":[{"type":"input_text","text":"ok"},{"type":"input_image","detail":"bad"}]}"#,
            r#"{"role":"user","content":[{"type":"input_file","detail":"original"}]}"#,
            r#"{"type":"message","id":"m4","role":"user","content":[{"type":"input_text","text":"ok"},{"type":"output_text","text":"x","annotations":null}]}"#,
            r#"{"type":"message","id":"m5","role":"user","content":[{"type":"input_text","text":"ok"},{"type":"input_image","detail":"bad"}]}"#,
            r#"{"type":"function_call","name":"f","arguments":"{}"}"#,
            r#"{"type":"function_call_output","call_id":"c1"}"#,
            r#"{"type":"reasoning","summary":[{"type":"summary_text"}]}"#,
            r#"{"role":7,"content":"hi"}"#,
            r#"{"role":"user","content":"hi","phase":"bad"}"#,
            r#"{"role":"user","content":"hi","phase":{"commentary":null}}"#,
            r#"{"type":"message","id":"m6","role":"user","content":[{"type":"input_image","detail":{"auto":null}}]}"#,
            r#"{"type":"message","id":"m7","role":"assistant","content":[{"type":"output_text","text":"hi","logprobs":{"content":[]}}]}"#,
            r#"{"role":"user","content":[{"type":"input_file","filename":"a.pdf","detail":{"low":null}}]}"#,
            r#"{"type":"function_call","call_id":"c1","name":"f","caller":{"type":"program","caller_id":"p1"}}"#,
            r#"{"type":"function_call_output","call_id":"c1","caller":{"type":"program","caller_id":"p1"}}"#,
            r#"{"type":"mcp_approval_request","id":"mcpr_1","server_label":"docs","name":"search","arguments":"{}"}"#,
            r#"{"type":"unknown_future_item","id":"x"}"#,
            r#"{"\u0074ype":"message","id":"m8","role":"user","content":[{"\u0074ype":"input_text","\u0074ext":"caf\u00e9"}]}"#,
            r#"{"type":"message","id":"m9","role":"user","content":[{"type":"input_text","text":"0"},{"type":"input_text","text":"1"},{"type":"input_text","text":"2"},{"type":"input_text","text":"3"},{"type":"input_text","text":"4"},{"type":"input_text","text":"5"},{"type":"input_text","text":"6"},{"type":"input_text","text":"7"},{"type":"input_text","text":"8"},{"type":"input_image","image_url":"https://e/9.png","detail":"low"}]}"#,
        ];
        for raw in cases {
            let value: Value = serde_json::from_str(raw).expect("valid JSON");
            let from_derived = ResponseInputOutputItem::deserialize(&value)
                .ok()
                .map(|item| format!("{:?}", ResponseInput::Items(vec![item])));
            let wrapped = format!(r#"{{"model":"m","input":[{raw}]}}"#);
            let from_str = serde_json::from_str::<ResponsesRequest>(&wrapped)
                .ok()
                .map(|req| format!("{:?}", req.input));
            let from_val = serde_json::from_value::<ResponsesRequest>(
                serde_json::json!({"model": "m", "input": [value]}),
            )
            .ok()
            .map(|req| format!("{:?}", req.input));
            assert_eq!(from_str, from_derived, "from_str mismatch on {raw}");
            assert_eq!(from_val, from_derived, "from_value mismatch on {raw}");
        }

        let err = serde_json::from_str::<ResponsesRequest>(
            r#"{"model":"m","input":[{"type":"message","id":"m5","role":"user","content":[{"type":"input_text","text":"ok"},{"type":"input_image","detail":"bad"}]}]}"#,
        )
        .expect_err("bad detail at index 1");
        assert!(err.to_string().contains("content[1].detail"), "{err}");

        for bad in [
            r#"{"model":"m","input":[{"type":"function_call","call_id":"c","name":"f","arguments":"{}","extra":1e400}]}"#,
            r#"{"model":"m","input":[{"type":"function_call","call_id":"c","name":"f","arguments":"{}","extra":"\udc00"}]}"#,
            r#"{"model":"m","input":[{"type":"message","id":"m1","role":"user","content":[{"type":"input_text","text":"a","text":"b"}]}]}"#,
            r#"{"model":"m","input":[{"type":"function_call","call_id":"c","name":"f","arguments":"{}","caller":{"type":"direct","type":"direct"}}]}"#,
        ] {
            assert!(
                serde_json::from_str::<ResponsesRequest>(bad).is_err(),
                "expected refusal on {bad}"
            );
        }
    }

    #[test]
    fn routing_text_matches_extract_text_for_text_only_requests() {
        let plain: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "gpt-4o",
            "input": "plain text prompt"
        }))
        .unwrap();
        assert_eq!(plain.extract_text_for_routing(), "plain text prompt");
        assert_eq!(plain.routing_text(), plain.extract_text_for_routing());

        let with_text_prompt_vars: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "gpt-4o",
            "prompt": {
                "id": "pmpt_1",
                "variables": {
                    "name": "Alice",
                    "note": {"type": "input_text", "text": "vip"}
                }
            },
            "input": "hello"
        }))
        .unwrap();
        assert_eq!(with_text_prompt_vars.extract_text_for_routing(), "hello");
        assert_eq!(
            with_text_prompt_vars.routing_text(),
            with_text_prompt_vars.extract_text_for_routing()
        );

        let items_only_text: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "gpt-4o",
            "input": [
                {"type": "message", "id": "m1", "role": "user", "content": [
                    {"type": "input_text", "text": "one"},
                    {"type": "refusal", "refusal": "ignored refusal"}
                ]},
                {"role": "assistant", "content": [
                    {"type": "output_text", "text": "two"}
                ]},
                {"role": "user", "content": "three"},
                {"type": "reasoning", "id": "r1", "summary": [], "content": [
                    {"type": "reasoning_text", "text": "four"}
                ]},
                {"type": "agent_message", "author": "a", "recipient": "b", "content": [
                    {"type": "input_text", "text": "five"},
                    {"type": "encrypted_content", "encrypted_content": "opaque"}
                ]},
                {"type": "function_call_output", "call_id": "c1", "output": "tool text"},
                {"type": "custom_tool_call_output", "call_id": "c2", "output": [
                    {"type": "input_text", "text": "custom text"}
                ]},
                {"type": "compaction", "encrypted_content": "enc_hist"}
            ]
        }))
        .unwrap();
        assert_eq!(
            items_only_text.extract_text_for_routing(),
            "one two three four five"
        );
        assert_eq!(
            items_only_text.routing_text(),
            items_only_text.extract_text_for_routing()
        );

        // Preserve empty-string spacing semantics of extract_text_for_routing verbatim.
        let empty_parts: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "gpt-4o",
            "input": [
                {"role": "user", "content": ""},
                {"role": "user", "content": "after"}
            ]
        }))
        .unwrap();
        assert_eq!(empty_parts.extract_text_for_routing(), " after");
        assert_eq!(empty_parts.routing_text(), " after");
    }

    #[test]
    fn routing_text_marks_all_media_and_file_variants_without_changing_extract_text() {
        let make = |input: Value| -> ResponsesRequest {
            serde_json::from_value(serde_json::json!({
                "model": "gpt-4o",
                "input": input
            }))
            .unwrap()
        };
        let text = serde_json::json!({"type": "input_text", "text": "describe this"});
        let img_url = |url: &str| serde_json::json!({"type": "input_image", "image_url": url});
        let img_file = |id: &str| serde_json::json!({"type": "input_image", "file_id": id});
        let file_id = |id: &str| serde_json::json!({"type": "input_file", "file_id": id});
        let file_url = |url: &str| serde_json::json!({"type": "input_file", "file_url": url});
        let file_data = |data: &str| serde_json::json!({"type": "input_file", "filename": "a.pdf", "file_data": data});

        // Marker format: 16 lowercase hex chars repeated 16 times = 256 chars, placed inline.
        let inline = make(serde_json::json!([{
            "role": "user",
            "content": [text, img_url("https://example.com/a.png"), text]
        }]));
        assert_eq!(
            inline.extract_text_for_routing(),
            "describe this describe this"
        );
        let key = inline.routing_text();
        assert!(key.starts_with("describe this ") && key.ends_with(" describe this"));
        assert_eq!(key.len(), 14 + 256 + 14);
        let marker = &key[14..14 + 256];
        assert!(marker
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
        assert_eq!(marker, marker[..16].repeat(16));

        // Message (tagged with id) and SimpleInputMessage both emit identical markers.
        let tagged_msg = make(serde_json::json!([{
            "type": "message",
            "id": "msg_1",
            "role": "user",
            "content": [text, img_url("https://example.com/a.png"), text]
        }]));
        assert_eq!(tagged_msg.routing_text(), key);
        assert_eq!(
            tagged_msg.extract_text_for_routing(),
            "describe this describe this"
        );

        // InputImage: image_url, file_id, detail differences.
        let key_img_a = make(serde_json::json!([{"role": "user", "content": [img_url("https://example.com/a.png")]}])).routing_text();
        let key_img_b = make(serde_json::json!([{"role": "user", "content": [img_url("https://example.com/b.png")]}])).routing_text();
        let key_img_file_a =
            make(serde_json::json!([{"role": "user", "content": [img_file("file-a")]}]))
                .routing_text();
        let key_img_file_b =
            make(serde_json::json!([{"role": "user", "content": [img_file("file-b")]}]))
                .routing_text();
        let key_img_high = make(serde_json::json!([{"role": "user", "content": [
            {"type": "input_image", "image_url": "https://example.com/a.png", "detail": "high"}
        ]}]))
        .routing_text();
        let key_img_low = make(serde_json::json!([{"role": "user", "content": [
            {"type": "input_image", "image_url": "https://example.com/a.png", "detail": "low"}
        ]}]))
        .routing_text();
        assert_eq!(key_img_a.len(), 256);
        assert_ne!(key_img_a, key_img_b);
        assert_ne!(key_img_file_a, key_img_file_b);
        assert_ne!(key_img_high, key_img_low);
        assert_ne!(key_img_high, key_img_a);

        // InputFile: file_id, file_url, file_data, filename, detail differences.
        let key_file_id_a =
            make(serde_json::json!([{"role": "user", "content": [file_id("file-a")]}]))
                .routing_text();
        let key_file_url_a =
            make(serde_json::json!([{"role": "user", "content": [file_url("file-a")]}]))
                .routing_text();
        let key_file_data_a =
            make(serde_json::json!([{"role": "user", "content": [file_data("AAAA")]}]))
                .routing_text();
        let key_file_data_b =
            make(serde_json::json!([{"role": "user", "content": [file_data("BBBB")]}]))
                .routing_text();
        let key_file_detail_hi = make(serde_json::json!([{"role": "user", "content": [
            {"type": "input_file", "file_id": "file-a", "detail": "high"}
        ]}]))
        .routing_text();
        let key_file_detail_lo = make(serde_json::json!([{"role": "user", "content": [
            {"type": "input_file", "file_id": "file-a", "detail": "low"}
        ]}]))
        .routing_text();
        assert_ne!(key_file_id_a, key_file_url_a);
        assert_ne!(key_file_data_a, key_file_data_b);
        assert_ne!(key_file_detail_hi, key_file_detail_lo);

        // Cross-variant and cross-field domain separation.
        assert_ne!(
            key_img_file_a, key_file_id_a,
            "InputImage(file_id) and InputFile(file_id) must not collide"
        );
        let key_img_as_url =
            make(serde_json::json!([{"role": "user", "content": [img_url("file-a")]}]))
                .routing_text();
        assert_ne!(
            key_img_file_a, key_img_as_url,
            "InputImage file_id and image_url must not collide"
        );

        // FunctionCallOutput nested image/file parts emit markers without altering extract_text.
        let fn_out = |part: Value| {
            make(serde_json::json!([
                {"role": "user", "content": [text]},
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [
                        {"type": "input_text", "text": "tool caption"},
                        part
                    ]
                }
            ]))
        };
        assert_eq!(
            fn_out(img_url("https://example.com/1.png")).extract_text_for_routing(),
            "describe this"
        );
        assert_ne!(
            fn_out(img_url("https://example.com/1.png")).routing_text(),
            fn_out(img_url("https://example.com/2.png")).routing_text()
        );
        assert_ne!(
            fn_out(file_id("f1")).routing_text(),
            fn_out(file_id("f2")).routing_text()
        );
        assert!(!fn_out(img_url("https://example.com/1.png"))
            .routing_text()
            .contains("tool caption"));

        // CustomToolCallOutput nested image/file parts emit markers without altering extract_text.
        let custom_out = |part: Value| {
            make(serde_json::json!([
                {"role": "user", "content": [text]},
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_2",
                    "output": [
                        {"type": "input_text", "text": "custom caption"},
                        part
                    ]
                }
            ]))
        };
        assert_eq!(
            custom_out(img_url("https://example.com/1.png")).extract_text_for_routing(),
            "describe this"
        );
        assert_ne!(
            custom_out(img_url("https://example.com/1.png")).routing_text(),
            custom_out(img_url("https://example.com/2.png")).routing_text()
        );
        assert_ne!(
            custom_out(file_url("https://example.com/1.pdf")).routing_text(),
            custom_out(file_url("https://example.com/2.pdf")).routing_text()
        );

        // ComputerCallOutput screenshot emits marker distinct from InputImage.
        let screenshot = |url: &str| {
            make(serde_json::json!([{
                "type": "computer_call_output",
                "call_id": "comp_1",
                "output": {
                    "type": "computer_screenshot",
                    "image_url": url
                }
            }]))
        };
        let shot_a = screenshot("https://example.com/a.png");
        let shot_b = screenshot("https://example.com/b.png");
        assert_eq!(shot_a.extract_text_for_routing(), "");
        assert_eq!(shot_a.routing_text().len(), 256);
        assert_ne!(shot_a.routing_text(), shot_b.routing_text());
        assert_ne!(
            shot_a.routing_text(),
            key_img_a,
            "ComputerScreenshot and InputImage must not collide"
        );

        // ImageGenerationCall: base64 result, id-only reference, error JSON key order independence.
        let ig_res = |res: &str| {
            make(serde_json::json!([{
                "type": "image_generation_call",
                "id": "ig_1",
                "status": "completed",
                "result": res
            }]))
        };
        assert_eq!(ig_res("AAA").extract_text_for_routing(), "");
        assert_ne!(ig_res("AAA").routing_text(), ig_res("BBB").routing_text());
        let ig_ref_1 = make(serde_json::json!([{"type": "image_generation_call", "id": "ig_1"}]));
        let ig_ref_2 = make(serde_json::json!([{"type": "image_generation_call", "id": "ig_2"}]));
        assert_ne!(ig_ref_1.routing_text(), ig_ref_2.routing_text());
        assert_ne!(
            ig_res("https://example.com/a.png").routing_text(),
            key_img_a,
            "ImageGenerationCall and InputImage must not collide"
        );
        let ig_err_1 = make(serde_json::json!([{
            "type": "image_generation_call",
            "id": "ig_err",
            "status": "failed",
            "error": {"code": "bad_prompt", "message": "blocked"}
        }]));
        let ig_err_2 = make(serde_json::json!([{
            "type": "image_generation_call",
            "id": "ig_err",
            "status": "failed",
            "error": {"message": "blocked", "code": "bad_prompt"}
        }]));
        assert_eq!(
            ig_err_1.routing_text(),
            ig_err_2.routing_text(),
            "error JSON folding must be key-order independent"
        );

        // Prompt variables: images and files emit markers before input, preserve multi-turn prefix,
        // and distinguish variable names and domain from inline parts.
        let prompt_req = |vars: Value, input: Value| -> ResponsesRequest {
            serde_json::from_value(serde_json::json!({
                "model": "gpt-4o",
                "prompt": {"id": "pmpt_1", "variables": vars},
                "input": input
            }))
            .unwrap()
        };
        let p_img_a = prompt_req(
            serde_json::json!({"photo": img_url("https://example.com/a.png")}),
            serde_json::json!("analyze"),
        );
        let p_img_b = prompt_req(
            serde_json::json!({"photo": img_url("https://example.com/b.png")}),
            serde_json::json!("analyze"),
        );
        let p_img_renamed = prompt_req(
            serde_json::json!({"other": img_url("https://example.com/a.png")}),
            serde_json::json!("analyze"),
        );
        let p_file_a = prompt_req(
            serde_json::json!({"doc": file_id("file-a")}),
            serde_json::json!(""),
        );
        assert_eq!(p_img_a.extract_text_for_routing(), "analyze");
        assert!(p_img_a.routing_text().ends_with(" analyze"));
        assert_eq!(p_img_a.routing_text().len(), 256 + 1 + "analyze".len());
        assert_ne!(p_img_a.routing_text(), p_img_b.routing_text());
        assert_ne!(p_img_a.routing_text(), p_img_renamed.routing_text());
        assert_eq!(p_file_a.routing_text().len(), 256);
        assert_ne!(
            p_file_a.routing_text(),
            key_file_id_a,
            "PromptFile and InputFile must not collide"
        );

        // Multi-turn prefix stability when prompt carries media and input grows.
        let p_turn1 = prompt_req(
            serde_json::json!({
                "z_doc": file_id("file-z"),
                "a_img": img_url("https://example.com/a.png")
            }),
            serde_json::json!([{"role": "user", "content": "first question"}]),
        );
        let p_turn2 = prompt_req(
            serde_json::json!({
                "a_img": img_url("https://example.com/a.png"),
                "z_doc": file_id("file-z")
            }),
            serde_json::json!([
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "follow-up"}
            ]),
        );
        assert!(p_turn2.routing_text().starts_with(&p_turn1.routing_text()));
    }

    #[test]
    fn routing_text_sampling_metadata_caps_and_marker_limit() {
        let make = |input: Value| -> ResponsesRequest {
            serde_json::from_value(serde_json::json!({
                "model": "gpt-4o",
                "input": input
            }))
            .unwrap()
        };
        let mutate = |len: usize, pos: usize| -> String {
            let mut bytes = vec![b'A'; len];
            bytes[pos] = b'Z';
            String::from_utf8(bytes).unwrap()
        };

        // >1024B payload sampling catches mutations at head, middle, and tail,
        // even when metadata fields are huge.
        let long_meta = "M".repeat(4096);
        let base_payload = "A".repeat(4096);
        for (name, build) in [
            (
                "input_image",
                Box::new(|payload: &str| {
                    serde_json::json!([{"role": "user", "content": [{
                        "type": "input_image",
                        "file_id": long_meta,
                        "image_url": payload
                    }]}])
                }) as Box<dyn Fn(&str) -> Value>,
            ),
            (
                "input_file",
                Box::new(|payload: &str| {
                    serde_json::json!([{"role": "user", "content": [{
                        "type": "input_file",
                        "filename": long_meta,
                        "file_id": long_meta,
                        "file_url": long_meta,
                        "file_data": payload
                    }]}])
                }),
            ),
            (
                "computer_screenshot",
                Box::new(|payload: &str| {
                    serde_json::json!([{
                        "type": "computer_call_output",
                        "call_id": "c1",
                        "output": {
                            "type": "computer_screenshot",
                            "file_id": long_meta,
                            "image_url": payload
                        }
                    }])
                }),
            ),
            (
                "image_generation_call",
                Box::new(|payload: &str| {
                    serde_json::json!([{
                        "type": "image_generation_call",
                        "id": long_meta,
                        "action": long_meta,
                        "background": long_meta,
                        "output_format": long_meta,
                        "quality": long_meta,
                        "size": long_meta,
                        "revised_prompt": long_meta,
                        "result": payload
                    }])
                }),
            ),
        ] {
            let base_key = make(build(&base_payload)).routing_text();
            for pos in [0usize, 2048, 4095] {
                let mutated = mutate(4096, pos);
                assert_ne!(
                    make(build(&mutated)).routing_text(),
                    base_key,
                    "{name} must detect payload mutation at byte {pos} despite huge metadata"
                );
            }
        }

        // 32-marker cap: 32nd image still parts two keys, 33rd does not, and
        // appending a later turn preserves the earlier key as a prefix.
        let forty = |changed: usize| -> Vec<Value> {
            (0..40)
                .map(|i| {
                    serde_json::json!({
                        "type": "input_image",
                        "image_url": format!("https://example.com/cap-{i}-{}.png", i == changed)
                    })
                })
                .collect()
        };
        let req_for =
            |parts: Vec<Value>| make(serde_json::json!([{"role": "user", "content": parts}]));
        assert_ne!(
            req_for(forty(31)).routing_text(),
            req_for(forty(40)).routing_text()
        );
        assert_eq!(
            req_for(forty(32)).routing_text(),
            req_for(forty(40)).routing_text()
        );
        let mut next_turn = forty(40);
        next_turn.push(serde_json::json!({"type": "input_text", "text": "follow up"}));
        next_turn.push(serde_json::json!({
            "type": "input_image",
            "image_url": "https://example.com/turn2.png"
        }));
        assert!(req_for(next_turn)
            .routing_text()
            .starts_with(&req_for(forty(40)).routing_text()));

        // Prompt media variables share the 32-marker cap with input items.
        let mut vars = serde_json::Map::new();
        for i in 0..32 {
            vars.insert(
                format!("img_{i:02}"),
                serde_json::json!({
                    "type": "input_image",
                    "image_url": format!("https://example.com/p-{i}.png")
                }),
            );
        }
        let capped_by_prompt = |extra_url: &str| -> ResponsesRequest {
            serde_json::from_value(serde_json::json!({
                "model": "gpt-4o",
                "prompt": {"id": "pmpt_1", "variables": vars},
                "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": "ask"},
                    {"type": "input_image", "image_url": extra_url}
                ]}]
            }))
            .unwrap()
        };
        assert_eq!(
            capped_by_prompt("https://example.com/extra-a.png").routing_text(),
            capped_by_prompt("https://example.com/extra-b.png").routing_text()
        );

        // Bounded top-32 prompt variable selection picks the 32 lexicographically
        // smallest keys regardless of extra keys with larger names.
        let mut vars_over = vars.clone();
        vars_over.insert(
            "z_overflow_33".to_string(),
            serde_json::json!({
                "type": "input_image",
                "image_url": "https://example.com/overflow-a.png"
            }),
        );
        let req_over_a: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "gpt-4o",
            "prompt": {"id": "pmpt_1", "variables": vars_over},
            "input": "ask"
        }))
        .unwrap();
        let mut vars_over_b = vars.clone();
        vars_over_b.insert(
            "z_overflow_33".to_string(),
            serde_json::json!({
                "type": "input_image",
                "image_url": "https://example.com/overflow-b.png"
            }),
        );
        let req_over_b: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "gpt-4o",
            "prompt": {"id": "pmpt_1", "variables": vars_over_b},
            "input": "ask"
        }))
        .unwrap();
        assert_eq!(req_over_a.routing_text(), req_over_b.routing_text());

        let mut vars_smaller = vars;
        vars_smaller.insert(
            "a_first".to_string(),
            serde_json::json!({
                "type": "input_image",
                "image_url": "https://example.com/a-first.png"
            }),
        );
        let req_smaller: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "gpt-4o",
            "prompt": {"id": "pmpt_1", "variables": vars_smaller},
            "input": "ask"
        }))
        .unwrap();
        assert_ne!(req_smaller.routing_text(), req_over_a.routing_text());

        // Leading empty text piece before media preserves its leading separator,
        // staying distinct from media without a leading empty text piece.
        let with_leading_empty = make(serde_json::json!([{
            "role": "user",
            "content": [
                {"type": "input_text", "text": ""},
                {"type": "input_image", "file_id": "file-a"},
                {"type": "input_text", "text": "after"}
            ]
        }]))
        .routing_text();
        let without_leading_empty = make(serde_json::json!([{
            "role": "user",
            "content": [
                {"type": "input_image", "file_id": "file-a"},
                {"type": "input_text", "text": "after"}
            ]
        }]))
        .routing_text();
        assert_eq!(with_leading_empty, format!(" {without_leading_empty}"));

        // `instructions` leads both `extract_text_for_routing()` and
        // `routing_text()`, ahead of prompt media and input markers.
        let instructed_img: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "gpt-4o",
            "instructions": "Be terse.",
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": "https://example.com/a.png"},
                    {"type": "input_text", "text": "hi"}
                ]
            }]
        }))
        .unwrap();
        assert_eq!(instructed_img.extract_text_for_routing(), "Be terse. hi");
        let instructed_key = instructed_img.routing_text();
        assert!(instructed_key.starts_with("Be terse. "));
        assert!(instructed_key.ends_with(" hi"));
        assert_eq!(instructed_key.len(), "Be terse. ".len() + 256 + " hi".len());
    }

    #[test]
    fn flat_part_entries_match_derived_on_sentinels_duplicates_and_depth() {
        let cases = [
            r#"{"type":"message","role":"user","content":[{"type":"input_text","text":"ok","$serde_json::private::RawValue":"123","$serde_json::private::Number":"4"}]}"#,
            r#"{"type":"message","role":"user","content":[{"$serde_json::private::RawValue":"123"}]}"#,
            r#"{"type":"message","id":"m1","role":"assistant","content":[{"type":"output_text","text":"hi","annotations":[{"$serde_json::private::RawValue":"1"}]}]}"#,
            r#"{"type":"function_call","call_id":"c1","name":"f","arguments":"{}","caller":{"type":"program","caller_id":"p1","$serde_json::private::RawValue":"x"}}"#,
            r#"{"type":"message","role":"user","content":[{"type":"input_image","image_url":"u","detail":{"high":null,"extra":1}}]}"#,
            r#"{"type":"message","role":"user","content":[{"type":"input_image","image_url":"u","detail":{"bogus":null,"extra":1}}]}"#,
            r#"{"type":"message","role":"user","content":[{"type":"input_image","image_url":"u","detail":{}}]}"#,
            r#"{"type":"message","id":"m1","role":"user","content":[]}"#,
            r#"{"type":"reasoning","summary":[],"content":[]}"#,
            r#"{"type":"function_call_output","call_id":"c1","output":[]}"#,
        ];
        for raw in cases {
            let value: Value = serde_json::from_str(raw).expect("valid JSON");
            let from_derived = ResponseInputOutputItem::deserialize(&value)
                .ok()
                .map(|item| format!("{:?}", ResponseInput::Items(vec![item])));
            let wrapped = format!(r#"{{"model":"m","input":[{raw}]}}"#);
            let from_str = serde_json::from_str::<ResponsesRequest>(&wrapped)
                .ok()
                .map(|req| format!("{:?}", req.input));
            let from_val = serde_json::from_value::<ResponsesRequest>(
                serde_json::json!({"model": "m", "input": [value]}),
            )
            .ok()
            .map(|req| format!("{:?}", req.input));
            assert_eq!(from_str, from_derived, "from_str mismatch on {raw}");
            assert_eq!(from_val, from_derived, "from_value mismatch on {raw}");
        }

        // Duplicate key past the linear-scan threshold (>16 keys) inside a flat part object.
        let mut many_keys = String::from(r#"{"type":"input_text","text":"ok""#);
        for i in 0..18 {
            many_keys.push_str(&format!(r#","k{i}":1"#));
        }
        let dup_part = format!(
            r#"{{"model":"m","input":[{{"type":"message","role":"user","content":[{many_keys},"k0":2}}]}}]}}"#
        );
        let err = serde_json::from_str::<ResponsesRequest>(&dup_part).expect_err("dup >16 keys");
        assert!(err.to_string().contains("duplicate field `k0`"), "{err}");

        // Depth boundary parity against serde_json::Value across nested arrays inside a part.
        for depth in [120usize, 123, 124, 125, 126, 127, 128] {
            let nested = format!("{}{}", "[".repeat(depth), "]".repeat(depth));
            let body = format!(
                r#"{{"model":"m","input":[{{"type":"message","role":"user","content":[{{"type":"input_text","text":"ok","x":{nested}}}]}}]}}"#
            );
            let val_ok = serde_json::from_str::<Value>(&body).is_ok();
            let req_ok = serde_json::from_str::<ResponsesRequest>(&body).is_ok();
            assert_eq!(req_ok, val_ok, "depth {depth} mismatch");
        }
    }

    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn fast_json_structured_items_real_stock_parity() {
        use axum::{
            body::Body,
            extract::FromRequest,
            http::{header::CONTENT_TYPE, Request},
        };

        use crate::validated::ValidatedJson;

        async fn run(ct: &'static str, body: Vec<u8>) -> Result<Value, (u16, Vec<u8>)> {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, ct)
                .body(Body::from(body))
                .expect("request builds");
            match ValidatedJson::<ResponsesRequest>::from_request(req, &()).await {
                Ok(ValidatedJson(r)) => Ok(serde_json::to_value(&r).expect("serialize")),
                Err(resp) => {
                    let status = resp.status().as_u16();
                    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
                        .await
                        .expect("error body")
                        .to_vec();
                    Err((status, bytes))
                }
            }
        }

        let many = |n: usize| {
            let items: String = (0..n)
                .map(|i| format!(r#"{{"type":"message","role":"user","content":"m{i}"}}"#))
                .collect::<Vec<_>>()
                .join(",");
            format!(r#"{{"model":"m","input":[{items}]}}"#).into_bytes()
        };
        let mut cases: Vec<(&str, Vec<u8>)> = vec![
            ("items_1", many(1)),
            ("items_2", many(2)),
            ("items_4", many(4)),
            ("items_6", many(6)),
            ("items_20", many(20)),
            ("items_100", many(100)),
            ("empty_items_refused", br#"{"model":"m","input":[]}"#.to_vec()),
            ("empty_str_content_refused", br#"{"model":"m","input":[{"role":"user","content":""}]}"#.to_vec()),
            ("empty_parts_refused", br#"{"model":"m","input":[{"role":"user","content":[]}]}"#.to_vec()),
            ("invalid_role_refused", br#"{"model":"m","input":[{"role":"bogus","content":"hi"}]}"#.to_vec()),
            ("additional_tools_normalize", br#"{"model":"m","input":[{"role":"user","content":"hi"},{"type":"additional_tools","tools":[{"type":"function","name":"f","parameters":{"type":"object"}}]}]}"#.to_vec()),
            ("additional_tools_empty_name_refused", br#"{"model":"m","input":[{"role":"user","content":"hi"},{"type":"additional_tools","tools":[{"type":"function","name":"","parameters":{"type":"object"}}]}]}"#.to_vec()),
            ("dense_escapes", br#"{"model":"m","input":[{"type":"function_call","call_id":"c1","name":"f","arguments":"\"\\\/\b\f\n\r\t\u0041\uD83D\uDE80"}]}"#.to_vec()),
            ("escaped_keys_and_ws", b"{\"model\":\"m\",\"input\":[{\"\\u0074ype\" : \"message\" , \"\\u0072ole\" : \"user\" , \"\\u0063ontent\" : \"ok\"}]}".to_vec()),
            ("lone_high_surrogate", br#"{"model":"m","input":[{"role":"user","content":"\uD800"}]}"#.to_vec()),
            ("lone_low_surrogate", br#"{"model":"m","input":[{"role":"user","content":"\uDC00"}]}"#.to_vec()),
            ("plus_u_escape", br#"{"model":"m","input":[{"role":"user","content":"\u+041"}]}"#.to_vec()),
            ("raw_ctrl_byte", b"{\"model\":\"m\",\"input\":[{\"role\":\"user\",\"content\":\"a\x01b\"}]}".to_vec()),
            ("invalid_escape", br#"{"model":"m","input":[{"role":"user","content":"\x"}]}"#.to_vec()),
            ("lone_surrogate_in_resumed_ignored", br#"{"model":"m","input":[{"role":"user","content":"hi"},{"type":"item_reference","id":"ir_1","ignored":"\uD800"}]}"#.to_vec()),
            ("bad_delim_after_item0", br#"{"model":"m","input":[{"role":"user","content":"hi"} x]}"#.to_vec()),
            ("malformed_detail_brace_null", br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://a","detail":{"high":{null}}}]}]}"#.to_vec()),
            ("escaped_4k", format!(r#"{{"model":"m","input":[{{"role":"user","content":"{}"}}]}}"#, "hello world\\n".repeat(320)).into_bytes()),
        ];
        for len in [63usize, 64, 65, 500] {
            let pad = "a".repeat(len);
            cases.push((
                "len_boundary",
                format!(r#"{{"model":"m","input":[{{"role":"user","content":"{pad}🚀"}}]}}"#)
                    .into_bytes(),
            ));
        }
        for (prefix, item0) in [
            ("d_item0", ""),
            ("d_item1", r#"{"role":"user","content":"ok"},"#),
        ] {
            for total_depth in 126..=129usize {
                let inner = total_depth - 3;
                let mut body = format!(
                    r#"{{"model":"m","input":[{item0}{{"type":"tool_search_call","arguments":"#
                )
                .into_bytes();
                body.resize(body.len() + inner, b'[');
                body.resize(body.len() + inner, b']');
                body.extend_from_slice(b"}]}");
                cases.push((prefix, body));
            }
        }
        for (label, body) in cases {
            let fast = run("application/json", body.clone()).await;
            let stock = run("application/vnd.api+json", body).await;
            assert_eq!(fast, stock, "real-stock parity mismatch for {label}");
        }
    }
}
