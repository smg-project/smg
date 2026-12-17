"""Infrastructure for parallel GPU test execution."""

from .constants import (  # Enums; Convenience sets; Fixture parameters; Defaults; Environment variables
    BRAVE_MCP_HOST,
    BRAVE_MCP_PORT,
    BRAVE_MCP_URL,
    CLOUD_RUNTIMES,
    DEFAULT_HOST,
    DEFAULT_MODEL,
    DEFAULT_ROUTER_TIMEOUT,
    DEFAULT_RUNTIME,
    DEFAULT_STARTUP_TIMEOUT,
    ENV_BACKENDS,
    ENV_CONNECTION_MODE,
    ENV_EXTERNAL_WORKERS,
    ENV_EXTERNAL_WORKERS_FLUSH_CACHE,
    ENV_GRAND_CENTRAL,
    ENV_HOST,
    ENV_MODEL,
    ENV_MODELS,
    ENV_RUNTIME,
    ENV_SHOW_ROUTER_LOGS,
    ENV_SHOW_WORKER_LOGS,
    ENV_SKIP_BACKEND_SETUP,
    ENV_SKIP_MODEL_POOL,
    ENV_STARTUP_TIMEOUT,
    HEALTH_CHECK_INTERVAL,
    LOCAL_MODES,
    LOCAL_RUNTIMES,
    LOG_SEPARATOR_WIDTH,
    MAX_RETRY_ATTEMPTS,
    MOCK_MCP_HOST,
    PARAM_BACKEND_ROUTER,
    PARAM_MODEL,
    PARAM_SETUP_BACKEND,
    RUNTIME_LABELS,
    ConnectionMode,
    Runtime,
    WorkerType,
    default_host,
    effective_startup_timeout,
    get_connection_mode_override,
    get_grand_central,
    get_mm_processing,
    get_mock_wire,
    get_runtime,
    get_servicer_impl,
    get_servicer_impl_setting,
    get_startup_timeout,
    get_zmq_engine_count,
    host_port,
    is_mlx,
    is_sglang,
    is_trtllm,
    is_vllm,
)
from .external_workers import (
    ExternalWorkerAttachError,
    ExternalWorkerEntry,
    ExternalWorkerRegistry,
    load_external_workers,
)
from .gateway import Gateway, WorkerInfo, launch_cloud_gateway
from .gpu_monitor import GPUMonitor
from .gpu_monitor import should_monitor as should_monitor_gpu
from .mm_processing import assert_mm_processing
from .model_specs import (  # Default model paths; Model groups
    CHAT_MODELS,
    DEFAULT_EMBEDDING_MODEL_PATH,
    DEFAULT_ENABLE_THINKING_MODEL_PATH,
    DEFAULT_GPT_OSS_MODEL_PATH,
    DEFAULT_MISTRAL_FUNCTION_CALLING_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_QWEN_FUNCTION_CALLING_MODEL_PATH,
    DEFAULT_REASONING_MODEL_PATH,
    DEFAULT_SMALL_MODEL_PATH,
    EMBEDDING_MODELS,
    FUNCTION_CALLING_MODELS,
    MODEL_SPECS,
    REASONING_MODELS,
    THIRD_PARTY_MODELS,
)
from .process_utils import (
    detect_ib_device,
    detect_rdma_fabric_device_names,
    detect_rdma_fabric_devices,
    get_open_port,
    kill_process_tree,
    release_port,
    terminate_process,
    wait_for_health,
    wait_for_workers_ready,
)
from .run_eval import run_eval
from .worker import Worker, start_workers, stop_workers, worker_startup_timeout
from .worker_pool import WorkerPool, cleanup_pool, get_pool

__all__ = [
    # Enums
    "ConnectionMode",
    "WorkerType",
    "Runtime",
    # Convenience sets
    "LOCAL_MODES",
    "LOCAL_RUNTIMES",
    "CLOUD_RUNTIMES",
    # Fixture params
    "PARAM_SETUP_BACKEND",
    "PARAM_BACKEND_ROUTER",
    "PARAM_MODEL",
    # Defaults
    "DEFAULT_MODEL",
    "DEFAULT_HOST",
    "default_host",
    "host_port",
    "BRAVE_MCP_HOST",
    "BRAVE_MCP_PORT",
    "BRAVE_MCP_URL",
    "MOCK_MCP_HOST",
    "DEFAULT_RUNTIME",
    "DEFAULT_STARTUP_TIMEOUT",
    "DEFAULT_ROUTER_TIMEOUT",
    "HEALTH_CHECK_INTERVAL",
    "MAX_RETRY_ATTEMPTS",
    "LOG_SEPARATOR_WIDTH",
    "RUNTIME_LABELS",
    # Env vars
    "ENV_MODELS",
    "ENV_BACKENDS",
    "ENV_MODEL",
    "ENV_RUNTIME",
    "ENV_CONNECTION_MODE",
    "ENV_EXTERNAL_WORKERS",
    "ENV_EXTERNAL_WORKERS_FLUSH_CACHE",
    "ENV_GRAND_CENTRAL",
    "ENV_HOST",
    "ENV_STARTUP_TIMEOUT",
    "ENV_SKIP_MODEL_POOL",
    "ENV_SKIP_BACKEND_SETUP",
    "ENV_SHOW_ROUTER_LOGS",
    "ENV_SHOW_WORKER_LOGS",
    # Runtime helpers
    "effective_startup_timeout",
    "get_runtime",
    "get_startup_timeout",
    "get_connection_mode_override",
    "get_grand_central",
    "get_mm_processing",
    "get_mock_wire",
    "assert_mm_processing",
    "get_servicer_impl",
    "get_servicer_impl_setting",
    "get_zmq_engine_count",
    "is_vllm",
    "is_sglang",
    "is_trtllm",
    "is_mlx",
    # Port utilities
    "get_open_port",
    "release_port",
    # Process utilities
    "kill_process_tree",
    "terminate_process",
    "wait_for_health",
    "wait_for_workers_ready",
    "detect_ib_device",
    "detect_rdma_fabric_devices",
    "detect_rdma_fabric_device_names",
    # GPU monitoring
    "GPUMonitor",
    "should_monitor_gpu",
    # Worker management
    "Worker",
    "start_workers",
    "stop_workers",
    "worker_startup_timeout",
    # Session-scoped worker cache
    "WorkerPool",
    "get_pool",
    "cleanup_pool",
    "ExternalWorkerAttachError",
    "ExternalWorkerEntry",
    "ExternalWorkerRegistry",
    "load_external_workers",
    "MODEL_SPECS",
    # Gateway
    "Gateway",
    "WorkerInfo",
    "launch_cloud_gateway",
    # Mock MCP server (for builtin-tool e2e tests)
    "MockMcpServer",
    "mock_mcp_server",
    "IMAGE_GENERATION_PNG_BASE64",
    # Default model paths
    "DEFAULT_MODEL_PATH",
    "DEFAULT_SMALL_MODEL_PATH",
    "DEFAULT_REASONING_MODEL_PATH",
    "DEFAULT_ENABLE_THINKING_MODEL_PATH",
    "DEFAULT_QWEN_FUNCTION_CALLING_MODEL_PATH",
    "DEFAULT_MISTRAL_FUNCTION_CALLING_MODEL_PATH",
    "DEFAULT_GPT_OSS_MODEL_PATH",
    "DEFAULT_EMBEDDING_MODEL_PATH",
    # Model groups
    "CHAT_MODELS",
    "EMBEDDING_MODELS",
    "REASONING_MODELS",
    "FUNCTION_CALLING_MODELS",
    "THIRD_PARTY_MODELS",
    # Evaluation
    "run_eval",
]

# The mock MCP server is only used by the agentic (responses) lane and drags
# in the `mcp` SDK at import time. Resolve its symbols lazily so infra
# consumers that never touch it — model download, chat/router lanes — keep
# working even when the venv's `mcp` lacks `mcp.server.fastmcp` (e.g.
# TensorRT-LLM's `pip install --pre` resolving mcp to a 2.x pre-release,
# which removed the module).
_LAZY_MOCK_MCP = ("IMAGE_GENERATION_PNG_BASE64", "MockMcpServer", "mock_mcp_server")


def __getattr__(name: str) -> object:
    if name in _LAZY_MOCK_MCP:
        from . import mock_mcp

        return getattr(mock_mcp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
