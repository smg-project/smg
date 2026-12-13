"""CLI entrypoint for the SGLang gRPC server.

Usage::

    python -m smg_grpc_servicer.sglang --model-path <model> --host 0.0.0.0 --port 50051

Loads SGLang plugins so ``--servicer-impl {python,rust}``, ``--metrics-port``,
and ``--metrics-host`` join SGLang's :class:`ServerArgs` parser, configures
SGLang's logger from ``server_args``, and runs
:func:`smg_grpc_servicer.sglang.server.serve_grpc` directly (or delegates to
:func:`smg_grpc_servicer.sglang.epd_launcher.run_server` when
``SMG_SGLANG_EPD=1``). Unlike ``sglang.launch_server --grpc-mode`` (which
SGLang 1.0+ restricts to ``--encoder-only``), this entrypoint works across
SGLang releases without passing ``--grpc-mode``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys

logger = logging.getLogger("smg_grpc_servicer.sglang")
_MANAGED_EPD_PLUGIN = "smg-managed-epd"


def _check_managed_epd_plugin_allowed(enable_env: str) -> None:
    if os.environ.get(enable_env, "0") != "1":
        return
    allowed_raw = os.environ.get("SGLANG_PLUGINS", "")
    if not allowed_raw:
        return
    allowed = {entry.strip() for entry in allowed_raw.split(",") if entry.strip()}
    if _MANAGED_EPD_PLUGIN not in allowed:
        from smg_grpc_servicer.rust_lifecycle import ServicerConfigError

        raise ServicerConfigError(
            f"{enable_env}=1 requires the {_MANAGED_EPD_PLUGIN!r} plugin, "
            f"but SGLANG_PLUGINS={allowed_raw!r} excludes it; add {_MANAGED_EPD_PLUGIN} "
            "to SGLANG_PLUGINS or unset SGLANG_PLUGINS"
        )


def _run_serve_grpc(server_args) -> None:
    from smg_grpc_servicer.rust_lifecycle import ServicerConfigError, configuration_exit
    from smg_grpc_servicer.sglang.rust import servicer_impl_source
    from smg_grpc_servicer.sglang.server import serve_grpc

    if getattr(server_args, "enable_metrics", False):
        try:
            impl, _ = servicer_impl_source(server_args)
        except ServicerConfigError as error:
            raise configuration_exit(error, logger) from None
        if impl == "python":
            raise configuration_exit(
                ServicerConfigError(
                    "--enable-metrics with --servicer-impl python is not supported by "
                    "`python -m smg_grpc_servicer.sglang` (no HTTP sidecar is attached); "
                    "use --servicer-impl rust, or launch via `sglang serve --grpc-mode` "
                    "on SGLang < 1.0"
                ),
                logger,
            )

    asyncio.run(serve_grpc(server_args))


def main(argv: list[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]

    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import configure_logger, kill_process_tree

    from smg_grpc_servicer.rust_lifecycle import ServicerConfigError, configuration_exit
    from smg_grpc_servicer.sglang import epd_plugin

    load_plugins()
    server_args = prepare_server_args(argv)
    if (
        getattr(server_args, "tokenizer_path", None) is None
        and getattr(server_args, "model_path", None) is not None
    ):
        server_args.tokenizer_path = server_args.model_path
    configure_logger(server_args)
    try:
        _check_managed_epd_plugin_allowed(epd_plugin.ENABLE_ENV)
        epd_plugin.native_launch(_run_serve_grpc, server_args)
    except ServicerConfigError as error:
        raise configuration_exit(error, logger) from None
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
