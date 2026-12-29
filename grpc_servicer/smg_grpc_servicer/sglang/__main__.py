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
_ZMQ_PLUGIN = "smg-zmq"


def _check_managed_epd_plugin_allowed(enable_env: str, server_args) -> None:
    if os.environ.get(enable_env, "0") != "1":
        return
    allowed_raw = os.environ.get("SGLANG_PLUGINS", "")
    if not allowed_raw:
        return
    allowed = {entry.strip() for entry in allowed_raw.split(",") if entry.strip()}
    required = (
        (_MANAGED_EPD_PLUGIN,)
        if getattr(server_args, "encoder_only", False)
        else (_MANAGED_EPD_PLUGIN, _ZMQ_PLUGIN)
    )
    missing = [plugin for plugin in required if plugin not in allowed]
    if missing:
        from smg_grpc_servicer.rust_lifecycle import ServicerConfigError

        missing_list = ", ".join(missing)
        raise ServicerConfigError(
            f"{enable_env}=1 requires plugin(s) [{missing_list}], "
            f"but SGLANG_PLUGINS={allowed_raw!r} excludes them; add {missing_list} "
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
    from smg_grpc_servicer.sglang.start_defaults import remember_cli_argv, start_defaults_enabled

    load_plugins()
    server_args = prepare_server_args(argv)
    if (
        getattr(server_args, "tokenizer_path", None) is None
        and getattr(server_args, "model_path", None) is not None
    ):
        server_args.tokenizer_path = server_args.model_path
    configure_logger(server_args)
    try:
        _check_managed_epd_plugin_allowed(epd_plugin.ENABLE_ENV, server_args)
        remember_cli_argv(server_args, argv)
        start_defaults_enabled()
        epd_plugin.native_launch(_run_serve_grpc, server_args)
    except ServicerConfigError as error:
        raise configuration_exit(error, logger) from None
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
