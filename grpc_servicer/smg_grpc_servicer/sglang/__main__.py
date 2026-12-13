"""CLI entrypoint for the SGLang gRPC server.

Usage::

    python -m smg_grpc_servicer.sglang --model-path <model> --host 0.0.0.0 --port 50051

Loads SGLang plugins so ``--servicer-impl {python,rust}``, ``--metrics-port``,
and ``--metrics-host`` join SGLang's :class:`ServerArgs` parser, then runs
:func:`smg_grpc_servicer.sglang.server.serve_grpc` directly. Unlike
``sglang.launch_server --grpc-mode`` (which SGLang 1.0+ restricts to
``--encoder-only``), this entrypoint works across SGLang releases without
passing ``--grpc-mode``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys


def main(argv: list[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    )

    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    from smg_grpc_servicer.sglang.server import serve_grpc

    load_plugins()
    server_args = prepare_server_args(argv)
    try:
        asyncio.run(serve_grpc(server_args))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
