"""
Scheduler process management for gRPC server.

This module handles launching and managing scheduler processes for the gRPC server,
including tensor parallelism, pipeline parallelism, and data parallelism configurations.
"""

import inspect
import logging
import multiprocessing as mp
import os
import signal

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.managers.data_parallel_controller import (
    run_data_parallel_controller_process,
)
from sglang.srt.managers.scheduler import run_scheduler_process
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import configure_logger, numa_utils
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

from smg_grpc_servicer.rust_lifecycle import READY_POLL_SECS
from smg_grpc_servicer.sglang import GRAMMAR_ATTRIBUTION_ENV, SERVICER_RANK_ENV

logger = logging.getLogger(__name__)

# SGLang 0.5.19 and 0.5.20 take the attention-CP and MoE ranks from the launcher,
# computed by their engine's own helper; 0.5.21 dropped them and derives them itself.
# 0.5.19's helper also takes `server_args` first; 0.5.20's reads the published config.
if "attn_cp_rank" in inspect.signature(run_scheduler_process).parameters:
    from sglang.srt.entrypoints.engine import _compute_parallelism_ranks

    _RANKS_NEED_SERVER_ARGS = (
        "server_args" in inspect.signature(_compute_parallelism_ranks).parameters
    )
else:
    _compute_parallelism_ranks = None
    _RANKS_NEED_SERVER_ARGS = False


def _scheduler_process_args(server_args, port_args, gpu_id, tp_rank, pp_rank, writer) -> tuple:
    """Positional arguments of `run_scheduler_process` for one rank, in the
    running release's order."""
    if _compute_parallelism_ranks is None:
        return (server_args, port_args, gpu_id, tp_rank, pp_rank, None, writer)
    if _RANKS_NEED_SERVER_ARGS:
        ranks = _compute_parallelism_ranks(server_args, tp_rank)
    else:
        ranks = _compute_parallelism_ranks(tp_rank)
    attn_cp_rank, moe_dp_rank, moe_ep_rank = ranks
    return (
        server_args,
        port_args,
        gpu_id,
        tp_rank,
        attn_cp_rank,
        moe_dp_rank,
        moe_ep_rank,
        pp_rank,
        None,  # dp_rank
        writer,
    )


class SchedulerStartError(RuntimeError):
    """A scheduler process did not start: it exited, closed its pipe or
    reported a failure before it was ready. The server answers it with a
    named exit instead of a traceback."""


def run_scheduler_with_signal_handling(*args, **kwargs):
    """
    Wrapper for run_scheduler_process that ignores SIGINT.

    The scheduler process should not handle Ctrl+C - it should only terminate
    when the parent gRPC server exits (via kill_itself_when_parent_died).

    Args:
        *args: Positional arguments for run_scheduler_process
        **kwargs: Keyword arguments for run_scheduler_process
    """
    # Ignore SIGINT in this subprocess - let the parent handle it
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    # Now run the actual scheduler process
    run_scheduler_process(*args, **kwargs)


def terminate_scheduler_processes(scheduler_procs: list[mp.Process]) -> None:
    """Terminate and reap scheduler processes without abandoning later ranks."""
    for i, proc in enumerate(scheduler_procs):
        try:
            if proc.is_alive():
                logger.info(f"Terminating scheduler process {i}...")
                proc.terminate()
            proc.join(timeout=2.0)
            if proc.is_alive():
                logger.warning(f"Scheduler process {i} did not terminate, killing...")
                proc.kill()
                proc.join(timeout=1.0)
        except Exception:
            logger.exception(f"Failed to terminate scheduler process {i}")

    logger.info("All scheduler processes terminated")


def launch_scheduler_process_only(
    server_args: ServerArgs,
    port_args: PortArgs | None = None,
) -> tuple[dict, PortArgs, list[mp.Process]]:
    """
    Launch only the scheduler process(es) without tokenizer/detokenizer.

    This function handles all scheduler startup logic including:
    - Tensor parallelism (tp_size)
    - Pipeline parallelism (pp_size)
    - Data parallelism (dp_size)
    - Multi-node distributed setup

    Args:
        server_args: Server configuration
        port_args: Port configuration (created if None)

    Returns:
        Tuple of (scheduler_info, port_args, scheduler_processes):
        - scheduler_info: Dict with model metadata and configuration
        - port_args: Port configuration used for IPC
        - scheduler_processes: List of launched scheduler Process objects

    Raises:
        RuntimeError: If any scheduler process fails to initialize
    """
    # No-op after serve_grpc publishes its config; resolves for direct callers.
    server_args.resolve_once()

    # Configure global environment
    configure_logger(server_args)
    server_args.check_server_args()

    # Fix CUDA multiprocessing issues - must be called before any CUDA operations
    mp.set_start_method("spawn", force=True)

    # The scheduler ranks load this package's SGLang plugin; with this set they
    # name the abort of a request whose grammar rejected a sampled token (see
    # `zmq_plugin.register_grammar_attribution`), which the servicer answers as
    # the constraint failing (`utils.grammar_abort`). Inherited by every rank,
    # the data-parallel controller's included.
    os.environ.setdefault(GRAMMAR_ATTRIBUTION_ENV, "1")
    # The marker of a servicer's rank: under it the plugin closes the
    # scheduler's metrics socket, which nothing here reads
    # (`zmq_plugin.close_unread_metrics`). Written whatever the environment
    # held, so it cannot be turned off from outside.
    os.environ[SERVICER_RANK_ENV] = "1"

    # Allocate ports for inter-process communications
    if port_args is None:
        port_args = PortArgs.init_new(server_args)
    logger.info(f"{server_args=}")

    scheduler_procs = []
    try:
        scheduler_info = _start_scheduler_processes(
            server_args,
            port_args,
            scheduler_procs,
        )
    except BaseException:
        terminate_scheduler_processes(scheduler_procs)
        raise

    return scheduler_info, port_args, scheduler_procs


def _start_scheduler_processes(
    server_args: ServerArgs,
    port_args: PortArgs,
    scheduler_procs: list[mp.Process],
) -> dict:
    """Start scheduler processes and wait for every ready handshake."""

    # Resolution preserves raw inputs; use the topology the engine will run.
    cfg = resolved_view(server_args)

    if cfg.dp_size == 1 and cfg.ep_join_mode != "scale":
        # Single data parallel group - launch TP/PP schedulers
        memory_saver_adapter = TorchMemorySaverAdapter.create(enable=cfg.enable_memory_saver)
        scheduler_pipe_readers = []

        # Calculate TP/PP distribution across nodes
        nnodes_per_tp_group = max(cfg.nnodes // cfg.pp_size, 1)
        tp_size_per_node = cfg.tp_size // nnodes_per_tp_group
        tp_rank_range = range(
            tp_size_per_node * (cfg.node_rank % nnodes_per_tp_group),
            tp_size_per_node * (cfg.node_rank % nnodes_per_tp_group + 1),
        )

        pp_size_per_node = max(cfg.pp_size // cfg.nnodes, 1)
        pp_rank_range = range(
            pp_size_per_node * (cfg.node_rank // nnodes_per_tp_group),
            pp_size_per_node * (cfg.node_rank // nnodes_per_tp_group + 1),
        )

        # Launch scheduler for each TP/PP rank combination
        for pp_rank in pp_rank_range:
            for tp_rank in tp_rank_range:
                reader, writer = mp.Pipe(duplex=False)

                # SGLang leaves the PP offset unstepped, which can collide with TP ranks.
                gpu_id = (
                    cfg.base_gpu_id
                    + ((pp_rank % pp_size_per_node) * tp_size_per_node * cfg.gpu_id_step)
                    + (tp_rank % tp_size_per_node) * cfg.gpu_id_step
                )

                proc = mp.Process(
                    target=run_scheduler_with_signal_handling,
                    args=_scheduler_process_args(
                        server_args, port_args, gpu_id, tp_rank, pp_rank, writer
                    ),
                )

                with (
                    memory_saver_adapter.configure_subprocess(),
                    numa_utils.configure_subprocess(server_args, gpu_id),
                ):
                    proc.start()
                    scheduler_procs.append(proc)
                # The rank holds its end of the pipe; this one closes, so a rank
                # that dies before reporting shows as EOF on the reader instead
                # of a wait that never ends.
                writer.close()

                scheduler_pipe_readers.append(reader)
    else:
        # Data parallelism - launch data parallel controller
        reader, writer = mp.Pipe(duplex=False)
        scheduler_pipe_readers = [reader]

        proc = mp.Process(
            target=run_data_parallel_controller_process,
            args=(server_args, port_args, writer),
        )
        proc.start()
        scheduler_procs.append(proc)
        writer.close()

    # TODO(CatherineSue): handle cases for multi-node

    # Wait for all scheduler processes to be ready: polling, so a process that
    # dies during its start (a weight load that fails, a crash) is noticed and
    # the launch fails, instead of a wait on a report that never comes.
    scheduler_infos = []
    for i, reader in enumerate(scheduler_pipe_readers):
        while not reader.poll(READY_POLL_SECS):
            dead = next((proc for proc in scheduler_procs if not proc.is_alive()), None)
            if dead is not None:
                dead.join(timeout=1.0)
                raise SchedulerStartError(
                    f"Scheduler process {dead.pid} exited with code {dead.exitcode} "
                    "before it was ready"
                )
        try:
            data = reader.recv()
        except EOFError:
            logger.error(f"Rank {i} scheduler is dead. Please check if there are relevant logs.")
            scheduler_procs[i].join()
            logger.error(f"Exit code: {scheduler_procs[i].exitcode}")
            raise SchedulerStartError(f"Failed to initialize scheduler rank {i}")

        if data.get("status") != "ready":
            raise SchedulerStartError(
                f"Scheduler rank {i} initialization failed: {data.get('error', 'Unknown error')}"
            )
        scheduler_infos.append(data)

    logger.info(f"All {len(scheduler_procs)} scheduler process(es) initialized successfully")

    # Return the first scheduler's info (they should all be the same)
    return scheduler_infos[0]
