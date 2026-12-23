"""The SGLang plugin's hooks, driven with fakes (no SGLang needed)."""

import dataclasses
from types import SimpleNamespace

import pytest

# The plugin's wire module imports pyzmq and msgspec (SGLang's own deps). The
# plain unit-test job installs msgspec but not pyzmq and skips this module;
# the SGLang ZMQ e2e lane runs it.
pytest.importorskip("msgspec")
pytest.importorskip("zmq")
from smg_grpc_servicer.sglang import zmq_plugin  # noqa: E402
from smg_grpc_servicer.sglang.zmq_msgpack import MsgpackRecvSocket, MsgpackSendSocket  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(zmq_plugin, "_state", zmq_plugin._State())
    monkeypatch.delenv(zmq_plugin.HANDSHAKE_ENV, raising=False)
    monkeypatch.delenv(zmq_plugin.ENGINE_INDEX_ENV, raising=False)
    monkeypatch.delenv(zmq_plugin.GRAMMAR_ATTRIBUTION_ENV, raising=False)


def test_register_is_inert_without_the_launcher_env():
    # No import of sglang, no hooks: a plain SGLang install stays untouched.
    assert zmq_plugin.active() is False
    assert zmq_plugin.attributes_grammar_aborts() is False
    zmq_plugin.register()


@pytest.mark.parametrize("available", [False, True])
def test_optional_media_broadcast_hook_requires_engine_support(monkeypatch, available):
    """Older engines keep inline broadcast without registering a missing method."""
    import sys

    from smg_grpc_servicer.sglang import mm_broadcast

    registered = []
    registry = SimpleNamespace(register=lambda *args: registered.append(args))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        SimpleNamespace(HookRegistry=registry, HookType=SimpleNamespace(AROUND=1, AFTER=2)),
    )
    monkeypatch.setattr(zmq_plugin, "attributes_grammar_aborts", lambda: False)
    monkeypatch.setattr(zmq_plugin, "active", lambda: True)
    monkeypatch.setattr(zmq_plugin, "_resolves", lambda target: available)
    monkeypatch.setattr(mm_broadcast, "enabled", lambda: True)
    zmq_plugin.register()
    media_hooks = [entry for entry in registered if entry[1] is mm_broadcast.broadcast_with_shm]
    assert len(media_hooks) == int(available)


def test_grammar_attribution_registers_under_either_env(monkeypatch):
    # The handshake implies it (the ZMQ wire carries the name); the Python
    # servicer asks for it alone, for the finish dicts it reads.
    monkeypatch.setenv(zmq_plugin.HANDSHAKE_ENV, "tcp://127.0.0.1:1")
    assert zmq_plugin.attributes_grammar_aborts() is True
    monkeypatch.delenv(zmq_plugin.HANDSHAKE_ENV)
    monkeypatch.setenv(zmq_plugin.GRAMMAR_ATTRIBUTION_ENV, "1")
    assert zmq_plugin.active() is False
    assert zmq_plugin.attributes_grammar_aborts() is True
    monkeypatch.setenv(zmq_plugin.GRAMMAR_ATTRIBUTION_ENV, "0")
    assert zmq_plugin.attributes_grammar_aborts() is False


class _Finish:
    """A stand-in for the scheduler's ``FINISH_ABORT``: a message, a status
    and the ``err_type`` its finish dict carries."""

    def __init__(self, message="Aborted", status_code=None, err_type=None):
        self.message = message
        self.status_code = status_code
        self.err_type = err_type


class _Grammar:
    def __init__(self, rejects: bool):
        self.rejects = rejects
        self.finished = False

    def accept_token(self, token):
        if self.rejects:
            raise ValueError(f"Tokens not accepted: {token}")

    def is_terminated(self):
        return False


class _Req:
    def __init__(self, rid, grammar=None, to_finish=None):
        self.rid = rid
        self.grammar = grammar
        self.to_finish = to_finish

    def finished(self):
        return self.to_finish is not None


def _accept_as_the_scheduler_does(processor, req, tokens):
    """The shape of the scheduler's own ``_accept_grammar_tokens``: a
    rejection becomes a bare ``FINISH_ABORT()`` on the request."""
    try:
        req.grammar.accept_token(tokens)
    except ValueError:
        req.to_finish = _Finish()
    return []


def test_the_grammar_hook_names_only_the_finish_the_advance_set():
    # A rejection: the bare abort gains the name and the message.
    req = _Req("r1", _Grammar(rejects=True))
    zmq_plugin.attribute_grammar_abort(_accept_as_the_scheduler_does, object(), req, [7])
    assert req.to_finish.err_type == zmq_plugin.GRAMMAR_REJECTED_ERR_TYPE
    assert req.to_finish.message == zmq_plugin.GRAMMAR_REJECTED_MESSAGE
    assert req.to_finish.status_code is None
    # An accepted token: nothing to name.
    req = _Req("r2", _Grammar(rejects=False))
    zmq_plugin.attribute_grammar_abort(_accept_as_the_scheduler_does, object(), req, [7])
    assert req.to_finish is None
    # A finish set before the advance (a length cap, an abort-all) is not the
    # grammar's, even when the advance leaves it in place.
    earlier = _Finish("Aborted")
    req = _Req("r3", _Grammar(rejects=False), to_finish=earlier)
    zmq_plugin.attribute_grammar_abort(_accept_as_the_scheduler_does, object(), req, [7])
    assert req.to_finish is earlier and earlier.err_type is None
    # The keyword form of the prefill path.
    req = _Req("r4", _Grammar(rejects=True))

    def apply_prefill(processor, *, req, next_token_id, already_advanced=False):
        return _accept_as_the_scheduler_does(processor, req, next_token_id)

    zmq_plugin.attribute_grammar_abort(apply_prefill, object(), req=req, next_token_id=9)
    assert req.to_finish.err_type == zmq_plugin.GRAMMAR_REJECTED_ERR_TYPE
    # A path that names the token itself keeps its own words and its status.
    req = _Req("r5", _Grammar(rejects=True))

    def decode_side(processor, req, tokens):
        req.to_finish = _Finish("Grammar accept_token failed for req r5 with token 7", 500)

    zmq_plugin.attribute_grammar_abort(decode_side, object(), req, [7])
    assert req.to_finish.err_type == zmq_plugin.GRAMMAR_REJECTED_ERR_TYPE
    assert req.to_finish.message == "Grammar accept_token failed for req r5 with token 7"
    assert req.to_finish.status_code == 500


def test_the_prebuilt_hook_names_the_grammar_requests_the_step_aborted():
    rejected = _Req("a", _Grammar(rejects=True))
    accepted = _Req("b", _Grammar(rejects=False))
    plain = _Req("c")
    batch = SimpleNamespace(reqs=[rejected, accepted, plain], has_grammar=True)

    def process_prebuilt(batch, future_map):
        for req in batch.reqs:
            if req.grammar is not None:
                try:
                    req.grammar.accept_token(1)
                except ValueError:
                    req.to_finish = _Finish("Grammar accept_token failed for req a", 500)
        # The step aborts a request without a grammar for its own reasons.
        batch.reqs[2].to_finish = _Finish("Aborted")
        return "prebuilt"

    assert zmq_plugin.attribute_prebuilt_grammar_aborts(process_prebuilt, batch, None) == "prebuilt"
    assert rejected.to_finish.err_type == zmq_plugin.GRAMMAR_REJECTED_ERR_TYPE
    assert rejected.to_finish.status_code == 500
    assert accepted.to_finish is None
    assert plain.to_finish.err_type is None, "no grammar: not the grammar's abort"
    # A batch without a grammar is not walked.
    untouched = _Req("d")
    batch = SimpleNamespace(reqs=[untouched], has_grammar=False)

    def abort_all(batch, future_map):
        batch.reqs[0].to_finish = _Finish("Aborted")

    zmq_plugin.attribute_prebuilt_grammar_aborts(abort_all, batch, None)
    assert untouched.to_finish.err_type is None


def test_grammar_hooks_follow_the_registry_calling_convention(monkeypatch):
    """AROUND on the three grammar paths, against the real registry on
    stand-in classes: the positional, the keyword-only and the batch form."""
    pytest.importorskip("sglang")
    import sys
    import types

    from sglang.srt.plugins.hook_registry import HookRegistry

    class SchedulerBatchResultProcessor:
        def _accept_grammar_tokens(self, req, tokens):
            return _accept_as_the_scheduler_does(self, req, tokens)

        def _apply_prefill_grammar(self, *, req, next_token_id, already_advanced=False):
            if not already_advanced:
                _accept_as_the_scheduler_does(self, req, next_token_id)
            req.grammar.finished = req.finished()

    class ScheduleBatchDisaggregationDecodeMixin:
        def process_prebuilt(self, future_map):
            for req in self.reqs:
                if req.grammar is not None:
                    _accept_as_the_scheduler_does(self, req, 1)

    class ScheduleBatch(ScheduleBatchDisaggregationDecodeMixin):
        def __init__(self, reqs):
            self.reqs = reqs
            self.has_grammar = any(req.grammar for req in reqs)

    mod = types.ModuleType("smg_zmq_plugin_grammar_contract")
    mod.SchedulerBatchResultProcessor = SchedulerBatchResultProcessor
    mod.ScheduleBatchDisaggregationDecodeMixin = ScheduleBatchDisaggregationDecodeMixin
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(
        zmq_plugin, "_BATCH_RESULTS", f"{mod.__name__}.SchedulerBatchResultProcessor"
    )
    monkeypatch.setattr(
        zmq_plugin, "_DECODE_BATCH", f"{mod.__name__}.ScheduleBatchDisaggregationDecodeMixin"
    )
    monkeypatch.setenv(zmq_plugin.GRAMMAR_ATTRIBUTION_ENV, "1")
    HookRegistry.reset()
    try:
        zmq_plugin.register()
        HookRegistry.apply_hooks()
        processor = SchedulerBatchResultProcessor()
        spec = _Req("spec", _Grammar(rejects=True))
        assert processor._accept_grammar_tokens(spec, [1, 2]) == []
        assert spec.to_finish.err_type == zmq_plugin.GRAMMAR_REJECTED_ERR_TYPE
        prefill = _Req("prefill", _Grammar(rejects=True))
        processor._apply_prefill_grammar(req=prefill, next_token_id=3)
        assert prefill.to_finish.err_type == zmq_plugin.GRAMMAR_REJECTED_ERR_TYPE
        assert prefill.grammar.finished is True
        fine = _Req("fine", _Grammar(rejects=False))
        processor._apply_prefill_grammar(req=fine, next_token_id=3, already_advanced=True)
        assert fine.to_finish is None
        decode = _Req("decode", _Grammar(rejects=True))
        ScheduleBatch([decode, _Req("plain")]).process_prebuilt(None)
        assert decode.to_finish.err_type == zmq_plugin.GRAMMAR_REJECTED_ERR_TYPE
    finally:
        HookRegistry.reset()


def test_this_releases_grammar_paths_are_named():
    """The hooks against the release's own result processor: its
    ``_accept_grammar_tokens`` and ``_apply_prefill_grammar`` set a
    ``FINISH_ABORT`` when the grammar raises, and the hook names it. Up to
    0.5.22 the speculative path's abort is bare and the hook writes the
    message too; 0.5.23 writes its own message, status and ``err_type``: the
    hook keeps the message and status and replaces the ``err_type``. (The PD
    decode path needs a device batch; its hook is covered above.)"""
    pytest.importorskip("sglang")
    import pkgutil

    for target in (
        f"{zmq_plugin._BATCH_RESULTS}._accept_grammar_tokens",
        f"{zmq_plugin._BATCH_RESULTS}._apply_prefill_grammar",
        f"{zmq_plugin._DECODE_BATCH}.process_prebuilt",
    ):
        assert zmq_plugin._resolves(target), target
    assert not zmq_plugin._resolves(f"{zmq_plugin._BATCH_RESULTS}._no_such_grammar_path")
    assert not zmq_plugin._resolves("smg_no_such_module.NoClass.method")

    processor_cls = pkgutil.resolve_name(zmq_plugin._BATCH_RESULTS)
    processor = processor_cls.__new__(processor_cls)  # the paths read nothing of self
    # The release's own abort, unhooked: bare, or with the release's message.
    unhooked = _Req("unhooked", _Grammar(rejects=True))
    assert processor_cls._accept_grammar_tokens(processor, unhooked, [11, 12]) == []
    release_message = unhooked.to_finish.message
    left_bare = release_message in (None, zmq_plugin._BARE_ABORT_MESSAGE)
    if not left_bare:  # the Rust decoder reads the message as `Option<String>`
        assert isinstance(release_message, str) and release_message

    spec = _Req("spec", _Grammar(rejects=True))
    retained = zmq_plugin.attribute_grammar_abort(
        processor_cls._accept_grammar_tokens, processor, spec, [11, 12]
    )
    assert retained == []
    assert type(spec.to_finish).__name__ == "FINISH_ABORT"
    assert spec.to_finish.err_type == zmq_plugin.GRAMMAR_REJECTED_ERR_TYPE
    # The hook keeps the release's status, keeps its message unless bare, and
    # replaces its err_type (0.5.23 writes `InternalServerError`).
    assert spec.to_finish.to_json() == {
        "type": "abort",
        "message": zmq_plugin.GRAMMAR_REJECTED_MESSAGE if left_bare else release_message,
        "status_code": unhooked.to_finish.status_code,
        "err_type": zmq_plugin.GRAMMAR_REJECTED_ERR_TYPE,
    }
    prefill = _Req("prefill", _Grammar(rejects=True))
    zmq_plugin.attribute_grammar_abort(
        processor_cls._apply_prefill_grammar, processor, req=prefill, next_token_id=3
    )
    assert prefill.to_finish.err_type == zmq_plugin.GRAMMAR_REJECTED_ERR_TYPE
    accepted = _Req("accepted", _Grammar(rejects=False))
    zmq_plugin.attribute_grammar_abort(
        processor_cls._accept_grammar_tokens, processor, accepted, [11]
    )
    assert accepted.to_finish is None


def test_engine_index_is_validated(monkeypatch):
    monkeypatch.setenv(zmq_plugin.ENGINE_INDEX_ENV, "70000")
    with pytest.raises(ValueError, match="0..=65535"):
        zmq_plugin.engine_index()
    monkeypatch.setenv(zmq_plugin.ENGINE_INDEX_ENV, "3")
    assert zmq_plugin.engine_index() == 3


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Channels:
    recv_from_tokenizer: object
    recv_from_rpc: object
    send_to_tokenizer: object
    send_to_detokenizer: object


def _original_create(cls, *, is_rank_zero, **_kwargs):
    if is_rank_zero:
        raise AssertionError("the plugin must not open tokenizer-manager sockets on rank zero")
    return _Channels(
        recv_from_tokenizer=None,
        recv_from_rpc=None,
        send_to_tokenizer="null-sender",
        send_to_detokenizer="null-sender",
    )


def test_rank_zero_channels_carry_one_deferred_sender_and_other_ranks_are_untouched():
    other = zmq_plugin.create_channels(_original_create, object, is_rank_zero=False)
    assert other.send_to_tokenizer == "null-sender" and zmq_plugin._state.sender is None

    channels = zmq_plugin.create_channels(_original_create, object, is_rank_zero=True)
    sender = zmq_plugin._state.sender
    assert isinstance(sender, MsgpackSendSocket)
    assert channels.send_to_tokenizer is sender and channels.send_to_detokenizer is sender
    assert channels.recv_from_tokenizer is None and channels.recv_from_rpc is None
    assert zmq_plugin._state.context is not None


def test_idle_sleeper_waits_for_the_handshake_only_on_the_io_rank():
    scheduler = SimpleNamespace(idle_sleeper="unset")
    calls = []
    zmq_plugin.init_idle_sleeper(lambda s: calls.append(s), scheduler)
    assert calls == [scheduler] and scheduler.idle_sleeper == "unset"

    zmq_plugin._state.sender = MsgpackSendSocket()
    zmq_plugin.init_idle_sleeper(lambda s: calls.append("not called"), scheduler)
    assert scheduler.idle_sleeper is None and calls == [scheduler]


def test_pull_raw_reqs_drains_the_msgpack_source_and_defers_otherwise():
    class Source(MsgpackRecvSocket):
        def __init__(self):  # no socket needed to test dispatch
            self.drained = []

        def drain(self, max_recv):
            self.drained.append(max_recv)
            return ["req"]

    source = Source()
    receiver = SimpleNamespace(recv_from_tokenizer=source, max_recv_per_poll=8)
    assert zmq_plugin.pull_raw_reqs(lambda r: ["original"], receiver) == ["req"]
    assert source.drained == [8]
    receiver = SimpleNamespace(recv_from_tokenizer=None, max_recv_per_poll=8)
    assert zmq_plugin.pull_raw_reqs(lambda r: ["original"], receiver) == ["original"]


def test_run_event_loop_announces_the_rank_is_gone():
    sent = []
    sender = MsgpackSendSocket()
    sender.send_engine_dead = lambda: sent.append("dead")  # type: ignore[method-assign]
    zmq_plugin._state.sender = sender

    def loop(_scheduler):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        zmq_plugin.run_event_loop(loop, object())
    assert sent == ["dead"]


def test_split_args_keeps_the_scheduler_tokenizer_and_validates():
    from smg_grpc_servicer.sglang.headless import split_args

    ours, rest = split_args(
        ["--zmq-handshake-address", "tcp://127.0.0.1:21000", "--model-path", "m"]
    )
    assert ours.zmq_handshake_address == "tcp://127.0.0.1:21000" and ours.zmq_engine_index == 0
    # SGLang's grammar backend only exists when the scheduler keeps its
    # tokenizer, so the launcher must not force --skip-tokenizer-init.
    assert rest == ["--model-path", "m"]
    with pytest.raises(SystemExit):
        split_args(["--zmq-handshake-address", "ipc:///x", "--model-path", "m"])


def test_hooks_follow_the_registry_calling_convention(monkeypatch):
    """The hooks are written for the wrappers SGLang's HookRegistry installs
    (AROUND on a classmethod gets ``(original, cls, **kwargs)``, AROUND on a
    method ``(original, self, ...)``, AFTER ``(result, self)``); pin that
    against the real registry on stand-in classes."""
    pytest.importorskip("sglang")
    import sys
    import types

    from sglang.srt.plugins.hook_registry import HookRegistry

    class Source(MsgpackRecvSocket):
        def __init__(self):  # no socket: dispatch only
            pass

        def drain(self, max_recv):
            return [f"drained:{max_recv}"]

    class Channels:
        @classmethod
        def create(cls, *, is_rank_zero, **_kwargs):
            assert is_rank_zero is False, "the plugin asks for non-rank-zero channels"
            return _Channels(
                recv_from_tokenizer=None,
                recv_from_rpc=None,
                send_to_tokenizer="null",
                send_to_detokenizer="null",
            )

    class Receiver:
        def __init__(self, source):
            self.recv_from_tokenizer = source
            self.max_recv_per_poll = 4

        def _pull_raw_reqs(self):
            return ["original"]

    class Scheduler:
        def __init__(self):
            self.idle_sleeper = "unset"
            self.recv_from_tokenizer = None
            self.server_args = SimpleNamespace(sleep_on_idle=False)
            self.skip_tokenizer_init = True

        def init_idle_sleeper(self):
            self.idle_sleeper = "sglang"

        def maybe_init_rust_server(self):
            return "rust-result"

        def run_event_loop(self):
            return "loop-done"

    mod = types.ModuleType("smg_zmq_plugin_contract")
    mod.Channels, mod.Receiver, mod.Scheduler = Channels, Receiver, Scheduler
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(zmq_plugin, "_CHANNELS", f"{mod.__name__}.Channels")
    monkeypatch.setattr(zmq_plugin, "_RECEIVER", f"{mod.__name__}.Receiver")
    monkeypatch.setattr(zmq_plugin, "_SCHEDULER", f"{mod.__name__}.Scheduler")
    monkeypatch.setenv(zmq_plugin.HANDSHAKE_ENV, "tcp://127.0.0.1:1")
    monkeypatch.setenv(zmq_plugin.ENGINE_INDEX_ENV, "0")
    connected = []

    def fake_connect(scheduler, context, sender, address, index):
        connected.append((address, index, sender is zmq_plugin._state.sender))
        return Source()

    monkeypatch.setattr(zmq_plugin, "connect_scheduler", fake_connect)
    HookRegistry.reset()
    try:
        zmq_plugin.register()
        HookRegistry.apply_hooks()

        channels = Channels.create(is_rank_zero=True)
        assert isinstance(channels.send_to_tokenizer, MsgpackSendSocket)
        scheduler = Scheduler()
        scheduler.init_idle_sleeper()
        assert scheduler.idle_sleeper is None, "deferred until the handshake"
        assert scheduler.maybe_init_rust_server() == "rust-result", "AFTER keeps the result"
        assert isinstance(scheduler.recv_from_tokenizer, Source)
        assert connected == [("tcp://127.0.0.1:1", 0, True)]
        assert Receiver(scheduler.recv_from_tokenizer)._pull_raw_reqs() == ["drained:4"]
        assert Receiver(None)._pull_raw_reqs() == ["original"]
        assert scheduler.run_event_loop() == "loop-done"
    finally:
        HookRegistry.reset()
        if zmq_plugin._state.context is not None:
            zmq_plugin._state.context.term()


def test_signal_handler_interrupts_startup_and_only_flags_afterwards():
    import signal
    import threading

    from smg_grpc_servicer.sglang.headless import Interrupted, make_signal_handler

    stop, faulted, started = threading.Event(), threading.Event(), threading.Event()
    handler = make_signal_handler(stop, faulted, started)
    with pytest.raises(Interrupted) as raised:
        handler(signal.SIGTERM, None)
    assert raised.value.signum == signal.SIGTERM and stop.is_set() and not faulted.is_set()
    started.set()
    handler(signal.SIGQUIT, None)  # after startup: flag the fault, let the loop exit
    assert faulted.is_set()


def test_signal_handler_raises_only_on_the_first_signal():
    """A second signal during an interrupted startup (an impatient Ctrl-C, a
    second rank's SIGQUIT) must not unwind the cleanup already under way."""
    import signal
    import threading

    from smg_grpc_servicer.sglang.headless import Interrupted, make_signal_handler

    stop, faulted, started = threading.Event(), threading.Event(), threading.Event()
    handler = make_signal_handler(stop, faulted, started)
    with pytest.raises(Interrupted):
        handler(signal.SIGINT, None)
    handler(signal.SIGQUIT, None)
    assert stop.is_set() and faulted.is_set()


def test_split_work_and_control_reqs_preserves_dp_scoped_aborts_on_normal_pd(monkeypatch):
    """Normal SGLang PD (DP>1) keeps DP-rank-targeted aborts in work_reqs while leaving
    global control requests and non-msgpack receivers untouched."""
    import sys
    import types

    class AbortReq:
        def __init__(self, rid):
            self.rid = rid

    class EncoderDispatchErrorReq:
        def __init__(self, rid):
            self.rid = rid

    class FlushCacheReq:
        pass

    io_struct = types.ModuleType("sglang.srt.managers.io_struct")
    io_struct.AbortReq = AbortReq
    io_struct.EncoderDispatchErrorReq = EncoderDispatchErrorReq
    monkeypatch.setitem(sys.modules, "sglang", types.ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", types.ModuleType("sglang.srt"))
    monkeypatch.setitem(sys.modules, "sglang.srt.managers", types.ModuleType("sglang.srt.managers"))
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.io_struct", io_struct)
    sys.modules["sglang.srt.managers"].io_struct = io_struct

    work_item = SimpleNamespace(rid="normal-pd-req")
    abort_dp1 = AbortReq("dp1-abort")
    dispatch_err = EncoderDispatchErrorReq("dp1-enc-err")
    flush_ctrl = FlushCacheReq()

    def original(_receiver, _recv_reqs):
        return [work_item], [abort_dp1, flush_ctrl, dispatch_err]

    class FakeMsgpackRecv(MsgpackRecvSocket):
        def __init__(self):
            pass

    # MsgpackRecvSocket (normal SMG ZMQ PD worker): move AbortReq & EncoderDispatchErrorReq to
    # work_reqs while preserving original receive order (e.g. stale abort before a retry ADD).
    msgpack_receiver = SimpleNamespace(recv_from_tokenizer=FakeMsgpackRecv())
    work_reqs, control_reqs = zmq_plugin.split_work_and_control_reqs(
        original, msgpack_receiver, [abort_dp1, work_item, flush_ctrl, dispatch_err]
    )
    assert work_reqs == [abort_dp1, work_item, dispatch_err]
    assert control_reqs == [flush_ctrl]

    # Non-Msgpack receiver (native SGLang without SMG ZMQ): untouched.
    native_receiver = SimpleNamespace(recv_from_tokenizer=object())
    work_reqs, control_reqs = zmq_plugin.split_work_and_control_reqs(
        original, native_receiver, [work_item, abort_dp1, flush_ctrl, dispatch_err]
    )
    assert work_reqs == [work_item]
    assert control_reqs == [abort_dp1, flush_ctrl, dispatch_err]


@pytest.mark.parametrize(
    ("socket", "active", "local"),
    [("msgpack", True, True), ("native", True, False), (None, False, False), (None, True, True)],
)
def test_only_smg_receivers_keep_per_rank_control_call_ids(monkeypatch, socket, active, local):
    """PP ranks without an input socket inherit the launcher's handshake setting."""
    import sys

    monkeypatch.setitem(
        sys.modules, "sglang.srt.managers", SimpleNamespace(io_struct=SimpleNamespace())
    )
    if active:
        monkeypatch.setenv(zmq_plugin.HANDSHAKE_ENV, "tcp://127.0.0.1:24321")
    if socket == "msgpack":
        socket = object.__new__(MsgpackRecvSocket)
    receiver = SimpleNamespace(recv_from_tokenizer=socket)
    work = SimpleNamespace(rid="dp1-req")
    flush = SimpleNamespace(rid="smg-control-0")
    profile = SimpleNamespace(rid="smg-control-3")
    native = SimpleNamespace(rid=None)
    malformed = SimpleNamespace(rid="smg-control-not-an-int")
    received = [flush, work, native, profile, malformed]
    controls = [flush, native, profile, malformed]

    def original(_receiver, _received):
        return [work], controls

    work_reqs, control_reqs = zmq_plugin.split_work_and_control_reqs(original, receiver, received)
    if local:
        assert [req.rid for req in work_reqs] == ["smg-control-0", "dp1-req", "smg-control-3"]
        assert [req.rid for req in control_reqs] == [None, "smg-control-not-an-int"]
    else:
        assert [req.rid for req in work_reqs] == ["dp1-req"]
        assert [req.rid for req in control_reqs] == [
            "smg-control-0",
            None,
            "smg-control-3",
            "smg-control-not-an-int",
        ]
