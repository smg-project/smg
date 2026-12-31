"""Unit tests for the reference media sidecar loop (engine-free, fake Redis).

Run with: pytest grpc_servicer/tests/test_vllm_mm_sidecar.py
"""

import asyncio
import sys
import time
import types
from dataclasses import InitVar, dataclass

import pytest

pytest.importorskip("msgspec")
from smg_grpc_servicer import mm_sidecar_protocol as proto  # noqa: E402
from smg_grpc_servicer.vllm import mm_processor, mm_sidecar  # noqa: E402


class FakePipeline:
    def __init__(self, store):
        self.store = store
        self.ops = []

    def hset(self, key, mapping=None):
        self.ops.append(("hset", key, dict(mapping or {})))

    def lpush(self, key, value):
        self.ops.append(("lpush", key, value))

    def expire(self, key, seconds):
        self.ops.append(("expire", key, seconds))

    async def execute(self):
        self.store.executed.append(list(self.ops))
        if self.store.execute_fail is not None:
            raise self.store.execute_fail
        return [True] * len(self.ops)


class FakeRedis:
    """Records transactions; brpop yields queued jobs then stops the loop."""

    def __init__(self, jobs=()):
        self.jobs = list(jobs)
        self.executed = []
        self.execute_fail = None

    def pipeline(self, transaction=True):
        assert transaction
        return FakePipeline(self)

    async def brpop(self, key, timeout=0):
        if self.jobs:
            return (key.encode(), proto.encode_job(self.jobs.pop(0)))
        raise asyncio.CancelledError


def stall_the_first_transaction(client):
    """Make the client's first transaction never answer; returns the stall flag."""
    stalled = []

    class Stalls(FakePipeline):
        async def execute(self):
            if not stalled:
                stalled.append(True)
                await asyncio.sleep(3600)
            return await super().execute()

    client.pipeline = lambda transaction=True: Stalls(client)
    return stalled


def fail_transactions_on(client, key, exc, times=None):
    """Make every transaction touching `key` raise `exc` (the first `times` of them if given)."""
    failures = []

    class Fails(FakePipeline):
        async def execute(self):
            self.store.executed.append(list(self.ops))
            if any(op[1] == key for op in self.ops) and (times is None or len(failures) < times):
                failures.append(exc)
                raise exc
            return [True] * len(self.ops)

    client.pipeline = lambda transaction=True: Fails(client)
    return failures


def pushed_values(client):
    return [op[2] for ops in client.executed for op in ops if op[0] == "lpush"]


def fingerprint():
    return proto.Fingerprint(
        model="m",
        vllm_version="0.27.1",
        dtype="torch.bfloat16",
        video_backend="opencv",
        media_io_kwargs="{}",
        mm_processor_kwargs="{}",
        limit_per_prompt="{}",
    )


# Shaped like vLLM's validated limit_per_prompt values (pydantic dataclasses).
@dataclass
class _BaseOptions:
    count: int = 999


@dataclass
class _ImageOptions(_BaseOptions):
    width: int | None = None
    height: int | None = None


@dataclass
class _VideoOptions(_BaseOptions):
    num_frames: int | None = None


class _MmConfig:
    def __init__(self, limit_per_prompt):
        self.limit_per_prompt = limit_per_prompt
        self.media_io_kwargs = {"video": {"num_frames": 8}}
        self.mm_processor_kwargs = None

    def get_limit_per_prompt(self, modality):
        options = self.limit_per_prompt.get(modality)
        return 999 if options is None or options.count is None else options.count


class _ModelConfig:
    def __init__(self, limit_per_prompt):
        self.model = "m"
        self.dtype = "torch.bfloat16"
        self._mm = _MmConfig(limit_per_prompt)

    def get_multimodal_config(self):
        return self._mm


def _fake_vllm(monkeypatch):
    fake = types.ModuleType("vllm")
    fake.__version__ = "0.27.1"
    fake.envs = types.SimpleNamespace(VLLM_VIDEO_LOADER_BACKEND="opencv")
    monkeypatch.setitem(sys.modules, "vllm", fake)


class TestFingerprintDerivation:
    def test_worker_and_sidecar_derive_the_same_fingerprint(self, monkeypatch):
        _fake_vllm(monkeypatch)
        limits = {"image": _ImageOptions(count=8)}
        engine = types.SimpleNamespace(model_config=_ModelConfig(limits))
        vllm_config = types.SimpleNamespace(model_config=_ModelConfig(limits))
        worker = mm_processor.engine_fingerprint(engine)
        assert worker == mm_sidecar.config_fingerprint(vllm_config)
        assert worker.limit_per_prompt == '{"*": {"count": 999}, "image": {"count": 8}}'

    def test_equivalent_limit_spellings_share_a_namespace(self, monkeypatch):
        _fake_vllm(monkeypatch)
        implicit = mm_processor.fingerprint_from_model_config(_ModelConfig({}))
        for spelled_out in (
            {"image": _ImageOptions(count=999)},
            {"point_cloud": _BaseOptions(count=999)},
            {"video": _VideoOptions(count=999), "audio": _BaseOptions()},
        ):
            assert mm_processor.fingerprint_from_model_config(_ModelConfig(spelled_out)) == implicit
        for skewed in (
            {"image": _ImageOptions(count=8)},
            {"image": _ImageOptions(count=999, width=4)},
            {"point_cloud": _BaseOptions(count=2)},
        ):
            fp = mm_processor.fingerprint_from_model_config(_ModelConfig(skewed))
            assert fp.namespace() != implicit.namespace(), skewed

    def test_the_fingerprint_reads_the_processor_kwargs_where_the_engine_keeps_them(
        self, monkeypatch
    ):
        _fake_vllm(monkeypatch)
        plain = _ModelConfig({})
        assert mm_processor.fingerprint_from_model_config(plain).mm_processor_kwargs == "{}"
        # The section behind the engine's accessor carries the kwargs.
        with_kwargs = _ModelConfig({})
        with_kwargs._mm.mm_processor_kwargs = {"max_pixels": 100_000, "do_resize": False}
        fp = mm_processor.fingerprint_from_model_config(with_kwargs)
        assert fp.mm_processor_kwargs == '{"do_resize": false, "max_pixels": 100000}'
        assert fp.namespace() != mm_processor.fingerprint_from_model_config(plain).namespace()
        # The engine's own layout: an init-only field moved into the section,
        # the attribute on the instance reading None.

        @dataclass
        class _EngineModelConfig:
            model: str = "m"
            dtype: str = "torch.bfloat16"
            mm_processor_kwargs: InitVar[dict | None] = None
            multimodal_config: _MmConfig | None = None

            def __post_init__(self, mm_processor_kwargs):
                self.multimodal_config = _MmConfig({})
                self.multimodal_config.mm_processor_kwargs = mm_processor_kwargs

            def get_multimodal_config(self):
                return self.multimodal_config

        engine_shaped = _EngineModelConfig(
            mm_processor_kwargs={"max_pixels": 100_000, "do_resize": False}
        )
        assert engine_shaped.mm_processor_kwargs is None
        assert mm_processor.fingerprint_from_model_config(engine_shaped) == fp

    def test_sibling_options_and_extra_modalities_stay_in_the_fingerprint(self):
        limits = {
            "video": _VideoOptions(count=2, num_frames=16),
            "image": _ImageOptions(count=8, width=4),
            "point_cloud": _BaseOptions(count=1),
        }
        assert mm_processor.resolved_mm_limits(_MmConfig(limits)) == {
            "*": {"count": 999},
            "image": {"count": 8, "width": 4},
            "point_cloud": {"count": 1},
            "video": {"count": 2, "num_frames": 16},
        }

    def test_unknown_limit_shapes_are_loud_not_lossy(self):
        class _Model:
            def __init__(self):
                self.count = 2
                self.num_frames = 16

            def model_dump(self):
                return {"count": self.count, "num_frames": self.num_frames}

        assert mm_processor._limit_options(_Model()) == {"count": 2, "num_frames": 16}
        plain = types.SimpleNamespace(count=2, num_frames=16, width=None)
        assert mm_processor._limit_options(plain) == {"count": 2, "num_frames": 16}
        assert mm_processor._limit_options(7) == {"count": 7}
        assert mm_processor._limit_options({"count": 3, "length": 9}) == {"count": 3, "length": 9}
        with pytest.raises(TypeError, match="unsupported limit_per_prompt value"):
            mm_processor._limit_options(object())

    def test_pydantic_dataclass_options_resolve_like_vllm(self):
        # vLLM's *DummyOptions are pydantic dataclasses; mirror the decorator so the
        # is_dataclass/asdict path runs without vLLM installed.
        pydantic = pytest.importorskip("pydantic")
        from pydantic.dataclasses import dataclass as pydantic_dataclass

        @pydantic_dataclass
        class _Base:
            count: int = pydantic.Field(999, ge=0)

        @pydantic_dataclass(config=pydantic.ConfigDict(extra="forbid"))
        class _Video(_Base):
            num_frames: int | None = pydantic.Field(None, gt=0)
            width: int | None = pydantic.Field(None, gt=0)

        cfg = _MmConfig({"video": _Video(count=2, num_frames=16), "image": _Base(count=999)})
        assert mm_processor.resolved_mm_limits(cfg) == {
            "*": {"count": 999},
            "video": {"count": 2, "num_frames": 16},
        }

    def test_option_spelled_at_its_default_resolves_like_unset(self):
        # vLLM 0.35 added `allow_embeds` (default True) to every limit options class.
        pydantic = pytest.importorskip("pydantic")
        from pydantic.dataclasses import dataclass as pydantic_dataclass

        @pydantic_dataclass
        class _Options:
            count: int = pydantic.Field(999, ge=0)
            allow_embeds: bool = True

        @dataclass
        class _StdlibOptions:
            count: int = 999
            allow_embeds: bool = True

        for options in (_Options, _StdlibOptions):
            spelled_out = _MmConfig({"image": options(count=999, allow_embeds=True)})
            assert mm_processor.resolved_mm_limits(spelled_out) == {"*": {"count": 999}}, options
            refused = _MmConfig({"image": options(count=999, allow_embeds=False)})
            assert mm_processor.resolved_mm_limits(refused) == {
                "*": {"count": 999},
                "image": {"count": 999, "allow_embeds": False},
            }, options

    def test_count_spelled_away_from_its_declared_default_is_a_setting(self):
        # vLLM 0.35 declares the video count as None (unset: capped by the model's
        # default_mm_limits), so a spelled 999 differs from unset though both resolve to 999.
        @dataclass
        class _CountUnset:
            count: int | None = None
            allow_embeds: bool = True
            num_frames: int | None = None

        @dataclass
        class _Count999:
            count: int = 999
            allow_embeds: bool = True
            num_frames: int | None = None

        refused = {"allow_embeds": False}
        frames = {"num_frames": 16}
        for options, spelled, expected in (
            (_CountUnset, {"count": 999}, {"video": {"count": 999}}),
            (_CountUnset, {"count": 4}, {"video": {"count": 4}}),
            (_CountUnset, {}, {}),
            (_CountUnset, {"count": None}, {}),
            (_CountUnset, refused, {"video": refused}),
            (_CountUnset, {"count": 999, **refused}, {"video": {"count": 999, **refused}}),
            (_CountUnset, frames, {"video": frames}),
            (_CountUnset, {"count": 999, **frames}, {"video": {"count": 999, **frames}}),
            (_Count999, {"count": 999}, {}),
            (_Count999, {}, {}),
            (_Count999, refused, {"video": {"count": 999, **refused}}),
            (_Count999, {"count": 999, **refused}, {"video": {"count": 999, **refused}}),
            (_Count999, frames, {"video": {"count": 999, **frames}}),
        ):
            cfg = _MmConfig({"video": options(**spelled)})
            assert mm_processor.resolved_mm_limits(cfg) == {"*": {"count": 999}, **expected}, (
                options,
                spelled,
            )

    def test_resolved_limits_match_vllm(self):
        pytest.importorskip("vllm")
        from vllm.config import MultiModalConfig
        from vllm.multimodal.processing import BaseProcessingInfo

        # The derivation keeps no modality for a count at its default, which is only
        # right while every default resolves to the one probed unset count and an
        # unknown key resolves to it instead of raising.
        cfg = MultiModalConfig()
        modalities = ("image", "video", "audio")
        assert {m: cfg.get_limit_per_prompt(m) for m in modalities} == dict.fromkeys(
            modalities, 999
        )
        assert cfg.get_limit_per_prompt(mm_processor._UNSET_MODALITY) == 999
        unset = mm_processor.resolved_mm_limits(cfg)
        assert unset == {"*": {"count": 999}}

        class _VideoCapped(BaseProcessingInfo):
            # Qwen3-VL's and LLaVA-OneVision's cap; vLLM before 0.35 reads none.
            default_mm_limits = {"video": 32}

            def get_supported_mm_limits(self):
                return dict.fromkeys(modalities)

        def caps(mm_config):
            ctx = types.SimpleNamespace(get_mm_config=lambda: mm_config)
            return _VideoCapped(ctx).allowed_mm_limits

        for modality in modalities:
            for spelled_out in (999, {}):
                explicit = MultiModalConfig(limit_per_prompt={modality: spelled_out})
                if caps(explicit) != caps(cfg):
                    assert mm_processor.resolved_mm_limits(explicit) == {
                        "*": {"count": 999},
                        modality: {"count": 999},
                    }, modality
                else:
                    assert mm_processor.resolved_mm_limits(explicit) == unset, (
                        modality,
                        spelled_out,
                    )
        if hasattr(MultiModalConfig, "is_mm_embeds_enabled"):
            # Dropping allow_embeds=True is only right while unconfigured embeds match it.
            for modality in modalities:
                unset_config = MultiModalConfig(enable_mm_embeds=True)
                spelled_config = MultiModalConfig(
                    enable_mm_embeds=True, limit_per_prompt={modality: {}}
                )
                unset_embeds = unset_config.is_mm_embeds_enabled(modality)
                assert spelled_config.is_mm_embeds_enabled(modality) == unset_embeds, modality
        resolved = mm_processor.resolved_mm_limits(
            MultiModalConfig(limit_per_prompt={"image": 8, "video": {"count": 2, "num_frames": 16}})
        )
        assert resolved["image"] == {"count": 8}
        assert resolved["video"] == {"count": 2, "num_frames": 16}


def sidecar(client):
    s = mm_sidecar.Sidecar.__new__(mm_sidecar.Sidecar)
    s._client = client
    s._fingerprint = fingerprint()
    s._keys = proto.Keys.for_namespace("t")
    s._schemes = "http,https,data"
    s._accepted = {"http", "https", "data"}
    s._started_at = time.time()
    s._concurrency = 1
    s._settings_sources = {"redis_url": "flag", "sidecar_namespace": "env"}
    s._max_result_bytes = proto.DEFAULT_MAX_RESULT_BYTES
    s._max_video_frames = proto.DEFAULT_MAX_VIDEO_FRAMES
    return s


def job(job_id="j1"):
    return proto.Job(
        v=proto.SCHEMA_VERSION,
        job_id=job_id,
        request_id="r1",
        fingerprint=fingerprint(),
        prompt_token_ids=[1, 2, 3],
        prompt=None,
        items=[proto.JobItem(modality="image", url="https://a/1.png")],
        enqueued_ms=0,
        deadline_ms=int(time.time() * 1000) + 60_000,
    )


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


class TestNativeAudio:
    def test_fetched_waveform_reaches_the_sidecar_renderer(self):
        s = sidecar(FakeRedis())
        waveform = ([0.25, -0.25], 16000)
        url = "data:audio/wav;base64,AAAA"
        fetched, rendered = [], []

        async def fetch_audio(actual_url):
            fetched.append(actual_url)
            return waveform

        async def render(prompt, **kwargs):
            rendered.append((prompt, kwargs))
            return {
                "prompt_token_ids": [258881],
                "mm_kwargs": {},
                "mm_hashes": {},
                "mm_placeholders": {},
            }

        s._connector = types.SimpleNamespace(fetch_audio_async=fetch_audio)
        s._tokens_prompt = lambda **kwargs: kwargs
        s._renderer = types.SimpleNamespace(process_for_engine_async=render)
        s._encoder = None  # The fake renderer produces no tensor payloads.
        request = job()
        request.items = [proto.JobItem(modality="audio", url=url)]
        result = run(s.handle(request))
        assert result.ok, result
        assert fetched == [url]
        assert rendered == [
            (
                {"prompt_token_ids": [1, 2, 3], "multi_modal_data": {"audio": [waveform]}},
                {"arrival_time": 0.0, "skip_mm_cache": True},
            )
        ]
        assert result.prompt_token_ids == [258881]


class TestNativeImage:
    def test_a_fetched_image_reaches_the_sidecar_renderer_as_fetched(self):
        s = sidecar(FakeRedis())
        image = object()
        fetched, rendered = [], []

        async def fetch_image(actual_url):
            fetched.append(actual_url)
            return image

        async def render(prompt, **kwargs):
            rendered.append(prompt)
            return {
                "prompt_token_ids": [258881],
                "mm_kwargs": {},
                "mm_hashes": {},
                "mm_placeholders": {},
            }

        s._connector = types.SimpleNamespace(fetch_image_async=fetch_image)
        s._tokens_prompt = lambda **kwargs: kwargs
        s._renderer = types.SimpleNamespace(process_for_engine_async=render)
        s._encoder = None  # The fake renderer produces no tensor payloads.
        result = run(s.handle(job()))
        assert result.ok, result
        assert fetched == ["https://a/1.png"]
        (prompt,) = rendered
        (handed,) = prompt["multi_modal_data"]["image"]
        assert handed is image


class TestConnector:
    def test_the_connector_reads_the_allow_list_as_the_guard_does(self, monkeypatch):
        """vLLM's own first-URL check is handed the list the guarded
        connection checks every hop against: trimmed, lowercased, blanks
        dropped; a list with nothing left stays as configured, refusing
        every host."""
        loaded = {}

        def module(name, **attrs):
            mod = types.ModuleType(name)
            mod.__dict__.update(attrs)
            monkeypatch.setitem(sys.modules, name, mod)

        class _Registry:
            @staticmethod
            def load(name, **kwargs):
                loaded.update(kwargs)
                return object()

        module(
            "vllm",
            TokensPrompt=dict,
            envs=types.SimpleNamespace(VLLM_MEDIA_CONNECTOR="http"),
        )
        module("vllm.multimodal")
        module("vllm.multimodal.media")
        module("vllm.multimodal.media.connector", MEDIA_CONNECTOR_REGISTRY=_Registry)
        module("vllm.connections", HTTPConnection=type("HTTPConnection", (), {}))
        module("vllm.transformers_utils")
        module("vllm.transformers_utils.processor", get_video_processor_cls_name=lambda cfg: "vp")
        module("vllm.v1")
        module("vllm.v1.serial_utils", MsgpackEncoder=lambda **kwargs: object())
        monkeypatch.setattr(mm_sidecar, "config_fingerprint", lambda cfg: fingerprint())

        def build(domains):
            mm_config = types.SimpleNamespace(media_io_kwargs=None)
            model_config = types.SimpleNamespace(
                get_multimodal_config=lambda: mm_config,
                allowed_local_media_path="",
                allowed_media_domains=domains,
            )
            mm_sidecar.Sidecar(
                types.SimpleNamespace(model_config=model_config),
                renderer=None,
                client=None,
                namespace="t",
                concurrency=1,
            )
            return loaded

        loaded = build([" Images.Example.com ", "", "[::1]"])
        assert type(loaded["connection"]).__name__ == "GuardedHTTPConnection"
        assert loaded["allowed_media_domains"] == ["[::1]", "images.example.com"]
        # A list that names no host still refuses every host, as it did.
        assert build([" "])["allowed_media_domains"] == [" "]
        assert build(None)["allowed_media_domains"] is None


class TestClassification:
    def test_fetch_errors(self):
        assert mm_sidecar.classify_fetch_error(ValueError("domain not allowed")) == (
            "domain_not_allowed"
        )
        assert mm_sidecar.classify_fetch_error(ValueError("bad base64")) == "fetch_failed"
        assert mm_sidecar.classify_fetch_error(TimeoutError("slow")) == "fetch_failed"

    def test_process_errors(self):
        assert mm_sidecar.classify_process_error(RuntimeError("placeholder")) == (
            "placeholder_mismatch"
        )
        # vLLM 0.27 wording: "At most 1 image(s) may be provided in one prompt."
        assert (
            mm_sidecar.classify_process_error(
                ValueError("At most 1 image(s) may be provided in one prompt.")
            )
            == "limit_exceeded"
        )
        assert mm_sidecar.classify_process_error(ValueError("cannot identify image")) == (
            "decode_failed"
        )
        assert mm_sidecar.classify_process_error(KeyError("mm_kwargs")) == "processor_error"


class TestWorkerLoop:
    def test_a_failing_handle_answers_and_keeps_the_loop_alive(self, monkeypatch, caplog):
        client = FakeRedis(jobs=[job("j1"), job("j2")])
        s = sidecar(client)
        calls = []

        async def handle(j):
            calls.append(j.job_id)
            if j.job_id == "j1":
                raise KeyError("mm_kwargs")
            return proto.JobResult(v=1, job_id=j.job_id, ok=True)

        monkeypatch.setattr(s, "handle", handle)
        with pytest.raises(asyncio.CancelledError):
            run(s._worker(0))
        assert calls == ["j1", "j2"], "the second job was still served"
        assert "job j1 failed: KeyError, message of" in caplog.text
        first, second = client.executed
        assert first[0][0] == "lpush" and first[0][1] == s._keys.result("j1")
        answered = proto.decode_result(first[0][2])
        assert not answered.ok and answered.code == "processor_error"
        assert first[1] == ("expire", s._keys.result("j1"), proto.RESULT_TTL_S)
        assert proto.decode_result(second[0][2]).ok

    def test_a_silent_redis_does_not_take_the_worker_with_it(self, monkeypatch):
        class Hangs(FakeRedis):
            def __init__(self, jobs=()):
                super().__init__(jobs)
                self.hung = 0

            async def brpop(self, key, timeout=0):
                if self.hung == 0:
                    self.hung += 1
                    await asyncio.sleep(3600)
                return await super().brpop(key, timeout)

        client = Hangs(jobs=[job("j4")])
        s = sidecar(client)
        monkeypatch.setattr(mm_sidecar, "JOB_WAIT_S", 0.01)
        monkeypatch.setattr(mm_sidecar, "JOB_WAIT_MARGIN_S", 0.01)
        monkeypatch.setattr(mm_sidecar, "RECONNECT_PAUSE_S", 0)
        served = []

        async def handle(j):
            served.append(j.job_id)
            return proto.JobResult(v=1, job_id=j.job_id, ok=True)

        monkeypatch.setattr(s, "handle", handle)
        with pytest.raises(asyncio.CancelledError):
            run(s._worker(0))
        assert client.hung == 1
        assert served == ["j4"], "the worker came back and served the next job"

    def test_a_stalled_result_push_does_not_take_the_worker_with_it(self, monkeypatch):
        client = FakeRedis(jobs=[job("j5"), job("j6")])
        stalled = stall_the_first_transaction(client)
        s = sidecar(client)
        served = []

        async def handle(j):
            served.append(j.job_id)
            return proto.JobResult(v=1, job_id=j.job_id, ok=True)

        monkeypatch.setattr(s, "handle", handle)
        monkeypatch.setattr(s, "_push_budget", lambda _job: 0.01)
        with pytest.raises(asyncio.CancelledError):
            run(s._worker(0))
        assert stalled, "the first push hung"
        assert served == ["j5", "j6"], "the worker came back and served the next job"

    def test_the_push_budget_is_what_the_job_has_left(self):
        pending = job("j7")
        pending.deadline_ms = int(time.time() * 1000) + 30_000
        assert 25 < mm_sidecar.Sidecar._push_budget(pending) <= 30

        lapsed = job("j8")
        lapsed.deadline_ms = int(time.time() * 1000) - 60_000
        assert mm_sidecar.Sidecar._push_budget(lapsed) == mm_sidecar.PUSH_FLOOR_S

    def test_result_push_is_one_transaction(self, monkeypatch):
        client = FakeRedis(jobs=[job("j3")])
        s = sidecar(client)

        async def handle(j):
            return proto.JobResult(v=1, job_id=j.job_id, ok=True)

        monkeypatch.setattr(s, "handle", handle)
        with pytest.raises(asyncio.CancelledError):
            run(s._worker(0))
        (ops,) = client.executed
        assert [op[0] for op in ops] == ["lpush", "expire"]


class TestResultDelivery:
    """A popped job is always answered on its result key, with something redis takes."""

    @staticmethod
    def _serve(client, results, monkeypatch, *, max_result_bytes=None):
        s = sidecar(client)
        if max_result_bytes is not None:
            s._max_result_bytes = max_result_bytes

        async def handle(j):
            return results[j.job_id]

        monkeypatch.setattr(s, "handle", handle)
        monkeypatch.setattr(s, "_push_budget", lambda _job: 0.5)
        with pytest.raises(asyncio.CancelledError):
            run(s._worker(0))
        return s

    def test_an_oversized_result_is_answered_with_result_too_large(self, monkeypatch, caplog):
        video_job = job("j1")
        video_job.items = [proto.JobItem(modality="video", url="https://a/1.mp4")]
        client = FakeRedis(jobs=[video_job])
        big = proto.JobResult(
            v=1,
            job_id="j1",
            ok=True,
            mm_kwargs={"video": [b"\x80" * 4096]},
            mm_placeholders={"video": [proto.Placeholder(offset=1, length=4)]},
        )
        with caplog.at_level("WARNING", logger="smg_grpc_servicer.vllm.mm_sidecar"):
            self._serve(client, {"j1": big}, monkeypatch, max_result_bytes=1024)
        (raw,) = pushed_values(client)
        assert len(raw) < 1024, "the oversized payload never reached redis"
        answered = proto.decode_result(raw)
        assert not answered.ok
        assert answered.code == proto.CODE_RESULT_TOO_LARGE
        assert "transport limit 1024 bytes" in answered.message
        assert "reduce video length" in answered.message
        (record,) = [r for r in caplog.records if r.levelname == "WARNING"]
        assert "j1" in record.getMessage() and "video" in record.getMessage()

    def test_a_result_under_the_limit_is_pushed_as_is(self, monkeypatch):
        client = FakeRedis(jobs=[job("j1")])
        fine = proto.JobResult(v=1, job_id="j1", ok=True, mm_kwargs={"image": [b"\x80" * 64]})
        self._serve(client, {"j1": fine}, monkeypatch)
        (raw,) = pushed_values(client)
        assert proto.decode_result(raw).ok

    def test_a_failed_push_is_answered_with_result_push_failed(self, monkeypatch):
        client = FakeRedis(jobs=[job("j1")])
        s = sidecar(client)
        key = s._keys.result("j1")
        failures = fail_transactions_on(
            client, key, ConnectionResetError("Connection reset by peer"), times=1
        )
        self._serve(client, {"j1": proto.JobResult(v=1, job_id="j1", ok=True)}, monkeypatch)
        assert len(failures) == 1
        first, second = pushed_values(client)
        assert proto.decode_result(first).ok, "the real result was tried first"
        answered = proto.decode_result(second)
        assert not answered.ok
        assert answered.code == proto.CODE_RESULT_PUSH_FAILED
        assert answered.message == "ConnectionResetError: Connection reset by peer"

    def test_two_failed_pushes_log_one_error_and_keep_the_loop_alive(self, monkeypatch, caplog):
        client = FakeRedis(jobs=[job("j1"), job("j2")])
        s = sidecar(client)
        # redis-py's text of a refused pipeline quotes the command, the result with it.
        refused = ConnectionResetError("Command # 1 (LPUSH private) of pipeline caused error")
        fail_transactions_on(client, s._keys.result("j1"), refused)
        results = {
            "j1": proto.JobResult(v=1, job_id="j1", ok=True),
            "j2": proto.JobResult(v=1, job_id="j2", ok=True),
        }
        with caplog.at_level("WARNING", logger="smg_grpc_servicer.vllm.mm_sidecar"):
            self._serve(client, results, monkeypatch)
        errors = [r for r in caplog.records if r.levelname == "ERROR"]
        assert len(errors) == 1
        assert "j1" in errors[0].getMessage()
        assert "private" not in caplog.text
        assert proto.decode_result(pushed_values(client)[-1]).job_id == "j2"
        assert proto.decode_result(pushed_values(client)[-1]).ok


class TestResultLimit:
    """The transport limit is redis's bulk-length cap or the configured one, whichever is lower."""

    class _Config(FakeRedis):
        def __init__(self, reply=None, fail=None):
            super().__init__()
            self.reply = reply
            self.fail = fail
            self.asked = []

        async def config_get(self, name):
            self.asked.append(name)
            if self.fail is not None:
                raise self.fail
            return self.reply

    def test_a_lower_redis_cap_wins(self):
        client = self._Config(reply={b"proto-max-bulk-len": b"1048576"})
        s = sidecar(client)
        run(s._learn_result_limit())
        assert client.asked == ["proto-max-bulk-len"]
        assert s._max_result_bytes == 1048576

    def test_a_higher_redis_cap_keeps_the_configured_limit(self):
        client = self._Config(reply={"proto-max-bulk-len": str(2**40)})
        s = sidecar(client)
        s._max_result_bytes = 4096
        run(s._learn_result_limit())
        assert s._max_result_bytes == 4096

    def test_config_get_failing_keeps_the_configured_limit(self, caplog):
        client = self._Config(fail=ConnectionError("CONFIG is disabled"))
        s = sidecar(client)
        with caplog.at_level("INFO", logger="smg_grpc_servicer.vllm.mm_sidecar"):
            run(s._learn_result_limit())
        assert s._max_result_bytes == proto.DEFAULT_MAX_RESULT_BYTES
        assert any(str(proto.DEFAULT_MAX_RESULT_BYTES) in r.getMessage() for r in caplog.records)

    def test_an_unreadable_reply_keeps_the_configured_limit(self):
        client = self._Config(reply={b"proto-max-bulk-len": b"lots"})
        s = sidecar(client)
        run(s._learn_result_limit())
        assert s._max_result_bytes == proto.DEFAULT_MAX_RESULT_BYTES


class TestHeartbeat:
    def test_hello_and_ttl_are_one_transaction(self, monkeypatch):
        client = FakeRedis()
        s = sidecar(client)
        monkeypatch.setattr(mm_sidecar, "HELLO_REFRESH_S", 0)

        async def stop_after_two():
            task = asyncio.ensure_future(s._heartbeat())
            while len(client.executed) < 2:
                await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        run(stop_after_two())
        ops = client.executed[0]
        assert ops[0][0] == "hset" and ops[0][1] == s._keys.hello
        assert ops[0][2]["schemes"] == "http,https,data"
        assert ops[0][2]["model"] == "m"
        assert ops[0][2]["settings_source"] == "redis_url=flag,sidecar_namespace=env"
        assert ops[0][2]["max_result_bytes"] == str(proto.DEFAULT_MAX_RESULT_BYTES)
        assert ops[1] == ("expire", s._keys.hello, proto.HELLO_TTL_S)

    def test_heartbeat_survives_a_stalled_refresh(self, monkeypatch):
        client = FakeRedis()
        stalled = stall_the_first_transaction(client)
        s = sidecar(client)
        monkeypatch.setattr(mm_sidecar, "HELLO_REFRESH_S", 0)
        monkeypatch.setattr(mm_sidecar, "HELLO_TTL_S", 0.01)

        async def stop_after_two():
            task = asyncio.ensure_future(s._heartbeat())
            while len(client.executed) < 2:
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        run(stop_after_two())
        assert stalled, "the first refresh hung"
        assert len(client.executed) >= 2, "the heartbeat came back and refreshed again"

    def test_heartbeat_survives_a_failed_refresh(self, monkeypatch):
        client = FakeRedis()
        client.execute_fail = ConnectionError("redis down")
        s = sidecar(client)
        monkeypatch.setattr(mm_sidecar, "HELLO_REFRESH_S", 0)

        async def stop_after_two():
            task = asyncio.ensure_future(s._heartbeat())
            while len(client.executed) < 2:
                await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        run(stop_after_two())
        assert len(client.executed) >= 2


class TestServe:
    """The entrypoint builds the client that actually runs in a deployment."""

    @staticmethod
    def _stub(monkeypatch):
        seen = {}

        def module(name, **attrs):
            mod = types.ModuleType(name)
            mod.__dict__.update(attrs)
            monkeypatch.setitem(sys.modules, name, mod)
            return mod

        def from_url(url, **kw):
            seen.update(kw)
            seen["url"] = url

        redis_asyncio = module("redis.asyncio", from_url=from_url)
        module("redis", asyncio=redis_asyncio)
        module("vllm")
        module("vllm.renderers")
        module("vllm.renderers.registry", renderer_from_config=lambda config: object())

        async def returns_at_once():
            return None

        def sidecar(*a, **kw):
            seen["sidecar_kwargs"] = kw
            return types.SimpleNamespace(run=returns_at_once)

        monkeypatch.setattr(mm_sidecar, "build_config", lambda args: object())
        monkeypatch.setattr(mm_sidecar, "Sidecar", sidecar)
        return seen

    def _serve(self, monkeypatch, args=None, env=None):
        seen = self._stub(monkeypatch)
        # Hermetic: none of the worker's variables may leak in from the machine.
        for _flag, env_name, _default in mm_processor._MM_SETTING_SPECS.values():
            monkeypatch.delenv(env_name, raising=False)
        for name, value in (env or {}).items():
            monkeypatch.setenv(name, value)
        if args is None:
            args = types.SimpleNamespace(
                redis_url="redis://cache:6379/0", namespace="ns", concurrency=2
            )
        run(mm_sidecar.serve(args))
        return seen

    def test_flags_reach_the_client_and_the_sidecar(self, monkeypatch):
        seen = self._serve(
            monkeypatch,
            env={
                "SMG_VLLM_MM_REDIS_URL": "redis://env:6379/3",
                "SMG_VLLM_MM_SIDECAR_NAMESPACE": "ns-env",
                # Worker-only, unreadable: the sidecar never reads it.
                "SMG_VLLM_MM_MAX_INFLIGHT": "sixty-four",
            },
        )
        assert seen["url"] == "redis://cache:6379/0"
        assert seen["sidecar_kwargs"]["namespace"] == "ns"
        assert seen["sidecar_kwargs"]["settings"].sources == {
            "redis_url": "flag",
            "sidecar_namespace": "flag",
            "allow_private_media_hosts": "default",
        }

    def test_the_startup_log_hides_redis_credentials(self, monkeypatch, caplog):
        args = types.SimpleNamespace(
            redis_url="redis://user:s3cret@cache:6379/0", namespace=None, concurrency=1
        )
        with caplog.at_level("INFO", logger="smg_grpc_servicer.vllm.mm_sidecar"):
            seen = self._serve(monkeypatch, args=args)
        assert seen["url"] == "redis://user:s3cret@cache:6379/0", "the client gets the real url"
        settings_lines = [
            r.getMessage() for r in caplog.records if "sidecar settings" in r.getMessage()
        ]
        assert settings_lines and "s3cret" not in settings_lines[0]
        assert "redis_url=redis://***@cache:6379/0" in settings_lines[0]
        assert mm_sidecar.redacted_url("redis://cache:6379/0") == "redis://cache:6379/0"
        # redis-py also reads credentials from the query string.
        assert (
            mm_sidecar.redacted_url("redis://cache:6379/0?password=s3cret&db=1")
            == "redis://cache:6379/0"
        )
        assert mm_sidecar.redacted_url("rediss://u:p@cache:6380/2#x") == "rediss://***@cache:6380/2"

    def test_env_fills_in_for_absent_flags(self, monkeypatch):
        args = types.SimpleNamespace(redis_url=None, namespace=None, concurrency=1)
        seen = self._serve(
            monkeypatch,
            args=args,
            env={
                "SMG_VLLM_MM_REDIS_URL": "redis://env:6379/3",
                "SMG_VLLM_MM_SIDECAR_NAMESPACE": "ns-env",
            },
        )
        assert seen["url"] == "redis://env:6379/3"
        assert seen["sidecar_kwargs"]["namespace"] == "ns-env"
        settings = seen["sidecar_kwargs"]["settings"]
        assert settings.sources["redis_url"] == "env"
        # The worker's timeout reaches the sidecar as each job's deadline, so
        # the sidecar resolves no timeout setting of its own.
        assert settings.sidecar_timeout_ms is None
        assert "sidecar_timeout_ms" not in settings.sources

    def test_the_parser_has_no_timeout_flag(self, monkeypatch):
        parser = mm_sidecar.build_parser(lambda parser: parser)
        args = parser.parse_args([])
        assert not hasattr(args, "mm_sidecar_timeout_ms")
        assert args.redis_url is None and args.namespace is None

    def test_waiting_for_a_job_has_no_read_deadline(self, monkeypatch):
        # The wait for the next job is meant to sit on the socket for JOB_WAIT_S.
        assert self._serve(monkeypatch)["socket_timeout"] is None

    def test_reaching_the_server_still_gives_up(self, monkeypatch):
        assert self._serve(monkeypatch)["socket_connect_timeout"] == 1.0
