"""Unit tests for the worker-side media processor configuration (engine-free).

Run with: pytest grpc_servicer/tests/test_vllm_mm_processor.py
"""

import argparse
import asyncio
import binascii
import errno
import importlib.util
import logging
import os
import socket
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

# Import the module directly to avoid pulling vllm via the package __init__
_MODULE_PATH = Path(__file__).parents[1] / "smg_grpc_servicer" / "vllm" / "mm_processor.py"
_spec = importlib.util.spec_from_file_location("mm_processor", _MODULE_PATH)
mm_processor = importlib.util.module_from_spec(_spec)
# Registered so dataclass decorators can resolve the module by name.
sys.modules[_spec.name] = mm_processor
_spec.loader.exec_module(mm_processor)

from smg_grpc_servicer.vllm.media_host_guard import mark_raised_by_fetch  # noqa: E402


@dataclass
class _Item:
    modality: str
    url: str


class TestResolveMode:
    def test_defaults_to_off(self):
        assert mm_processor.resolve_mm_processor_mode({}) == "off"
        assert mm_processor.resolve_mm_processor_mode({"SMG_VLLM_MM_PROCESSOR": ""}) == "off"

    def test_normalizes_case_and_whitespace(self):
        assert mm_processor.resolve_mm_processor_mode({"SMG_VLLM_MM_PROCESSOR": " InProcess "}) == (
            "inprocess"
        )

    def test_rejects_unknown_mode(self):
        # The flag is the interface now; the message names it first.
        with pytest.raises(ValueError, match="--mm-processor / SMG_VLLM_MM_PROCESSOR='sidecar'"):
            mm_processor.resolve_mm_processor_mode({"SMG_VLLM_MM_PROCESSOR": "sidecar"})


class TestEnvInt:
    def test_default_when_unset(self):
        assert mm_processor.env_int({}, "K", 7) == 7
        assert mm_processor.env_int({"K": "  "}, "K", 7) == 7

    def test_parses_positive(self):
        assert mm_processor.env_int({"K": "12"}, "K", 7) == 12

    @pytest.mark.parametrize("raw", ["0", "-1", "abc"])
    def test_rejects_invalid(self, raw):
        with pytest.raises(ValueError, match="K="):
            mm_processor.env_int({"K": raw}, "K", 7)

    def test_zero_is_allowed_only_when_asked_for(self):
        assert mm_processor.env_int({"K": "0"}, "K", 7, minimum=0) == 0
        with pytest.raises(ValueError, match="K='-1' must be at least 0"):
            mm_processor.env_int({"K": "-1"}, "K", 7, minimum=0)


class TestVideoFrameBudget:
    def test_no_budget_leaves_the_kwargs_alone(self):
        kwargs = {"video": {"num_frames": 40, "fps": 2}}
        assert mm_processor.clamp_video_frames(kwargs, 0) is kwargs
        assert mm_processor.clamp_video_frames(None, 0) is None

    def test_a_budget_caps_an_explicit_frame_count(self):
        kwargs = {"video": {"num_frames": 40, "fps": 2}, "image": {"x": 1}}
        assert mm_processor.clamp_video_frames(kwargs, 16) == {
            "video": {"num_frames": 16, "fps": 2},
            "image": {"x": 1},
        }
        assert kwargs["video"]["num_frames"] == 40, "the engine config is not mutated"

    def test_a_budget_never_raises_the_frame_count(self):
        kwargs = {"video": {"num_frames": 8}}
        assert mm_processor.clamp_video_frames(kwargs, 16) == {"video": {"num_frames": 8}}
        assert mm_processor.clamp_video_frames({}, 16, default_frames=32) == {
            "video": {"num_frames": 16}
        }
        assert mm_processor.clamp_video_frames({}, 64, default_frames=32) == {
            "video": {"num_frames": 32}
        }

    def test_an_explicit_every_frame_setting_is_capped_too(self):
        # vLLM reads num_frames <= 0 as "every frame": the very case the budget is for.
        for every in (-1, 0):
            assert mm_processor.clamp_video_frames({"video": {"num_frames": every}}, 16) == {
                "video": {"num_frames": 16}
            }

    def test_an_unknown_default_leaves_sampling_untouched(self, caplog):
        # A budget caps sampling and never raises it: with vLLM's default
        # unknown and no explicit count, writing the budget could do just that.
        assert mm_processor.clamp_video_frames(None, 16) is None
        kwargs = {"image": {}}
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert mm_processor.clamp_video_frames(kwargs, 16, default_frames=None) is kwargs
        assert sum("SMG_VLLM_MM_MAX_VIDEO_FRAMES" in r.getMessage() for r in caplog.records) == 1

    def test_vllms_default_is_read_from_the_media_package(self, monkeypatch):
        # vllm.multimodal.media re-exports VideoMediaIO; vllm.multimodal.video
        # does not exist on the vLLM this servicer targets.
        class _VideoMediaIO:
            def __init__(self, image_io, num_frames: int = 24, **kwargs):
                pass

        media = types.ModuleType("vllm.multimodal.media")
        media.VideoMediaIO = _VideoMediaIO
        monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
        monkeypatch.setitem(sys.modules, "vllm.multimodal", types.ModuleType("vllm.multimodal"))
        monkeypatch.setitem(sys.modules, "vllm.multimodal.media", media)
        monkeypatch.delitem(sys.modules, "vllm.multimodal.video", raising=False)
        assert mm_processor.vllm_default_video_frames() == 24
        del media.VideoMediaIO
        assert mm_processor.vllm_default_video_frames() is None


class TestItemBytes:
    def test_non_data_urls_are_unbounded(self):
        assert mm_processor.data_url_payload_bytes("https://a/1.png") is None
        assert mm_processor.data_url_payload_bytes("file:///a.png") is None

    def test_base64_payload_estimate(self):
        assert mm_processor.data_url_payload_bytes("data:image/png;base64,AAAAAAAA") == 6

    def test_plain_payload_length(self):
        assert mm_processor.data_url_payload_bytes("DATA:text/plain,hello") == 5

    def test_enforce_caps_data_urls_only(self):
        items = [
            _Item("image", "https://a/1.png"),
            _Item("image", "data:image/png;base64,AAAAAAAA"),
        ]
        mm_processor.enforce_item_bytes(items, 6)
        with pytest.raises(
            ValueError,
            match=(
                "media_refs\\[1\\].*6 bytes, above the 5-byte cap "
                "\\(the worker's --mm-max-item-bytes, SMG_VLLM_MM_MAX_ITEM_BYTES\\)"
            ),
        ) as raised:
            mm_processor.enforce_item_bytes(items, 5)
        assert mm_processor.client_media_code(raised.value) == "media_too_large"


class TestItemCount:
    class _MmConfig:
        def __init__(self, limits):
            self._limits = limits

        def get_limit_per_prompt(self, modality):
            return self._limits[modality]

    def test_within_cap_passes(self):
        items = [_Item("image", f"https://a/{i}.png") for i in range(3)]
        mm_processor.enforce_item_count(items, {"image": 3, "video": 1})

    def test_over_cap_is_rejected(self):
        items = [_Item("image", f"https://a/{i}.png") for i in range(4)]
        with pytest.raises(ValueError, match="4 image items, above this worker's limit of 3"):
            mm_processor.enforce_item_count(items, {"image": 3, "video": 1})

    def test_each_kind_is_counted_on_its_own(self):
        items = [_Item("image", "https://a/1.png"), _Item("video", "https://a/1.mp4")]
        mm_processor.enforce_item_count(items, {"image": 1, "video": 1})
        with pytest.raises(ValueError, match="1 video items, above this worker's limit of 0"):
            mm_processor.enforce_item_count(items, {"image": 1, "video": 0})

    def test_limits_follow_the_engine_by_default(self):
        cfg = self._MmConfig({"image": 200, "video": 4, "audio": 3})
        assert mm_processor.item_limits(cfg) == {"image": 200, "video": 4, "audio": 3}

    def test_override_applies_to_every_kind(self):
        cfg = self._MmConfig({"image": 200, "video": 4, "audio": 3})
        assert mm_processor.item_limits(cfg, 2) == {"image": 2, "video": 2, "audio": 2}


class TestBuildProcessor:
    class _ModelConfig:
        def __init__(self, multimodal: bool):
            self.is_multimodal_model = multimodal

    class _Engine:
        def __init__(self, multimodal: bool = True):
            self.model_config = TestBuildProcessor._ModelConfig(multimodal)

    def test_off_returns_none(self):
        assert mm_processor.build_mm_processor(self._Engine(), env={}) is None

    def test_non_multimodal_model_returns_none(self):
        env = {"SMG_VLLM_MM_PROCESSOR": "inprocess"}
        assert mm_processor.build_mm_processor(self._Engine(multimodal=False), env=env) is None

    def test_smg_mode_is_the_rust_servicers(self):
        # The mode parses (the launcher's flag takes it) but the Python servicer
        # has no such processor: refused with the pointer to the Rust one.
        assert mm_processor.MmSettings(processor="smg").resolve(env={}).processor == "smg"
        with pytest.raises(ValueError, match="Rust servicer"):
            mm_processor.build_mm_processor(self._Engine(), env={"SMG_VLLM_MM_PROCESSOR": "smg"})

    def test_smg_mode_is_refused_before_any_engine_exists(self, caplog):
        # The launcher's settings alone decide: the same refusal, with no
        # engine built and no model loaded, in the flag and the env form.
        MmSettings = mm_processor.MmSettings
        check = mm_processor.require_python_servicer_mode
        with pytest.raises(ValueError, match="Rust servicer") as flagged:
            check(MmSettings(processor="smg"), env={})
        with pytest.raises(ValueError, match="Rust servicer") as exported:
            check(MmSettings(), env={"SMG_VLLM_MM_PROCESSOR": "smg"})
        with pytest.raises(ValueError, match="Rust servicer") as late:
            mm_processor.build_mm_processor(self._Engine(), env={"SMG_VLLM_MM_PROCESSOR": "smg"})
        assert str(flagged.value) == str(exported.value) == str(late.value)
        assert str(late.value) == mm_processor.SMG_MODE_REFUSAL
        # A resolved settings object gets the same verdict.
        with pytest.raises(ValueError, match="Rust servicer"):
            check(MmSettings(processor="smg").resolve(env={}), env={})
        # The modes the Python servicer serves pass, flag over env, default off.
        assert check(MmSettings(processor="inprocess"), env={}) == "inprocess"
        assert check(MmSettings(processor="inprocess"), env={"SMG_VLLM_MM_PROCESSOR": "smg"}) == (
            "inprocess"
        )
        assert check(MmSettings(), env={"SMG_VLLM_MM_PROCESSOR": "redis"}) == "redis"
        assert check(MmSettings(), env={}) == "off"
        assert check(None, env={}) == "off"
        with pytest.raises(ValueError, match="is not one of"):
            check(MmSettings(), env={"SMG_VLLM_MM_PROCESSOR": "sidecar"})
        # Every other setting is validated as the servicer's constructor
        # validates it, whatever the mode: a knob it cannot use is refused
        # before the load too.
        with pytest.raises(ValueError, match="--mm-max-inflight=0 must be positive"):
            check(MmSettings(processor="off", max_inflight=0), env={})
        with pytest.raises(ValueError, match="SMG_VLLM_MM_MAX_ITEM_BYTES='abc' is not an integer"):
            check(MmSettings(), env={"SMG_VLLM_MM_MAX_ITEM_BYTES": "abc"})
        with pytest.raises(ValueError, match="SMG_VLLM_MM_SIDECAR_MAX_QUEUE='-1' must be positive"):
            check(MmSettings(processor="inprocess"), env={"SMG_VLLM_MM_SIDECAR_MAX_QUEUE": "-1"})
        assert check(MmSettings(processor="off", max_inflight=8), env={}) == "off"
        # So is the frame budget the processors read at construction, for the
        # modes that read it.
        frames = "SMG_VLLM_MM_MAX_VIDEO_FRAMES"
        with pytest.raises(ValueError, match=f"{frames}='abc' is not an integer"):
            check(MmSettings(processor="inprocess"), env={frames: "abc"})
        with pytest.raises(ValueError, match=f"{frames}='-1' must be at least 0"):
            check(MmSettings(processor="redis"), env={frames: "-1"})
        assert check(MmSettings(processor="inprocess"), env={frames: "0"}) == "inprocess"
        assert check(MmSettings(processor="off"), env={frames: "abc"}) == "off"
        # No deprecation line of its own for the variable behind a defined
        # flag: the servicer's own resolve logs that once, later.
        caplog.set_level(logging.WARNING)
        ns = argparse.Namespace(mm_processor=None, mm_max_items=None)
        env = {"SMG_VLLM_MM_PROCESSOR": "inprocess", "SMG_VLLM_MM_MAX_ITEMS": "2"}
        assert check(MmSettings.from_args(ns), env=env) == "inprocess"
        assert "deprecated" not in caplog.text

    def test_invalid_item_cap_is_rejected_before_construction(self):
        env = {"SMG_VLLM_MM_PROCESSOR": "inprocess", "SMG_VLLM_MM_MAX_ITEM_BYTES": "0"}
        with pytest.raises(ValueError, match="SMG_VLLM_MM_MAX_ITEM_BYTES"):
            mm_processor.build_mm_processor(self._Engine(), env=env)

    def test_invalid_inflight_is_rejected_even_while_off(self):
        # The cap also bounds router-preprocessed media, so it is read either way.
        env = {"SMG_VLLM_MM_MAX_INFLIGHT": "sixty-four"}
        with pytest.raises(ValueError, match="SMG_VLLM_MM_MAX_INFLIGHT"):
            mm_processor.build_mm_processor(self._Engine(), env=env)

    def test_invalid_inflight_is_rejected_when_on(self):
        env = {"SMG_VLLM_MM_PROCESSOR": "inprocess", "SMG_VLLM_MM_MAX_INFLIGHT": "0"}
        with pytest.raises(ValueError, match="SMG_VLLM_MM_MAX_INFLIGHT"):
            mm_processor.build_mm_processor(self._Engine(), env=env)

    def test_invalid_item_count_is_rejected_when_on(self):
        env = {"SMG_VLLM_MM_PROCESSOR": "inprocess", "SMG_VLLM_MM_MAX_ITEMS": "-1"}
        with pytest.raises(ValueError, match="SMG_VLLM_MM_MAX_ITEMS"):
            mm_processor.build_mm_processor(self._Engine(), env=env)

    def test_flag_settings_beat_the_env(self):
        # --mm-processor off keeps the processor unset even with the env asking for one.
        env = {"SMG_VLLM_MM_PROCESSOR": "inprocess"}
        settings = mm_processor.MmSettings(processor="off")
        assert mm_processor.build_mm_processor(self._Engine(), env=env, settings=settings) is None

    def test_invalid_frame_budget_is_rejected_when_on(self):
        env = {"SMG_VLLM_MM_PROCESSOR": "inprocess", "SMG_VLLM_MM_MAX_VIDEO_FRAMES": "-4"}
        with pytest.raises(ValueError, match="SMG_VLLM_MM_MAX_VIDEO_FRAMES"):
            mm_processor.build_mm_processor(self._Engine(), env=env)


class TestMmSettings:
    """Flag > env > default, each value remembering where it came from."""

    LOGGER = "mm_processor"

    def test_defaults_when_nothing_is_set(self):
        resolved = mm_processor.MmSettings().resolve(env={})
        assert resolved.processor == "off"
        assert resolved.max_inflight == mm_processor.DEFAULT_MAX_INFLIGHT
        assert resolved.max_item_bytes == mm_processor.DEFAULT_MAX_ITEM_BYTES
        assert resolved.max_items is None
        assert resolved.redis_url == "redis://127.0.0.1:6379/0"
        assert resolved.sidecar_timeout_ms == 30_000
        assert resolved.sidecar_max_queue == 256
        assert resolved.sidecar_namespace is None
        assert resolved.turbojpeg == "prefer"
        assert resolved.source == "default"
        assert set(resolved.sources.values()) == {"default"}
        assert resolved.resolved

    @staticmethod
    def _launcher_with_the_flags(**values):
        """A namespace as a launcher that defines every `--mm-*` flag parses it."""
        return types.SimpleNamespace(
            **{f"mm_{name}": values.get(name) for name in mm_processor._MM_SETTING_SPECS},
            model="m",
        )

    def test_env_fills_what_the_flags_left_unset(self, caplog):
        """The launcher defines the flags, the operator set the variables: the
        values apply, each with a line pointing at the flag it stands in for."""
        env = {
            "SMG_VLLM_MM_PROCESSOR": " Redis ",
            "SMG_VLLM_MM_MAX_ITEM_BYTES": "4096",
            "SMG_VLLM_MM_SIDECAR_TIMEOUT_MS": "1000",
            "SMG_VLLM_MM_MAX_ITEMS": "3",
        }
        settings = mm_processor.MmSettings.from_args(self._launcher_with_the_flags())
        with caplog.at_level("WARNING", logger=self.LOGGER):
            resolved = settings.resolve(env=env)
        assert resolved.processor == "redis"
        assert resolved.max_item_bytes == 4096
        assert resolved.sidecar_timeout_ms == 1000
        assert resolved.max_items == 3
        assert resolved.sources["processor"] == "env"
        assert resolved.sources["max_item_bytes"] == "env"
        assert resolved.sources["max_inflight"] == "default"
        assert resolved.source == "env"
        messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert (
            "SMG_VLLM_MM_PROCESSOR is deprecated in favour of --mm-processor; env support ends"
            " in the next minor release"
        ) in messages
        assert sum("SMG_VLLM_MM_PROCESSOR is deprecated" in m for m in messages) == 1
        assert sum("is deprecated in favour of" in m for m in messages) == 4

    def test_env_alone_on_a_launcher_without_the_flags_logs_no_deprecation(self, caplog):
        """A launcher that defines no `--mm-*` flag (upstream's stock gRPC
        launcher without this package's plugin, a servicer built without a
        namespace): the variables are its one way to set the values, and are
        read as such, without a deprecation line pointing at a flag it lacks."""
        env = {"SMG_VLLM_MM_PROCESSOR": "smg", "SMG_VLLM_MM_MAX_ITEM_BYTES": "4096"}
        older_launcher = types.SimpleNamespace(model="m")
        with caplog.at_level("WARNING", logger=self.LOGGER):
            bare = mm_processor.MmSettings().resolve(env=env)
            older = mm_processor.MmSettings.from_args(older_launcher).resolve(env=env)
        assert not [r for r in caplog.records if "deprecated" in r.getMessage()]
        for resolved in (bare, older):
            assert (resolved.processor, resolved.max_item_bytes) == ("smg", 4096)
            assert resolved.source == "env" and resolved.sources["max_item_bytes"] == "env"
            assert resolved.flags_defined == frozenset()

    def test_the_turbojpeg_variable_is_not_deprecated_beside_its_flag(self, caplog):
        """`SMG_VLLM_MM_TURBOJPEG` is documented beside `--mm-turbojpeg` as a
        supported way to set the policy (as the router's `SMG_MM_TURBOJPEG`
        is), not a legacy spelling of it: a launcher that defines the flag
        reads the variable without a deprecation line."""
        settings = mm_processor.MmSettings.from_args(self._launcher_with_the_flags())
        with caplog.at_level("WARNING", logger=self.LOGGER):
            resolved = settings.resolve(env={"SMG_VLLM_MM_TURBOJPEG": "require"})
        assert not [r for r in caplog.records if "deprecated" in r.getMessage()]
        assert (resolved.turbojpeg, resolved.sources["turbojpeg"]) == ("require", "env")

    def test_the_deprecation_line_follows_the_flags_the_launcher_defines(self, caplog):
        """A launcher with some of the flags: the variable behind a flag it
        defines logs the line, the variable behind one it lacks does not."""
        settings = mm_processor.MmSettings.from_args(
            types.SimpleNamespace(mm_processor=None, model="m")
        )
        env = {"SMG_VLLM_MM_PROCESSOR": "inprocess", "SMG_VLLM_MM_MAX_INFLIGHT": "7"}
        with caplog.at_level("WARNING", logger=self.LOGGER):
            resolved = settings.resolve(env=env)
        assert [r.getMessage() for r in caplog.records] == [
            "SMG_VLLM_MM_PROCESSOR is deprecated in favour of --mm-processor; env support ends"
            " in the next minor release"
        ]
        assert (resolved.processor, resolved.max_inflight) == ("inprocess", 7)
        assert resolved.sources["processor"] == resolved.sources["max_inflight"] == "env"
        assert settings.flags_defined == resolved.flags_defined == frozenset({"processor"})

    def test_flags_win_over_env_and_log_no_deprecation(self, caplog):
        requested = mm_processor.MmSettings(
            processor="inprocess", max_item_bytes=64, sidecar_timeout_ms=5
        )
        env = {
            "SMG_VLLM_MM_PROCESSOR": "redis",
            "SMG_VLLM_MM_MAX_ITEM_BYTES": "4096",
            "SMG_VLLM_MM_SIDECAR_TIMEOUT_MS": "1000",
        }
        with caplog.at_level("WARNING", logger=self.LOGGER):
            resolved = requested.resolve(env=env)
        assert resolved.processor == "inprocess"
        assert resolved.max_item_bytes == 64
        assert resolved.sidecar_timeout_ms == 5
        assert resolved.sources["processor"] == "flag"
        assert resolved.sources["sidecar_timeout_ms"] == "flag"
        assert resolved.source == "flag"
        assert not [r for r in caplog.records if "deprecated" in r.getMessage()]

    def test_from_args_reads_the_launcher_namespace(self):
        """Read all current flags while accepting older launcher namespaces."""
        args = types.SimpleNamespace(
            mm_processor="redis",
            mm_max_inflight=None,
            mm_max_item_bytes=None,
            mm_max_items=None,
            mm_redis_url="redis://cache:6379/1",
            mm_sidecar_timeout_ms=None,
            mm_sidecar_max_queue=None,
            mm_sidecar_namespace="ns",
            mm_turbojpeg=None,
            mm_fetch_timeout_ms=None,
            mm_video_fetch_timeout_ms=None,
            mm_fetch_max_retries=None,
            mm_fetch_initial_backoff_ms=None,
            mm_fetch_max_backoff_ms=None,
            mm_allow_private_media_hosts=None,
            model="m",
        )
        settings = mm_processor.MmSettings.from_args(args)
        assert settings == mm_processor.MmSettings(
            processor="redis", redis_url="redis://cache:6379/1", sidecar_namespace="ns"
        )
        assert settings.flags_defined == frozenset(mm_processor._MM_SETTING_SPECS)
        # An older launcher namespace without the flags asks for nothing, and
        # is remembered as a launcher without them.
        older = mm_processor.MmSettings.from_args(types.SimpleNamespace(model="m"))
        assert older == mm_processor.MmSettings()
        assert older.flags_defined == frozenset()

    def test_flag_values_are_validated_like_env_values(self):
        with pytest.raises(ValueError, match="--mm-processor='sidecar' is not one of"):
            mm_processor.MmSettings(processor="sidecar").resolve(env={})
        with pytest.raises(ValueError, match="--mm-max-item-bytes=0 must be positive"):
            mm_processor.MmSettings(max_item_bytes=0).resolve(env={})
        with pytest.raises(ValueError, match="SMG_VLLM_MM_MAX_INFLIGHT"):
            mm_processor.MmSettings().resolve(env={"SMG_VLLM_MM_MAX_INFLIGHT": "0"})

    def test_private_media_hosts_are_refused_unless_the_flag_or_variable_allows_them(self):
        resolved = mm_processor.MmSettings().resolve(env={})
        assert resolved.allow_private_media_hosts is False
        assert resolved.sources["allow_private_media_hosts"] == "default"
        env = {"SMG_MM_ALLOW_PRIVATE_MEDIA_HOSTS": "true"}
        resolved = mm_processor.MmSettings().resolve(env=env)
        assert (
            resolved.allow_private_media_hosts,
            resolved.sources["allow_private_media_hosts"],
        ) == (
            True,
            "env",
        )
        with pytest.raises(ValueError, match="is not a boolean"):
            mm_processor.MmSettings().resolve(env={"SMG_MM_ALLOW_PRIVATE_MEDIA_HOSTS": "maybe"})
        parser = argparse.ArgumentParser()
        assert "--mm-allow-private-media-hosts" in mm_processor.add_mm_arguments(parser)
        args = parser.parse_args(["--mm-allow-private-media-hosts"])
        assert args.mm_allow_private_media_hosts is True
        assert parser.parse_args([]).mm_allow_private_media_hosts is None
        resolved = mm_processor.MmSettings.from_args(args).resolve(env={})
        assert (
            resolved.allow_private_media_hosts,
            resolved.sources["allow_private_media_hosts"],
        ) == (
            True,
            "flag",
        )
        # Carried into the environment as the servicer without a namespace reads it.
        environ: dict[str, str] = {}
        mm_processor.export_mm_flags(args, environ)
        assert mm_processor.MmSettings().resolve(env=environ).allow_private_media_hosts is True

    def test_turbojpeg_policy_reads_prefer_or_require_and_refuses_the_rest(self):
        """The TurboJPEG policy: `prefer` by default, either value in any case
        from the flag or the variable, anything else refused at start."""
        assert mm_processor.MmSettings().resolve(env={}).turbojpeg == "prefer"
        resolved = mm_processor.MmSettings(turbojpeg=" Require ").resolve(env={})
        assert (resolved.turbojpeg, resolved.sources["turbojpeg"]) == ("require", "flag")
        resolved = mm_processor.MmSettings().resolve(env={"SMG_VLLM_MM_TURBOJPEG": "REQUIRE"})
        assert (resolved.turbojpeg, resolved.sources["turbojpeg"]) == ("require", "env")
        blank = mm_processor.MmSettings().resolve(env={"SMG_VLLM_MM_TURBOJPEG": "  "})
        assert (blank.turbojpeg, blank.sources["turbojpeg"]) == ("prefer", "default")
        with pytest.raises(ValueError, match="--mm-turbojpeg='required' is not one of"):
            mm_processor.MmSettings(turbojpeg="required").resolve(env={})
        with pytest.raises(ValueError, match="SMG_VLLM_MM_TURBOJPEG='required' is not one of"):
            mm_processor.MmSettings().resolve(env={"SMG_VLLM_MM_TURBOJPEG": "required"})
        parser = argparse.ArgumentParser()
        assert "--mm-turbojpeg" in mm_processor.add_mm_arguments(parser)
        assert parser.parse_args(["--mm-turbojpeg", "require"]).mm_turbojpeg == "require"
        # argparse checks `choices` after `type`: the flag reads in any case
        # with blanks around it, as `_validate_flag` reads the value.
        assert parser.parse_args(["--mm-turbojpeg", " REQUIRE "]).mm_turbojpeg == "require"
        assert parser.parse_args(["--mm-processor", "SMG"]).mm_processor == "smg"
        with pytest.raises(SystemExit):
            parser.parse_args(["--mm-turbojpeg", "required"])

    def test_a_subset_resolves_only_itself_under_its_own_flag_names(self, caplog):
        env = {
            "SMG_VLLM_MM_REDIS_URL": "redis://env:6379/3",
            "SMG_VLLM_MM_MAX_INFLIGHT": "not-a-number",  # worker-only, must not be read
            "SMG_VLLM_MM_PROCESSOR": "redis",  # worker-only, must not warn
        }
        with caplog.at_level("WARNING", logger=self.LOGGER):
            resolved = mm_processor.MmSettings(sidecar_namespace="ns").resolve(
                env=env,
                only=("redis_url", "sidecar_namespace", "sidecar_timeout_ms"),
                flags={"redis_url": "--redis-url", "sidecar_namespace": "--namespace"},
            )
        assert resolved.redis_url == "redis://env:6379/3"
        assert resolved.sidecar_namespace == "ns"
        assert resolved.sidecar_timeout_ms == 30_000
        assert resolved.max_inflight is None and resolved.processor is None
        assert resolved.sources == {
            "redis_url": "env",
            "sidecar_namespace": "flag",
            "sidecar_timeout_ms": "default",
        }
        messages = [r.getMessage() for r in caplog.records]
        assert messages == [
            "SMG_VLLM_MM_REDIS_URL is deprecated in favour of --redis-url; env support ends"
            " in the next minor release"
        ]

    def test_an_unknown_subset_name_fails_loudly(self):
        with pytest.raises(ValueError, match="unknown mm settings: \\['redis-url'\\]"):
            mm_processor.MmSettings().resolve(env={}, only=("redis-url",))

    def test_a_subset_resolved_object_cannot_build_a_processor(self):
        subset = mm_processor.MmSettings(processor="redis").resolve(env={}, only=("processor",))
        with pytest.raises(ValueError, match="resolved without"):
            mm_processor.build_mm_processor(
                types.SimpleNamespace(model_config=None), env={}, settings=subset
            )

    def test_resolving_twice_is_stable_and_quiet(self, caplog):
        env = {"SMG_VLLM_MM_PROCESSOR": "redis"}
        settings = mm_processor.MmSettings.from_args(self._launcher_with_the_flags())
        with caplog.at_level("WARNING", logger=self.LOGGER):
            once = settings.resolve(env=env)
            again = once.resolve(env={})
        assert again == once
        assert again.flags_defined == settings.flags_defined
        assert sum("deprecated" in r.getMessage() for r in caplog.records) == 1


class TestLauncherFlags:
    """The `--mm-*` flags on a launcher parser that lacks them, and their
    carry-over to a servicer built without the namespace."""

    LOGGER = "mm_processor"

    def test_add_mm_arguments_defines_what_from_args_reads(self, caplog):
        parser = argparse.ArgumentParser(prog="grpc_server")
        parser.add_argument("--port", type=int, default=50051)
        added = mm_processor.add_mm_arguments(parser)
        assert added == [flag for flag, _env, _default in mm_processor._MM_SETTING_SPECS.values()]
        args = parser.parse_args(
            ["--mm-processor", "smg", "--mm-max-item-bytes", "4096", "--mm-sidecar-namespace", "ns"]
        )
        settings = mm_processor.MmSettings.from_args(args)
        assert settings == mm_processor.MmSettings(
            processor="smg", max_item_bytes=4096, sidecar_namespace="ns"
        )
        assert settings.flags_defined == frozenset(mm_processor._MM_SETTING_SPECS)
        # The flag wins over the variable, quietly; a flag left out takes the
        # variable, with the line that points at the flag.
        env = {"SMG_VLLM_MM_PROCESSOR": "redis", "SMG_VLLM_MM_MAX_INFLIGHT": "9"}
        with caplog.at_level("WARNING", logger=self.LOGGER):
            resolved = settings.resolve(env=env)
        assert (resolved.processor, resolved.max_inflight) == ("smg", 9)
        assert (resolved.sources["processor"], resolved.sources["max_inflight"]) == ("flag", "env")
        assert [r.getMessage() for r in caplog.records] == [
            "SMG_VLLM_MM_MAX_INFLIGHT is deprecated in favour of --mm-max-inflight; env support"
            " ends in the next minor release"
        ]
        # A parser that has the flags already (a `vllm serve` with its own) gets none twice.
        assert mm_processor.add_mm_arguments(parser) == []
        assert "--mm-processor" in parser.format_help()
        # Bad values are the parser's errors, as for any flag.
        for argv in (["--mm-processor", "sidecar"], ["--mm-max-inflight", "many"]):
            with pytest.raises(SystemExit):
                parser.parse_args(argv)

    def test_carry_mm_flags_keeps_the_settings_for_a_servicer_built_without_them(
        self, monkeypatch, caplog
    ):
        """Upstream's launcher builds the servicer without its namespace: the
        settings the plugin kept from the parse are what the servicer resolves
        when given none, so a flag's value stays `source=flag` and a variable
        behind a flag the launcher has still gets its deprecation line; the
        set values reach the environment as well."""
        monkeypatch.setattr(mm_processor, "_launcher_settings", None)
        monkeypatch.setattr(mm_processor, "_environ_before_carry", None)
        monkeypatch.setenv("SMG_VLLM_MM_PROCESSOR", "off")
        assert mm_processor.launcher_settings() is None
        parser = argparse.ArgumentParser(prog="grpc_server")
        mm_processor.add_mm_arguments(parser)
        kept = mm_processor.carry_mm_flags(parser.parse_args(["--mm-processor", "inprocess"]))
        assert mm_processor.launcher_settings() is kept
        assert kept.flags_defined == frozenset(mm_processor._MM_SETTING_SPECS)
        assert os.environ["SMG_VLLM_MM_PROCESSOR"] == "inprocess"
        # The servicer's own expression, given no settings.
        env = {"SMG_VLLM_MM_PROCESSOR": "inprocess", "SMG_VLLM_MM_MAX_INFLIGHT": "7"}
        with caplog.at_level("WARNING", logger=self.LOGGER):
            resolved = (
                None or mm_processor.launcher_settings() or mm_processor.MmSettings()
            ).resolve(env=env)
        assert (resolved.processor, resolved.source) == ("inprocess", "flag")
        assert (resolved.max_inflight, resolved.sources["max_inflight"]) == (7, "env")
        assert [r.getMessage() for r in caplog.records] == [
            "SMG_VLLM_MM_MAX_INFLIGHT is deprecated in favour of --mm-max-inflight; env support"
            " ends in the next minor release"
        ]

    def test_export_mm_flags_carries_the_values_to_a_servicer_without_the_namespace(self):
        parser = argparse.ArgumentParser(prog="grpc_server")
        mm_processor.add_mm_arguments(parser)
        args = parser.parse_args(["--mm-processor", "inprocess", "--mm-max-items", "2"])
        environ = {"SMG_VLLM_MM_PROCESSOR": "redis"}
        exported = mm_processor.export_mm_flags(args, environ)
        assert exported == {"SMG_VLLM_MM_PROCESSOR": "inprocess", "SMG_VLLM_MM_MAX_ITEMS": "2"}
        assert environ == exported
        # A servicer built without the namespace resolves the same values, quietly.
        resolved = mm_processor.MmSettings().resolve(env=environ)
        assert (resolved.processor, resolved.max_items, resolved.source) == ("inprocess", 2, "env")
        # Flags left out export nothing: the environment keeps its own values.
        untouched = {"SMG_VLLM_MM_MAX_INFLIGHT": "5"}
        assert mm_processor.export_mm_flags(parser.parse_args([]), untouched) == {}
        assert untouched == {"SMG_VLLM_MM_MAX_INFLIGHT": "5"}


class TestInProcessConstruction:
    """The frame budget reaches the connector the in-process processor fetches with."""

    @staticmethod
    def _stub_vllm(monkeypatch, loaded, video_io=True):
        def module(name, **attrs):
            mod = types.ModuleType(name)
            mod.__dict__.update(attrs)
            monkeypatch.setitem(sys.modules, name, mod)
            return mod

        class _Registry:
            @staticmethod
            def load(name, **kwargs):
                loaded.update(kwargs)
                return object()

        class _VideoMediaIO:
            def __init__(self, image_io, num_frames: int = 32, **kwargs):
                pass

        module(
            "vllm", __version__="0.29.0", envs=types.SimpleNamespace(VLLM_MEDIA_CONNECTOR="http")
        )
        module("vllm.exceptions", VLLMClientError=ValueError)
        module("vllm.multimodal")
        media = module("vllm.multimodal.media")
        if video_io:
            media.VideoMediaIO = _VideoMediaIO
            module("vllm.multimodal.media.video", VideoMediaIO=_VideoMediaIO)
        module("vllm.multimodal.media.connector", MEDIA_CONNECTOR_REGISTRY=_Registry)
        module("vllm.connections", HTTPConnection=type("HTTPConnection", (), {}))
        module("vllm.transformers_utils")
        module("vllm.transformers_utils.processor", get_video_processor_cls_name=lambda cfg: "vp")

    @staticmethod
    def _engine(media_io_kwargs):
        mm_config = types.SimpleNamespace(
            media_io_kwargs=media_io_kwargs, get_limit_per_prompt=lambda modality: 4
        )
        model_config = types.SimpleNamespace(
            get_multimodal_config=lambda: mm_config,
            allowed_local_media_path="",
            allowed_media_domains=["example.com"],
        )

        class _Renderer:
            async def process_for_engine_async(self, prompt, *, arrival_time, skip_mm_cache):
                return prompt

        return types.SimpleNamespace(model_config=model_config, renderer=_Renderer())

    def test_budget_caps_the_connectors_video_frames(self, monkeypatch):
        loaded = {}
        self._stub_vllm(monkeypatch, loaded)
        engine = self._engine({"video": {"num_frames": 40}})
        mm_processor.InProcessMediaProcessor(engine, max_video_frames=16)
        assert loaded["media_io_kwargs"] == {"video": {"num_frames": 16}}
        assert engine.model_config.get_multimodal_config().media_io_kwargs == {
            "video": {"num_frames": 40}
        }

    def test_the_connector_fetches_through_the_media_host_guard(self, monkeypatch):
        loaded = {}
        self._stub_vllm(monkeypatch, loaded)
        mm_processor.InProcessMediaProcessor(self._engine(None))
        assert type(loaded["connection"]).__name__ == "GuardedHTTPConnection"
        assert loaded["allowed_media_domains"] == ["example.com"]

    def test_vllm_checks_the_first_url_against_the_allow_list_as_the_guard_reads_it(
        self, monkeypatch
    ):
        # vLLM's own check is exact membership: an entry it is handed with a
        # space or a capital would refuse the host the guard admits.
        loaded = {}
        self._stub_vllm(monkeypatch, loaded)
        engine = self._engine(None)
        engine.model_config.allowed_media_domains = [" Images.Example.com ", "", "[::1]"]
        mm_processor.InProcessMediaProcessor(engine)
        assert loaded["allowed_media_domains"] == ["[::1]", "images.example.com"]
        # A list that names no host still refuses every host, as it did.
        engine.model_config.allowed_media_domains = [" ", ""]
        mm_processor.InProcessMediaProcessor(engine)
        assert loaded["allowed_media_domains"] == [" ", ""]
        engine.model_config.allowed_media_domains = None
        mm_processor.InProcessMediaProcessor(engine)
        assert loaded["allowed_media_domains"] is None

    def test_budget_above_vllms_default_keeps_the_default(self, monkeypatch):
        loaded = {}
        self._stub_vllm(monkeypatch, loaded)
        mm_processor.InProcessMediaProcessor(self._engine(None), max_video_frames=64)
        assert loaded["media_io_kwargs"] == {"video": {"num_frames": 32}}

    def test_no_budget_passes_the_engine_kwargs_through(self, monkeypatch):
        loaded = {}
        self._stub_vllm(monkeypatch, loaded)
        mm_processor.InProcessMediaProcessor(self._engine({"video": {"num_frames": 40}}))
        assert loaded["media_io_kwargs"] == {"video": {"num_frames": 40}}

    def test_unknown_default_leaves_num_frames_absent(self, monkeypatch):
        loaded = {}
        self._stub_vllm(monkeypatch, loaded, video_io=False)
        mm_processor.InProcessMediaProcessor(self._engine({"image": {}}), max_video_frames=64)
        assert loaded["media_io_kwargs"] == {"image": {}}

    def test_a_fetched_image_reaches_the_engines_processor_as_fetched(self, monkeypatch, caplog):
        # The engine's processor floors a small image by its own rule: a raise
        # here first would move the size it lands on.
        caplog.set_level(logging.INFO)
        self._stub_vllm(monkeypatch, {})
        engine = self._engine(None)
        engine.model_config.model = "/models/ckpt"
        engine.model_config.hf_config = types.SimpleNamespace(model_type="minimax_m3_vl")
        p = mm_processor.InProcessMediaProcessor(engine)

        class _Image:
            def __init__(self, width, height):
                self.size = (width, height)

            def resize(self, size, resample):
                return _Image(*size)

        fetched = _Image(16, 16)

        async def fetch_image(url):
            return fetched

        p._connector = types.SimpleNamespace(fetch_image_async=fetch_image)
        image = run(p._fetch(0, _Item("image", "https://a/1.png")))
        assert image.size == (16, 16)
        assert image is fetched
        assert "raised" not in caplog.text


class TestRedisClient:
    @staticmethod
    def _stub(monkeypatch):
        calls = {}
        asyncio_mod = types.ModuleType("redis.asyncio")
        asyncio_mod.from_url = lambda url, **kwargs: calls.setdefault("kwargs", kwargs)
        redis_mod = types.ModuleType("redis")
        redis_mod.asyncio = asyncio_mod
        monkeypatch.setitem(sys.modules, "redis", redis_mod)
        monkeypatch.setitem(sys.modules, "redis.asyncio", asyncio_mod)
        return calls

    def test_reads_have_no_deadline_of_their_own(self, monkeypatch):
        calls = self._stub(monkeypatch)
        mm_processor._redis_client("redis://127.0.0.1:6379")
        # Redis 8 defaults this to five seconds, which is shorter than the waits
        # this client is built to make; the caller bounds each call instead.
        assert calls["kwargs"]["socket_timeout"] is None

    def test_connecting_still_gives_up(self, monkeypatch):
        calls = self._stub(monkeypatch)
        mm_processor._redis_client("redis://127.0.0.1:6379")
        assert calls["kwargs"]["socket_connect_timeout"] == 1.0

    def test_a_missing_client_names_the_extra(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "redis", None)
        with pytest.raises(ValueError, match="vllm-redis"):
            mm_processor._redis_client("redis://127.0.0.1:6379")


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


class TestFetchAll:
    def test_returns_results_in_order(self):
        async def value(v, delay):
            await asyncio.sleep(delay)
            return v

        assert run(mm_processor._fetch_all([value("a", 0.02), value("b", 0.0)])) == ["a", "b"]

    def test_first_failure_cancels_siblings(self):
        state = {"slow_cancelled": False, "slow_finished": False}

        async def slow():
            try:
                await asyncio.sleep(5)
                state["slow_finished"] = True
            except asyncio.CancelledError:
                state["slow_cancelled"] = True
                raise

        async def bad():
            await asyncio.sleep(0)
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            run(mm_processor._fetch_all([slow(), bad()]))
        assert state["slow_cancelled"] and not state["slow_finished"]

    def test_outer_cancellation_reaches_the_fetches(self):
        state = {"cancelled": False}

        async def slow():
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise

        async def scenario():
            outer = asyncio.ensure_future(mm_processor._fetch_all([slow()]))
            await asyncio.sleep(0.01)
            outer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await outer

        run(scenario())
        assert state["cancelled"]


class TestFetchErrorClassification:
    class _CallerError(Exception):
        """Stands in for vLLM's own "the caller sent something unusable" error."""

    class _Connector:
        def __init__(self, exc):
            self.exc = exc

        async def fetch_image_async(self, url):
            raise self.exc

    def processor(self, exc):
        p = mm_processor.InProcessMediaProcessor.__new__(mm_processor.InProcessMediaProcessor)
        p._connector = self._Connector(exc)
        p._video_processor = None
        p._caller_error = self._CallerError
        p._data_url_first_semicolon = False
        return p

    def test_transport_failures_are_retryable(self):
        p = self.processor(TimeoutError("image fetch timed out"))
        with pytest.raises(
            mm_processor.MmProcessorUnavailable,
            match="media_refs\\[3\\]: fetch failed: image fetch timed out",
        ) as raised:
            run(p._fetch(3, _Item("image", "https://a/1.png")))
        assert mm_processor.client_media_code(raised.value) is None

    @staticmethod
    def from_download(cause, wrapped=None):
        """What vLLM's loader raises when its download raises `cause`: the
        guarded connection marks it, and the loader may wrap it `from` it."""
        mark_raised_by_fetch(cause)
        if wrapped is None:
            return cause
        try:
            raise wrapped from cause
        except BaseException as e:  # noqa: BLE001 - the wrapped exception is the result
            return e

    def code_of(self, exc, url="https://a/1.png", processor=None):
        p = processor or self.processor(exc)
        with pytest.raises(type(exc)) as raised:
            run(p._fetch(0, _Item("image", url)))
        assert raised.value is exc
        return mm_processor.client_media_code(raised.value)

    def test_a_failure_that_names_the_references_host_is_typed_as_the_medias(self):
        """A refused connection and a name that does not resolve are the
        reference's own (client); a timeout and an origin 5xx may pass
        (transient). Each leaves as a fetch fault with its kind, still an
        `MmProcessorUnavailable`; a timeout, which has no words, gets its own."""

        class ClientConnectorError(OSError):
            def __init__(self, os_error, host="a"):
                super().__init__(f"Cannot connect to host {host}:443 [{os_error}]")
                self.os_error, self.host = os_error, host

        class ClientResponseError(Exception):
            def __init__(self, status):
                super().__init__(f"{status}, message='the origin said so'")
                self.status = status

        # Stands in for the fetcher's HTTP client library: the exception
        # classes the classifier reads, with the library's own inheritance.
        http = types.SimpleNamespace(
            ClientConnectorError=ClientConnectorError,
            ClientConnectorDNSError=type("DNSError", (ClientConnectorError,), {}),
            ClientSSLError=type("SSLError", (ClientConnectorError,), {}),
            ClientProxyConnectionError=type("ProxyConnectionError", (ClientConnectorError,), {}),
            ClientResponseError=ClientResponseError,
            ClientHttpProxyError=type("HttpProxyError", (ClientResponseError,), {}),
        )
        no_name = socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        wrong_version = OSError(1, "[SSL: WRONG_VERSION_NUMBER] wrong version number")
        for exc, fault, words in [
            (ClientConnectorError(ConnectionRefusedError(111, "refused")), "client", None),
            (http.ClientConnectorDNSError(no_name), "client", None),
            # Read by its class: the TLS library's generic code 1 is EPERM's.
            (http.ClientSSLError(wrong_version), "client", None),
            (TimeoutError(), "transient", "timed out"),
            (ClientResponseError(503), "transient", None),
        ]:
            p = self.processor(exc)
            p._fetch_fault = mm_processor.fetch_fault_classifier(http)
            with pytest.raises(mm_processor.MmMediaFetchFault) as raised:
                run(p._fetch(3, _Item("image", "https://a/1.png")))
            assert raised.value.fault == fault, repr(exc)
            assert str(raised.value) == f"media_refs[3]: fetch failed: {words or exc}", repr(exc)
            assert isinstance(raised.value, mm_processor.MmProcessorUnavailable)
        # What names the worker (its proxy, its resolver, its route, its
        # egress rules) or another host stays the plain retryable error.
        for exc in [
            http.ClientProxyConnectionError(ConnectionRefusedError(111, "refused")),
            http.ClientHttpProxyError(502),
            ClientConnectorError(ConnectionRefusedError(111, "refused"), host="b"),
            http.ClientConnectorDNSError(socket.gaierror(socket.EAI_AGAIN, "try again")),
            ClientConnectorError(OSError(errno.EHOSTUNREACH, "No route to host")),
            ClientConnectorError(PermissionError(errno.EPERM, "Operation not permitted")),
            ClientConnectorError(ConnectionResetError(104, "Connection reset by peer")),
            ClientResponseError(429),
        ]:
            p = self.processor(exc)
            p._fetch_fault = mm_processor.fetch_fault_classifier(http)
            with pytest.raises(mm_processor.MmProcessorUnavailable) as raised:
                run(p._fetch(3, _Item("image", "https://a/1.png")))
            assert type(raised.value) is mm_processor.MmProcessorUnavailable, repr(exc)

    def test_a_failed_fetch_is_quoted_at_debug_alone(self, caplog):
        with caplog.at_level(logging.INFO), pytest.raises(mm_processor.MmProcessorUnavailable):
            run(self.processor(OSError("?sig=x"))._fetch(0, _Item("image", "https://a/1.png")))
        assert "fetch failed for image: OSError, message of 6" in caplog.text
        assert "sig=x" not in caplog.text

    def test_caller_errors_pass_through(self):
        p = self.processor(self._CallerError("415 Unsupported Media Type"))
        with pytest.raises(self._CallerError, match="^415 Unsupported Media Type$"):
            run(p._fetch(0, _Item("image", "https://a/1.png")))

    def test_an_origins_refusal_is_a_failed_fetch(self):
        """An origin's 4xx, which vLLM wraps as its caller error: the fetch
        was attempted and failed, as the router answers it."""
        refused = self.from_download(
            RuntimeError("403, message='Forbidden'"),
            self._CallerError("Failed to fetch media from URL: HTTP 403 error"),
        )
        assert self.code_of(refused) == "media_fetch_failed"
        # A refusal the download raises as it is, unwrapped, reads the same.
        assert self.code_of(self.from_download(ValueError("bad redirect"))) == "media_fetch_failed"

    @pytest.mark.parametrize(
        "failure",
        [
            ValueError("Failed to load image: cannot identify image file"),
            ValueError("Failed to load image: image file is truncated"),
            binascii.Error("Incorrect padding"),
        ],
    )
    def test_media_that_does_not_decode_is_refused_as_sent(self, failure):
        """Bytes the fetch delivered (or a data URL carried) that do not
        decode: the request's media as it sent it, as the router answers an
        image that does not decode or bad base64, not a failed fetch."""
        assert self.code_of(failure) == "invalid_multimodal_request"
        p = self.processor(failure)
        assert self.code_of(failure, url="data:image/png;base64,AAAA", processor=p) == (
            "invalid_multimodal_request"
        )

    def test_a_reference_refused_before_the_download_is_refused_as_sent(self):
        """A URL that does not parse, a domain off the allow-list, a scheme
        the fetcher does not take, a data URL with no payload: all raised
        before any fetch."""
        refused = self._CallerError("The URL must be from one of the allowed domains")
        assert self.code_of(refused) == "invalid_multimodal_request"

    def test_a_download_over_the_size_cap_is_too_large(self):
        class _TooLarge(ValueError):
            pass

        too_large = self.from_download(
            _TooLarge("Remote media download exceeds VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB=10"),
            self._CallerError("Failed to fetch media from URL: Remote media download exceeds"),
        )
        p = self.processor(too_large)
        p._download_too_large = (_TooLarge,)
        assert self.code_of(too_large, processor=p) == "media_too_large"

    def test_a_host_the_policy_refuses_is_refused_as_the_request_sent_it(self):
        """The host guard's refusal, raised in the download and wrapped by
        vLLM, answers as the router answers a host its policy refuses:
        `invalid_multimodal_request`, not a failed fetch."""
        refused = self.from_download(
            mm_processor.MediaHostRefused("media host '127.0.0.1' is a loopback address"),
            self._CallerError("Failed to fetch media from URL: Invalid URL"),
        )
        assert self.code_of(refused, url="http://127.0.0.1/a.png") == "invalid_multimodal_request"

    def test_a_redirect_the_policy_refuses_is_a_failed_fetch(self):
        """The guard's refusal of a redirect target, wrapped by vLLM: the URL
        the request named was fetched and its origin redirected somewhere the
        worker does not go, which the router answers `media_fetch_failed`."""
        refused = self.from_download(
            mm_processor.MediaRedirectRefused("redirect refused: media host '10.0.0.1' is private"),
            self._CallerError("Failed to fetch media from URL: Invalid URL"),
        )
        assert self.code_of(refused) == "media_fetch_failed"

    def test_a_reference_form_the_fetcher_does_not_take_is_the_callers_fault(self):
        """A data URL that is not base64: the fetcher refuses it as not
        implemented, which no other worker would take either, so it leaves as
        the caller's error (INVALID_ARGUMENT, no retry), not as unavailable."""
        p = self.processor(NotImplementedError("Only base64 data URLs are supported for now."))
        with pytest.raises(
            ValueError, match="^media_refs\\[0\\]: Only base64 data URLs are supported for now\\.$"
        ) as raised:
            run(p._fetch(0, _Item("image", "data:image/jpeg,%FF%D8%FF%E0garbage")))
        assert mm_processor.client_media_code(raised.value) == "invalid_multimodal_request"

    def test_a_not_implemented_failure_on_a_remote_reference_stays_retryable(self):
        """Only a data URL turns the fetcher's "not implemented" into the caller's
        error: on a remote reference it is the worker's (a loader it lacks) and
        stays retryable, with the fetch-failed warning."""
        p = self.processor(NotImplementedError("load_bytes is not implemented"))
        with pytest.raises(
            mm_processor.MmProcessorUnavailable,
            match="^media_refs\\[0\\]: fetch failed: load_bytes is not implemented$",
        ):
            run(p._fetch(0, _Item("image", "https://a/1.png")))

    def test_a_not_implemented_failure_on_a_base64_data_url_stays_retryable(self):
        """A well-formed base64 data URL passes the fetcher's encoding check; a
        "not implemented" after that is a loader the worker lacks, the worker's
        fault, and stays retryable like the same failure on a remote reference."""
        p = self.processor(NotImplementedError())
        with pytest.raises(
            mm_processor.MmProcessorUnavailable, match="^media_refs\\[0\\]: fetch failed: $"
        ):
            run(p._fetch(0, _Item("image", "data:image/png;base64,iVBORw0KGgo=")))

    def test_the_unencoded_data_url_check_mirrors_the_fetchers(self):
        check = mm_processor._is_unencoded_data_url
        for unencoded in [
            "data:image/jpeg,%FF%D8%FF%E0garbage",
            "data:,plain",
            "data:image/png;charset=utf-8,abc",
            "DATA:image/jpeg;BASE64x,abc",
        ]:
            assert check(unencoded, first_semicolon=False), unencoded
            assert check(unencoded, first_semicolon=True), unencoded
        for other in [
            "data:image/png;base64,iVBORw0KGgo=",
            "data:video/mp4;base64,AAAA",
            "data:image/png;base64",
            "https://a/1.png",
            "file:///tmp/a.png",
        ]:
            assert not check(other, first_semicolon=False), other
            assert not check(other, first_semicolon=True), other
        # An RFC 2397 parameter before ;base64: taken from 0.27.0 on, refused
        # before it, and the check says so for each.
        for parameterised in [
            "data:image/png;charset=utf-8;base64,iVBORw0KGgo=",
            "data:image/svg+xml;charset=utf-8;base64,PHN2Zz4=",
        ]:
            assert not check(parameterised, first_semicolon=False), parameterised
            assert check(parameterised, first_semicolon=True), parameterised

    def test_the_fetchers_data_url_reading_follows_its_version(self):
        split_first = mm_processor._fetcher_splits_data_url_at_first_semicolon
        for before in ["0.20.0", "0.26.9", "0.26.9.post1"]:
            assert split_first(before), before
        for after in ["0.27.0", "0.27.1rc1", "0.31.0", "1.0.0"]:
            assert not split_first(after), after
        assert split_first("unknown"), "an unparsed version takes the stricter reading"

    def test_a_parameterised_base64_data_url_an_older_fetcher_refuses_is_the_callers_fault(self):
        """Before 0.27.0 the fetcher refuses a base64 data URL that carries an
        RFC 2397 parameter as not implemented; on that release the refusal is
        read as the caller's, like any other form the fetcher does not take,
        so the request is not retried into the same refusal."""
        p = self.processor(NotImplementedError("Only base64 data URLs are supported for now."))
        p._data_url_first_semicolon = True
        with pytest.raises(ValueError, match="^media_refs\\[0\\]: Only base64 data URLs"):
            run(p._fetch(0, _Item("image", "data:image/png;charset=utf-8;base64,iVBORw0KGgo=")))

    def test_value_errors_pass_through(self):
        p = self.processor(ValueError("domain not allowed"))
        with pytest.raises(ValueError, match="^domain not allowed$"):
            run(p._fetch(0, _Item("image", "https://a/1.png")))

    def test_cancellation_is_not_swallowed(self):
        p = self.processor(asyncio.CancelledError())
        with pytest.raises(asyncio.CancelledError):
            run(p._fetch(0, _Item("image", "https://a/1.png")))


class TestProcess:
    """The engine-free half of process(): caps run before any fetch, and vLLM's
    placeholder validation error is the client's."""

    class _CallerError(Exception):
        """Stands in for vLLM's own "the caller sent something unusable" error."""

    class _Connector:
        def __init__(self, exc=None):
            self.fetched: list[str] = []
            self.exc = exc

        async def fetch_image_async(self, url):
            self.fetched.append(url)
            if self.exc is not None:
                raise self.exc
            return object()

    class _Renderer:
        def __init__(self, exc=None):
            self.exc = exc
            self.calls: list[dict] = []

        async def process_for_engine_async(self, prompt, *, arrival_time, skip_mm_cache):
            self.calls.append(prompt)
            if self.exc is not None:
                raise self.exc
            return {"prompt": prompt, "skip_mm_cache": skip_mm_cache}

    def processor(self, renderer, *, max_items=16, fetch_exc=None):
        p = mm_processor.InProcessMediaProcessor.__new__(mm_processor.InProcessMediaProcessor)
        p._engine = type("E", (), {"renderer": renderer})()
        p._connector = self._Connector(fetch_exc)
        p._video_processor = None
        p._max_item_bytes = mm_processor.DEFAULT_MAX_ITEM_BYTES
        p._item_limits = dict.fromkeys(("image", "video", "audio"), max_items)
        p._caller_error = self._CallerError
        p._data_url_first_semicolon = False
        return p

    def test_item_cap_rejects_before_any_fetch(self):
        p = self.processor(self._Renderer(), max_items=1)
        items = [_Item("image", "https://a/1.png"), _Item("image", "https://a/2.png")]
        with pytest.raises(ValueError, match="2 image items, above this worker's limit of 1"):
            run(p.process([1, 2, 3], None, items, 0.0))
        assert p._connector.fetched == []

    def test_unusable_media_stays_the_callers_fault(self):
        p = self.processor(self._Renderer(), fetch_exc=self._CallerError("not an image"))
        with pytest.raises(self._CallerError):
            run(p.process([1, 2, 3], None, [_Item("image", "https://a/1.png")], 0.0))

    def test_transient_fetch_failure_is_retryable(self):
        p = self.processor(self._Renderer(), fetch_exc=TimeoutError("origin timed out"))
        with pytest.raises(mm_processor.MmProcessorUnavailable, match="fetch failed"):
            run(p.process([1, 2, 3], None, [_Item("image", "https://a/1.png")], 0.0))

    def test_a_non_base64_data_url_is_the_callers_fault_and_not_retried(self):
        p = self.processor(
            self._Renderer(),
            fetch_exc=NotImplementedError("Only base64 data URLs are supported for now."),
        )
        with pytest.raises(ValueError, match="Only base64 data URLs are supported for now"):
            run(p.process([1, 2, 3], None, [_Item("image", "data:image/jpeg,%FF%D8garbage")], 0.0))

    def test_fetched_media_reaches_the_renderer_uncached(self):
        renderer = self._Renderer()
        p = self.processor(renderer)
        out = run(p.process([1, 2, 3], "hi", [_Item("image", "https://a/1.png")], 0.0))
        assert p._connector.fetched == ["https://a/1.png"]
        assert out["skip_mm_cache"] is True
        assert renderer.calls[0]["prompt"] == "hi"
        assert renderer.calls[0]["prompt_token_ids"] == [1, 2, 3]
        assert len(renderer.calls[0]["multi_modal_data"]["image"]) == 1

    def test_native_audio_waveform_and_rate_reach_renderer(self):
        renderer = self._Renderer()
        p = self.processor(renderer)
        waveform = ([0.25, -0.25], 16000)

        async def fetch_audio(url):
            assert url == "data:audio/wav;base64,AAAA"
            return waveform

        p._connector.fetch_audio_async = fetch_audio
        out = run(
            p.process([258881], "<|audio|>", [_Item("audio", "data:audio/wav;base64,AAAA")], 0.0)
        )
        assert out["skip_mm_cache"] is True
        assert renderer.calls[0]["multi_modal_data"]["audio"] == [waveform]
        assert renderer.calls[0]["prompt_token_ids"] == [258881]

    def test_audio_limit_zero_rejects_before_fetch(self):
        p = self.processor(self._Renderer(), max_items=0)
        with pytest.raises(ValueError, match="1 audio items.*limit of 0"):
            run(p.process([258881], None, [_Item("audio", "https://a/x.wav")], 0.0))
        assert p._connector.fetched == []

    def test_placeholder_validation_is_a_client_error(self):
        p = self.processor(self._Renderer(RuntimeError("Expected 1 image placeholders, found 0")))
        with pytest.raises(ValueError, match="multimodal placeholder validation failed: Expected"):
            run(p.process([1, 2, 3], None, [_Item("image", "https://a/1.png")], 0.0))


@pytest.mark.usefixtures("the_python_vllm_servicer_chosen")
class TestServicerWiring:
    """With vLLM installed, the servicer constructor stays two-argument and reads the env."""

    def test_default_off_keeps_processor_unset(self, monkeypatch):
        pytest.importorskip("vllm")
        from smg_grpc_servicer.vllm.servicer import VllmEngineServicer

        monkeypatch.delenv("SMG_VLLM_MM_PROCESSOR", raising=False)

        class _Engine:
            vllm_config = type("VC", (), {"kv_events_config": None})()
            model_config = type("MC", (), {"is_multimodal_model": False})()

        servicer = VllmEngineServicer(_Engine(), start_time=0.0)
        assert servicer._mm_processor is None
        assert servicer._mm_settings.source == "default"

    def test_a_servicer_built_without_settings_takes_the_launchers(self, monkeypatch, caplog):
        """Upstream's launcher builds the servicer without its namespace: it
        resolves the settings the plugin kept from the parse, so a flag's value
        is reported as such and a variable behind a flag the launcher has still
        gets its deprecation line."""
        pytest.importorskip("vllm")
        # The servicer reads the slot of the installed module, not of the copy
        # this file loads from its path.
        from smg_grpc_servicer.vllm import mm_processor as installed
        from smg_grpc_servicer.vllm.servicer import VllmEngineServicer

        parsed = types.SimpleNamespace(
            **{f"mm_{name}": None for name in installed._MM_SETTING_SPECS}, model="m"
        )
        parsed.mm_processor = "off"
        monkeypatch.setattr(installed, "_launcher_settings", installed.MmSettings.from_args(parsed))
        monkeypatch.delenv("SMG_VLLM_MM_PROCESSOR", raising=False)
        monkeypatch.setenv("SMG_VLLM_MM_MAX_INFLIGHT", "3")

        class _Engine:
            vllm_config = type("VC", (), {"kv_events_config": None})()
            model_config = type("MC", (), {"is_multimodal_model": False})()

        with caplog.at_level("WARNING", logger="mm_processor"):
            servicer = VllmEngineServicer(_Engine(), start_time=0.0)
        assert servicer._mm_processor is None
        assert servicer._mm_settings.source == "flag"
        assert servicer._mm_limit == 3
        assert servicer._mm_settings.sources["max_inflight"] == "env"
        assert any(
            "SMG_VLLM_MM_MAX_INFLIGHT is deprecated in favour of --mm-max-inflight"
            in r.getMessage()
            for r in caplog.records
        )

    def test_launcher_settings_take_precedence_and_name_their_source(self, monkeypatch, caplog):
        pytest.importorskip("vllm")
        from smg_grpc_servicer.vllm.servicer import VllmEngineServicer

        monkeypatch.setenv("SMG_VLLM_MM_PROCESSOR", "inprocess")
        monkeypatch.setenv("SMG_VLLM_MM_MAX_INFLIGHT", "3")

        class _Engine:
            vllm_config = type("VC", (), {"kv_events_config": None})()
            model_config = type("MC", (), {"is_multimodal_model": False})()

        settings = mm_processor.MmSettings(processor="off")
        with caplog.at_level("INFO", logger="smg_grpc_servicer.vllm.servicer"):
            servicer = VllmEngineServicer(_Engine(), start_time=0.0, mm_settings=settings)
        assert servicer._mm_processor is None
        assert servicer._mm_settings.source == "flag"
        assert servicer._mm_limit == 3, "an env-supplied cap still applies when the flag is silent"
        assert any(
            "VllmEngineServicer initialized (mm_processor=off, source=flag)" in r.getMessage()
            for r in caplog.records
        )


@pytest.mark.parametrize(
    "name,default", [("fetch_timeout_ms", 10000), ("video_fetch_timeout_ms", 30000)]
)
def test_fetch_timeout_precedence_and_validation(name, default, caplog):
    """Both download budgets use flag > env > default and reject invalid input."""
    parser = argparse.ArgumentParser()
    mm_processor.add_mm_arguments(parser)
    flag = "--mm-" + name.replace("_", "-")
    env_name = "SMG_VLLM_MM_" + name.upper()
    requested = mm_processor.MmSettings.from_args(parser.parse_args([]))
    assert getattr(requested.resolve(env={}), name) == default
    assert getattr(requested.resolve(env={env_name: " "}), name) == default
    assert getattr(requested.resolve(env={env_name: "120000"}), name) == 120000
    assert not [r for r in caplog.records if "deprecated" in r.getMessage()]
    explicit = mm_processor.MmSettings.from_args(parser.parse_args([flag, "60000"]))
    assert getattr(explicit.resolve(env={env_name: "invalid"}), name) == 60000
    for raw in ("0", "-1", "invalid", "1.5"):
        with pytest.raises(ValueError, match=env_name):
            requested.resolve(env={env_name: raw})
    for raw in ("0", "-1"):
        with pytest.raises(ValueError, match=flag):
            mm_processor.MmSettings.from_args(parser.parse_args([flag, raw])).resolve(env={})


def test_fetch_retry_precedence_and_validation(caplog):
    """Fetch retry settings default to disabled (0 retries), resolve as flag > env > default,
    and reject invalid or inverted backoff bounds."""
    parser = argparse.ArgumentParser()
    mm_processor.add_mm_arguments(parser)
    requested = mm_processor.MmSettings.from_args(parser.parse_args([]))

    defaults = requested.resolve(env={})
    assert defaults.fetch_max_retries == 0
    assert defaults.fetch_initial_backoff_ms == 50
    assert defaults.fetch_max_backoff_ms == 5000

    blank = requested.resolve(
        env={
            "SMG_VLLM_MM_FETCH_MAX_RETRIES": " ",
            "SMG_VLLM_MM_FETCH_INITIAL_BACKOFF_MS": " ",
            "SMG_VLLM_MM_FETCH_MAX_BACKOFF_MS": " ",
        }
    )
    assert blank.fetch_max_retries == 0
    assert blank.fetch_initial_backoff_ms == 50
    assert blank.fetch_max_backoff_ms == 5000

    from_env = requested.resolve(
        env={
            "SMG_VLLM_MM_FETCH_MAX_RETRIES": "3",
            "SMG_VLLM_MM_FETCH_INITIAL_BACKOFF_MS": "100",
            "SMG_VLLM_MM_FETCH_MAX_BACKOFF_MS": "2000",
        }
    )
    assert from_env.fetch_max_retries == 3
    assert from_env.fetch_initial_backoff_ms == 100
    assert from_env.fetch_max_backoff_ms == 2000
    assert not [r for r in caplog.records if "deprecated" in r.getMessage()]

    explicit = mm_processor.MmSettings.from_args(
        parser.parse_args(
            [
                "--mm-fetch-max-retries",
                "0",
                "--mm-fetch-initial-backoff-ms",
                "25",
                "--mm-fetch-max-backoff-ms",
                "25",
            ]
        )
    ).resolve(
        env={
            "SMG_VLLM_MM_FETCH_MAX_RETRIES": "bad",
            "SMG_VLLM_MM_FETCH_INITIAL_BACKOFF_MS": "bad",
            "SMG_VLLM_MM_FETCH_MAX_BACKOFF_MS": "bad",
        }
    )
    assert explicit.fetch_max_retries == 0
    assert explicit.fetch_initial_backoff_ms == 25
    assert explicit.fetch_max_backoff_ms == 25

    assert requested.resolve(env={"SMG_VLLM_MM_FETCH_MAX_RETRIES": "0"}).fetch_max_retries == 0
    for raw in ("-1", "invalid", "1.5"):
        with pytest.raises(ValueError, match="SMG_VLLM_MM_FETCH_MAX_RETRIES"):
            requested.resolve(env={"SMG_VLLM_MM_FETCH_MAX_RETRIES": raw})
    with pytest.raises(ValueError, match="--mm-fetch-max-retries"):
        mm_processor.MmSettings.from_args(
            parser.parse_args(["--mm-fetch-max-retries", "-1"])
        ).resolve(env={})

    for name in ("fetch_initial_backoff_ms", "fetch_max_backoff_ms"):
        flag = "--mm-" + name.replace("_", "-")
        env_name = "SMG_VLLM_MM_" + name.upper()
        for raw in ("0", "-1", "invalid", "1.5"):
            with pytest.raises(ValueError, match=env_name):
                requested.resolve(env={env_name: raw})
        for raw in ("0", "-1"):
            with pytest.raises(ValueError, match=flag):
                mm_processor.MmSettings.from_args(parser.parse_args([flag, raw])).resolve(env={})

    with pytest.raises(ValueError, match="--mm-fetch-max-backoff-ms"):
        mm_processor.MmSettings.from_args(
            parser.parse_args(
                ["--mm-fetch-initial-backoff-ms", "500", "--mm-fetch-max-backoff-ms", "200"]
            )
        ).resolve(env={})
    with pytest.raises(ValueError, match="SMG_VLLM_MM_FETCH_MAX_BACKOFF_MS"):
        requested.resolve(
            env={
                "SMG_VLLM_MM_FETCH_INITIAL_BACKOFF_MS": "500",
                "SMG_VLLM_MM_FETCH_MAX_BACKOFF_MS": "200",
            }
        )
