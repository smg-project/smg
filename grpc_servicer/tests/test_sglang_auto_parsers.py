"""``--reasoning-parser auto`` and ``--tool-call-parser auto`` reach the
scheduler ranks resolved, as SGLang's own launcher leaves them."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
from smg_grpc_servicer.sglang import compat


def _stub_parser_resolution(monkeypatch, resolved_view=lambda args: SimpleNamespace(**vars(args))):
    """Engine modules the parser resolution reads, recording each detection. The
    resolved view is a copy, so a test can tell which object detection got."""
    detected = []
    detection = ModuleType("sglang.srt.parser.template_detection")
    detection.resolve_auto_parsers = detected.append
    view = ModuleType("sglang.srt.arg_groups.model_override_base")
    view.resolved_view = resolved_view
    monkeypatch.setitem(sys.modules, detection.__name__, detection)
    monkeypatch.setitem(sys.modules, view.__name__, view)
    return detected


@pytest.mark.parametrize(
    "parsers", [("auto", None), (None, "auto"), ("auto", "auto"), ("auto", "deepseekv3")]
)
def test_auto_parser_is_detected(monkeypatch, parsers):
    """An ``auto`` parser goes to the engine's detection, as its own launcher does."""
    detected = _stub_parser_resolution(monkeypatch)
    args = SimpleNamespace(reasoning_parser=parsers[0], tool_call_parser=parsers[1])
    compat.resolve_auto_parsers(args)
    # Detection declares on the record itself, not on the resolved view.
    assert len(detected) == 1 and detected[0] is args


@pytest.mark.parametrize("parsers", [(None, None), ("qwen3", None), ("deepseek-v41", "deepseekv4")])
def test_named_or_omitted_parser_is_left_as_is(monkeypatch, parsers):
    """Without ``auto`` nothing is detected, so a launch that starts today is unchanged."""
    detected = _stub_parser_resolution(monkeypatch)
    compat.resolve_auto_parsers(
        SimpleNamespace(reasoning_parser=parsers[0], tool_call_parser=parsers[1])
    )
    assert detected == []


def test_auto_parser_already_resolved_is_not_detected_again(monkeypatch):
    """A caller that already detected (and may have published) is not declared on again."""
    detected = _stub_parser_resolution(
        monkeypatch,
        resolved_view=lambda _args: SimpleNamespace(
            reasoning_parser="qwen3", tool_call_parser=None
        ),
    )
    compat.resolve_auto_parsers(SimpleNamespace(reasoning_parser="auto", tool_call_parser=None))
    assert detected == []
