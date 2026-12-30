"""Enable Thinking E2E Tests.

Tests for chat completions with enable_thinking feature (Qwen3 reasoning).

Source: Migrated from e2e_grpc/features/test_enable_thinking.py
"""

from __future__ import annotations

import json
import logging

import openai
import pytest
from infra import ConnectionMode, get_connection_mode_override
from infra.constants import is_trtllm, trtllm_runs_engines_own_servicer

logger = logging.getLogger(__name__)

# API key is not validated by the gateway, but required for OpenAI-compatible headers
API_KEY = "not-used"

# TRT-LLM's own gRPC server names no grammar start, so the gateway holds a forced reply to its
# JSON schema alone, which that engine applies before the model can think.
needs_a_grammar_start = pytest.mark.skipif(
    is_trtllm() and trtllm_runs_engines_own_servicer(),
    reason="TRT-LLM's own gRPC server names no constrained_decoding_start",
)


# =============================================================================
# Enable Thinking Tests (Qwen3)
# =============================================================================


@pytest.mark.engine("sglang", "vllm", "trtllm")
@pytest.mark.gpu(1)
@pytest.mark.model("Qwen/Qwen3-30B-A3B")
@pytest.mark.gateway(extra_args=["--reasoning-parser", "qwen3", "--history-backend", "memory"])
@pytest.mark.parametrize("setup_backend", ["grpc"], indirect=True)
@pytest.mark.parametrize("api_client", ["openai", "smg"], indirect=True)
class TestEnableThinking:
    """Tests for enable_thinking feature with Qwen3 reasoning parser."""

    def test_chat_completion_with_reasoning(self, model, api_client):
        """Test non-streaming with enable_thinking=True, reasoning_content should not be empty."""

        response = api_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0,
            extra_body={
                "separate_reasoning": True,
                "chat_template_kwargs": {"enable_thinking": True},
            },
        )

        assert len(response.choices) > 0
        assert response.choices[0].message.reasoning_content is not None

    def test_chat_completion_without_reasoning(self, model, api_client):
        """Test non-streaming with enable_thinking=False, reasoning_content should be empty."""

        response = api_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0,
            extra_body={
                "separate_reasoning": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

        assert len(response.choices) > 0
        # With enable_thinking=False, reasoning_content should be empty
        assert response.choices[0].message.reasoning_content is None

    def test_stream_chat_completion_with_reasoning(self, model, api_client):
        """Test streaming with enable_thinking=True, reasoning_content should not be empty."""

        has_reasoning = False
        has_content = False
        with api_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0,
            stream=True,
            extra_body={
                "separate_reasoning": True,
                "chat_template_kwargs": {"enable_thinking": True},
            },
        ) as stream:
            for chunk in stream:
                if chunk.choices and len(chunk.choices) > 0:
                    if getattr(chunk.choices[0].delta, "reasoning_content", None):
                        has_reasoning = True
                    if chunk.choices[0].delta.content:
                        has_content = True

        assert has_reasoning, "The reasoning content is not included in the stream response"
        assert has_content, "The stream response does not contain normal content"

    def test_stream_chat_completion_without_reasoning(self, model, api_client):
        """Test streaming with enable_thinking=False, reasoning_content should be empty."""

        has_reasoning = False
        has_content = False
        with api_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0,
            stream=True,
            extra_body={
                "separate_reasoning": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        ) as stream:
            for chunk in stream:
                if chunk.choices and len(chunk.choices) > 0:
                    if getattr(chunk.choices[0].delta, "reasoning_content", None):
                        has_reasoning = True
                    if chunk.choices[0].delta.content:
                        has_content = True

        assert not has_reasoning, (
            "The reasoning content should not be included in the stream response"
        )
        assert has_content, "The stream response does not contain normal content"

    # Qwen3's chat template leaves `<think>` to the model. On a worker that applies the grammar
    # from the first token, the grammar must write `<think>`, or the thought comes back in content.

    @needs_a_grammar_start
    def test_json_schema_answer_with_reasoning(self, model, api_client):
        """Test json_schema with enable_thinking=True: thought in reasoning, JSON in content."""

        response = api_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": "Which city is the capital of France? Answer in JSON."}
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "capital",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
                        "required": ["city", "country"],
                        "additionalProperties": False,
                    },
                },
            },
            temperature=0,
            max_tokens=4096,
            extra_body={
                "separate_reasoning": True,
                "chat_template_kwargs": {"enable_thinking": True},
            },
        )

        message = response.choices[0].message
        assert message.reasoning_content, "The thought should be in reasoning_content"
        assert set(json.loads(message.content)) == {"city", "country"}

    @needs_a_grammar_start
    def test_required_tool_call_with_reasoning(self, model, api_client):
        """Test tool_choice="required" with enable_thinking=True: the thought is reasoning."""

        response = api_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "What is the weather like in Paris?"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather in a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            tool_choice="required",
            temperature=0,
            max_tokens=4096,
            extra_body={
                "separate_reasoning": True,
                "chat_template_kwargs": {"enable_thinking": True},
            },
        )

        message = response.choices[0].message
        assert message.reasoning_content, "The thought should be in reasoning_content"
        assert "</think>" not in (message.content or ""), message.content
        assert message.tool_calls, "No tool_calls in the response"


@pytest.mark.gpu(1)
@pytest.mark.model("Qwen/Qwen3-30B-A3B")
@pytest.mark.gateway(extra_args=["--reasoning-parser", "qwen3"])
@pytest.mark.parametrize("setup_backend", ["grpc"], indirect=True)
class _ThinkingTokenBudget:
    zero_budget: dict

    @pytest.mark.parametrize("use_zero_budget", [False, True], ids=["worker-default", "zero"])
    def test_thinking_budget_limits_only_reasoning(self, model, api_client, use_zero_budget):
        options = {"chat_template_kwargs": {"enable_thinking": True}}
        if use_zero_budget:
            options.update(self.zero_budget)
        request = dict(
            model=model,
            messages=[{"role": "user", "content": "What is 17 times 23?"}],
            temperature=0,
            max_tokens=256,
            extra_body=options,
        )
        # The direct ZMQ lanes reuse these gRPC cases. Their registered workers
        # do not advertise a reasoning budget to placement.
        if use_zero_budget and get_connection_mode_override() == ConnectionMode.ZMQ:
            with pytest.raises(openai.BadRequestError) as exc:
                api_client.chat.completions.create(**request)
            assert exc.value.code == "unsupported_thinking_token_budget"
            return

        response = api_client.chat.completions.create(**request)
        message = response.choices[0].message
        reasoning = (getattr(message, "reasoning_content", None) or "").strip()
        if not use_zero_budget:
            assert reasoning, "The control request should produce reasoning on this model."
        else:
            assert not reasoning
            assert (message.content or "").strip(), "The final answer still has its token budget."


@pytest.mark.engine("vllm")
@pytest.mark.workers(
    extra_engine_args=[
        "--reasoning-config",
        '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}',
    ]
)
class TestVllmThinkingTokenBudget(_ThinkingTokenBudget):
    """The worker's sampler enforces the budget between Qwen3's reasoning markers."""

    zero_budget = {"thinking_token_budget": 0}


@pytest.mark.engine("sglang")
@pytest.mark.workers(
    extra_engine_args=[
        "--enable-strict-thinking",
        "--reasoning-parser",
        "qwen3",
        "--grammar-backend",
        "xgrammar",
    ]
)
class TestSglangThinkingTokenBudget(_ThinkingTokenBudget):
    """The worker's strict reasoning grammar enforces the budget."""

    zero_budget = {"custom_params": {"thinking_budget": 0}}
