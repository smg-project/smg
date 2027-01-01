"""
Unit tests for argument parsing functionality in smg.

These tests focus on testing the argument parsing logic in isolation,
without starting actual router instances.
"""

import argparse
import logging
import re
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from smg.launch_router import CustomHelpFormatter, RouterArgs, parse_router_args
from smg.router import Router, backend_from_str, policy_from_str
from smg.smg_rs import (
    BackendType,
    get_available_reasoning_parsers,
    get_available_tool_call_parsers,
)


class TestRouterArgs:
    """Test RouterArgs dataclass and its methods."""

    @pytest.mark.parametrize("use_prefix", [False, True])
    def test_cli_help_formats_without_percent_error(self, use_prefix):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=use_prefix)
        rendered = parser.format_help()
        assert "90% of" in " ".join(rendered.split())

    @pytest.mark.parametrize("use_prefix", [False, True])
    def test_role_engine_counts_and_hidden_legacy_flags(self, use_prefix):
        prefix = "--router-" if use_prefix else "--"
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=use_prefix)
        args = RouterArgs.from_cli_args(
            parser.parse_args(
                [
                    f"{prefix}engine-count",
                    "2",
                    f"{prefix}prefill-engine-count",
                    "4",
                    f"{prefix}decode-engine-count",
                    "16",
                    f"{prefix}encode-engine-count",
                    "1",
                ]
            ),
            use_router_prefix=use_prefix,
        )
        assert (
            args.engine_count,
            args.prefill_engine_count,
            args.decode_engine_count,
            args.encode_engine_count,
        ) == (
            2,
            4,
            16,
            1,
        )
        legacy = RouterArgs.from_cli_args(
            parser.parse_args(
                [f"{prefix}zmq-engine-count", "4", f"{prefix}decode-zmq-engine-count", "16"]
            ),
            use_router_prefix=use_prefix,
        )
        assert (legacy.zmq_engine_count, legacy.decode_zmq_engine_count) == (4, 16)
        assert legacy.engine_count is None and legacy.decode_engine_count is None
        assert "zmq-engine-count" not in parser.format_help()
        with pytest.raises(SystemExit):
            parser.parse_args([f"{prefix}encode-engine-count", "0"])

    @pytest.mark.parametrize("role", ["prefill", "decode"])
    def test_pd_readiness_capacity_flags(self, role):
        """Both roles expose fixed-denominator percentage and absolute gates."""
        args = parse_router_args(
            [
                "--pd-disaggregation",
                f"--{role}-expected-workers",
                "8",
                f"--{role}-min-ready-workers",
                "4",
                f"--{role}-min-ready-percent",
                "75",
            ]
        )
        assert getattr(args, f"{role}_expected_workers") == 8
        assert getattr(args, f"{role}_min_ready_workers") == 4
        assert getattr(args, f"{role}_min_ready_percent") == 75

    @pytest.mark.parametrize("role", ["prefill", "decode"])
    @pytest.mark.parametrize("percent", ["0", "101"])
    def test_pd_readiness_invalid_percentage(self, role, percent):
        """Invalid percentages fail parsing rather than silently disabling readiness."""
        with pytest.raises(SystemExit):
            parse_router_args([f"--{role}-min-ready-percent", percent])

    @pytest.mark.parametrize("role", ["prefill", "decode"])
    def test_pd_readiness_reaches_native_validation(self, role):
        """The Python wrapper forwards role gates to Rust before startup."""
        args = RouterArgs(pd_disaggregation=True, **{f"{role}_min_ready_percent": 75})
        with pytest.raises(ValueError, match="expected_workers"):
            Router.from_args(args).start()

    @pytest.mark.parametrize("role", ["prefill", "decode"])
    @pytest.mark.parametrize("flag", ["expected-workers", "min-ready-workers"])
    @pytest.mark.parametrize("count", ["0", "-1"])
    def test_pd_readiness_invalid_worker_count(self, role, flag, count):
        """Invalid counts fail parsing before conversion to the unsigned native type."""
        with pytest.raises(SystemExit):
            parse_router_args([f"--{role}-{flag}", count])

    def test_default_values(self):
        """Test that RouterArgs has correct default values."""
        args = RouterArgs()

        # Test basic defaults
        assert args.host == "0.0.0.0"
        assert args.port == 30000
        assert args.policy is None
        assert args.worker_urls == []
        assert args.pd_disaggregation is False
        assert args.prefill_urls == []
        assert args.decode_urls == []

        # Test PD-specific defaults
        assert args.prefill_policy is None
        assert args.decode_policy is None

        # Test service discovery defaults
        assert args.service_discovery is False
        assert args.discovery_provider is None
        assert args.selected_discovery_provider() is None
        assert args.discovery_file is None
        assert args.discovery_check_interval_secs is None
        assert args.slurm_job_name == []
        assert args.slurm_port is None
        assert args.slurm_user is None
        assert args.consul_service is None
        assert args.consul_address is None
        assert args.consul_datacenter is None
        assert args.selector == {}
        assert args.service_discovery_port == 80
        assert args.service_discovery_namespace is None

        # Test retry and circuit breaker defaults
        assert args.retry_max_retries == 5
        assert args.cb_failure_threshold == 10
        assert args.disable_retries is False
        assert args.disable_circuit_breaker is False
        assert args.mesh_advertise_host is None

        # RL control plane defaults
        assert args.enable_rl is False
        assert args.rl_control_timeout_secs == 600
        assert args.rl_fanout_concurrency == 32

    def test_rl_flags_parse(self):
        """RL control-plane flags land on the dataclass."""
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser)
        args = RouterArgs.from_cli_args(
            parser.parse_args(
                [
                    "--enable-rl",
                    "--rl-control-timeout-secs",
                    "1200",
                    "--rl-fanout-concurrency",
                    "8",
                ]
            )
        )
        assert args.enable_rl is True
        assert args.rl_control_timeout_secs == 1200
        assert args.rl_fanout_concurrency == 8

    def test_parse_selector_valid(self):
        """Test parsing valid selector arguments."""
        # Test single key-value pair
        result = RouterArgs._parse_selector(["app=worker"])
        assert result == {"app": "worker"}

        # Test multiple key-value pairs
        result = RouterArgs._parse_selector(["app=worker", "env=prod", "version=v1"])
        assert result == {"app": "worker", "env": "prod", "version": "v1"}

        # Test empty list
        result = RouterArgs._parse_selector([])
        assert result == {}

        # Test None
        result = RouterArgs._parse_selector(None)
        assert result == {}

    def test_parse_selector_invalid(self):
        """An entry without '=' or without a key is refused by the field's name;
        the first '=' splits a value that holds another."""
        refusal = "Invalid value for field 'selector': app - expected 'key=value'"
        with pytest.raises(ValueError, match=re.escape(refusal)):
            RouterArgs._parse_selector(["app"])

        refusal = "Invalid value for field 'prefill_selector': =prefill - expected 'key=value'"
        with pytest.raises(ValueError, match=re.escape(refusal)):
            RouterArgs._parse_selector(["=prefill"], "prefill_selector")

        # Test multiple equals signs (should use first one)
        result = RouterArgs._parse_selector(["app=worker=extra"])
        assert result == {"app": "worker=extra"}

    def test_parse_selector_spaced_items(self):
        """Every item may hold several space-separated pairs, in any mix."""
        result = RouterArgs._parse_selector(["app=worker env=prod"])
        assert result == {"app": "worker", "env": "prod"}

        result = RouterArgs._parse_selector(["app=worker env=prod", "tier=engine"])
        assert result == {"app": "worker", "env": "prod", "tier": "engine"}

    def test_parse_model_aliases(self):
        result = RouterArgs._parse_model_aliases(["GLM-5.2-Coding=GLM-5.2", "glm-5.2=GLM-5.2"])

        assert result == {
            "GLM-5.2-Coding": "GLM-5.2",
            "glm-5.2": "GLM-5.2",
        }

    @pytest.mark.parametrize(
        "entries",
        [
            ["missing-separator"],
            ["=GLM-5.2"],
            ["GLM-5.2-Coding="],
            ["GLM-5.2=GLM-5.2"],
            ["shared=model-a", "shared=model-b"],
        ],
    )
    def test_parse_model_aliases_rejects_invalid_entries(self, entries):
        with pytest.raises(ValueError):
            RouterArgs._parse_model_aliases(entries)

    def test_parse_prefill_urls_valid(self):
        """Test parsing valid prefill URL arguments."""
        # Test with bootstrap port
        result = RouterArgs._parse_prefill_urls([["http://prefill1:8000", "9000"]])
        assert result == [("http://prefill1:8000", 9000)]

        # Test with 'none' bootstrap port
        result = RouterArgs._parse_prefill_urls([["http://prefill1:8000", "none"]])
        assert result == [("http://prefill1:8000", None)]

        # Test without bootstrap port
        result = RouterArgs._parse_prefill_urls([["http://prefill1:8000"]])
        assert result == [("http://prefill1:8000", None)]

        # Test multiple prefill URLs
        result = RouterArgs._parse_prefill_urls(
            [
                ["http://prefill1:8000", "9000"],
                ["http://prefill2:8000", "none"],
                ["http://prefill3:8000"],
            ]
        )
        expected = [
            ("http://prefill1:8000", 9000),
            ("http://prefill2:8000", None),
            ("http://prefill3:8000", None),
        ]
        assert result == expected

        # Test empty list
        result = RouterArgs._parse_prefill_urls([])
        assert result == []

        # Test None
        result = RouterArgs._parse_prefill_urls(None)
        assert result == []

    def test_parse_prefill_urls_invalid(self):
        """Test parsing invalid prefill URL arguments."""
        # Test invalid bootstrap port
        with pytest.raises(ValueError, match="Invalid bootstrap port"):
            RouterArgs._parse_prefill_urls([["http://prefill1:8000", "invalid"]])

    def test_parse_encode_urls_valid(self):
        """Test parsing valid encode URL arguments."""
        result = RouterArgs._parse_encode_urls([["http://encode1:8000", "9000"]])
        assert result == [("http://encode1:8000", 9000)]

        result = RouterArgs._parse_encode_urls([["http://encode1:8000", "none"]])
        assert result == [("http://encode1:8000", None)]

        result = RouterArgs._parse_encode_urls([["http://encode1:8000"]])
        assert result == [("http://encode1:8000", None)]

    def test_parse_decode_urls_valid(self):
        """Test parsing valid decode URL arguments."""
        # Test single decode URL
        result = RouterArgs._parse_decode_urls([["http://decode1:8001"]])
        assert result == ["http://decode1:8001"]

        # Test multiple decode URLs
        result = RouterArgs._parse_decode_urls([["http://decode1:8001"], ["http://decode2:8001"]])
        assert result == ["http://decode1:8001", "http://decode2:8001"]

        # Test empty list
        result = RouterArgs._parse_decode_urls([])
        assert result == []

        # Test None
        result = RouterArgs._parse_decode_urls(None)
        assert result == []

    def test_from_cli_args_basic(self):
        """Test creating RouterArgs from basic CLI arguments."""
        args = SimpleNamespace(
            host="0.0.0.0",
            port=30001,
            worker_urls=["http://worker1:8000", "http://worker2:8000"],
            policy="round_robin",
            prefill=None,
            decode=None,
            router_policy="round_robin",
            router_pd_disaggregation=False,
            router_prefill_policy=None,
            router_decode_policy=None,
            router_worker_startup_timeout_secs=300,
            router_worker_startup_check_interval=15,
            router_cache_threshold=0.7,
            router_balance_abs_threshold=128,
            router_balance_rel_threshold=2.0,
            router_eviction_interval=180,
            router_max_tree_size=2**28,
            router_max_payload_size=1024 * 1024 * 1024,  # 1GB
            router_dp_aware=True,
            router_api_key="test-key",
            router_log_dir="/tmp/logs",
            router_log_level="debug",
            router_service_discovery=True,
            router_selector=["app=worker", "env=test"],
            router_service_discovery_port=8080,
            router_service_discovery_namespace="default",
            router_prefill_selector=["app=prefill"],
            router_decode_selector=["app=decode"],
            router_prometheus_port=29000,
            router_prometheus_host="0.0.0.0",
            router_request_id_headers=["x-request-id", "x-trace-id"],
            router_storage_context_headers=["x-tenant-id=tenant_id", "x-user-id=user_id"],
            router_request_timeout_secs=1200,
            router_grpc_request_timeout_secs=30,
            router_max_concurrent_requests=512,
            router_queue_size=200,
            router_queue_timeout_secs=120,
            router_rate_limit_tokens_per_second=100,
            router_cors_allowed_origins=["http://localhost:3000"],
            router_retry_max_retries=3,
            router_retry_initial_backoff_ms=100,
            router_retry_max_backoff_ms=10000,
            router_retry_backoff_multiplier=2.0,
            router_retry_jitter_factor=0.1,
            router_cb_failure_threshold=5,
            router_cb_success_threshold=2,
            router_cb_timeout_duration_secs=30,
            router_cb_window_duration_secs=60,
            router_disable_retries=False,
            router_disable_circuit_breaker=False,
            router_health_failure_threshold=2,
            router_health_success_threshold=1,
            router_health_check_timeout_secs=3,
            router_health_check_interval_secs=30,
            router_health_check_endpoint="/healthz",
        )

        router_args = RouterArgs.from_cli_args(args, use_router_prefix=True)

        # Test basic configuration
        assert router_args.host == "0.0.0.0"
        assert router_args.port == 30001
        assert router_args.worker_urls == ["http://worker1:8000", "http://worker2:8000"]
        assert router_args.policy == "round_robin"

        # Test PD configuration
        assert router_args.pd_disaggregation is False
        assert router_args.prefill_urls == []
        assert router_args.decode_urls == []

        # Test service discovery
        assert router_args.service_discovery is True
        assert router_args.selector == {"app": "worker", "env": "test"}
        assert router_args.service_discovery_port == 8080
        assert router_args.service_discovery_namespace == "default"
        assert router_args.prefill_selector == {"app": "prefill"}
        assert router_args.decode_selector == {"app": "decode"}

        # Test other configurations
        assert router_args.dp_aware is True
        assert router_args.api_key == "test-key"
        assert router_args.log_dir == "/tmp/logs"
        assert router_args.log_level == "debug"
        assert router_args.prometheus_port == 29000
        assert router_args.prometheus_host == "0.0.0.0"
        assert router_args.request_id_headers == ["x-request-id", "x-trace-id"]
        assert router_args.storage_context_headers == {
            "x-tenant-id": "tenant_id",
            "x-user-id": "user_id",
        }
        assert router_args.request_timeout_secs == 1200
        assert router_args.grpc_request_timeout_secs == 30
        assert router_args.max_concurrent_requests == 512
        assert router_args.queue_size == 200
        assert router_args.queue_timeout_secs == 120
        assert router_args.rate_limit_tokens_per_second == 100
        assert router_args.cors_allowed_origins == ["http://localhost:3000"]

        # Test retry configuration
        assert router_args.retry_max_retries == 3
        assert router_args.retry_initial_backoff_ms == 100
        assert router_args.retry_max_backoff_ms == 10000
        assert router_args.retry_backoff_multiplier == 2.0
        assert router_args.retry_jitter_factor == 0.1

        # Test circuit breaker configuration
        assert router_args.cb_failure_threshold == 5
        assert router_args.cb_success_threshold == 2
        assert router_args.cb_timeout_duration_secs == 30
        assert router_args.cb_window_duration_secs == 60
        assert router_args.disable_retries is False
        assert router_args.disable_circuit_breaker is False

        # Test health check configuration
        assert router_args.health_failure_threshold == 2
        assert router_args.health_success_threshold == 1
        assert router_args.health_check_timeout_secs == 3
        assert router_args.health_check_interval_secs == 30
        assert router_args.health_check_endpoint == "/healthz"

        # Note: model_path and tokenizer_path are not available in current RouterArgs

    def test_from_cli_args_pd_mode(self):
        """Test creating RouterArgs from CLI arguments in PD mode."""
        args = SimpleNamespace(
            host="127.0.0.1",
            port=30000,
            worker_urls=[],
            policy="cache_aware",
            prefill=[
                ["http://prefill1:8000", "9000"],
                ["http://prefill2:8000", "none"],
            ],
            decode=[["http://decode1:8001"], ["http://decode2:8001"]],
            router_prefill=[
                ["http://prefill1:8000", "9000"],
                ["http://prefill2:8000", "none"],
            ],
            router_decode=[["http://decode1:8001"], ["http://decode2:8001"]],
            router_policy="cache_aware",
            router_pd_disaggregation=True,
            router_prefill_policy="power_of_two",
            router_decode_policy="round_robin",
            # Include all required fields with defaults
            router_worker_startup_timeout_secs=600,
            router_worker_startup_check_interval=30,
            router_cache_threshold=0.3,
            router_balance_abs_threshold=64,
            router_balance_rel_threshold=1.5,
            router_eviction_interval=120,
            router_max_tree_size=2**26,
            router_max_payload_size=512 * 1024 * 1024,
            router_dp_aware=False,
            router_api_key=None,
            router_log_dir=None,
            router_log_level=None,
            router_service_discovery=False,
            router_selector=None,
            router_service_discovery_port=80,
            router_service_discovery_namespace=None,
            router_prefill_selector=None,
            router_decode_selector=None,
            router_prometheus_port=None,
            router_prometheus_host=None,
            router_request_id_headers=None,
            router_storage_context_headers=None,
            router_request_timeout_secs=1800,
            router_grpc_request_timeout_secs=0,
            router_max_concurrent_requests=256,
            router_queue_size=100,
            router_queue_timeout_secs=60,
            router_rate_limit_tokens_per_second=None,
            router_cors_allowed_origins=[],
            router_retry_max_retries=5,
            router_retry_initial_backoff_ms=50,
            router_retry_max_backoff_ms=30000,
            router_retry_backoff_multiplier=1.5,
            router_retry_jitter_factor=0.2,
            router_cb_failure_threshold=10,
            router_cb_success_threshold=3,
            router_cb_timeout_duration_secs=60,
            router_cb_window_duration_secs=120,
            router_disable_retries=False,
            router_disable_circuit_breaker=False,
            router_health_failure_threshold=3,
            router_health_success_threshold=2,
            router_health_check_timeout_secs=5,
            router_health_check_interval_secs=60,
            router_health_check_endpoint="/health",
        )

        router_args = RouterArgs.from_cli_args(args, use_router_prefix=True)

        # Test PD configuration
        assert router_args.pd_disaggregation is True
        assert router_args.prefill_urls == [
            ("http://prefill1:8000", 9000),
            ("http://prefill2:8000", None),
        ]
        assert router_args.decode_urls == ["http://decode1:8001", "http://decode2:8001"]
        assert router_args.prefill_policy == "power_of_two"
        assert router_args.decode_policy == "round_robin"
        assert router_args.policy == "cache_aware"  # Main policy still set

    def test_from_cli_args_without_prefix(self):
        """Test creating RouterArgs from CLI arguments without router prefix."""
        args = SimpleNamespace(
            host="127.0.0.1",
            port=30000,
            worker_urls=["http://worker1:8000"],
            policy="random",
            prefill=None,
            decode=None,
            pd_disaggregation=False,
            prefill_policy=None,
            decode_policy=None,
            worker_startup_timeout_secs=600,
            worker_startup_check_interval=30,
            cache_threshold=0.3,
            balance_abs_threshold=64,
            balance_rel_threshold=1.5,
            eviction_interval=120,
            max_tree_size=2**26,
            max_payload_size=512 * 1024 * 1024,
            dp_aware=False,
            api_key=None,
            log_dir=None,
            log_level=None,
            service_discovery=False,
            selector=None,
            service_discovery_port=80,
            service_discovery_namespace=None,
            prefill_selector=None,
            decode_selector=None,
            prometheus_port=None,
            prometheus_host=None,
            request_id_headers=None,
            storage_context_headers=None,
            request_timeout_secs=1800,
            grpc_request_timeout_secs=0,
            max_concurrent_requests=256,
            queue_size=100,
            queue_timeout_secs=60,
            rate_limit_tokens_per_second=None,
            cors_allowed_origins=[],
            retry_max_retries=5,
            retry_initial_backoff_ms=50,
            retry_max_backoff_ms=30000,
            retry_backoff_multiplier=1.5,
            retry_jitter_factor=0.2,
            cb_failure_threshold=10,
            cb_success_threshold=3,
            cb_timeout_duration_secs=60,
            cb_window_duration_secs=120,
            disable_retries=False,
            disable_circuit_breaker=False,
            health_failure_threshold=3,
            health_success_threshold=2,
            health_check_timeout_secs=5,
            health_check_interval_secs=60,
            health_check_endpoint="/health",
            model_path=None,
            tokenizer_path=None,
        )

        router_args = RouterArgs.from_cli_args(args, use_router_prefix=False)

        assert router_args.host == "127.0.0.1"
        assert router_args.port == 30000
        assert router_args.worker_urls == ["http://worker1:8000"]
        assert router_args.policy == "random"
        assert router_args.pd_disaggregation is False

    def test_prefixed_args_fall_back_to_backend_args_by_default(self):
        """Prefixed router args should still fall back to backend args unless disabled."""
        args = SimpleNamespace(
            router_model_path=None,
            router_disable_arg_fallback=False,
            model_path="backend/model",
            router_tokenizer_path=None,
            tokenizer_path="backend/tokenizer",
            router_worker_urls=[],
            worker_urls=[],
            router_prefill=None,
            router_decode=None,
            router_selector=None,
            router_prefill_selector=None,
            router_decode_selector=None,
            router_router_selector=None,
        )

        router_args = RouterArgs.from_cli_args(args, use_router_prefix=True)

        assert router_args.model_path == "backend/model"
        assert router_args.tokenizer_path == "backend/tokenizer"

    def test_prefixed_args_can_disable_backend_fallback(self):
        """When router fallback is disabled, backend args should not fill router args."""
        args = SimpleNamespace(
            router_model_path=None,
            router_disable_arg_fallback=True,
            model_path="backend/model",
            router_tokenizer_path=None,
            tokenizer_path="backend/tokenizer",
            router_worker_urls=[],
            worker_urls=[],
            router_prefill=None,
            router_decode=None,
            router_selector=None,
            router_prefill_selector=None,
            router_decode_selector=None,
            router_router_selector=None,
        )

        router_args = RouterArgs.from_cli_args(args, use_router_prefix=True)

        assert router_args.model_path is None
        assert router_args.tokenizer_path is None


class TestPolicyFromStr:
    """Test policy string to enum conversion."""

    def test_valid_policies(self):
        """Test conversion of valid policy strings."""
        from smg.smg_rs import PolicyType

        assert policy_from_str("random") == PolicyType.Random
        assert policy_from_str("round_robin") == PolicyType.RoundRobin
        assert policy_from_str("cache_aware") == PolicyType.CacheAware
        assert policy_from_str("power_of_two") == PolicyType.PowerOfTwo
        assert policy_from_str("consistent_hashing") == PolicyType.ConsistentHashing
        assert policy_from_str("prefix_hash") == PolicyType.PrefixHash

    def test_invalid_policy(self):
        """Test conversion of invalid policy string."""
        with pytest.raises(KeyError):
            policy_from_str("invalid_policy")


class TestBackendChoices:
    """``--backend`` takes the Rust CLI's seven names, so the Gemini provider
    route and the TensorRT-LLM label can be chosen from Python and the chart."""

    @pytest.mark.parametrize(
        "name", ["sglang", "vllm", "trtllm", "tokenspeed", "openai", "anthropic", "gemini"]
    )
    def test_every_cli_backend_parses_and_converts(self, name):
        assert parse_router_args(["--backend", name]).backend == name
        assert backend_from_str(name) == getattr(BackendType, name.capitalize())

    def test_no_backend_is_the_default_and_pins_no_wire(self):
        """Without ``--backend`` the launcher names no engine, as the Rust CLI: a ZMQ
        worker's wire is left to the gateway's detection step (it used to be pinned
        to SGLang here and to vLLM EngineCore by the binary)."""
        assert RouterArgs().backend is None
        assert parse_router_args([]).backend is None
        assert backend_from_str(None) is None


class TestParseRouterArgs:
    """Test the parse_router_args function."""

    def test_parse_basic_args(self):
        """Test parsing basic router arguments."""
        args = [
            "--host",
            "0.0.0.0",
            "--port",
            "30001",
            "--worker-urls",
            "http://worker1:8000",
            "http://worker2:8000",
            "--policy",
            "round_robin",
        ]

        router_args = parse_router_args(args)

        assert router_args.host == "0.0.0.0"
        assert router_args.port == 30001
        assert router_args.worker_urls == ["http://worker1:8000", "http://worker2:8000"]
        assert router_args.policy == "round_robin"

    def test_parse_mm_per_request_image_limit(self):
        """Deployment-wide image-count limit; unset keeps model spec limits."""
        router_args = parse_router_args(["--mm-per-request-image-limit", "128"])
        assert router_args.mm_per_request_image_limit == 128

        defaults = parse_router_args([])
        assert defaults.mm_per_request_image_limit is None

    def test_parse_mm_settings_flags(self):
        """Media placement and engine-side media knobs; unset leaves each to its env fallback."""
        router_args = parse_router_args(
            [
                "--mm-processing",
                "worker",
                "--mm-pixel-cache-mb",
                "256",
                "--mm-pixel-rdma",
                "--rdma-listen-ip",
                "10.0.0.7",
                "--rdma-slot-ttl-s",
                "600",
                "--log-mm-timing",
                "--mm-allowed-media-domains",
                "media.example, cdn.example",
                "--mm-allow-private-media-hosts",
                "--mm-turbojpeg",
                "require",
            ]
        )
        assert router_args.mm_processing == "worker"
        assert router_args.mm_pixel_cache_mb == 256
        assert router_args.mm_pixel_rdma is True
        assert router_args.rdma_listen_ip == "10.0.0.7"
        assert router_args.rdma_slot_ttl_s == 600
        assert router_args.log_mm_timing is True
        assert router_args.mm_allowed_media_domains == ["media.example", "cdn.example"]
        assert router_args.mm_allow_private_media_hosts is True
        assert router_args.mm_turbojpeg == "require"

        defaults = parse_router_args([])
        assert defaults.mm_processing is None
        assert defaults.mm_pixel_cache_mb is None
        assert defaults.mm_pixel_rdma is False
        assert defaults.rdma_listen_ip is None
        assert defaults.rdma_slot_ttl_s is None
        assert defaults.log_mm_timing is False
        assert defaults.mm_allowed_media_domains is None
        assert defaults.mm_allow_private_media_hosts is False
        assert defaults.mm_turbojpeg is None

        with pytest.raises(SystemExit):
            parse_router_args(["--mm-processing", "routers"])
        with pytest.raises(SystemExit):
            parse_router_args(["--mm-turbojpeg", "required"])
        assert parse_router_args(["--mm-turbojpeg", "Require"]).mm_turbojpeg == "require"
        # Same spelling rules as the Rust CLI: case-insensitive, sign-checked.
        assert parse_router_args(["--mm-processing", "Router"]).mm_processing == "router"
        for flag in ("--mm-pixel-cache-mb", "--rdma-slot-ttl-s"):
            with pytest.raises(SystemExit):
                parse_router_args([flag, "-1"])
        assert parse_router_args(["--mm-pixel-cache-mb", "0"]).mm_pixel_cache_mb == 0

    @pytest.mark.parametrize("name", ["fetch_timeout_ms", "video_fetch_timeout_ms"])
    def test_media_fetch_timeout_flags(self, name):
        """Positive millisecond overrides reach the binding; unset preserves fallback."""
        flag = "--mm-" + name.replace("_", "-")
        assert getattr(parse_router_args([]), "mm_" + name) is None
        args = parse_router_args([flag, "60000"])
        assert getattr(args, "mm_" + name) == 60000
        with patch("smg.router._Router") as native:
            Router.from_args(args)
        assert native.call_args.kwargs["mm_" + name] == 60000
        for raw in ("0", "-1", "invalid", "1.5"):
            with pytest.raises(SystemExit):
                parse_router_args([flag, raw])

    def test_media_fetch_retry_flags(self):
        """Media fetch retry flags default to None, validate bounds, and reach the binding."""
        defaults = parse_router_args([])
        assert defaults.mm_fetch_max_retries is None
        assert defaults.mm_fetch_initial_backoff_ms is None
        assert defaults.mm_fetch_max_backoff_ms is None

        assert parse_router_args(["--mm-fetch-max-retries", "0"]).mm_fetch_max_retries == 0
        args = parse_router_args(
            [
                "--mm-fetch-max-retries",
                "3",
                "--mm-fetch-initial-backoff-ms",
                "100",
                "--mm-fetch-max-backoff-ms",
                "2000",
            ]
        )
        assert args.mm_fetch_max_retries == 3
        assert args.mm_fetch_initial_backoff_ms == 100
        assert args.mm_fetch_max_backoff_ms == 2000
        with patch("smg.router._Router") as native:
            Router.from_args(args)
        assert native.call_args.kwargs["mm_fetch_max_retries"] == 3
        assert native.call_args.kwargs["mm_fetch_initial_backoff_ms"] == 100
        assert native.call_args.kwargs["mm_fetch_max_backoff_ms"] == 2000

        for raw in ("-1", "invalid", "1.5"):
            with pytest.raises(SystemExit):
                parse_router_args(["--mm-fetch-max-retries", raw])
        for flag in ("--mm-fetch-initial-backoff-ms", "--mm-fetch-max-backoff-ms"):
            for raw in ("0", "-1", "invalid", "1.5"):
                with pytest.raises(SystemExit):
                    parse_router_args([flag, raw])

    def test_rdma_listen_ip_takes_an_ip_address_only(self):
        """The RDMA listener address is parsed as the router validates it: a plain IPv4
        or IPv6 literal (padding dropped, blank is unset); a non-address, a hostname, a
        port or brackets are refused by the parser, before the router is built."""
        for value, parsed in [
            ("10.0.0.7", "10.0.0.7"),
            ("fd00::1", "fd00::1"),
            (" 10.0.0.7 ", "10.0.0.7"),
            ("   ", None),
        ]:
            assert parse_router_args(["--rdma-listen-ip", value]).rdma_listen_ip == parsed
        for value in [
            "999.1.1.1",
            "10.0.0",
            "gateway.example",
            "10.0.0.7:18515",
            "[fd00::1]",
            "fd00::1%eth0",
        ]:
            with pytest.raises(SystemExit):
                parse_router_args(["--rdma-listen-ip", value])

    def test_parse_routing_key_headers(self):
        """Ordered list flag; unset keeps the x-smg-routing-key default."""
        router_args = parse_router_args(
            ["--routing-key-headers", "x-routing-key", "x-smg-routing-key"]
        )
        assert router_args.routing_key_headers == ["x-routing-key", "x-smg-routing-key"]

        defaults = parse_router_args([])
        assert defaults.routing_key_headers == ["x-smg-routing-key"]

    def test_parse_cache_index_args(self):
        """Comma-separated boundaries plus the index/TTL knobs."""
        router_args = parse_router_args(
            [
                "--cache-boundaries",
                "2048,8192,32768",
                "--cache-index",
                "hash",
                "--cache-ttl-secs",
                "120",
            ]
        )
        assert router_args.cache_boundaries == [2048, 8192, 32768]
        assert router_args.cache_index == "hash"
        assert router_args.cache_ttl_secs == 120

        defaults = parse_router_args([])
        assert defaults.cache_boundaries == []
        assert defaults.cache_index == "tree"
        assert defaults.cache_ttl_secs is None

    def test_parse_worker_overload_args(self):
        """Both overload flags round-trip, and both default as the Rust CLI does.

        The argparse names are built from an f-string prefix, so a typo or a
        dest/field mismatch would leave the field at its default and silently
        disable the feature from Python -- `from_cli_args` skips keys it cannot
        find.
        """
        router_args = parse_router_args(
            [
                "--worker-overload-waiting-requests",
                "64",
                "--worker-overload-token-usage",
                "0.9",
            ]
        )
        assert router_args.worker_overload_waiting_requests == 64
        assert router_args.worker_overload_token_usage == pytest.approx(0.9)

        defaults = parse_router_args([])
        assert defaults.worker_overload_waiting_requests is ...
        assert defaults.worker_overload_token_usage is ...

    def test_prefixed_worker_overload_args(self):
        """The --router-prefixed aliases reach the same fields."""
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(
            [
                "--router-worker-overload-waiting-requests",
                "8",
                "--router-worker-overload-token-usage",
                "0.75",
            ]
        )

        router_args = RouterArgs.from_cli_args(namespace, use_router_prefix=True)

        assert router_args.worker_overload_waiting_requests == 8
        assert router_args.worker_overload_token_usage == pytest.approx(0.75)

    def test_parse_overload_protection_and_monitoring_flags(self):
        """Protection is on by default, as in the Rust CLI; the disable flag
        switches it off and the legacy enable flag keeps it on.

        Same failure mode as the threshold flags: a dest/field mismatch would
        silently change the feature from Python.
        """
        router_args = parse_router_args(
            ["--worker-overload-protection", "--disable-load-monitoring"]
        )
        assert router_args.worker_overload_protection is True
        assert router_args.disable_load_monitoring is True

        defaults = parse_router_args([])
        assert defaults.worker_overload_protection is None
        assert defaults.disable_load_monitoring is False

        disabled = parse_router_args(["--disable-worker-overload-protection"])
        assert disabled.worker_overload_protection is False

    def test_parse_overload_shed_liveness_warmup_and_selection_flags(self):
        """Every RouterConfig field the Rust CLI exposes reaches RouterArgs,
        with the CLI's defaults when the flags are absent."""
        router_args = parse_router_args(
            [
                "--worker-overload-shed",
                "--worker-stall-secs",
                "5",
                "--worker-wedge-secs",
                "7",
                "--worker-stale-secs",
                "9",
                "--worker-warmup-secs",
                "30",
                "--worker-warmup-share",
                "0.5",
                "--worker-warmup-blocks",
                "256",
                "--worker-warmup-thin-ratio",
                "0.25",
                "--worker-warmup-divert-every",
                "4",
                "--selection-policy",
                "cache-aware-default",
                "--selection-accounting-ttl-ms",
                "250",
                "--zmq-startup-timeout-secs",
                "900",
                "--balance-prefix-margin-tokens",
                "4096",
                "--balance-uncached-credit",
            ]
        )
        assert router_args.worker_overload_shed is True
        assert router_args.zmq_startup_timeout_secs == 900
        assert router_args.worker_stall_secs == 5
        assert router_args.worker_wedge_secs == 7
        assert router_args.worker_stale_secs == 9
        assert router_args.worker_warmup_secs == 30
        assert router_args.worker_warmup_share == pytest.approx(0.5)
        assert router_args.worker_warmup_blocks == 256
        assert router_args.worker_warmup_thin_ratio == pytest.approx(0.25)
        assert router_args.worker_warmup_divert_every == 4
        assert router_args.selection_policy == "cache-aware-default"
        assert router_args.selection_accounting_ttl_ms == 250
        assert router_args.balance_prefix_margin_tokens == 4096
        assert router_args.balance_uncached_credit is True

        defaults = parse_router_args([])
        assert defaults.worker_overload_shed is False
        assert defaults.zmq_startup_timeout_secs is None
        assert (
            parse_router_args(["--zmq-startup-timeout-secs", "3600"]).zmq_startup_timeout_secs
            == 3600
        )
        assert (
            _prefixed(["--router-zmq-startup-timeout-secs", "3600"]).zmq_startup_timeout_secs
            == 3600
        )
        assert _prefixed([]).zmq_startup_timeout_secs is None
        assert defaults.worker_stall_secs == 2
        assert defaults.worker_wedge_secs == 3
        assert defaults.worker_stale_secs == 15
        assert defaults.worker_warmup_secs == 60
        assert defaults.worker_warmup_share == pytest.approx(0.25)
        assert defaults.worker_warmup_blocks == 1024
        assert defaults.worker_warmup_thin_ratio == pytest.approx(0.5)
        assert defaults.worker_warmup_divert_every == 8
        assert defaults.selection_policy == "cache-aware-default"
        assert defaults.selection_accounting_ttl_ms == 0
        assert defaults.balance_prefix_margin_tokens == 0
        assert defaults.balance_uncached_credit is False

    @pytest.mark.parametrize("use_prefix", [False, True])
    def test_zmq_startup_timeout_help_omits_none_default(self, use_prefix):
        """CustomHelpFormatter must not append (default: None) after (default: 3600)."""
        prefix = "--router-" if use_prefix else "--"
        parser = argparse.ArgumentParser(
            formatter_class=lambda prog: CustomHelpFormatter(prog, width=10_000)
        )
        RouterArgs.add_cli_args(parser, use_router_prefix=use_prefix)
        help_text = parser.format_help()
        match = re.search(
            rf"^\s+{re.escape(prefix)}zmq-startup-timeout-secs\b.*?(?=\n\s+--|\Z)",
            help_text,
            re.MULTILINE | re.DOTALL,
        )
        assert match is not None
        section = match.group(0)
        assert "(default: 3600)" in section
        assert "(default: None)" not in section

        omitted = RouterArgs.from_cli_args(parser.parse_args([]), use_router_prefix=use_prefix)
        assert omitted.zmq_startup_timeout_secs is None
        explicit = RouterArgs.from_cli_args(
            parser.parse_args([f"{prefix}zmq-startup-timeout-secs", "3600"]),
            use_router_prefix=use_prefix,
        )
        assert explicit.zmq_startup_timeout_secs == 3600

    def test_removed_kv_index_flags_are_refused(self):
        """The deprecated --kv-index, --kv-indexer-ttl-secs and
        --kv-indexer-max-entries flags went with the positional indexer they
        configured, from the Rust CLI and the launcher alike: a launch line
        that still carries one is refused by the parser, not accepted and
        ignored."""
        for argv in (
            ["--kv-index", "chain"],
            ["--kv-indexer-ttl-secs", "600"],
            ["--kv-indexer-max-entries", "500000"],
        ):
            with pytest.raises(SystemExit):
                parse_router_args(argv)

    def test_parse_tenancy_flags(self):
        """The tenancy flags of the Rust CLI reach RouterArgs: tenant header
        trust, per-tenant data-plane keys, the priority scheduler and the
        tenant rate limit, with the CLI's defaults when the flags are absent."""
        router_args = parse_router_args(
            [
                "--trust-tenant-header",
                "--tenant-header-name",
                "x-acme-tenant",
                "--tenant-api-key",
                "team-red:secret-red",
                "--tenant-api-key",
                " team-blue : secret:with:colons ",
                "--priority-scheduler-enabled",
                "--priority-scheduler-default-max-class",
                "interactive",
                "--priority-scheduler-config",
                "/etc/smg/scheduler.yaml",
                "--priority-scheduler-tenant-metric-top-n",
                "8",
                "--tenant-rate-limit-enabled",
                "--tenant-rate-limit-config",
                "/etc/smg/rate-limit.yaml",
            ]
        )
        assert router_args.trust_tenant_header is True
        assert router_args.tenant_header_name == "x-acme-tenant"
        assert router_args.tenant_api_keys == [
            ("team-red", "secret-red"),
            ("team-blue", "secret:with:colons"),
        ]
        assert router_args.priority_scheduler_enabled is True
        assert router_args.priority_scheduler_default_max_class == "interactive"
        assert router_args.priority_scheduler_config == "/etc/smg/scheduler.yaml"
        assert router_args.priority_scheduler_tenant_metric_top_n == 8
        assert router_args.tenant_rate_limit_enabled is True
        assert router_args.tenant_rate_limit_config == "/etc/smg/rate-limit.yaml"

        enabled = parse_router_args(["--tenant-token-metrics-enabled"])
        assert enabled.tenant_token_metrics_enabled is True

        defaults = parse_router_args([])
        assert defaults.trust_tenant_header is False
        assert defaults.tenant_header_name == "x-smg-tenant-id"
        assert defaults.tenant_api_keys == []
        assert defaults.priority_scheduler_enabled is False
        assert defaults.priority_scheduler_default_max_class == "default"
        assert defaults.priority_scheduler_config is None
        assert defaults.priority_scheduler_tenant_metric_top_n == 32
        assert defaults.tenant_rate_limit_enabled is False
        assert defaults.tenant_rate_limit_config is None
        assert defaults.tenant_token_metrics_enabled is False

    def test_tenant_api_key_without_separator_is_rejected(self):
        """A key without the ':' separator fails to parse, and the error does
        not echo the value (it may be the plaintext credential)."""
        with pytest.raises(ValueError, match="missing ':' separator") as excinfo:
            parse_router_args(["--tenant-api-key", "no-separator-secret"])
        assert "no-separator-secret" not in str(excinfo.value)

    def test_prefixed_tenancy_flags(self):
        """The --router-prefixed tenancy flags reach the same fields."""
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(
            [
                "--router-trust-tenant-header",
                "--router-tenant-api-key",
                "team-red:secret-red",
                "--router-tenant-rate-limit-enabled",
                "--router-tenant-rate-limit-config",
                "/etc/smg/rate-limit.yaml",
                "--router-tenant-token-metrics-enabled",
            ]
        )

        router_args = RouterArgs.from_cli_args(namespace, use_router_prefix=True)

        assert router_args.trust_tenant_header is True
        assert router_args.tenant_api_keys == [("team-red", "secret-red")]
        assert router_args.tenant_rate_limit_enabled is True
        assert router_args.tenant_rate_limit_config == "/etc/smg/rate-limit.yaml"
        assert router_args.tenant_token_metrics_enabled is True

    def test_prefixed_disable_overload_protection_flag(self):
        """The --router-prefixed disable flag reaches the same field."""
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(["--router-disable-worker-overload-protection"])

        router_args = RouterArgs.from_cli_args(namespace, use_router_prefix=True)

        assert router_args.worker_overload_protection is False

    def test_prefixed_overload_protection_and_monitoring_flags(self):
        """The --router-prefixed aliases reach the same fields."""
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(
            ["--router-worker-overload-protection", "--router-disable-load-monitoring"]
        )

        router_args = RouterArgs.from_cli_args(namespace, use_router_prefix=True)

        assert router_args.worker_overload_protection is True
        assert router_args.disable_load_monitoring is True

    def test_parse_pd_args(self):
        """Test parsing PD disaggregated mode arguments."""
        args = [
            "--pd-disaggregation",
            "--prefill",
            "http://prefill1:8000",
            "9000",
            "--prefill",
            "http://prefill2:8000",
            "none",
            "--decode",
            "http://decode1:8001",
            "--decode",
            "http://decode2:8001",
            "--prefill-policy",
            "power_of_two",
            "--decode-policy",
            "round_robin",
        ]

        router_args = parse_router_args(args)

        assert router_args.pd_disaggregation is True
        assert router_args.prefill_urls == [
            ("http://prefill1:8000", 9000),
            ("http://prefill2:8000", None),
        ]
        assert router_args.decode_urls == ["http://decode1:8001", "http://decode2:8001"]
        assert router_args.prefill_policy == "power_of_two"
        assert router_args.decode_policy == "round_robin"

    def test_parse_epd_args(self):
        """Test parsing EPD disaggregated mode arguments."""
        args = [
            "--epd-disaggregation",
            "--encode",
            "http://encode1:8000",
            "9000",
            "--encode",
            "http://encode2:8000",
            "none",
            "--prefill",
            "http://prefill1:8000",
            "9001",
            "--decode",
            "http://decode1:8001",
            "--encode-policy",
            "consistent_hashing",
            "--prefill-policy",
            "cache_aware",
            "--decode-policy",
            "round_robin",
        ]

        router_args = parse_router_args(args)

        assert router_args.epd_disaggregation is True
        assert router_args.encode_urls == [
            ("http://encode1:8000", 9000),
            ("http://encode2:8000", None),
        ]
        assert router_args.prefill_urls == [("http://prefill1:8000", 9001)]
        assert router_args.decode_urls == ["http://decode1:8001"]
        assert router_args.encode_policy == "consistent_hashing"
        assert router_args.prefill_policy == "cache_aware"
        assert router_args.decode_policy == "round_robin"

    def test_parse_pd_args_with_new_policies(self):
        """Test parsing PD disaggregated mode arguments with new policy options."""
        # Test consistent_hashing for both prefill and decode
        args = [
            "--pd-disaggregation",
            "--prefill",
            "http://prefill1:8000",
            "--decode",
            "http://decode1:8001",
            "--prefill-policy",
            "consistent_hashing",
            "--decode-policy",
            "consistent_hashing",
        ]

        router_args = parse_router_args(args)

        assert router_args.pd_disaggregation is True
        assert router_args.prefill_policy == "consistent_hashing"
        assert router_args.decode_policy == "consistent_hashing"

        # Test prefix_hash for both prefill and decode
        args = [
            "--pd-disaggregation",
            "--prefill",
            "http://prefill1:8000",
            "--decode",
            "http://decode1:8001",
            "--prefill-policy",
            "prefix_hash",
            "--decode-policy",
            "prefix_hash",
        ]

        router_args = parse_router_args(args)

        assert router_args.pd_disaggregation is True
        assert router_args.prefill_policy == "prefix_hash"
        assert router_args.decode_policy == "prefix_hash"

        # Test mixed policies
        args = [
            "--pd-disaggregation",
            "--prefill",
            "http://prefill1:8000",
            "--decode",
            "http://decode1:8001",
            "--prefill-policy",
            "consistent_hashing",
            "--decode-policy",
            "prefix_hash",
        ]

        router_args = parse_router_args(args)

        assert router_args.pd_disaggregation is True
        assert router_args.prefill_policy == "consistent_hashing"
        assert router_args.decode_policy == "prefix_hash"

    def test_parse_pd_prefill_admission_args(self):
        """Test parsing explicit Prefill admission options."""
        args = [
            "--pd-disaggregation",
            "--prefill",
            "http://prefill1:8000",
            "none",
            "--decode",
            "http://decode1:8001",
            "--prefill-max-inflight-requests-per-worker",
            "7",
            "--prefill-queue-size",
            "13",
            "--prefill-queue-timeout-secs",
            "17",
        ]

        router_args = parse_router_args(args)

        assert router_args.prefill_max_inflight_requests_per_worker == 7
        assert router_args.prefill_queue_size == 13
        assert router_args.prefill_queue_timeout_secs == 17

    def test_parse_discovery_provider_kubernetes(self):
        """--discovery-provider kubernetes selects Kubernetes without the legacy flag."""
        router_args = parse_router_args(
            ["--discovery-provider", "kubernetes", "--selector", "app=worker"]
        )

        assert router_args.discovery_provider == "kubernetes"
        assert router_args.service_discovery is False
        assert router_args.selected_discovery_provider() == "kubernetes"
        assert router_args.selector == {"app": "worker"}

    def test_parse_discovery_provider_file(self):
        """The file provider's flags parse into RouterArgs."""
        router_args = parse_router_args(
            [
                "--discovery-provider",
                "file",
                "--discovery-file",
                "/run/smg/workers.json",
                "--discovery-check-interval-secs",
                "5",
            ]
        )

        assert router_args.selected_discovery_provider() == "file"
        assert router_args.discovery_file == "/run/smg/workers.json"
        assert router_args.discovery_check_interval_secs == 5

    def test_parse_discovery_provider_slurm(self):
        """The Slurm provider's flags parse into RouterArgs, the job-name
        flags repeatable."""
        router_args = parse_router_args(
            [
                "--discovery-provider",
                "slurm",
                "--slurm-encode-job-name",
                "encode",
                "--slurm-prefill-job-name",
                "prefill-a",
                "--slurm-prefill-job-name",
                "prefill-b",
                "--slurm-decode-job-name",
                "decode",
                "--slurm-port",
                "8000",
                "--slurm-bootstrap-port",
                "8998",
                "--slurm-user",
                "svc",
                "--slurm-account",
                "acct",
                "--slurm-partition",
                "gpu",
                "--discovery-check-interval-secs",
                "10",
            ]
        )

        assert router_args.selected_discovery_provider() == "slurm"
        assert router_args.slurm_job_name == []
        assert router_args.slurm_encode_job_name == ["encode"]
        assert router_args.slurm_prefill_job_name == ["prefill-a", "prefill-b"]
        assert router_args.slurm_decode_job_name == ["decode"]
        assert router_args.slurm_port == 8000
        assert router_args.slurm_bootstrap_port == 8998
        assert router_args.slurm_user == "svc"
        assert router_args.slurm_account == "acct"
        assert router_args.slurm_partition == "gpu"
        assert router_args.discovery_check_interval_secs == 10

    def test_parse_discovery_provider_consul(self):
        """The Consul provider's flags parse into RouterArgs."""
        router_args = parse_router_args(
            [
                "--discovery-provider",
                "consul",
                "--consul-service",
                "smg-worker",
                "--consul-address",
                "https://consul.internal:8501",
                "--consul-datacenter",
                "dc2",
                "--discovery-check-interval-secs",
                "10",
            ]
        )

        assert router_args.selected_discovery_provider() == "consul"
        assert router_args.consul_service == "smg-worker"
        assert router_args.consul_address == "https://consul.internal:8501"
        assert router_args.consul_datacenter == "dc2"
        assert router_args.discovery_check_interval_secs == 10

    def test_service_discovery_and_discovery_provider_are_exclusive(self):
        """Both spellings of one choice is a usage error, not a precedence rule."""
        with pytest.raises(SystemExit):
            parse_router_args(["--service-discovery", "--discovery-provider", "kubernetes"])

    def test_unknown_discovery_provider_is_rejected(self):
        with pytest.raises(SystemExit):
            parse_router_args(["--discovery-provider", "zookeeper"])

    def test_selected_discovery_provider_programmatic(self):
        """RouterArgs built in code follows the CLI's rules."""
        assert RouterArgs(service_discovery=True).selected_discovery_provider() == "kubernetes"
        assert (
            RouterArgs(discovery_provider="kubernetes").selected_discovery_provider()
            == "kubernetes"
        )
        with pytest.raises(ValueError, match="not both"):
            RouterArgs(
                service_discovery=True, discovery_provider="kubernetes"
            ).selected_discovery_provider()
        with pytest.raises(ValueError, match="Unknown discovery provider"):
            RouterArgs(discovery_provider="zookeeper").selected_discovery_provider()

    def test_parse_service_discovery_args(self):
        """Test parsing service discovery arguments."""
        args_a = [
            "--service-discovery",
            "--selector",
            "app=worker",
            "env=prod",
            "--service-discovery-port",
            "8080",
            "--service-discovery-namespace",
            "default",
            "--kv-connector-annotation",
            "example.com/connector",
            "--kv-engine-id-annotation",
            "example.com/engine-id",
            "--pairing-protocol-label",
            "example.com/rollout",
        ]
        args_b = [
            "--service-discovery",
            "--selector",
            # OME has this style
            "app=worker env=prod",
            "--service-discovery-port",
            "8080",
            "--service-discovery-namespace",
            "default",
            "--kv-connector-annotation",
            "example.com/connector",
            "--kv-engine-id-annotation",
            "example.com/engine-id",
            "--pairing-protocol-label",
            "example.com/rollout",
        ]

        for args in [args_a, args_b]:
            router_args = parse_router_args(args)

            assert router_args.service_discovery is True
            assert router_args.selector == {"app": "worker", "env": "prod"}
            assert router_args.service_discovery_port == 8080
            assert router_args.service_discovery_namespace == "default"
            assert router_args.kv_connector_annotation == "example.com/connector"
            assert router_args.kv_engine_id_annotation == "example.com/engine-id"
            assert router_args.pairing_protocol_label == "example.com/rollout"

        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser)
        defaults = parser.parse_args([])
        assert defaults.kv_connector_annotation == RouterArgs.kv_connector_annotation
        assert defaults.kv_engine_id_annotation == RouterArgs.kv_engine_id_annotation
        assert defaults.pairing_protocol_label == RouterArgs.pairing_protocol_label

    def test_repeated_list_flags_accumulate(self):
        """Repeated occurrences of list flags append, matching the Rust CLI."""
        router_args = parse_router_args(
            [
                "--selector",
                "component=engine",
                "--selector",
                "ome.io/inferenceservice=svc",
                "--encode-selector",
                "app=e",
                "--encode-selector",
                "role=encode",
                "--prefill-selector",
                "app=p",
                "--prefill-selector",
                "role=prefill",
                "--decode-selector",
                "app=d",
                "--decode-selector",
                "role=decode",
                "--router-selector",
                "app=r",
                "--router-selector",
                "role=router",
                "--storage-context-headers",
                "x-tenant-id=tenant_id",
                "--storage-context-headers",
                "x-user-id=user_id",
                "--worker-urls",
                "http://w1:8000",
                "--worker-urls",
                "http://w2:8000",
                "--request-id-headers",
                "x-request-id",
                "--request-id-headers",
                "x-trace-id",
                "--cors-allowed-origins",
                "http://a",
                "--cors-allowed-origins",
                "http://b",
                "--ca-cert-paths",
                "/ca/one.pem",
                "--ca-cert-paths",
                "/ca/two.pem",
                "--tls-client-ca-paths",
                "/client-ca/one.pem",
                "--tls-client-ca-paths",
                "/client-ca/two.pem",
                "--tls-client-auth",
                "optional",
                "--mesh-peer-urls",
                "peer1:39527",
                "--mesh-peer-urls",
                "peer2:39527",
                "--prometheus-duration-buckets",
                "0.1",
                "--prometheus-duration-buckets",
                "0.5",
                "--control-plane-api-keys",
                "k1:Svc:admin:s1",
                "--control-plane-api-keys",
                "k2:Ro:user:s2",
                "--jwt-role-mapping",
                "Gateway.Admin=admin",
                "--jwt-role-mapping",
                "Gateway.User=user",
            ]
        )

        assert router_args.selector == {
            "component": "engine",
            "ome.io/inferenceservice": "svc",
        }
        assert router_args.encode_selector == {"app": "e", "role": "encode"}
        assert router_args.prefill_selector == {"app": "p", "role": "prefill"}
        assert router_args.decode_selector == {"app": "d", "role": "decode"}
        assert router_args.router_selector == {"app": "r", "role": "router"}
        assert router_args.storage_context_headers == {
            "x-tenant-id": "tenant_id",
            "x-user-id": "user_id",
        }
        assert router_args.worker_urls == ["http://w1:8000", "http://w2:8000"]
        assert router_args.request_id_headers == ["x-request-id", "x-trace-id"]
        assert router_args.cors_allowed_origins == ["http://a", "http://b"]
        assert router_args.ca_cert_paths == ["/ca/one.pem", "/ca/two.pem"]
        assert router_args.tls_client_ca_paths == ["/client-ca/one.pem", "/client-ca/two.pem"]
        assert router_args.tls_client_auth == "optional"
        assert router_args.mesh_peer_urls == ["peer1:39527", "peer2:39527"]
        assert router_args.prometheus_duration_buckets == [0.1, 0.5]
        assert router_args.control_plane_api_keys == [
            ("k1", "Svc", "s1", "admin"),
            ("k2", "Ro", "s2", "user"),
        ]
        assert router_args.jwt_role_mapping == {
            "Gateway.Admin": "admin",
            "Gateway.User": "user",
        }

    def test_selector_spaced_values_mix_with_repeats(self):
        """Spaced pairs in one occurrence compose with additional occurrences."""
        router_args = parse_router_args(
            [
                "--selector",
                "app=worker env=prod",
                "--selector",
                "tier=engine",
            ]
        )

        assert router_args.selector == {"app": "worker", "env": "prod", "tier": "engine"}

    def test_list_flags_default_empty(self):
        """Absent list flags parse to the documented empty defaults."""
        router_args = parse_router_args([])

        assert router_args.selector == {}
        assert router_args.encode_selector == {}
        assert router_args.prefill_selector == {}
        assert router_args.decode_selector == {}
        assert router_args.router_selector == {}
        assert router_args.storage_context_headers == {}
        assert router_args.worker_urls == []
        assert router_args.cors_allowed_origins == []
        assert router_args.ca_cert_paths == []
        assert router_args.tls_client_ca_paths == []
        assert router_args.mesh_peer_urls == []
        assert router_args.control_plane_api_keys == []
        assert router_args.jwt_role_mapping == {}

    @pytest.mark.parametrize(
        "argv",
        [
            ["--tls-client-ca-paths"],
            [
                "--tls-cert-path",
                "server.crt",
                "--tls-key-path",
                "server.key",
                "--tls-client-ca-paths",
            ],
            ["--tls-client-ca-paths", "--port", "8080"],
        ],
    )
    def test_tls_client_ca_paths_rejects_empty_flag(self, argv):
        """Bare --tls-client-ca-paths must fail parsing rather than disabling mTLS."""
        with pytest.raises(SystemExit):
            parse_router_args(argv)

    def test_prefixed_repeated_selector_accumulates(self):
        """Repeated --router-selector occurrences accumulate in prefixed mode."""
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(
            [
                "--router-selector",
                "component=engine",
                "--router-selector",
                "env=prod",
            ]
        )

        router_args = RouterArgs.from_cli_args(namespace, use_router_prefix=True)

        assert router_args.selector == {"component": "engine", "env": "prod"}

    def test_parse_repeated_model_alias_args(self):
        router_args = parse_router_args(
            [
                "--model-alias",
                "GLM-5.2-Coding=GLM-5.2",
                "--model-alias",
                "glm-5.2=GLM-5.2",
            ]
        )

        assert router_args.model_aliases == {
            "GLM-5.2-Coding": "GLM-5.2",
            "glm-5.2": "GLM-5.2",
        }

    def test_parse_prefixed_model_alias_args(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(["--router-model-alias", "GLM-5.2-Coding=GLM-5.2"])

        router_args = RouterArgs.from_cli_args(namespace, use_router_prefix=True)

        assert router_args.model_aliases == {"GLM-5.2-Coding": "GLM-5.2"}

    def test_parse_retry_and_circuit_breaker_args(self):
        """Test parsing retry and circuit breaker arguments."""
        args = [
            "--retry-max-retries",
            "3",
            "--retry-initial-backoff-ms",
            "100",
            "--retry-max-backoff-ms",
            "10000",
            "--retry-backoff-multiplier",
            "2.0",
            "--retry-jitter-factor",
            "0.1",
            "--disable-retries",
            "--cb-failure-threshold",
            "5",
            "--cb-success-threshold",
            "2",
            "--cb-timeout-duration-secs",
            "30",
            "--cb-window-duration-secs",
            "60",
            "--disable-circuit-breaker",
        ]

        router_args = parse_router_args(args)

        # Test retry configuration
        assert router_args.retry_max_retries == 3
        assert router_args.retry_initial_backoff_ms == 100
        assert router_args.retry_max_backoff_ms == 10000
        assert router_args.retry_backoff_multiplier == 2.0
        assert router_args.retry_jitter_factor == 0.1
        assert router_args.disable_retries is True

        # Test circuit breaker configuration
        assert router_args.cb_failure_threshold == 5
        assert router_args.cb_success_threshold == 2
        assert router_args.cb_timeout_duration_secs == 30
        assert router_args.cb_window_duration_secs == 60
        assert router_args.disable_circuit_breaker is True

    def test_parse_rate_limiting_args(self):
        """Test parsing rate limiting arguments."""
        args = [
            "--max-concurrent-requests",
            "512",
            "--queue-size",
            "200",
            "--queue-timeout-secs",
            "120",
            "--rate-limit-tokens-per-second",
            "100",
        ]

        router_args = parse_router_args(args)

        assert router_args.max_concurrent_requests == 512
        assert router_args.queue_size == 200
        assert router_args.queue_timeout_secs == 120
        assert router_args.rate_limit_tokens_per_second == 100

        assert parse_router_args([]).queue_size is None
        assert parse_router_args(["--queue-size", "0"]).queue_size == 0
        assert parse_router_args(["--queue-size", "100"]).queue_size == 100

    def test_parse_health_check_args(self):
        """Test parsing health check arguments."""
        args = [
            "--health-failure-threshold",
            "2",
            "--health-success-threshold",
            "1",
            "--health-check-timeout-secs",
            "3",
            "--health-check-interval-secs",
            "30",
            "--health-check-endpoint",
            "/healthz",
        ]

        router_args = parse_router_args(args)

        assert router_args.health_failure_threshold == 2
        assert router_args.health_success_threshold == 1
        assert router_args.health_check_timeout_secs == 3
        assert router_args.health_check_interval_secs == 30
        assert router_args.health_check_endpoint == "/healthz"

    def test_parse_mesh_advertise_host_args(self):
        """Test parsing mesh advertise host arguments."""
        args = [
            "--enable-mesh",
            "--mesh-host",
            "0.0.0.0",
            "--mesh-advertise-host",
            "10.0.0.42",
            "--mesh-port",
            "39527",
            "--mesh-peer-urls",
            "10.0.0.43:39527",
        ]

        router_args = parse_router_args(args)

        assert router_args.enable_mesh is True
        assert router_args.mesh_host == "0.0.0.0"
        assert router_args.mesh_advertise_host == "10.0.0.42"
        assert router_args.mesh_port == 39527
        assert router_args.mesh_peer_urls == ["10.0.0.43:39527"]

    def test_parse_mesh_tls_args(self):
        """The mesh TLS flags land in the dataclass; absent, they stay None."""
        router_args = parse_router_args(
            [
                "--enable-mesh",
                "--mesh-host",
                "::",
                "--mesh-advertise-host",
                "fd00::7",
                "--mesh-tls-ca-cert",
                "/etc/smg/mesh/ca.pem",
                "--mesh-tls-cert",
                "/etc/smg/mesh/node.pem",
                "--mesh-tls-key",
                "/etc/smg/mesh/node-key.pem",
            ]
        )

        assert router_args.mesh_tls_ca_cert == "/etc/smg/mesh/ca.pem"
        assert router_args.mesh_tls_cert == "/etc/smg/mesh/node.pem"
        assert router_args.mesh_tls_key == "/etc/smg/mesh/node-key.pem"

        plain = parse_router_args(["--enable-mesh", "--mesh-host", "127.0.0.1"])
        assert (plain.mesh_tls_ca_cert, plain.mesh_tls_cert, plain.mesh_tls_key) == (
            None,
            None,
            None,
        )

    def test_parse_cors_args(self):
        """Test parsing CORS arguments."""
        args = [
            "--cors-allowed-origins",
            "http://localhost:3000",
            "https://example.com",
        ]

        router_args = parse_router_args(args)

        assert router_args.cors_allowed_origins == [
            "http://localhost:3000",
            "https://example.com",
        ]

    def test_parse_access_log_fields(self):
        """The access-log record's optional fields are listed by name, space- or
        comma-separated (the Rust CLI's spelling works here too); the default
        keeps the record's fields; an unknown name is refused in either form."""
        args = ["--access-log-fields", "client_addr", "worker", "--access-log-fields", "tenant"]
        assert parse_router_args(args).access_log_fields == ["client_addr", "worker", "tenant"]
        args = ["--access-log-fields", "client_addr,worker", "--access-log-fields", "tenant"]
        assert parse_router_args(args).access_log_fields == ["client_addr", "worker", "tenant"]
        assert parse_router_args(
            ["--access-log-fields", "client_addr, worker"]
        ).access_log_fields == [
            "client_addr",
            "worker",
        ]
        assert parse_router_args([]).access_log_fields == []
        for unknown in (["peer"], ["client_addr,peer"]):
            with pytest.raises(SystemExit):
                parse_router_args(["--access-log-fields", *unknown])

    def test_parse_tokenizer_args(self):
        """Test parsing tokenizer arguments."""
        # Note: model-path and tokenizer-path arguments are not available in current implementation
        # This test is skipped until those arguments are added
        pytest.skip("Tokenizer arguments not available in current implementation")

    def test_parse_valid_policies(self):
        """Test parsing all valid policy arguments."""
        # Test consistent_hashing policy
        router_args = parse_router_args(["--policy", "consistent_hashing"])
        assert router_args.policy == "consistent_hashing"

        # Test prefix_hash policy
        router_args = parse_router_args(["--policy", "prefix_hash"])
        assert router_args.policy == "prefix_hash"

        # Test all policies in the choices list
        valid_policies = [
            "random",
            "round_robin",
            "cache_aware",
            "power_of_two",
            "manual",
            "consistent_hashing",
            "prefix_hash",
        ]
        for policy in valid_policies:
            router_args = parse_router_args(["--policy", policy])
            assert router_args.policy == policy

    def test_parse_invalid_args(self):
        """Test parsing invalid arguments."""
        # Test invalid policy
        with pytest.raises(SystemExit):
            parse_router_args(["--policy", "invalid_policy"])

        # Test invalid bootstrap port
        with pytest.raises(ValueError, match="Invalid bootstrap port"):
            parse_router_args(
                [
                    "--pd-disaggregation",
                    "--prefill",
                    "http://prefill1:8000",
                    "invalid_port",
                ]
            )

    def test_help_output(self):
        """Test that help output is generated correctly."""
        with pytest.raises(SystemExit) as exc_info:
            parse_router_args(["--help"])

        # SystemExit with code 0 indicates help was displayed
        assert exc_info.value.code == 0


class TestPrefixHashArgs:
    """The prefix_hash knobs parse, default, and honor the router prefix."""

    def test_defaults(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser)
        namespace = parser.parse_args([])
        router_args = RouterArgs.from_cli_args(namespace)
        assert router_args.prefix_token_count == 256
        assert router_args.prefix_hash_load_factor == 1.25

    def test_flags(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser)
        namespace = parser.parse_args(
            ["--prefix-token-count", "4096", "--prefix-hash-load-factor", "1.5"]
        )
        router_args = RouterArgs.from_cli_args(namespace)
        assert router_args.prefix_token_count == 4096
        assert router_args.prefix_hash_load_factor == 1.5

    def test_router_prefix_flags(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(
            [
                "--router-prefix-token-count",
                "8192",
                "--router-prefix-hash-load-factor",
                "2.0",
            ]
        )
        router_args = RouterArgs.from_cli_args(namespace, use_router_prefix=True)
        assert router_args.prefix_token_count == 8192
        assert router_args.prefix_hash_load_factor == 2.0


class TestCacheBoundariesArgs:
    """Boundary-list parsing beyond the basic parse/default coverage."""

    def test_router_prefix_flag(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(["--router-cache-boundaries", "4096"])
        router_args = RouterArgs.from_cli_args(namespace, use_router_prefix=True)
        assert router_args.cache_boundaries == [4096]

    def test_non_numeric_rejected(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser)
        with pytest.raises(SystemExit):
            parser.parse_args(["--cache-boundaries", "2048,big"])


class TestFlagAliases:
    """Intent-revealing alias flags land on the same dests as the canonical names."""

    def test_alias_flags_land_on_canonical_dests(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser)
        namespace = parser.parse_args(
            [
                "--sticky-sessions",
                "--worker-auto-recovery",
                "--cache-match-threshold",
                "0.6",
                "--spill-abs-threshold",
                "8",
                "--spill-rel-threshold",
                "1.2",
                "--sticky-key-idle-secs",
                "300",
            ]
        )
        router_args = RouterArgs.from_cli_args(namespace)
        assert router_args.routing_key_override is True
        assert router_args.remove_unhealthy_workers is True
        assert router_args.cache_threshold == 0.6
        assert router_args.balance_abs_threshold == 8
        assert router_args.balance_rel_threshold == 1.2
        assert router_args.max_idle_secs == 300

    def test_alias_flags_match_canonical_parse(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser)
        canonical = RouterArgs.from_cli_args(
            parser.parse_args(["--routing-key-override", "--cache-threshold", "0.6"])
        )
        aliased = RouterArgs.from_cli_args(
            parser.parse_args(["--sticky-sessions", "--cache-match-threshold", "0.6"])
        )
        assert canonical == aliased

    def test_alias_flags_honor_router_prefix(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(["--router-sticky-sessions", "--router-worker-auto-recovery"])
        router_args = RouterArgs.from_cli_args(namespace, use_router_prefix=True)
        assert router_args.routing_key_override is True
        assert router_args.remove_unhealthy_workers is True

    def test_worker_auto_recovery_is_tri_state(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser)
        # Absent: undecided — the Rust core derives the default from the
        # service-discovery setting (recovery works by removal + discovery
        # re-registration, so it is on exactly when discovery is).
        absent = RouterArgs.from_cli_args(parser.parse_args([]))
        assert absent.remove_unhealthy_workers is None
        # The --no- form pins it off even under service discovery.
        pinned_off = RouterArgs.from_cli_args(parser.parse_args(["--no-remove-unhealthy-workers"]))
        assert pinned_off.remove_unhealthy_workers is False


def out_of_place(names: list[str]) -> str:
    """Which name breaks the alphabetical order, and where it belongs."""
    expected = sorted(names)
    for i, (seen, wanted) in enumerate(zip(names, expected)):
        if seen != wanted:
            before = names[i - 1] if i else "the start"
            return (
                f"{wanted} is out of alphabetical order: it belongs after {before}, before {seen}"
            )
    return "in order"


class TestRouterArgsFieldOrder:
    """``RouterArgs`` binds three fields by position (worker_urls, host, port) and
    every other field by keyword, so the prefix's order is the only one a caller
    can depend on. The keyword-only fields are kept in alphabetical order: a new
    field goes at its place in the list, never at the tail, so two additions do
    not touch the same lines of ``router_args.py`` (nor of the Rust constructor,
    which keeps the same order; ``test_router_config.py`` pins it)."""

    POSITIONAL_PREFIX = ["worker_urls", "host", "port"]

    @staticmethod
    def names() -> list[str]:
        import dataclasses

        return [f.name for f in dataclasses.fields(RouterArgs)]

    def test_the_positional_prefix_is_frozen(self):
        assert self.names()[: len(self.POSITIONAL_PREFIX)] == self.POSITIONAL_PREFIX

    @pytest.mark.skipif(sys.version_info < (3, 10), reason="dataclasses.KW_ONLY needs 3.10")
    def test_every_other_field_is_keyword_only(self):
        import inspect

        parameters = inspect.signature(RouterArgs).parameters.values()
        positional = [p.name for p in parameters if p.kind is not inspect.Parameter.KEYWORD_ONLY]
        assert positional == self.POSITIONAL_PREFIX
        with pytest.raises(TypeError):
            RouterArgs(["http://w:8000"], "0.0.0.0", 30000, None)

    def test_the_keyword_only_fields_are_in_alphabetical_order(self):
        tail = self.names()[len(self.POSITIONAL_PREFIX) :]
        assert tail == sorted(tail), out_of_place(tail)


class TestHelpGroups:
    """The launcher's --help lists an option under the heading of what it bounds."""

    @staticmethod
    def options_by_group() -> dict[str, set[str]]:
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser)
        return {
            group.title: {
                spelling for action in group._group_actions for spelling in action.option_strings
            }
            for group in parser._action_groups
            if group.title is not None
        }

    @pytest.mark.parametrize(
        "flag",
        [
            "--worker-startup-timeout-secs",
            "--worker-startup-delay",
            "--worker-startup-check-interval",
        ],
    )
    def test_the_worker_start_up_bounds_are_worker_configuration_options(self, flag):
        """They bound every worker's start-up, not a disaggregated deployment's."""
        groups = self.options_by_group()
        assert flag in groups["Worker Configuration"], f"{flag} is listed under another heading"
        assert flag not in groups["PD/EPD Disaggregation"]


def test_http2_connection_window_default_and_override():
    assert parse_router_args([]).http2_connection_window_bytes is None
    args = parse_router_args(["--http2-connection-window-bytes", "8388608"])
    assert args.http2_connection_window_bytes == 8 * 1024 * 1024


class TestConnectionTimeouts:
    """The HTTP edge's connection-level timeouts: their defaults and the
    disabling zero."""

    def test_defaults(self):
        args = parse_router_args([])
        assert args.header_read_timeout_secs == 30
        assert args.idle_connection_timeout_secs == 90

    def test_flags_parse_and_zero_disables(self):
        args = parse_router_args(
            [
                "--header-read-timeout-secs",
                "5",
                "--idle-connection-timeout-secs",
                "0",
            ]
        )
        assert args.header_read_timeout_secs == 5
        assert args.idle_connection_timeout_secs == 0


class TestAdminListener:
    """The admin listener is off by default; its port and bind host parse
    (a host without a port is refused by the Rust validator, by name)."""

    def test_off_by_default(self):
        args = parse_router_args([])
        assert args.admin_port is None
        assert args.admin_host is None

    def test_flags_parse(self):
        args = parse_router_args(["--admin-port", "9001", "--admin-host", "10.0.0.5"])
        assert args.admin_port == 9001
        assert args.admin_host == "10.0.0.5"


class TestMaxConnections:
    """The HTTP listener's connection limit: no bound by default, a bound
    parses, a negative count is refused by the parser."""

    def test_default_is_no_bound(self):
        assert parse_router_args([]).max_connections == 0

    def test_flag_parses(self):
        assert parse_router_args(["--max-connections", "4096"]).max_connections == 4096

    def test_negative_is_refused(self):
        with pytest.raises(SystemExit):
            parse_router_args(["--max-connections", "-1"])


class TestAdminMaxConnections:
    """The admin listener's own connection bound: no bound by default, a
    bound parses, a negative count is refused by the parser."""

    def test_default_is_no_bound(self):
        assert parse_router_args([]).admin_max_connections == 0

    def test_flag_parses(self):
        assert parse_router_args(["--admin-max-connections", "64"]).admin_max_connections == 64

    def test_negative_is_refused(self):
        with pytest.raises(SystemExit):
            parse_router_args(["--admin-max-connections", "-1"])

    def test_the_help_names_the_port_and_the_probe_listener(self):
        """The bound needs --admin-port and a probe on the admin port falls
        under it: the help says both and sends probes to --health-check-port,
        which no bound covers."""
        # Wide enough that the formatter breaks no flag at its hyphens.
        parser = argparse.ArgumentParser(
            formatter_class=lambda prog: argparse.HelpFormatter(prog, width=10_000)
        )
        RouterArgs.add_cli_args(parser)
        help_text = " ".join(parser.format_help().split())

        assert "Needs --admin-port. Probes on the admin port fall under the bound" in help_text
        assert "--health-check-port, which no bound covers" in help_text
        assert "--admin-port, which it does not cover" not in help_text


class TestPrometheusHostDefault:
    """--prometheus-host is unset by default: the router derives the metrics
    bind address from --host's family (:: for an IPv6 host, 0.0.0.0 otherwise)
    instead of the launcher pinning an IPv4-only 0.0.0.0."""

    def _parse(self, argv):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser)
        return RouterArgs.from_cli_args(parser.parse_args(argv))

    def test_unset_by_default(self):
        assert self._parse([]).prometheus_host is None
        assert self._parse(["--host", "[::]"]).prometheus_host is None
        assert self._parse(["--host", "127.0.0.1"]).prometheus_host is None

    def test_explicit_value_is_kept(self):
        assert self._parse(["--prometheus-host", "::"]).prometheus_host == "::"
        assert self._parse(["--prometheus-host", "[::]"]).prometheus_host == "[::]"
        assert self._parse(["--prometheus-host", "127.0.0.1"]).prometheus_host == "127.0.0.1"
        assert self._parse(["--prometheus-host", "0.0.0.0"]).prometheus_host == "0.0.0.0"

    def test_router_prefix_unset_by_default(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        args = RouterArgs.from_cli_args(parser.parse_args([]), use_router_prefix=True)
        assert args.prometheus_host is None


class TestPrometheusBucketsReachNativeValidation:
    """The launcher passes the bucket list through; the native router refuses
    the shapes the binary refuses at parse time, before anything binds."""

    def test_a_bucket_list_that_does_not_ascend_is_refused_before_start(self):
        args = parse_router_args(["--prometheus-duration-buckets", "1", "0.5"])
        with pytest.raises(ValueError, match="bucket bounds must ascend strictly"):
            Router.from_args(args).start()

    def test_a_bucket_bound_of_zero_is_refused_before_start(self):
        args = parse_router_args(["--prometheus-duration-buckets", "0", "1"])
        with pytest.raises(ValueError, match="every bucket bound must be a finite number above 0"):
            Router.from_args(args).start()


class TestControlPlaneApiKeyEntryErrors:
    """A malformed entry is refused without the entry in the message: it carries the credential."""

    @pytest.mark.parametrize(
        "entry", ["bad", "i:n:bogus:s3cr3t", "ops:Ops Key:sk-live-abc123:admin"]
    )
    def test_the_error_does_not_echo_the_entry(self, entry):
        with pytest.raises(ValueError) as excinfo:
            RouterArgs._parse_control_plane_api_keys([entry])
        text = str(excinfo.value)
        assert "s3cr3t" not in text
        assert "sk-live-abc123" not in text
        assert "'bad'" not in text


class TestParserNames:
    """The CLI accepts the Symphony registry's public names."""

    def test_parser_flags_accept_registered_formats_and_the_tokenizer_template(self):
        choices = get_available_tool_call_parsers()
        assert choices == get_available_reasoning_parsers() == sorted(set(choices))
        assert {"sarashina", "muse_spark", "qwen3_tagged", "hf"} <= set(choices)
        assert {"muse", "qwen_xml", "base", "deepseek_r1", "pythonic", "passthrough"}.isdisjoint(
            choices
        )
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser)
        args = RouterArgs.from_cli_args(
            parser.parse_args(
                ["--reasoning-parser", "muse_spark", "--tool-call-parser", "sarashina"]
            )
        )
        assert (args.tool_call_parser, args.reasoning_parser) == ("sarashina", "muse_spark")
        for flags in (
            ["--tool-call-parser", "qwen_xml"],
            ["--reasoning-parser", "base"],
            ["--parser", "legacy"],
        ):
            with pytest.raises(SystemExit):
                parser.parse_args(flags)

    def test_combined_launcher_inherits_only_backend_names_registered_by_symphony(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--tool-call-parser")
        parser.add_argument("--reasoning-parser")
        RouterArgs.add_cli_args(parser, use_router_prefix=True)

        def parse(*flags):
            return RouterArgs.from_cli_args(parser.parse_args(flags), use_router_prefix=True)

        backend = ["--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3"]
        settings = parse(*backend)
        assert (settings.tool_call_parser, settings.reasoning_parser) == (None, "qwen3")
        settings = parse(*backend, "--router-tool-call-parser", "qwen3_tagged")
        assert (settings.tool_call_parser, settings.reasoning_parser) == ("qwen3_tagged", "qwen3")


class TestDrainSettleSecs:
    """--drain-settle-secs is a launcher option with the Rust CLI's default (5 s), by
    both spellings, and reaches the Rust router; a launcher-started router used to
    drain for 5 s with no way to say otherwise."""

    def test_default_is_the_rust_cli_default(self):
        assert RouterArgs().drain_settle_secs == 5
        assert parse_router_args([]).drain_settle_secs == 5

    def test_value_lands_on_the_dataclass(self):
        assert parse_router_args(["--drain-settle-secs", "0"]).drain_settle_secs == 0
        assert parse_router_args(["--drain-settle-secs", "30"]).drain_settle_secs == 30

    def test_negative_is_refused_at_parse_time(self):
        with pytest.raises(SystemExit):
            parse_router_args(["--drain-settle-secs", "-1"])

    def test_router_prefixed_spelling(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(["--router-drain-settle-secs", "12"])
        router_args = RouterArgs.from_cli_args(namespace, use_router_prefix=True)
        assert router_args.drain_settle_secs == 12

    def test_reaches_the_rust_router(self):
        with patch("smg.router._Router") as rust_router:
            Router.from_args(RouterArgs(worker_urls=["http://w:8000"], drain_settle_secs=12))
        assert rust_router.call_args.kwargs["drain_settle_secs"] == 12


class TestStorageContextHeadersEntries:
    """A --storage-context-headers entry without '=' is refused with the Rust CLI's
    message, where it used to be skipped and the router started with no mapping."""

    REFUSAL = "Invalid value for field 'storage_context_headers': x-tenant - expected 'header-name=context-key'"

    def test_entry_without_equals_is_refused(self):
        with pytest.raises(ValueError, match=re.escape(self.REFUSAL)):
            parse_router_args(["--storage-context-headers", "x-tenant"])

    def test_router_prefixed_spelling_is_refused_too(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(
            ["--router-storage-context-headers", "x-user=user_id", "x-tenant"]
        )
        with pytest.raises(ValueError, match=re.escape(self.REFUSAL)):
            RouterArgs.from_cli_args(namespace, use_router_prefix=True)

    def test_well_formed_entries_map_header_to_context_key(self):
        router_args = parse_router_args(
            ["--storage-context-headers", "x-tenant=tenant_id", "x-user=user=v2"]
        )
        assert router_args.storage_context_headers == {"x-tenant": "tenant_id", "x-user": "user=v2"}


class TestDiscoverySelectorEntries:
    """A discovery selector entry without '=' is refused with the Rust CLI's
    message, where it used to be skipped and the selector that remained matched
    more pods than the line said."""

    SELECTOR_FLAGS = [
        "--selector",
        "--encode-selector",
        "--prefill-selector",
        "--decode-selector",
        "--router-selector",
    ]

    @pytest.mark.parametrize("flag", SELECTOR_FLAGS)
    def test_entry_without_equals_is_refused(self, flag):
        field = flag.lstrip("-").replace("-", "_")
        refusal = f"Invalid value for field '{field}': tier - expected 'key=value'"
        with pytest.raises(ValueError, match=re.escape(refusal)):
            parse_router_args([flag, "app=engine", "tier"])

    def test_entry_without_a_key_is_refused(self):
        refusal = "Invalid value for field 'selector': =engine - expected 'key=value'"
        with pytest.raises(ValueError, match=re.escape(refusal)):
            parse_router_args(["--selector", "=engine"])

    def test_router_prefixed_spelling_is_refused_too(self):
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(["--router-prefill-selector", "app=engine tier"])
        refusal = "Invalid value for field 'prefill_selector': tier - expected 'key=value'"
        with pytest.raises(ValueError, match=re.escape(refusal)):
            RouterArgs.from_cli_args(namespace, use_router_prefix=True)

    def test_well_formed_entries_keep_the_space_split_allowance(self):
        router_args = parse_router_args(["--selector", "app=engine tier=prod", "zone=a=b"])
        assert router_args.selector == {"app": "engine", "tier": "prod", "zone": "a=b"}

    @pytest.mark.parametrize("blank", ["", " "])
    def test_blank_entry_is_refused(self, blank):
        """A blank item, an unset shell variable in ``--selector "$SELECTOR"``,
        is refused like the CLI refuses it instead of reading as no selector."""
        with pytest.raises(
            ValueError, match=re.escape("Invalid value for field 'router_selector':")
        ):
            RouterArgs._parse_selector([blank], "router_selector")


class TestRustCliSecondSpellings:
    """The Rust CLI's spellings of the options the launcher named differently parse
    onto the same field, plain and --router- prefixed."""

    @pytest.mark.parametrize(
        ("cli_spelling", "launcher_spelling", "value", "field"),
        [
            ("--eviction-interval", "--eviction-interval-secs", "30", "eviction_interval_secs"),
            ("--runtime", "--backend", "vllm", "backend"),
            ("--oracle-dsn", "--oracle-connect-descriptor", "db_high", "oracle_connect_descriptor"),
            ("--oracle-user", "--oracle-username", "admin", "oracle_username"),
            ("--postgres-pool-max-size", "--postgres-pool-max", "8", "postgres_pool_max"),
            ("--redis-pool-max-size", "--redis-pool-max", "8", "redis_pool_max"),
        ],
    )
    def test_both_spellings_parse_alike(self, cli_spelling, launcher_spelling, value, field):
        expected = int(value) if value.isdigit() else value
        assert getattr(parse_router_args([cli_spelling, value]), field) == expected
        assert getattr(parse_router_args([launcher_spelling, value]), field) == expected
        parser = argparse.ArgumentParser(allow_abbrev=False)
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args([f"--router-{cli_spelling[2:]}", value])
        router_args = RouterArgs.from_cli_args(namespace, use_router_prefix=True)
        assert getattr(router_args, field) == expected


SECRET_ENV_NAMES = (
    "SMG_API_KEY",
    "SMG_API_KEY_FILE",
    "SMG_TENANT_API_KEYS",
    "SMG_TENANT_API_KEYS_FILE",
    "CONTROL_PLANE_API_KEYS",
    "CONTROL_PLANE_API_KEYS_FILE",
    "SMG_POSTGRES_DB_URL",
    "SMG_POSTGRES_DB_URL_FILE",
    "POSTGRES_DB_URL",
    "SMG_REDIS_URL",
    "SMG_REDIS_URL_FILE",
    "REDIS_URL",
    "ATP_PASSWORD",
)


class TestSecretSources:
    """The shared key, the tenant keys and the store URLs come from the flag,
    the environment or a file, under the Rust CLI's rule: the flag beats the
    environment, a value together with a file is refused, a refusal carries
    no value, and --help shows none either."""

    @pytest.fixture(autouse=True)
    def _clean_environment(self, monkeypatch):
        for name in SECRET_ENV_NAMES:
            monkeypatch.delenv(name, raising=False)

    def test_secrets_are_read_from_the_environment_when_the_flags_are_absent(self, monkeypatch):
        monkeypatch.setenv("SMG_API_KEY", "env-shared-key")
        monkeypatch.setenv("SMG_TENANT_API_KEYS", "red:env-red, blue:env-blue\n green:env-green ,")
        monkeypatch.setenv("SMG_POSTGRES_DB_URL", "postgresql://u:env-pg@db.example:5432/smg")
        monkeypatch.setenv("SMG_REDIS_URL", "redis://:env-redis@cache.example:6379/0")
        monkeypatch.setenv("ATP_PASSWORD", "env-oracle-password")
        monkeypatch.setenv(
            "CONTROL_PLANE_API_KEYS", "ops:Ops:admin:env-ops-key, ro:Read:user:env-ro-key"
        )

        args = parse_router_args(["--history-backend", "postgres"])

        assert args.api_key == "env-shared-key"
        assert args.tenant_api_keys == [
            ("red", "env-red"),
            ("blue", "env-blue"),
            ("green", "env-green"),
        ]
        assert args.control_plane_api_keys == [
            ("ops", "Ops", "env-ops-key", "admin"),
            ("ro", "Read", "env-ro-key", "user"),
        ]
        assert args.postgres_db_url == "postgresql://u:env-pg@db.example:5432/smg"
        assert args.redis_url == "redis://:env-redis@cache.example:6379/0"
        assert args.oracle_password == "env-oracle-password"

    def test_a_value_from_the_environment_is_trimmed_like_a_file(self, monkeypatch):
        """A Secret made from a file carries the editor's trailing newline into
        the variable; the key and the URLs come out bare, as off a file."""
        monkeypatch.setenv("SMG_API_KEY", "env-shared-key\n")
        monkeypatch.setenv("SMG_POSTGRES_DB_URL", " postgresql://u:env-pg@db.example:5432/smg\n")

        args = parse_router_args(["--history-backend", "postgres"])

        assert args.api_key == "env-shared-key"
        assert args.postgres_db_url == "postgresql://u:env-pg@db.example:5432/smg"

    def test_the_command_line_beats_the_environment(self, monkeypatch):
        monkeypatch.setenv("SMG_API_KEY", "env-shared-key")
        monkeypatch.setenv("SMG_TENANT_API_KEYS", "red:env-red")
        monkeypatch.setenv("CONTROL_PLANE_API_KEYS", "ops:Ops:admin:env-ops-key")
        monkeypatch.setenv("SMG_POSTGRES_DB_URL", "postgresql://u:env@db.example:5432/smg")
        monkeypatch.setenv("ATP_PASSWORD", "env-oracle-password")

        args = parse_router_args(
            [
                "--api-key",
                "flag-shared-key",
                "--tenant-api-key",
                "blue:flag-blue",
                "--control-plane-api-keys",
                "ci:CI:admin:flag-ci-key",
                "--postgres-db-url",
                "postgresql://u:flag@db.example:5432/smg",
                "--oracle-password",
                "flag-oracle-password",
            ]
        )

        assert args.api_key == "flag-shared-key"
        assert args.tenant_api_keys == [("blue", "flag-blue")]
        assert args.control_plane_api_keys == [("ci", "CI", "flag-ci-key", "admin")]
        assert args.postgres_db_url == "postgresql://u:flag@db.example:5432/smg"
        assert args.oracle_password == "flag-oracle-password"

    def test_without_a_source_no_secret_is_set(self):
        args = parse_router_args([])

        assert args.api_key is None
        assert args.tenant_api_keys == []
        assert args.control_plane_api_keys == []
        assert args.postgres_db_url is None
        assert args.redis_url is None
        assert args.oracle_password is None

    def test_the_older_store_url_variables_still_apply(self, monkeypatch):
        """POSTGRES_DB_URL and REDIS_URL, the names the launcher read before
        the SMG_ names, still apply; the SMG_ name wins when both are set."""
        monkeypatch.setenv("POSTGRES_DB_URL", "postgresql://u:old@db.example:5432/smg")
        monkeypatch.setenv("REDIS_URL", "redis://old.example:6379")
        args = parse_router_args([])
        assert args.postgres_db_url == "postgresql://u:old@db.example:5432/smg"
        assert args.redis_url == "redis://old.example:6379"

        monkeypatch.setenv("SMG_POSTGRES_DB_URL", "postgresql://u:new@db.example:5432/smg")
        monkeypatch.setenv("SMG_REDIS_URL", "redis://new.example:6379")
        args = parse_router_args([])
        assert args.postgres_db_url == "postgresql://u:new@db.example:5432/smg"
        assert args.redis_url == "redis://new.example:6379"

    def test_the_key_files_reach_the_arguments_as_paths(self, tmp_path, monkeypatch):
        """A key file named by the flag or the environment reaches the arguments
        as its path alone: the binding reads it and the key reload watches it.
        A key given as a value leaves no path."""
        api_key = tmp_path / "api-key"
        api_key.write_text("file-shared-key\n")
        tenants = tmp_path / "tenants"
        tenants.write_text("red:file-red\n")
        operators = tmp_path / "control-plane-keys"
        operators.write_text("ops:Ops:admin:file-ops-key\n")

        by_flag = parse_router_args(
            [
                "--api-key-file",
                str(api_key),
                "--tenant-api-keys-file",
                str(tenants),
                "--control-plane-api-keys-file",
                str(operators),
            ]
        )
        assert by_flag.api_key_file == str(api_key)
        assert by_flag.tenant_api_keys_file == str(tenants)
        assert by_flag.control_plane_api_keys_file == str(operators)
        assert by_flag.api_key is None, "the binding reads the file"
        assert by_flag.tenant_api_keys == [] and by_flag.control_plane_api_keys == []

        monkeypatch.setenv("SMG_API_KEY_FILE", str(api_key))
        by_env = parse_router_args([])
        assert by_env.api_key_file == str(api_key)
        assert by_env.api_key is None
        monkeypatch.delenv("SMG_API_KEY_FILE")

        by_value = parse_router_args(["--api-key", "flag-key", "--tenant-api-key", "red:flag-red"])
        assert by_value.api_key_file is None
        assert by_value.tenant_api_keys_file is None
        assert by_value.control_plane_api_keys_file is None

    def test_the_binding_reads_a_key_file_and_refuses_a_key_given_twice(self, tmp_path):
        """A RouterArgs naming a key file alone is taken: the binding reads the
        file as the CLI does. A key beside a file holding another is refused
        by the file's path; no refusal carries a key."""
        key_file = tmp_path / "api-key"
        key_file.write_text("file-shared-key\n")
        tenants = tmp_path / "tenants"
        tenants.write_text("red:file-red\n")
        operators = tmp_path / "control-plane-keys"
        operators.write_text("ops:Ops:admin:file-ops-key\n")
        worker_urls = ["http://localhost:8000"]
        Router.from_args(
            RouterArgs(
                worker_urls=worker_urls,
                api_key_file=str(key_file),
                tenant_api_keys_file=str(tenants),
                control_plane_api_keys_file=str(operators),
            )
        )
        with pytest.raises(ValueError, match=r"^api_key_file \S+ no longer holds the api_key"):
            Router.from_args(
                RouterArgs(worker_urls=worker_urls, api_key="k", api_key_file=str(key_file))
            )
        with pytest.raises(ValueError, match=r"^tenant_api_keys and tenant_api_keys_file"):
            Router.from_args(
                RouterArgs(
                    worker_urls=worker_urls,
                    tenant_api_keys=[("red", "k")],
                    tenant_api_keys_file=str(tenants),
                )
            )
        with pytest.raises(ValueError, match=r"^control_plane_auth.api_keys and") as excinfo:
            Router.from_args(
                RouterArgs(
                    worker_urls=worker_urls,
                    control_plane_api_keys=[("ops", "Ops", "k", "admin")],
                    control_plane_api_keys_file=str(operators),
                )
            )
        assert "file-ops-key" not in str(excinfo.value)

    def test_the_key_files_are_watched_only_when_asked(self):
        assert parse_router_args([]).secrets_auto_reload is False
        assert parse_router_args(["--secrets-auto-reload"]).secrets_auto_reload is True

    def test_secrets_are_read_from_files(self, tmp_path, monkeypatch):
        """A store URL file is read whole with its trailing newline dropped; a
        key file reaches the arguments as its path, for the binding to read.
        Each file is named by its flag or its environment variable."""
        api_key = tmp_path / "api-key"
        api_key.write_text("file-shared-key\n")
        tenants = tmp_path / "tenants"
        tenants.write_text(
            "# the tenants\r\n\nred:file-red\r\n  blue : file-blue  \n\n# trailing\n"
        )
        pg = tmp_path / "pg-url"
        pg.write_text("postgresql://u:file-pg@db.example:5432/smg")
        redis = tmp_path / "redis-url"
        redis.write_text("  redis://:file-redis@cache.example:6379/1\n\n")
        operators = tmp_path / "control-plane-keys"
        operators.write_text(
            "# the operators\n\nops:Ops:admin:file-ops-key\r\n  ro:Read:user:file-ro-key  \n"
        )

        by_flag = parse_router_args(
            [
                "--api-key-file",
                str(api_key),
                "--tenant-api-keys-file",
                str(tenants),
                "--control-plane-api-keys-file",
                str(operators),
                "--history-backend",
                "postgres",
                "--postgres-db-url-file",
                str(pg),
            ]
        )
        assert by_flag.api_key is None and by_flag.api_key_file == str(api_key)
        assert by_flag.tenant_api_keys == [] and by_flag.tenant_api_keys_file == str(tenants)
        assert by_flag.control_plane_api_keys == []
        assert by_flag.control_plane_api_keys_file == str(operators)
        assert by_flag.postgres_db_url == "postgresql://u:file-pg@db.example:5432/smg"

        monkeypatch.setenv("SMG_API_KEY_FILE", str(api_key))
        monkeypatch.setenv("SMG_TENANT_API_KEYS_FILE", str(tenants))
        monkeypatch.setenv("CONTROL_PLANE_API_KEYS_FILE", str(operators))
        monkeypatch.setenv("SMG_REDIS_URL_FILE", str(redis))
        by_env = parse_router_args(["--history-backend", "redis"])
        assert by_env.api_key is None and by_env.api_key_file == str(api_key)
        assert by_env.tenant_api_keys == [] and by_env.tenant_api_keys_file == str(tenants)
        assert by_env.control_plane_api_keys_file == str(operators)
        assert by_env.redis_url == "redis://:file-redis@cache.example:6379/1"

    @pytest.mark.parametrize(
        ("argv", "env", "flag"),
        [
            (["--api-key", "flag-secret", "--api-key-file", "FILE"], {}, "--api-key"),
            (["--api-key", "flag-secret"], {"SMG_API_KEY_FILE": "FILE"}, "--api-key"),
            ([], {"SMG_API_KEY": "env-secret", "SMG_API_KEY_FILE": "FILE"}, "--api-key"),
            (["--api-key-file", "FILE"], {"SMG_API_KEY": "env-secret"}, "--api-key"),
            (
                ["--tenant-api-key", "red:flag-secret", "--tenant-api-keys-file", "FILE"],
                {},
                "--tenant-api-key",
            ),
            (
                ["--tenant-api-keys-file", "FILE"],
                {"SMG_TENANT_API_KEYS": "red:env-secret"},
                "--tenant-api-key",
            ),
            (
                [
                    "--control-plane-api-keys",
                    "ci:CI:admin:flag-secret",
                    "--control-plane-api-keys-file",
                    "FILE",
                ],
                {},
                "--control-plane-api-keys",
            ),
            (
                ["--control-plane-api-keys-file", "FILE"],
                {"CONTROL_PLANE_API_KEYS": "ci:CI:admin:env-secret"},
                "--control-plane-api-keys",
            ),
            (
                [
                    "--history-backend",
                    "postgres",
                    "--postgres-db-url",
                    "postgresql://u:flag-secret@db.example/smg",
                    "--postgres-db-url-file",
                    "FILE",
                ],
                {},
                "--postgres-db-url",
            ),
            (
                ["--history-backend", "redis"],
                {
                    "SMG_REDIS_URL": "redis://:env-secret@cache.example/0",
                    "SMG_REDIS_URL_FILE": "FILE",
                },
                "--redis-url",
            ),
        ],
    )
    def test_a_value_and_a_file_for_one_secret_are_refused(
        self, tmp_path, monkeypatch, argv, env, flag
    ):
        """A value (from the flag or the environment) and a file for the same
        secret are refused, whichever way each is given; the refusal names
        the sources and carries no value."""
        secret_file = tmp_path / "secret"
        secret_file.write_text("file-secret")
        argv = [arg.replace("FILE", str(secret_file)) for arg in argv]
        for name, value in env.items():
            monkeypatch.setenv(name, value.replace("FILE", str(secret_file)))

        with pytest.raises(ValueError, match="given twice") as excinfo:
            parse_router_args(argv)

        text = str(excinfo.value)
        file_flag = "--tenant-api-keys-file" if flag == "--tenant-api-key" else f"{flag}-file"
        assert flag in text and file_flag in text, text
        assert "SMG_" in text or "CONTROL_PLANE_API_KEYS" in text, text
        for secret in ("flag-secret", "env-secret", "file-secret"):
            assert secret not in text

    def test_secret_files_that_cannot_be_used_are_refused_by_path(self, tmp_path):
        missing = tmp_path / "missing"
        empty = tmp_path / "empty"
        empty.write_text("\n")
        two_lines = tmp_path / "two-lines"
        two_lines.write_text("first-secret\nsecond-secret\n")
        comments_only = tmp_path / "comments-only"
        comments_only.write_text("# nothing here\n\n")

        # The store URL files are the launcher's: refused by the flag and the path.
        for argv, flag, reason in [
            (
                ["--history-backend", "postgres", "--postgres-db-url-file", str(two_lines)],
                "--postgres-db-url-file",
                "more than one line",
            ),
            (
                ["--history-backend", "redis", "--redis-url-file", str(missing)],
                "--redis-url-file",
                "cannot be read",
            ),
        ]:
            with pytest.raises(ValueError) as excinfo:
                parse_router_args(argv)
            text = str(excinfo.value)
            assert flag in text and str(tmp_path) in text and reason in text, text
            assert "first-secret" not in text

        # The key files are the binding's: refused by the file's setting and the path.
        worker_urls = ["http://localhost:8000"]
        for kwargs, setting, reason in [
            ({"api_key_file": str(missing)}, "api-key-file", "cannot be read"),
            ({"api_key_file": str(empty)}, "api-key-file", "is empty"),
            ({"api_key_file": str(two_lines)}, "api-key-file", "more than one line"),
            (
                {"tenant_api_keys_file": str(comments_only)},
                "tenant-api-keys-file",
                "holds no entry",
            ),
            ({"tenant_api_keys_file": str(missing)}, "tenant-api-keys-file", "cannot be read"),
            (
                {"control_plane_api_keys_file": str(comments_only)},
                "control-plane-api-keys-file",
                "holds no entry",
            ),
            (
                {"control_plane_api_keys_file": str(missing)},
                "control-plane-api-keys-file",
                "cannot be read",
            ),
        ]:
            with pytest.raises(ValueError) as excinfo:
                Router.from_args(RouterArgs(worker_urls=worker_urls, **kwargs))
            text = str(excinfo.value)
            assert setting in text and str(tmp_path) in text and reason in text, text
            assert "first-secret" not in text

    def test_tenant_entries_from_the_environment_are_checked_like_the_flags(self, monkeypatch):
        monkeypatch.setenv("SMG_TENANT_API_KEYS", " , \n")
        with pytest.raises(ValueError, match="SMG_TENANT_API_KEYS is set but holds no entry"):
            parse_router_args([])

        monkeypatch.setenv("SMG_TENANT_API_KEYS", "no-separator-secret")
        with pytest.raises(ValueError, match="missing ':' separator") as excinfo:
            parse_router_args([])
        assert "no-separator-secret" not in str(excinfo.value)

    def test_store_url_files_are_read_for_the_selected_backend_alone(self, monkeypatch):
        monkeypatch.setenv("SMG_POSTGRES_DB_URL_FILE", "/nonexistent/pg-url")
        monkeypatch.setenv("SMG_REDIS_URL_FILE", "/nonexistent/redis-url")

        args = parse_router_args([])
        assert args.postgres_db_url is None
        assert args.redis_url is None

        with pytest.raises(ValueError, match="--postgres-db-url-file"):
            parse_router_args(["--history-backend", "postgres"])
        with pytest.raises(ValueError, match="--redis-url-file"):
            parse_router_args(["--history-backend", "redis"])

    def test_prefixed_secret_file_flags_reach_the_same_fields(self, tmp_path):
        api_key = tmp_path / "api-key"
        api_key.write_text("file-shared-key\n")
        tenants = tmp_path / "tenants"
        tenants.write_text("red:file-red\n")
        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        namespace = parser.parse_args(
            [
                "--router-api-key-file",
                str(api_key),
                "--router-tenant-api-keys-file",
                str(tenants),
            ]
        )

        args = RouterArgs.from_cli_args(namespace, use_router_prefix=True)

        assert args.api_key is None and args.api_key_file == str(api_key)
        assert args.tenant_api_keys == [] and args.tenant_api_keys_file == str(tenants)

    def test_the_help_names_the_sources_and_shows_no_value(self, monkeypatch):
        """The launcher's --help prints every default, so a secret from the
        environment is never a default: with the variables set, the help
        names them and shows none of their values."""
        from smg.launch_router import CustomHelpFormatter

        for name in SECRET_ENV_NAMES:
            monkeypatch.setenv(name, f"hunter2-{name.lower()}")
        parser = argparse.ArgumentParser(formatter_class=CustomHelpFormatter)
        RouterArgs.add_cli_args(parser)

        help_text = parser.format_help()

        for named in (
            "SMG_API_KEY",
            "--api-key-file",
            "SMG_TENANT_API_KEYS",
            "--tenant-api-keys-file",
            "CONTROL_PLANE_API_KEYS",
            "--control-plane-api-keys-file",
            "CONTROL_PLANE_API_KEYS_FILE",
            "SMG_POSTGRES_DB_URL",
            "--postgres-db-url-file",
            "SMG_REDIS_URL",
            "--redis-url-file",
        ):
            assert named in help_text, named
        assert "hunter2" not in help_text


def _prefixed(argv: list[str]) -> RouterArgs:
    parser = argparse.ArgumentParser()
    RouterArgs.add_cli_args(parser, use_router_prefix=True)
    return RouterArgs.from_cli_args(parser.parse_args(argv), use_router_prefix=True)


def _rust_router_kwargs(**fields) -> dict:
    with patch("smg.router._Router") as rust_router:
        Router.from_args(RouterArgs(worker_urls=["http://w:8000"], **fields))
    return dict(rust_router.call_args.kwargs)


class TestEngineMetrics:
    """--engine-metrics is a launcher option, off by default as on the Rust CLI, and
    reaches the Rust router; the launcher had no way to ask for the engine gauges
    without a load-aware policy."""

    def test_off_by_default(self):
        assert RouterArgs().engine_metrics is False
        assert parse_router_args([]).engine_metrics is False

    def test_flag_turns_it_on(self):
        assert parse_router_args(["--engine-metrics"]).engine_metrics is True

    def test_router_prefixed_spelling(self):
        assert _prefixed(["--router-engine-metrics"]).engine_metrics is True

    def test_reaches_the_rust_router(self):
        assert _rust_router_kwargs(engine_metrics=True)["engine_metrics"] is True
        assert _rust_router_kwargs()["engine_metrics"] is False


class TestDebugHeaders:
    """--debug-headers is off by default, as on the Rust CLI, and reaches the Rust
    router: a launcher-started router keeps the routed worker's address off its
    responses unless asked."""

    def test_off_by_default(self):
        assert RouterArgs().debug_headers is False
        assert parse_router_args([]).debug_headers is False

    def test_flag_turns_it_on(self):
        assert parse_router_args(["--debug-headers"]).debug_headers is True
        assert _prefixed(["--router-debug-headers"]).debug_headers is True

    def test_reaches_the_rust_router(self):
        assert _rust_router_kwargs(debug_headers=True)["debug_headers"] is True
        assert _rust_router_kwargs()["debug_headers"] is False


class TestPdPairingMode:
    """--pd-pairing-mode takes the Rust CLI's choices with its default (lenient) and
    reaches the Rust router; a launcher-started router always paired leniently."""

    def test_default_is_the_rust_cli_default(self):
        assert RouterArgs().pd_pairing_mode == "lenient"
        assert parse_router_args([]).pd_pairing_mode == "lenient"

    @pytest.mark.parametrize("mode", ["off", "lenient", "strict"])
    def test_each_choice_parses(self, mode):
        assert parse_router_args(["--pd-pairing-mode", mode]).pd_pairing_mode == mode
        assert _prefixed(["--router-pd-pairing-mode", mode]).pd_pairing_mode == mode

    def test_an_unknown_mode_is_refused_at_parse_time(self):
        with pytest.raises(SystemExit):
            parse_router_args(["--pd-pairing-mode", "sideways"])

    def test_reaches_the_rust_router(self):
        assert _rust_router_kwargs(pd_pairing_mode="strict")["pd_pairing_mode"] == "strict"


class TestGrandCentral:
    def test_the_switch_and_document_have_defaults(self):
        for args in (RouterArgs(), parse_router_args([])):
            assert args.grand_central == "off"
            assert args.policy_spec is None

    @pytest.mark.parametrize("value", ["on", "off"])
    def test_the_switch_parses_each_choice(self, value):
        assert parse_router_args(["--grand-central", value]).grand_central == value
        assert _prefixed(["--router-grand-central", value]).grand_central == value
        # The option's name before the rename parses onto the same field.
        assert parse_router_args(["--policy-controller", value]).grand_central == value
        assert _prefixed(["--router-policy-controller", value]).grand_central == value

    def test_an_unknown_switch_value_is_refused(self):
        with pytest.raises(SystemExit):
            parse_router_args(["--grand-central", "other"])

    def test_the_document_path_survives_parsing(self):
        assert parse_router_args(["--policy-spec", "routing.yaml"]).policy_spec == "routing.yaml"
        assert _prefixed(["--router-policy-spec", "routing.yaml"]).policy_spec == "routing.yaml"

    def test_the_switch_and_document_reach_the_native_constructor(self):
        keywords = _rust_router_kwargs(grand_central="on", policy_spec="routing.yaml")
        assert keywords["grand_central"] == "on"
        assert keywords["policy_spec"] == "routing.yaml"

    def test_the_two_policy_spec_switches_are_off_by_default(self):
        for args in (RouterArgs(), parse_router_args([])):
            assert args.print_policy_spec is False
            assert args.check_policy_spec is False

    def test_the_two_policy_spec_switches_parse(self):
        assert parse_router_args(["--print-policy-spec"]).print_policy_spec is True
        checked = parse_router_args(["--policy-spec", "routing.yaml", "--check-policy-spec"])
        assert checked.check_policy_spec is True
        assert checked.policy_spec == "routing.yaml"

    @pytest.mark.parametrize(
        ("line", "said"),
        [
            (["--check-policy-spec"], "--check-policy-spec needs --policy-spec FILE"),
            (
                ["--print-policy-spec", "--policy-spec", "routing.yaml"],
                "--print-policy-spec cannot be used with --policy-spec",
            ),
            (
                ["--print-policy-spec", "--check-policy-spec"],
                "--print-policy-spec cannot be used with --check-policy-spec",
            ),
        ],
    )
    def test_the_parser_refuses_what_the_cli_refuses_of_the_two_switches(self, line, said, capsys):
        with pytest.raises(SystemExit) as refused:
            parse_router_args(line)
        assert refused.value.code == 2
        assert said in capsys.readouterr().err

    @pytest.mark.parametrize("switch", ["--router-print-policy-spec", "--router-check-policy-spec"])
    def test_the_serving_command_takes_neither_switch(self, switch):
        with pytest.raises(SystemExit):
            _prefixed([switch])

    def test_the_two_policy_spec_switches_reach_the_native_constructor(self):
        keywords = _rust_router_kwargs(print_policy_spec=True)
        assert keywords["print_policy_spec"] is True
        assert keywords["check_policy_spec"] is False

    def test_a_controllers_address_is_unset_by_default(self):
        for args in (RouterArgs(), parse_router_args([])):
            assert args.grand_central_address is None
        assert _rust_router_kwargs()["grand_central_address"] is None

    def test_a_controllers_address_survives_parsing(self):
        address = "controller:30100"
        parsed = parse_router_args(["--grand-central-address", address])
        assert parsed.grand_central_address == address
        prefixed = _prefixed(["--router-grand-central-address", address])
        assert prefixed.grand_central_address == address

    def test_a_controllers_address_reaches_the_native_constructor(self):
        address = "controller:30100"
        keywords = _rust_router_kwargs(grand_central="on", grand_central_address=address)
        assert keywords["grand_central_address"] == address

    def test_the_root_of_a_controllers_dial_is_unset_by_default(self):
        for args in (RouterArgs(), parse_router_args([])):
            assert args.grand_central_ca_cert_path is None
        assert _rust_router_kwargs()["grand_central_ca_cert_path"] is None

    def test_the_root_of_a_controllers_dial_survives_parsing(self):
        root = "/etc/smg/controller/ca.crt"
        parsed = parse_router_args(["--grand-central-ca-cert-path", root])
        assert parsed.grand_central_ca_cert_path == root
        prefixed = _prefixed(["--router-grand-central-ca-cert-path", root])
        assert prefixed.grand_central_ca_cert_path == root

    def test_the_root_of_a_controllers_dial_reaches_the_native_constructor(self):
        root = "/etc/smg/controller/ca.crt"
        keywords = _rust_router_kwargs(
            grand_central="on",
            grand_central_address="controller:30100",
            grand_central_ca_cert_path=root,
        )
        assert keywords["grand_central_ca_cert_path"] == root

    def test_controller_client_cert_and_key_default_parse_and_reach_native(self):
        cert = "/etc/smg/controller/client.crt"
        key = "/etc/smg/controller/client.key"
        for args in (RouterArgs(), parse_router_args([])):
            assert args.grand_central_client_cert_path is None
            assert args.grand_central_client_key_path is None
        defaults = _rust_router_kwargs()
        assert defaults["grand_central_client_cert_path"] is None
        assert defaults["grand_central_client_key_path"] is None
        parsed = parse_router_args(
            [
                "--grand-central-client-cert-path",
                cert,
                "--grand-central-client-key-path",
                key,
            ]
        )
        assert parsed.grand_central_client_cert_path == cert
        assert parsed.grand_central_client_key_path == key
        prefixed = _prefixed(
            [
                "--router-grand-central-client-cert-path",
                cert,
                "--router-grand-central-client-key-path",
                key,
            ]
        )
        assert prefixed.grand_central_client_cert_path == cert
        assert prefixed.grand_central_client_key_path == key
        keywords = _rust_router_kwargs(
            grand_central="on",
            grand_central_address="controller:30100",
            grand_central_ca_cert_path="/etc/smg/controller/ca.crt",
            grand_central_client_cert_path=cert,
            grand_central_client_key_path=key,
        )
        assert keywords["grand_central_client_cert_path"] == cert
        assert keywords["grand_central_client_key_path"] == key

    def test_an_omitted_policy_stays_unset_through_parsing_and_keyword_conversion(self):
        assert parse_router_args([]).policy is None
        assert _prefixed([]).policy is None
        assert _rust_router_kwargs()["policy"] is None
        assert _prefixed(["--router-policy", "cache_aware"]).policy == "cache_aware"

    @pytest.mark.parametrize(
        ("policies", "message"),
        [
            (
                {"prefill_policy": "random"},
                "Using --prefill-policy 'random' for prefill nodes and --policy 'cache_aware' for decode nodes.",
            ),
            (
                {"decode_policy": "random"},
                "Using --policy 'cache_aware' for prefill nodes and --decode-policy 'random' for decode nodes.",
            ),
            (
                {"prefill_policy": "random", "decode_policy": "random"},
                "Both --prefill-policy and --decode-policy are specified. "
                "The main --policy flag will be ignored for PD mode.",
            ),
        ],
    )
    def test_pd_policy_messages_use_the_default_without_a_document(self, caplog, policies, message):
        args = RouterArgs(pd_disaggregation=True, **policies)
        with caplog.at_level(logging.INFO):
            args._validate_router_args()
            assert caplog.messages == [message]
            caplog.clear()
            args.policy_spec = "routing.yaml"
            args._validate_router_args()
            assert caplog.messages == []

    @pytest.mark.parametrize(
        ("flags", "policy"),
        [
            ([], "passthrough"),
            (["--router-grand-central", "on", "--router-policy-spec", "routing.yaml"], None),
        ],
    )
    def test_single_worker_serve_preserves_the_policy_when_given_a_document(self, flags, policy):
        from smg.serve import ServeOrchestrator

        parser = argparse.ArgumentParser()
        RouterArgs.add_cli_args(parser, use_router_prefix=True)
        args = parser.parse_args(flags)
        args.data_parallel_size = 1
        with patch("smg.serve.BACKEND_LAUNCHERS", {"worker": object}):
            assert ServeOrchestrator("worker", args, [])._build_router_args().policy == policy


class TestPowerOfTwoLoadMetric:
    """--power-of-two-load-metric takes resident_tokens:<request_tokens> besides the
    metric names, and refuses it without a non-negative cost at parse time."""

    def test_resident_tokens_parses(self):
        args = parse_router_args(["--power-of-two-load-metric", "resident_tokens:62500"])
        assert args.power_of_two_load_metric == "resident_tokens:62500"

    def test_resident_tokens_without_a_cost_is_refused(self):
        with pytest.raises(SystemExit):
            parse_router_args(["--power-of-two-load-metric", "resident_tokens"])


class TestGroupedDpSticky:
    """--grouped-dp-sticky takes the Rust CLI's choices with its default (off: no
    request is pinned to an engine of a grouped worker) and reaches the Rust router."""

    def test_default_is_the_rust_cli_default(self):
        assert RouterArgs().grouped_dp_sticky == "off"
        assert parse_router_args([]).grouped_dp_sticky == "off"

    @pytest.mark.parametrize("mode", ["off", "hash"])
    def test_each_choice_parses(self, mode):
        assert parse_router_args(["--grouped-dp-sticky", mode]).grouped_dp_sticky == mode
        assert _prefixed(["--router-grouped-dp-sticky", mode]).grouped_dp_sticky == mode

    def test_an_unknown_mode_is_refused_at_parse_time(self):
        with pytest.raises(SystemExit):
            parse_router_args(["--grouped-dp-sticky", "round_robin"])

    def test_reaches_the_rust_router(self):
        assert _rust_router_kwargs(grouped_dp_sticky="hash")["grouped_dp_sticky"] == "hash"
        assert _rust_router_kwargs()["grouped_dp_sticky"] == "off"


class TestRuntimeWorkerThreads:
    """--runtime-worker-threads is a launcher option, unset by default as on the Rust
    CLI (the runtime's own size), and reaches the Rust router; a negative count is
    refused at parse time, zero by the router's validation as on the CLI."""

    def test_unset_by_default(self):
        assert RouterArgs().runtime_worker_threads is None
        assert parse_router_args([]).runtime_worker_threads is None

    def test_value_lands_on_the_dataclass(self):
        assert parse_router_args(["--runtime-worker-threads", "4"]).runtime_worker_threads == 4

    def test_negative_is_refused_at_parse_time(self):
        with pytest.raises(SystemExit):
            parse_router_args(["--runtime-worker-threads", "-1"])

    def test_router_prefixed_spelling(self):
        assert _prefixed(["--router-runtime-worker-threads", "3"]).runtime_worker_threads == 3

    def test_reaches_the_rust_router(self):
        assert _rust_router_kwargs(runtime_worker_threads=2)["runtime_worker_threads"] == 2
        assert _rust_router_kwargs()["runtime_worker_threads"] is None


class TestWebrtcOptions:
    """--webrtc-bind-addr (an IP address) and --webrtc-stun-server (host:port or
    none) are launcher options, unset by default as on the Rust CLI, and reach the
    Rust router."""

    def test_unset_by_default(self):
        router_args = parse_router_args([])
        assert router_args.webrtc_bind_addr is None
        assert router_args.webrtc_stun_server is None

    @pytest.mark.parametrize("address", ["127.0.0.1", "0.0.0.0", "::1", "::"])
    def test_bind_addr_takes_an_ip_address(self, address):
        assert parse_router_args(["--webrtc-bind-addr", address]).webrtc_bind_addr == address

    @pytest.mark.parametrize(
        "value", ["localhost", "127.0.0.1:3478", "[::1]", "", " 127.0.0.1 ", " "]
    )
    def test_bind_addr_refuses_what_is_not_an_ip_address(self, value):
        # Blank and padded values are refused too, as the CLI refuses them: an
        # unset variable must not fall back to the default without a word.
        with pytest.raises(SystemExit):
            parse_router_args(["--webrtc-bind-addr", value])

    def test_runtime_worker_threads_must_be_at_least_one(self):
        assert parse_router_args(["--runtime-worker-threads", "1"]).runtime_worker_threads == 1
        assert parse_router_args(["--runtime-worker-threads", "8"]).runtime_worker_threads == 8
        for value in ["0", "-1"]:
            with pytest.raises(SystemExit):
                parse_router_args(["--runtime-worker-threads", value])

    @pytest.mark.parametrize("server", ["stun.example.net:3478", "none"])
    def test_stun_server_value(self, server):
        assert parse_router_args(["--webrtc-stun-server", server]).webrtc_stun_server == server

    def test_router_prefixed_spellings(self):
        router_args = _prefixed(
            ["--router-webrtc-bind-addr", "::1", "--router-webrtc-stun-server", "none"]
        )
        assert router_args.webrtc_bind_addr == "::1"
        assert router_args.webrtc_stun_server == "none"

    def test_reach_the_rust_router(self):
        kwargs = _rust_router_kwargs(webrtc_bind_addr="127.0.0.1", webrtc_stun_server="none")
        assert kwargs["webrtc_bind_addr"] == "127.0.0.1"
        assert kwargs["webrtc_stun_server"] == "none"


class TestJwtRoleClaim:
    """--jwt-role-claim is a launcher option with the Rust CLI's default (roles) and
    reaches the JWT configuration, not the router's own arguments; a
    launcher-started router always read the role from the roles claim."""

    def test_default_is_the_rust_cli_default(self):
        assert RouterArgs().jwt_role_claim == "roles"
        assert parse_router_args([]).jwt_role_claim == "roles"

    def test_value_lands_on_the_dataclass(self):
        assert parse_router_args(["--jwt-role-claim", "groups"]).jwt_role_claim == "groups"

    def test_router_prefixed_spelling(self):
        assert _prefixed(["--router-jwt-role-claim", "groups"]).jwt_role_claim == "groups"

    def test_reaches_the_jwt_configuration(self):
        kwargs = _rust_router_kwargs(
            jwt_issuer="https://issuer.example", jwt_audience="aud", jwt_role_claim="groups"
        )
        assert "jwt_role_claim" not in kwargs
        assert kwargs["control_plane_auth"].jwt.role_claim == "groups"

    def test_default_reaches_the_jwt_configuration(self):
        kwargs = _rust_router_kwargs(jwt_issuer="https://issuer.example", jwt_audience="aud")
        assert kwargs["control_plane_auth"].jwt.role_claim == "roles"
